//! Device test of the GDP conv and recurrent kernels against the CPU references at NemoChonk's geometry: sequences in
//! non-trivial state slots, keeping the states after the last two tokens (one overwrites the slot it starts from).
//! Run on the Gaudi host: `cargo run --release -p yage-kernels --example gdp [window...]`, or `... -- bench`.
mod common;

use std::error::Error;
use std::time::Instant;

use common::model::gdp::{CONV, DECAY_COL, EPS, GATE_COL, HEADS, PROJ};
use common::{Diff, Rng, bytes};
use half::bf16;
use hpu::{DType, Device, Graph, Recipe, Stream};
use yage_kernels::gdp::{self, ALPHA, DK, DV, Front, GATES, Recurrent};

const POOL: usize = 6;
/// Per sequence: the slot read, the first slot written.
const SLOTS: [[i32; 2]; 2] = [[2, 2], [0, 4]];
const SNAPSHOTS: usize = 2;

struct Weights {
    conv: Vec<bf16>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<bf16>,
}

impl Weights {
    fn random(rng: &mut Rng) -> Weights {
        let conv = rng.bf16s(4 * CONV, 0.4);
        let a_log = (0..HEADS).map(|_| bf16::from_f32((1.0 + 15.0 * rng.uniform()).ln()).to_f32()).collect();
        let dt_bias = (0..HEADS).map(|_| bf16::from_f32(rng.normal() - 2.0).to_f32()).collect();
        let norm = rng.bf16s(HEADS * DV, 0.1).iter().map(|v| bf16::from_f32(1.0 + v.to_f32())).collect();
        Weights { conv, a_log, dt_bias, norm }
    }
}

fn max_abs(got: &[bf16], want: &[bf16]) -> f32 {
    got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a.to_f32() - b.to_f32()).abs()))
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    if args.iter().any(|a| a == "bench") {
        return bench(&device, &stream);
    }
    let windows: Vec<usize> = args.iter().filter_map(|s| s.parse().ok()).collect();
    let windows = if windows.is_empty() { vec![1, 4, 19] } else { windows };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let weights = Weights::random(&mut rng);

    let mut failed = false;
    for window in windows {
        failed |= check(&device, &stream, &mut rng, &weights, window, false)?;
        if window >= 64 && window.is_multiple_of(64) {
            failed |= check(&device, &stream, &mut rng, &weights, window, true)?;
        }
    }
    if failed {
        return Err("mismatch beyond tolerance".into());
    }
    Ok(())
}

fn graph(device: &Device, batch: usize, window: usize, chunked: bool) -> hpu::Result<Recipe> {
    let (b, w) = (batch as u64, window as u64);
    let mut g = Graph::new(device);
    let proj = g.external("proj", DType::BF16, &[b, w, PROJ as u64])?;
    let weight = g.external("conv_weight", DType::BF16, &[4, CONV as u64])?;
    let slots = g.external("slots", DType::I32, &[b, 2])?;
    let conv_state = g.external("conv_state", DType::BF16, &[POOL as u64, 3, CONV as u64])?;
    let qkv = g.external("qkv", DType::BF16, &[b, w, CONV as u64])?;
    let a_log = g.external("a_log", DType::F32, &[HEADS as u64])?;
    let dt_bias = g.external("dt_bias", DType::F32, &[HEADS as u64])?;
    let gates = g.external("gates", DType::F32, &[b, w, GATES as u64])?;
    let norm = g.external("norm", DType::BF16, &[(HEADS * DV) as u64])?;
    let state = g.external("state", DType::F32, &[POOL as u64, HEADS as u64, DK as u64, DV as u64])?;
    let out = g.external("out", DType::BF16, &[b, w, (HEADS * DV) as u64])?;
    let front = Front {
        proj,
        logit_col: DECAY_COL,
        weight,
        a_log,
        dt_bias,
        slots,
        state: conv_state,
        snapshots: SNAPSHOTS,
        qkv,
        gates,
    };
    gdp::front(&mut g, &front)?;
    let core =
        Recurrent { qkv, proj, gate_col: GATE_COL, gates, norm, eps: EPS, slots, state, snapshots: SNAPSHOTS, out };
    if chunked {
        gdp::prefill(&mut g, &core)?;
    } else {
        gdp::recurrent(&mut g, &core)?;
    }
    g.compile(&format!("example_gdp_{window}_{chunked}"))
}

/// One window: the recurrent kernel on every sequence of `SLOTS`, or (`chunked`) the prefill kernel on the first.
fn check(
    device: &Device,
    stream: &Stream,
    rng: &mut Rng,
    weights: &Weights,
    window: usize,
    chunked: bool,
) -> Result<bool, Box<dyn Error>> {
    let mut failed = false;
    let batch = if chunked { 1 } else { SLOTS.len() };
    let recipe = graph(device, batch, window, chunked)?;

    let proj_v = rng.bf16s(batch * window * PROJ, 1.0);
    let conv_state_v = rng.bf16s(POOL * 3 * CONV, 1.0);
    let state_v: Vec<f32> = (0..POOL * HEADS * DK * DV).map(|_| 0.05 * rng.normal()).collect();
    let started = Instant::now();
    let result = common::run(
        &recipe,
        stream,
        &[
            ("proj", bytes(&proj_v)),
            ("conv_weight", bytes(&weights.conv)),
            ("slots", bytes(SLOTS[..batch].as_flattened())),
            ("conv_state", bytes(&conv_state_v)),
            ("a_log", bytes(&weights.a_log)),
            ("dt_bias", bytes(&weights.dt_bias)),
            ("norm", bytes(&weights.norm)),
            ("state", bytes(&state_v)),
        ],
    )?;
    let elapsed = started.elapsed();
    let got_qkv: &[bf16] = result.get("qkv");
    let got_conv_state: &[bf16] = result.get("conv_state");
    let got_gates: &[f32] = result.get("gates");
    let got_out: &[bf16] = result.get("out");
    let got_state: &[f32] = result.get("state");

    // The references run token by token from the slot read; the states after the last tokens go to the slots
    // written, every other slot keeps its contents.
    let (mut want_conv_state, mut want_state) = (conv_state_v.clone(), state_v.clone());
    let (mut conv_h, mut out_h) = (Diff::default(), Diff::default());
    let (mut state_err, mut gate_err, mut out_err) = (0f32, 0f32, 0f32);
    let kept = window - SNAPSHOTS.min(window);
    let (conv_size, state_size) = (3 * CONV, HEADS * DK * DV);
    for (i, &[read, first]) in SLOTS[..batch].iter().enumerate() {
        let (read, first) = (read as usize, first as usize);
        let proj_i = &proj_v[i * window * PROJ..][..window * PROJ];
        let mut cs = conv_state_v[read * conv_size..][..conv_size].to_vec();
        let mut want_qkv = Vec::new();
        for (t, row) in proj_i.chunks(PROJ).enumerate() {
            want_qkv.extend(gdp::conv_reference(row, PROJ, &weights.conv, &mut cs));
            if t >= kept {
                want_conv_state[(first + t - kept) * conv_size..][..conv_size].copy_from_slice(&cs);
            }
        }
        let got_qkv_i = &got_qkv[i * window * CONV..][..window * CONV];
        conv_h += Diff::of(got_qkv_i, &want_qkv);

        let got_gates_i = &got_gates[i * window * GATES..][..window * GATES];
        let want_gates = gdp::gates_reference(proj_i, PROJ, DECAY_COL, &weights.a_log, &weights.dt_bias);
        for (row_got, row_want) in got_gates_i.chunks(GATES).zip(want_gates.chunks(GATES)) {
            for k in (HEADS..HEADS * 4).chain(ALPHA..ALPHA + HEADS).chain(gdp::LOG_DECAY..gdp::LOG_DECAY + HEADS) {
                let (a, b) = (row_got[k], row_want[k]);
                gate_err = gate_err.max((a - b).abs() / b.abs().max(f32::MIN_POSITIVE));
            }
        }

        // The normalized outputs are O(1); where a dot cancels, fp32 order differences show as many ulps of a small
        // value, so the check is on absolute error. The recurrence runs on the device's conv output and gates, so
        // its check is independent of theirs.
        let mut s = state_v[read * state_size..][..state_size].to_vec();
        let mut want_out = Vec::new();
        for t in 0..window {
            let (qkv_t, proj_t) = (&got_qkv_i[t * CONV..][..CONV], &proj_i[t * PROJ..][..PROJ]);
            let gates_t = &got_gates_i[t * GATES..][..GATES];
            let norm = &weights.norm;
            want_out.extend(gdp::recurrent_reference(qkv_t, proj_t, PROJ, GATE_COL, gates_t, norm, EPS, &mut s));
            if !chunked && t >= kept {
                want_state[(first + t - kept) * state_size..][..state_size].copy_from_slice(&s);
            }
        }
        if chunked {
            let mut start = state_v[read * state_size..][..state_size].to_vec();
            let norm = &weights.norm;
            let hopper = gdp::prefill_reference(got_qkv_i, proj_i, PROJ, GATE_COL, got_gates_i, norm, EPS, &mut start);
            let slot = (first + SNAPSHOTS - 1) * state_size;
            want_state[slot..][..state_size].copy_from_slice(&start);
            println!("FLA vs recurrent: max output delta {:.3e}", max_abs(&hopper, &want_out));
            want_out = hopper;
        }
        let got_out_i = &got_out[i * window * HEADS * DV..][..window * HEADS * DV];
        out_err = out_err.max(max_abs(got_out_i, &want_out));
        out_h += Diff::of(got_out_i, &want_out);
    }
    for (slot, (got_s, want_s)) in got_state.chunks(state_size).zip(want_state.chunks(state_size)).enumerate() {
        let written = SLOTS[..batch].iter().any(|&[_, first]| {
            let end = first as usize + SNAPSHOTS.min(window);
            (end - if chunked { 1 } else { SNAPSHOTS.min(window) }..end).contains(&slot)
        });
        if !written && got_s != want_s {
            eprintln!("W={window} modified unused state slot {slot}");
            failed = true;
        }
        let scale = want_s.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (a, b) in got_s.iter().zip(want_s) {
            state_err = state_err.max((a - b).abs() / scale);
        }
    }
    let conv_state_ok = got_conv_state == &want_conv_state[..];
    println!(
        "W={window:<3} B={batch} | conv: {conv_h} | conv state {} | gates rel err {gate_err:.1e} | core out: {} equal, \
         {} at 1 ulp, {} more (max abs err {out_err:.1e}) | state max err {state_err:.2e} of max | {:.1} ms incl. \
         copies",
        if conv_state_ok { "exact" } else { "WRONG" },
        out_h.equal,
        out_h.one,
        out_h.more,
        elapsed.as_secs_f64() * 1e3
    );
    failed |= !conv_state_ok
        || conv_h.worst > 1
        || gate_err > 4e-6
        || !got_gates.iter().all(|v| v.is_finite())
        || !got_out.iter().all(|v| v.is_finite())
        || !got_state.iter().all(|v| v.is_finite());
    if chunked {
        let rms =
            (got_state.iter().zip(&want_state).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / state_size as f32).sqrt();
        failed |= out_err > 0.125 || state_err > 0.01 || rms > 0.0001 || out_h.more * 100 > got_out.len();
    } else {
        failed |= out_err > 2e-2 || state_err > 1e-4;
    }
    Ok(failed)
}

/// Device time of each kernel alone (zeroed data, one state slot per sequence).
fn bench(device: &Device, stream: &Stream) -> Result<(), Box<dyn Error>> {
    for (batch, window) in [(1u64, 1u64), (1, 4), (16, 1), (32, 1), (1, 512), (1, 4096), (1, 8192)] {
        let profile = std::env::var_os("HABANA_PROFILE").is_some();
        if profile && window != 4096 {
            continue;
        }
        let mut times = Vec::new();
        let core = if window >= 64 { "prefill" } else { "recurrent" };
        for kernel in ["conv", core] {
            let mut g = Graph::new(device);
            let proj = g.external("proj", DType::BF16, &[batch, window, PROJ as u64])?;
            let slots = g.external("slots", DType::I32, &[batch, 2])?;
            let qkv = g.external("qkv", DType::BF16, &[batch, window, CONV as u64])?;
            let gates = g.external("gates", DType::F32, &[batch, window, GATES as u64])?;
            if kernel == "conv" {
                let f = Front {
                    proj,
                    logit_col: DECAY_COL,
                    weight: g.external("conv_weight", DType::BF16, &[4, CONV as u64])?,
                    a_log: g.external("a_log", DType::F32, &[HEADS as u64])?,
                    dt_bias: g.external("dt_bias", DType::F32, &[HEADS as u64])?,
                    slots,
                    state: g.external("conv_state", DType::BF16, &[batch, 3, CONV as u64])?,
                    snapshots: 1,
                    qkv,
                    gates,
                };
                gdp::front(&mut g, &f)?;
            } else {
                let r = Recurrent {
                    qkv,
                    proj,
                    gate_col: GATE_COL,
                    gates,
                    norm: g.external("norm", DType::BF16, &[(HEADS * DV) as u64])?,
                    eps: EPS,
                    slots,
                    state: g.external("state", DType::F32, &[batch, HEADS as u64, DK as u64, DV as u64])?,
                    snapshots: 1,
                    out: g.external("out", DType::BF16, &[batch, window, (HEADS * DV) as u64])?,
                };
                if kernel == "prefill" {
                    gdp::prefill(&mut g, &r)?;
                } else {
                    gdp::recurrent(&mut g, &r)?;
                }
            }
            let recipe = g.compile(&format!("bench_gdp_{kernel}_{batch}x{window}"))?;
            if kernel == "prefill" {
                println!("W={window} workspace {:.1} MiB", recipe.workspace_bytes() as f64 / 1048576.);
            }
            times.push(recipe.benchmark(stream, if profile { 1 } else { 20 })?);
        }
        let tokens = (batch * window) as f64;
        println!(
            "B={batch:<3} W={window:<4} | conv {:>8.1} us | {core} {:>8.1} us | {:.2} us per token",
            times[0].as_secs_f64() * 1e6,
            times[1].as_secs_f64() * 1e6,
            (times[0] + times[1]).as_secs_f64() * 1e6 / tokens
        );
    }
    Ok(())
}
