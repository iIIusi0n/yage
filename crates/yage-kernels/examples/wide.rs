//! Device test of the wide-residual step, every variant, against the CPU reference. Written streams must match bit
//! for bit; normed outputs may differ by one BF16 ulp where the fp32 sum of squares is added in another order.
//! Run on the Gaudi host: `cargo run --release -p yage-kernels --example wide [tokens...]`.
mod common;

use std::error::Error;

use common::{Rng, bytes, compare};
use half::bf16;
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::smqa;
use yage_kernels::wide::{self, Read, Read0, ReadOut, Write, WriteLogits};

const HIDDEN: usize = 3072;
const EPS: [f32; 2] = [1e-5, 1e-6];

fn logits(rng: &mut Rng, center: f32) -> [f32; 3] {
    [0, 1, 2].map(|_| center + rng.normal())
}

fn bits_differ(got: &[bf16], want: &[bf16]) -> usize {
    got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count()
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let token_counts: Vec<usize> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let token_counts = if token_counts.is_empty() { vec![1, 5, 200] } else { token_counts };
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut failed = false;

    for tokens in token_counts {
        for (write, extra, reads) in
            [(false, false, 1), (false, false, 2), (true, false, 1), (true, false, 2), (true, true, 1), (true, true, 2)]
        {
            for quant in [false, true] {
                let variant = Variant { tokens, write, extra, reads, quant };
                failed |= variant.check(&device, &stream, &mut rng)?;
            }
        }
    }
    if failed {
        return Err("mismatch beyond tolerance".into());
    }
    Ok(())
}

/// One kernel of the step: with or without the write (and its extra term), and one or two normed reads.
struct Variant {
    tokens: usize,
    write: bool,
    extra: bool,
    reads: usize,
    quant: bool,
}

impl Variant {
    fn check(&self, device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
        let Variant { tokens, write, extra, reads, quant } = *self;
        let streams = rng.bf16s(tokens * 3 * HIDDEN, 2.0);
        let update = rng.bf16s(tokens * HIDDEN, 0.7);
        let extra_v = rng.bf16s(tokens * HIDDEN, 0.7);
        let norms = [rng.bf16s(HIDDEN, 0.2), rng.bf16s(HIDDEN, 0.2)]
            .map(|n| -> Vec<bf16> { n.iter().map(|v| bf16::from_f32(1.0 + v.to_f32())).collect() });
        let write_logits = WriteLogits { write: logits(rng, -4.0), retention: logits(rng, 6.0) };
        let (read, read2) = (logits(rng, 0.0), logits(rng, 0.0));
        let coeffs = wide::coefficients(write.then_some(&write_logits), &read, (reads == 2).then_some(&read2));

        let (t, h) = (tokens as u64, HIDDEN as u64);
        let mut g = Graph::new(device);
        let s_id = g.external("streams", DType::BF16, &[t, 3, h])?;
        let w = if write {
            let update = g.external("update", DType::BF16, &[t, h])?;
            let extra = if extra { Some(g.external("extra", DType::BF16, &[t, h])?) } else { None };
            let new_streams = g.external("new_streams", DType::BF16, &[t, 3, h])?;
            Some(Write { update, extra, new_streams })
        } else {
            None
        };
        let c_id = g.external("coeffs", DType::F32, &[wide::COEFFS as u64])?;
        let norm0 = g.external("norm0", DType::BF16, &[h])?;
        let out0 = if quant {
            ReadOut::Fp8 {
                values: g.external("out0_f8", DType::F8E4M3, &[t, h])?,
                scales: g.external("out0_s", DType::F32, &[t])?,
            }
        } else {
            ReadOut::Bf16(g.external("out0", DType::BF16, &[t, h])?)
        };
        let read0 = Read0 { norm: norm0, eps: EPS[0], out: out0 };
        let read1 = if reads == 2 {
            let norm = g.external("norm1", DType::BF16, &[h])?;
            let out = g.external("out1", DType::BF16, &[t, h])?;
            Some(Read { norm, eps: EPS[1], out })
        } else {
            None
        };
        wide::step_quant(&mut g, s_id, c_id, w, read0, read1)?;
        let name = format!("example_wide_{tokens}_{}{}{reads}_q{}", u8::from(write), u8::from(extra), u8::from(quant));
        let recipe = g.compile(&name)?;

        // The variant decides which of these tensors exist.
        let inputs = [
            ("streams", bytes(&streams)),
            ("update", bytes(&update)),
            ("extra", bytes(&extra_v)),
            ("coeffs", bytes(&coeffs)),
            ("norm0", bytes(&norms[0])),
            ("norm1", bytes(&norms[1])),
        ];
        let inputs: Vec<_> = inputs.into_iter().filter(|(name, _)| recipe.index(name).is_some()).collect();
        let out = common::run(&recipe, stream, &inputs)?;

        let write_args = write.then(|| (&update[..], extra.then_some(&extra_v[..])));
        let read_args: Vec<(&[bf16], f32)> = (0..reads).map(|r| (&norms[r][..], EPS[r])).collect();
        let (want_streams, want_outs) = wide::reference(&streams, HIDDEN, &coeffs, write_args, &read_args);
        let mut failed = false;
        let mut report = format!("T={tokens:<4} write={write:<5} extra={extra:<5} reads={reads} q={}", u8::from(quant));
        if let Some(want) = want_streams {
            let bad = bits_differ(out.get("new_streams"), &want);
            report += &format!(" | streams: {bad} differ");
            failed |= bad != 0;
        }
        if quant {
            let got_f8: &[u8] = out.bytes("out0_f8");
            let got_s: &[f32] = out.get("out0_s");
            let mut max_rel = 0.0f64;
            for t_i in 0..tokens {
                let want_row = &want_outs[0][t_i * HIDDEN..(t_i + 1) * HIDDEN];
                let mut err2 = 0.0f64;
                let mut ref2 = 0.0f64;
                for j in 0..HIDDEN {
                    let elem = smqa::cache_element_at(j, HIDDEN);
                    let got_v = f64::from(smqa::e4m3_value(got_f8[t_i * HIDDEN + j]) * got_s[t_i]);
                    let want_v = f64::from(want_row[elem].to_f32());
                    err2 += (got_v - want_v).powi(2);
                    ref2 += want_v.powi(2);
                }
                max_rel = max_rel.max((err2 / ref2.max(1e-30)).sqrt());
            }
            report += &format!(" | fp8 rel_rms={max_rel:.3e}");
            failed |= max_rel > 0.04;
        } else {
            let got: &[bf16] = out.get("out0");
            let (_, worst) = compare(got, &want_outs[0]);
            report += &format!(" | out0: {} differ (max {worst} ulp)", bits_differ(got, &want_outs[0]));
            failed |= worst > 1;
        }
        if reads == 2 {
            let got: &[bf16] = out.get("out1");
            let (_, worst) = compare(got, &want_outs[1]);
            report += &format!(" | out1: {} differ (max {worst} ulp)", bits_differ(got, &want_outs[1]));
            failed |= worst > 1;
        }
        println!("{report}");
        Ok(failed)
    }
}
