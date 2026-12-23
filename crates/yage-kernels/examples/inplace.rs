//! Device test of state that persists across launches, in graphs shaped like the model's: the e4m3 caches (stored,
//! loaded and attended over in one graph) and the GDP conv/recurrent state (updated in place). Each graph is built
//! with its intermediates internal (as the engine's step recipes) and external (as the tapped recipes); both run two
//! launches (tokens `0..T`, then `T..2T`) and must agree. `cargo run --release -p yage-kernels --example inplace`
mod common;

use std::collections::HashMap;
use std::error::Error;

use common::model::gdp::{CONV, DECAY_COL, EPS, GATE_COL, HEADS, PROJ};
use common::{Rng, bytes};
use half::bf16;
use hpu::{Binding, DType, Device, DeviceBuffer, Graph, HostBuffer, Recipe, Stream, TensorId};
use yage_kernels::gdp::{self, DK, DV, Front, GATES, Recurrent};
use yage_kernels::smqa;

/// Device buffers by tensor name that outlive launches.
struct Buffers<'d> {
    device: &'d Device,
    stream: &'d Stream,
    map: HashMap<String, DeviceBuffer>,
}

impl Buffers<'_> {
    fn set(&mut self, name: &str, data: &[u8]) -> hpu::Result<()> {
        let buffer = DeviceBuffer::new(self.device, data.len() as u64)?;
        let mut host = HostBuffer::new(self.device, data.len() as u64)?;
        host.as_bytes_mut().copy_from_slice(data);
        self.stream.upload(&host, 0, &buffer, 0, data.len() as u64)?;
        self.stream.synchronize()?;
        self.map.insert(name.into(), buffer);
        Ok(())
    }

    fn get(&self, name: &str) -> hpu::Result<Vec<u8>> {
        let buffer = &self.map[name];
        let host = HostBuffer::new(self.device, buffer.size())?;
        self.stream.download(buffer, 0, &host, 0, buffer.size())?;
        self.stream.synchronize()?;
        Ok(host.as_bytes().to_vec())
    }

    /// Launches `recipe`; tensors without a buffer get a zeroed one.
    fn run(&mut self, recipe: &mut Recipe, prepared: bool, step: &[(&str, Vec<u8>)]) -> hpu::Result<()> {
        for spec in recipe.tensors() {
            if !self.map.contains_key(&spec.name) {
                let buffer = DeviceBuffer::new(self.device, spec.bytes().max(1))?;
                self.stream.zero(&buffer, 0, spec.bytes().max(1))?;
                self.map.insert(spec.name.clone(), buffer);
            }
        }
        let workspace = DeviceBuffer::new(self.device, recipe.workspace_bytes().max(1))?;
        let bindings: Vec<Binding<'_>> = recipe.tensors().iter().map(|s| Binding::from(&self.map[&s.name])).collect();
        if !prepared {
            recipe.launch(self.stream, Some(&workspace), &bindings)?;
        } else if !recipe.is_prepared() {
            recipe.prepare(&bindings)?;
            recipe.launch_prepared(self.stream, Some(&workspace), [])?;
        } else {
            let names = step.iter().map(|(name, _)| *name).chain(["seqs"]);
            let rebound =
                names.filter(|name| recipe.index(name).is_some()).map(|name| (name, Binding::from(&self.map[name])));
            recipe.launch_prepared(self.stream, Some(&workspace), rebound)?;
        }
        self.stream.synchronize()
    }
}

fn mid(graph: &mut Graph, tapped: bool, name: &str, dtype: DType, shape: &[u64]) -> hpu::Result<TensorId> {
    if tapped { graph.external(name, dtype, shape) } else { graph.internal(name, dtype, shape) }
}

const T: usize = 8;
const L: usize = 64;
const D: usize = 256;

/// K|V and index keys stored at the sequence's position, then every cached index key scored and every row attended.
fn cache_graph(device: &Device, tapped: bool) -> hpu::Result<Recipe> {
    let (t, l, d) = (T as u64, L as u64, D as u64);
    let w = smqa::HEADS as u64 * smqa::HEAD_DIM as u64;
    let mut g = Graph::new(device);
    let x = g.external("x", DType::BF16, &[t, d])?;
    let seqs = g.external("seqs", DType::I32, &[1, 2])?;
    let wkv = g.external("wkv", DType::BF16, &[512, d])?;
    let wk = g.external("wk", DType::BF16, &[128, d])?;
    let kv = mid(&mut g, tapped, "kv", DType::BF16, &[t, 512])?;
    g.gemm(x, wkv, kv, false, true)?;
    let ki = mid(&mut g, tapped, "ki", DType::BF16, &[t, 128])?;
    g.gemm(x, wk, ki, false, true)?;
    let index = smqa::Fp8Cache {
        values: g.external("index_cache", DType::U8, &[l, 128])?,
        scales: g.external("index_scales", DType::F32, &[l, 1])?,
    };
    let index = smqa::fp8_store(&mut g, ki, seqs, index)?;
    let keys3 = g.internal("keys3", DType::BF16, &[1, l, 128])?;
    smqa::fp8_load(&mut g, index, seqs, keys3)?;
    let keys = mid(&mut g, tapped, "keys", DType::BF16, &[l, 128])?;
    g.reshape(keys3, keys)?;
    let qi = g.external("qi", DType::BF16, &[t, 128])?;
    let dots = g.external("dots", DType::F32, &[t, l])?;
    g.gemm(qi, keys, dots, false, true)?;
    let cache = smqa::Fp8Cache {
        values: g.external("kv_cache", DType::U8, &[l, 512])?,
        scales: g.external("kv_scales", DType::F32, &[l, 4])?,
    };
    let cache = smqa::fp8_store(&mut g, kv, seqs, cache)?;
    let q = g.external("q", DType::BF16, &[t, w])?;
    let list = g.external("list", DType::I32, &[t, 2048])?;
    let count = g.external("count", DType::I32, &[t])?;
    let attn = mid(&mut g, tapped, "attn", DType::BF16, &[t, w])?;
    smqa::attend(&mut g, q, cache, list, count, attn, 0.0625 * std::f32::consts::LOG2_E)?;
    let wo = g.external("wo", DType::BF16, &[d, w])?;
    let out = g.external("out", DType::BF16, &[t, d])?;
    g.gemm(attn, wo, out, false, true)?;
    g.compile(&format!("inplace_cache_{}", if tapped { "tapped" } else { "plain" }))
}

fn gdp_graph(device: &Device, tapped: bool) -> hpu::Result<Recipe> {
    let (t, d, p) = (T as u64, D as u64, PROJ as u64);
    let mut g = Graph::new(device);
    let x = g.external("x", DType::BF16, &[t, d])?;
    let wp = g.external("wp", DType::BF16, &[p, d])?;
    let proj = mid(&mut g, tapped, "proj", DType::BF16, &[t, p])?;
    g.gemm(x, wp, proj, false, true)?;
    let proj3 = g.internal("proj3", DType::BF16, &[1, t, p])?;
    g.reshape(proj, proj3)?;
    let slots = g.external("slots", DType::I32, &[1, 2])?;
    let qkv = mid(&mut g, tapped, "qkv", DType::BF16, &[1, t, CONV as u64])?;
    let gates = mid(&mut g, tapped, "gates", DType::F32, &[1, t, GATES as u64])?;
    let front = Front {
        proj: proj3,
        logit_col: DECAY_COL,
        weight: g.external("conv", DType::BF16, &[4, CONV as u64])?,
        a_log: g.external("a_log", DType::F32, &[HEADS as u64])?,
        dt_bias: g.external("dt_bias", DType::F32, &[HEADS as u64])?,
        slots,
        state: g.external("conv_state", DType::BF16, &[1, 3, CONV as u64])?,
        snapshots: 1,
        qkv,
        gates,
    };
    gdp::front(&mut g, &front)?;
    let core3 = g.internal("core3", DType::BF16, &[1, t, (HEADS * DV) as u64])?;
    let recurrent = Recurrent {
        qkv,
        proj: proj3,
        gate_col: GATE_COL,
        gates,
        norm: g.external("norm", DType::BF16, &[(HEADS * DV) as u64])?,
        eps: EPS,
        slots,
        state: g.external("state", DType::F32, &[1, HEADS as u64, DK as u64, DV as u64])?,
        snapshots: 1,
        out: core3,
    };
    gdp::recurrent(&mut g, &recurrent)?;
    let core = mid(&mut g, tapped, "core", DType::BF16, &[t, (HEADS * DV) as u64])?;
    g.reshape(core3, core)?;
    let wo = g.external("wo", DType::BF16, &[d, (HEADS * DV) as u64])?;
    let out = g.external("out", DType::BF16, &[t, d])?;
    g.gemm(core, wo, out, false, true)?;
    g.compile(&format!("inplace_gdp_{}", if tapped { "tapped" } else { "plain" }))
}

/// Runs `recipe` at positions 0 and `T` with fresh state; returns the outputs and state of the second launch.
fn two_launches(
    device: &Device,
    stream: &Stream,
    recipe: &mut Recipe,
    prepared: bool,
    fixed: &[(&str, Vec<u8>)],
    steps: &[Vec<(&str, Vec<u8>)>],
    read: &[&str],
) -> hpu::Result<Vec<Vec<u8>>> {
    let mut b = Buffers { device, stream, map: HashMap::new() };
    for (name, data) in fixed {
        b.set(name, data)?;
    }
    for (i, step) in steps.iter().enumerate() {
        b.set("seqs", bytes(&[(i * T) as i32, 0]))?;
        for (name, data) in step {
            b.set(name, data)?;
        }
        b.run(recipe, prepared, step)?;
    }
    read.iter().map(|name| b.get(name)).collect()
}

/// [`two_launches`] of a graph with external, then with internal intermediates (those on prepared bindings).
fn both_variants(
    device: &Device,
    stream: &Stream,
    build: fn(&Device, bool) -> hpu::Result<Recipe>,
    fixed: &[(&str, Vec<u8>)],
    steps: &[Vec<(&str, Vec<u8>)>],
    read: &[&str],
) -> hpu::Result<Vec<Vec<Vec<u8>>>> {
    let mut results = Vec::new();
    for tapped in [true, false] {
        let mut recipe = build(device, tapped)?;
        results.push(two_launches(device, stream, &mut recipe, !tapped, fixed, steps, read)?);
    }
    Ok(results)
}

/// ` name N` for each tensor of `read`, with the bytes that differ between the variants, and whether any does.
fn differences(read: &[&str], results: &[Vec<Vec<u8>>]) -> (String, bool) {
    let (mut line, mut any) = (String::new(), false);
    for (i, name) in read.iter().enumerate() {
        let n = results[0][i].iter().zip(&results[1][i]).filter(|(x, y)| x != y).count();
        any |= n != 0;
        line += &format!(" {name} {n}");
    }
    (line, any)
}

fn caches(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let w = smqa::HEADS * smqa::HEAD_DIM;
    let fixed = vec![
        ("wkv", bytes(&rng.bf16s(512 * D, 0.06)).to_vec()),
        ("wk", bytes(&rng.bf16s(128 * D, 0.06)).to_vec()),
        ("wo", bytes(&rng.bf16s(D * w, 0.02)).to_vec()),
    ];
    let mut steps = Vec::new();
    for s in 0..2 {
        let mut list = vec![0i32; T * 2048];
        for tok in 0..T {
            for j in 0..=s * T + tok {
                list[tok * 2048 + j] = j as i32;
            }
        }
        let count: Vec<i32> = (0..T).map(|tok| (s * T + tok + 1) as i32).collect();
        steps.push(vec![
            ("x", bytes(&rng.bf16s(T * D, 1.0)).to_vec()),
            ("qi", bytes(&rng.bf16s(T * 128, 1.0)).to_vec()),
            ("q", bytes(&rng.bf16s(T * w, 1.0)).to_vec()),
            ("list", bytes(&list).to_vec()),
            ("count", bytes(&count).to_vec()),
        ]);
    }
    let read = ["out", "dots", "kv_cache", "kv_scales", "index_cache", "index_scales"];
    let results = both_variants(device, stream, cache_graph, &fixed, &steps, &read)?;
    let out: &[bf16] = bytemuck::cast_slice(&results[1][0]);
    let nan = out.iter().filter(|v| !v.to_f32().is_finite()).count();
    let (line, differ) = differences(&read, &results);
    println!(
        "caches (internal vs external intermediates, second launch):{line} bytes differ; non-finite outputs {nan}"
    );
    Ok(differ || nan > 0)
}

fn gdp_state(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let fixed = vec![
        ("wp", bytes(&rng.bf16s(PROJ * D, 0.06)).to_vec()),
        ("conv", bytes(&rng.bf16s(4 * CONV, 0.5)).to_vec()),
        ("a_log", bytes(&(0..HEADS).map(|_| rng.uniform() * 2.0 - 1.0).collect::<Vec<f32>>()).to_vec()),
        ("dt_bias", bytes(&(0..HEADS).map(|_| rng.normal()).collect::<Vec<f32>>()).to_vec()),
        ("norm", bytes(&rng.bf16s(HEADS * DV, 1.0)).to_vec()),
        ("wo", bytes(&rng.bf16s(D * HEADS * DV, 0.03)).to_vec()),
        ("slots", bytes(&[0i32, 0]).to_vec()),
    ];
    let steps: Vec<Vec<(&str, Vec<u8>)>> =
        (0..2).map(|_| vec![("x", bytes(&rng.bf16s(T * D, 1.0)).to_vec())]).collect();
    let read = ["out", "conv_state", "state"];
    let results = both_variants(device, stream, gdp_graph, &fixed, &steps, &read)?;
    let (line, differ) = differences(&read, &results);
    println!("gdp (internal vs external intermediates, second launch):{line} bytes differ");
    Ok(differ)
}

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut failed = false;
    for check in [caches, gdp_state] {
        failed |= check(&device, &stream, &mut rng)?;
    }
    if failed {
        return Err("inplace: internal intermediates change the results".into());
    }
    Ok(())
}
