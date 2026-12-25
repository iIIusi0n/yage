//! Device test of the sparse-MQA kernels (e4m3 rows, LayerNorm, DSA scores and selection, attention) and the
//! embedding against the CPU references, with device timings of the indexer and the prefill attention.
//! Run on the Gaudi host: `cargo run --release -p yage-kernels --example smqa`.
mod common;

use std::error::Error;

use common::{Rng, bytes, compare};
use half::bf16;
use hpu::{DType, Device, Graph, Stream};
use yage_kernels::{embed, norm, smqa};

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let device = Device::acquire()?;
    let stream = Stream::new(&device)?;
    let mut rng = Rng(0x5851_f42d_4c95_7f2d);
    let mut failed = false;
    for check in [
        fp8_rows,
        fp8_bytes,
        layer_norm,
        attend,
        embedding,
        draft_window,
        indexer,
        indexer_bench,
        prefill_attention,
        prefill_attention_bench,
    ] {
        failed |= check(&device, &stream, &mut rng)?;
    }
    if failed {
        return Err("smqa: device results outside tolerance".into());
    }
    println!("smqa: all checks passed");
    Ok(())
}

/// e4m3: quantize-dequantize rows, and cache rows stored as bytes + scales then loaded back, at the K|V width
/// (512) and the indexer width (128). Groups span e4m3 subnormals to the top binade (256..448), plus all-zero and
/// tiny groups. Two sequences of 3 tokens: one at position PAGE_ROWS - 2 in pages 3 and 1 (its third token in its
/// second page), one at position 2 in pages 0 and 2.
fn fp8_rows(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let mut failed = false;
    for c in [512usize, 128] {
        let (t, page) = (6usize, smqa::PAGE_ROWS);
        let (rows, region) = (4 * page, page + 64);
        let (positions, pages) = ([page - 2, 2], [[3usize, 1], [0, 2]]);
        let seqs: Vec<i32> = (0..2).flat_map(|s| smqa::seqs_row(positions[s], pages[s])).collect();
        let row_at = |s: usize, p: usize| pages[s][p / page] * page + p % page;
        let row_of = |i: usize| row_at(i / 3, positions[i / 3] + i % 3);
        let mut x = Vec::new();
        for i in 0..t * c / 128 {
            let scale = [1.0, 3e-3, 40.0, 0.0, 1e-30, 1.0][i % 6];
            // Wide dynamic range inside the group: magnitudes over 2^-24..1 of the group's scale. Zero groups are +0
            // (a -0 input stores as 0x00, not 0x80: see tpc/fp8.h).
            x.extend((0..128).map(|_| bf16::from_f32(rng.normal() * scale * 2f32.powf(-24.0 * rng.uniform()) + 0.0)));
        }
        let mut graph = Graph::new(device);
        let xt = graph.external("x", DType::BF16, &[t as u64, c as u64])?;
        let st = graph.external("seqs", DType::I32, &[2, 3])?;
        let plain = graph.external("plain", DType::BF16, &[t as u64, c as u64])?;
        let cache = smqa::Fp8Cache {
            values: graph.external("values", DType::U8, &[rows as u64, c as u64])?,
            scales: graph.external("scales", DType::F32, &[rows as u64, (c / 128) as u64])?,
        };
        let loaded = graph.external("loaded", DType::BF16, &[2, region as u64, c as u64])?;
        smqa::fp8_rows(&mut graph, xt, plain)?;
        let stored = smqa::fp8_store(&mut graph, xt, st, cache)?;
        smqa::fp8_load(&mut graph, stored, st, loaded)?;
        let recipe = graph.compile(&format!("smqa_fp8_test_{c}"))?;
        let (sentinel_bytes, sentinel_scales) = (vec![0x3au8; rows * c], vec![0.5f32; rows * c / 128]);
        let out = common::run(
            &recipe,
            stream,
            &[
                ("x", bytes(&x)),
                ("seqs", bytes(&seqs)),
                ("values", &sentinel_bytes),
                ("scales", bytes(&sentinel_scales)),
            ],
        )?;
        let want: Vec<bf16> = x.chunks(c).flat_map(smqa::fp8_row_reference).collect();
        let (diff, worst) = compare(out.get("plain"), &want);
        failed |= diff != 0;

        let (values, scales) = (out.bytes("values"), out.get::<f32>("scales"));
        let (mut byte_diff, mut scale_diff) = (0, 0);
        let zeros = x.iter().filter(|v| v.to_f32() == 0.0).count();
        for (i, row) in x.chunks(c).enumerate() {
            let (want_bytes, want_scales) = smqa::fp8_store_reference(row);
            let want_bytes = smqa::to_device_order(&want_bytes);
            let r = row_of(i);
            byte_diff += values[r * c..][..c].iter().zip(&want_bytes).filter(|(a, b)| a != b).count();
            scale_diff += scales[r * c / 128..][..c / 128].iter().zip(&want_scales).filter(|(a, b)| a != b).count();
        }
        let written: Vec<usize> = (0..t).map(row_of).collect();
        let kept = values.chunks(c).enumerate().all(|(r, row)| written.contains(&r) || row.iter().all(|&b| b == 0x3a));
        // The loader's row p of sequence s is the cache row of position p.
        let loaded: &[bf16] = out.get("loaded");
        let got: Vec<bf16> =
            (0..t).flat_map(|i| loaded[((i / 3) * region + positions[i / 3] + i % 3) * c..][..c].to_vec()).collect();
        let (load_diff, _) = compare(&got, &want);
        let top = x.chunks(128).filter(|g| g.iter().any(|v| v.to_f32() != 0.0)).count();
        println!(
            "fp8 C={c}: rows {diff} of {} differ (max {worst} ulps); store: {byte_diff} bytes and {scale_diff} scales \
             differ, other rows kept: {kept}; load: {load_diff} differ ({top} non-zero groups, {zeros} zero inputs)",
            want.len()
        );
        failed |= byte_diff != 0 || scale_diff != 0 || !kept || load_diff != 0;
    }
    Ok(failed)
}

/// Every e4m3fn byte through the loader (scales 1 and 2^-3), NaN codes excepted.
fn fp8_bytes(device: &Device, stream: &Stream, _rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let codes: Vec<u8> = (0..=255).collect();
    let mut graph = Graph::new(device);
    let cache = smqa::Fp8Cache {
        values: graph.external("values", DType::U8, &[2, 128])?,
        scales: graph.external("scales", DType::F32, &[2, 1])?,
    };
    let st = graph.external("seqs", DType::I32, &[1, 2])?;
    let loaded = graph.external("loaded", DType::BF16, &[1, 2, 128])?;
    smqa::fp8_load(&mut graph, cache, st, loaded)?;
    let recipe = graph.compile("smqa_fp8_codes_test")?;
    let inputs = [("values", &codes[..]), ("scales", bytes(&[1.0f32, 0.125])), ("seqs", bytes(&[0i32, 0]))];
    let out = common::run(&recipe, stream, &inputs)?;
    let loaded: &[bf16] = out.get("loaded");
    let wrong: Vec<u8> = codes
        .iter()
        .filter(|&&b| b & 0x78 != 0x78)
        .filter(|&&b| {
            let want = smqa::e4m3_value(b) * if b < 128 { 1.0 } else { 0.125 };
            let (r, j) = (b as usize / 128, b as usize % 128);
            loaded[r * 128 + smqa::cache_element_at(j, 128)].to_f32() != want
        })
        .copied()
        .collect();
    println!("fp8_143 decode: {} of 240 codes wrong {:02x?}", wrong.len(), &wrong[..wrong.len().min(16)]);
    Ok(!wrong.is_empty())
}

/// LayerNorm at the indexer's two widths.
fn layer_norm(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let mut failed = false;
    for width in [3072usize, 128] {
        let t = 7usize;
        let x: Vec<bf16> = (0..t * width).map(|i| bf16::from_f32(rng.normal() * 2.0 + (i % 3) as f32)).collect();
        let (w, b) = (rng.bf16s(width, 1.0), rng.bf16s(width, 0.5));
        let mut graph = Graph::new(device);
        let xt = graph.external("x", DType::BF16, &[t as u64, width as u64])?;
        let wt = graph.external("w", DType::BF16, &[width as u64])?;
        let bt = graph.external("b", DType::BF16, &[width as u64])?;
        let ot = graph.external("out", DType::BF16, &[t as u64, width as u64])?;
        norm::layer_norm(&mut graph, xt, wt, bt, ot, 1e-6)?;
        let recipe = graph.compile(&format!("layer_norm_test_{width}"))?;
        let out = common::run(&recipe, stream, &[("x", bytes(&x)), ("w", bytes(&w)), ("b", bytes(&b))])?;
        let got: &[bf16] = out.get("out");
        let (diff, worst) = compare(got, &norm::layer_norm_reference(&x, &w, &b, 1e-6));
        println!("layer_norm H={width}: {diff} of {} differ (max {worst} ulps)", got.len());
        // Where (x - mean) * rstd * w nearly cancels b, f32 summation order shows in the BF16 result.
        failed |= worst > 2 || diff * 1000 > got.len();
    }
    Ok(failed)
}

/// Attention over selected rows of an e4m3 cache: none, 1, 64, 70, 300 and 1500 entries (empty and partial
/// slices, several tiles in a slice), two sequences of 3 tokens whose rows start at 0 and 2048.
fn attend(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let (context, k, row) = (4096usize, 2048usize, 2 * smqa::HEAD_DIM);
    let counts = [70i32, 1, 1500, 64, 0, 300];
    let base = |tok: usize| if tok < 3 { 0 } else { 2048 };
    let t = counts.len();
    let width = smqa::HEADS * smqa::HEAD_DIM;
    let q = rng.bf16s(t * width, 1.0);
    let x = rng.bf16s(context * row, 1.0);
    let (mut values, mut scales) = (Vec::new(), Vec::new());
    for r in x.chunks(row) {
        let (b, s) = smqa::fp8_store_reference(r);
        values.extend(smqa::to_device_order(&b));
        scales.extend(s);
    }
    let kv: Vec<bf16> = x.chunks(row).flat_map(smqa::fp8_row_reference).collect();
    let mut list = vec![-1i32; t * k];
    for (tok, &n) in counts.iter().enumerate() {
        let mut chosen: Vec<i32> =
            (0..2048).filter(|_| rng.uniform() < 0.8).take(n as usize).map(|p| base(tok) + p).collect();
        chosen.sort_unstable();
        assert_eq!(chosen.len(), n as usize);
        list[tok * k..][..n as usize].copy_from_slice(&chosen);
    }
    let scale = (0.0625f64 * std::f64::consts::LOG2_E) as f32;
    let mut graph = Graph::new(device);
    let qt = graph.external("q", DType::BF16, &[t as u64, width as u64])?;
    let kvt = smqa::Fp8Cache {
        values: graph.external("kv", DType::U8, &[context as u64, row as u64])?,
        scales: graph.external("kv_scales", DType::F32, &[context as u64, (row / 128) as u64])?,
    };
    let lt = graph.external("list", DType::I32, &[t as u64, k as u64])?;
    let ct = graph.external("count", DType::I32, &[t as u64])?;
    let ot = graph.external("out", DType::BF16, &[t as u64, width as u64])?;
    smqa::attend(&mut graph, qt, kvt, lt, ct, ot, scale)?;
    let recipe = graph.compile("smqa_attend_test")?;
    let out = common::run(
        &recipe,
        stream,
        &[
            ("q", bytes(&q)),
            ("kv", &values),
            ("kv_scales", bytes(&scales)),
            ("list", bytes(&list)),
            ("count", bytes(&counts)),
        ],
    )?;
    let got: &[bf16] = out.get("out");
    let mut want = Vec::new();
    for (tok, &n) in counts.iter().enumerate() {
        for h in 0..smqa::HEADS {
            let qh = &q[tok * width + h * smqa::HEAD_DIM..][..smqa::HEAD_DIM];
            want.extend(smqa::attend_reference(qh, &kv, &list[tok * k..][..n as usize], scale));
        }
    }
    let (diff, worst) = compare(got, &want);
    // Near-zero outputs (a head's weighted average cancelling) differ by more ulps than their size warrants: judge
    // each value against its head's largest, in BF16 ulps at that scale (2^-7 relative).
    let mut worst_scaled = 0f32;
    for (g, w) in got.chunks(smqa::HEAD_DIM).zip(want.chunks(smqa::HEAD_DIM)) {
        let scale = w.iter().map(|v| v.to_f32().abs()).fold(0.0, f32::max).max(f32::MIN_POSITIVE);
        let ulp = 2f32.powi(scale.log2().floor() as i32 - 7);
        for (a, b) in g.iter().zip(w) {
            worst_scaled = worst_scaled.max((a.to_f32() - b.to_f32()).abs() / ulp);
        }
    }
    println!("attend: {diff} of {} differ (max {worst} ulps, {worst_scaled:.2} ulps of the head's largest)", got.len());
    Ok(worst_scaled > 1.0 || diff * 100 > got.len())
}

fn embedding(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let (t, dim, vocab) = (5usize, 3072usize, 1000usize);
    let table = rng.bf16s(vocab * dim, 1.0);
    // Tokens 1 and 3 take their image rows.
    let image = rng.bf16s(t * dim, 1.0);
    let ids: Vec<i32> = (0..t).map(|i| if i % 2 == 1 { embed::IMAGE_ROW } else { (i * 377 % vocab) as i32 }).collect();
    let mut graph = Graph::new(device);
    let it = graph.external("ids", DType::I32, &[t as u64, 1])?;
    let tt = graph.external("table", DType::BF16, &[vocab as u64, dim as u64])?;
    let mt = graph.external("image", DType::BF16, &[t as u64, dim as u64])?;
    let st = graph.external("streams", DType::BF16, &[t as u64, 3, dim as u64])?;
    embed::embed(&mut graph, it, tt, mt, st)?;
    let recipe = graph.compile("embed_test")?;
    let inputs = [("ids", bytes(&ids)), ("table", bytes(&table)), ("image", bytes(&image))];
    let out = common::run(&recipe, stream, &inputs)?;
    let want: Vec<bf16> = ids
        .iter()
        .enumerate()
        .flat_map(|(i, &id)| {
            let row = if id < 0 { &image[i * dim..][..dim] } else { &table[id as usize * dim..][..dim] };
            row.repeat(3)
        })
        .collect();
    let ok = out.get::<bf16>("streams") == want.as_slice();
    println!("embed: {}", if ok { "exact" } else { "MISMATCH" });
    Ok(!ok)
}

/// The DSA indexer (index store, query quantization, fused and prefill selection) against the CPU reference.
fn indexer(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let page = smqa::PAGE_ROWS;
    let mut failed = false;
    // Cover page boundaries, partial blocks, and both stages of the 64-page reduction.
    for (label, context, num_pages, positions, seq_pages, top_k, prefill) in [
        ("1K dense and sparse", 1024, 2, vec![700, 200], vec![vec![1], vec![0]], 256, false),
        ("ties across pages", 32768, 3, vec![page + 504], vec![vec![2, 0]], 128, true),
        ("recency overflow 64K", 65536, 4, vec![40000], vec![vec![1, 3, 0, 2]], 256, true),
        ("ties across half-pages", 65536, 4, vec![40959], vec![vec![2, 0, 3, 1]], 2048, false),
        ("verify 32K", 65536, 4, vec![32767], vec![vec![2, 0, 3, 1]], 2048, false),
        ("verify 256K", 1048576, 64, vec![262143], vec![(0..64).rev().collect()], 2048, false),
        ("ties across groups", 1048576, 64, vec![524287], vec![(0..64).rev().collect()], 2048, false),
        ("verify page boundary", 262144, 16, vec![page - 1], vec![(0..16).rev().collect()], 2048, false),
        ("4K prefix to sparse", 4096, 2, vec![239], vec![vec![1]], 256, true),
        ("4K single-page", 4096, 2, vec![3000], vec![vec![1]], 256, true),
        ("64K 2-stage+partial", 65536, 5, vec![33000, 1000], vec![vec![3, 0, 2, 4], vec![1, 4, 4, 4]], 2048, false),
        ("64K prefill 4-page", 65536, 4, vec![40000], vec![vec![2, 0, 3, 1]], 2048, true),
        ("256K 3-stage", 262144, 16, vec![200000], vec![(0..16).map(|p| (p * 5 + 3) % 16).collect()], 2048, false),
        ("256K eight-page merge", 262144, 16, vec![232448], vec![(0..16).rev().collect()], 2048, true),
        ("1M partial block", 1048576, 64, vec![1048576 - 257], vec![(0..64).rev().collect()], 2048, false),
    ] {
        let case = Dsa { label, context, num_pages, positions, seq_pages, top_k, prefill };
        failed |= case.check(device, stream, rng)?;
    }
    Ok(failed)
}

fn index_scale() -> f32 {
    (128f64.powf(-0.5) * 4f64.powf(-0.5)) as f32
}

/// An indexer case. Windows are 3 tokens, or 64 with `prefill`, which also runs the prefill kernel.
struct Dsa {
    label: &'static str,
    context: usize,
    num_pages: usize,
    positions: Vec<usize>,
    seq_pages: Vec<Vec<usize>>,
    top_k: usize,
    prefill: bool,
}

/// Host data of a case: the cache holds the keys before each position; `keys[sequence][position]` are dequantized.
struct DsaInputs {
    window: usize,
    cache_vals: Vec<u8>,
    cache_scales: Vec<f32>,
    keys: Vec<Vec<Vec<f32>>>,
    new_keys: Vec<bf16>,
    qi: Vec<bf16>,
    hw: Vec<bf16>,
    seqs: Vec<i32>,
}

impl Dsa {
    fn inputs(&self, rng: &mut Rng) -> DsaInputs {
        let (page, positions) = (smqa::PAGE_ROWS, &self.positions);
        let b = positions.len();
        let window = if self.prefill { 64 } else { 3 };
        let t = b * window;
        let ties = self.label.starts_with("ties across");
        let recency = self.label == "recency overflow 64K";
        let mut cache_vals = vec![0u8; self.num_pages * smqa::GROUP * page];
        let mut cache_scales = vec![0f32; self.num_pages * page];
        let mut keys: Vec<Vec<Vec<f32>>> = vec![Vec::new(); b];
        let mut new_keys = vec![bf16::ZERO; t * smqa::GROUP];
        for s in 0..b {
            let len = positions[s] + window;
            keys[s].resize(len, Vec::new());
            for pos in 0..len {
                // Sparse-ish synthetic keys so scores vary cleanly without flooding 16M RNG calls at 256K:
                let row: Vec<bf16> = if ties {
                    // Force the quota to run out inside a vector across discontiguous pages.
                    let value = if pos < page - 64 {
                        0.
                    } else {
                        match (pos * 3) % 7 {
                            0 => 9.,
                            1 | 2 => 5.,
                            _ => 1.,
                        }
                    };
                    vec![bf16::from_f32(value); smqa::GROUP]
                } else if recency {
                    // Later pages have strictly larger keys so >3072 keys beat page 0's threshold.
                    let boost = (pos / page + 1) as f32 * 4.0 + ((pos * 13) % 31) as f32 * 0.1;
                    vec![bf16::from_f32(boost); smqa::GROUP]
                } else if pos >= positions[s] || pos < 64 || pos % 17 == 0 {
                    rng.bf16s(smqa::GROUP, 1.0)
                } else {
                    let v = bf16::from_f32(((pos * 7 + s * 13) % 29) as f32 * 0.05 - 0.7);
                    vec![v; smqa::GROUP]
                };
                let (dq, sc) = smqa::fp8_143_group_reference(&row);
                keys[s][pos] = dq;
                if pos >= positions[s] {
                    let tok = s * window + (pos - positions[s]);
                    new_keys[tok * smqa::GROUP..][..smqa::GROUP].copy_from_slice(&row);
                } else {
                    let pg = self.seq_pages[s][pos / page];
                    let pip = pos % page;
                    cache_scales[pg * page + pip] = sc;
                    let inv = if sc == 0.0 { 0.0 } else { 1.0 / sc };
                    let bytes_el: Vec<u8> =
                        row.iter().map(|v| smqa::e4m3_byte(smqa::fp8_143(v.to_f32() * inv))).collect();
                    let dev = smqa::to_device_order(&bytes_el);
                    let blk = pip / 256;
                    let pib = pip % 256;
                    for d in 0..smqa::GROUP {
                        cache_vals[((pg * 64 + blk) * smqa::GROUP + d) * 256 + pib] = dev[d];
                    }
                }
            }
        }
        let mut qi = rng.bf16s(t * smqa::INDEX_HEADS * smqa::GROUP, 1.0);
        let mut hw = rng.bf16s(t * smqa::INDEX_HEADS, 1.0);
        if ties || recency {
            qi.fill(bf16::ONE);
            hw.fill(bf16::ONE);
        }
        let seqs = (0..b).flat_map(|s| smqa::seqs_row(positions[s], self.seq_pages[s].iter().copied())).collect();
        DsaInputs { window, cache_vals, cache_scales, keys, new_keys, qi, hw, seqs }
    }

    /// The device's rows and count per token; the dense prefill kernel's mask must agree with its list.
    fn select(
        &self,
        device: &Device,
        stream: &Stream,
        data: &DsaInputs,
        prefill: bool,
    ) -> Result<(Vec<i32>, Vec<i32>), Box<dyn Error>> {
        let (page, context, top_k) = (smqa::PAGE_ROWS, self.context, self.top_k);
        let (b, t) = (self.positions.len(), self.positions.len() * data.window);
        let mut g = Graph::new(device);
        let xk = g.external("xk", DType::BF16, &[t as u64, smqa::GROUP as u64])?;
        let qit = g.external("qi", DType::BF16, &[t as u64, (smqa::INDEX_HEADS * smqa::GROUP) as u64])?;
        let wt = g.external("w", DType::BF16, &[t as u64, smqa::INDEX_HEADS as u64])?;
        let st = g.external("seqs", DType::I32, &[b as u64, (1 + smqa::pages(context)) as u64])?;
        let values_shape = [self.num_pages as u64, (page / 256) as u64, smqa::GROUP as u64, 256];
        let cache = smqa::Fp8Cache {
            values: g.external("values", DType::F8E4M3, &values_shape)?,
            scales: g.external("scales", DType::F32, &[self.num_pages as u64, page as u64])?,
        };
        let cache = smqa::index_store(&mut g, xk, st, cache)?;
        let iq_f8 = g.internal("iq_f8", DType::F8E4M3, &[(t * smqa::INDEX_HEADS) as u64, smqa::GROUP as u64])?;
        let w_eff = g.internal("w_eff", DType::F32, &[t as u64, smqa::INDEX_HEADS as u64])?;
        smqa::index_q_quant(&mut g, qit, wt, iq_f8, w_eff, index_scale())?;
        let list = g.external("list", DType::I32, &[t as u64, top_k as u64])?;
        let mask = prefill && smqa::dense_prefill(context);
        let mut shape = vec![t as u64];
        if mask {
            shape.push(context as u64);
        }
        let count = g.external("count", DType::I32, &shape)?;
        if prefill {
            smqa::dsa_select_prefill(&mut g, iq_f8, w_eff, cache, st, context, list, count)?;
        } else {
            smqa::dsa_select_fused(&mut g, iq_f8, w_eff, cache, st, context, list, count)?;
        }
        let recipe = g.compile(&format!("dsa_f8_{}_{}", self.label.replace(' ', "_"), prefill))?;
        let out = common::run(
            &recipe,
            stream,
            &[
                ("xk", bytes(&data.new_keys)),
                ("qi", bytes(&data.qi)),
                ("w", bytes(&data.hw)),
                ("seqs", bytes(&data.seqs)),
                ("values", &data.cache_vals),
                ("scales", bytes(&data.cache_scales)),
            ],
        )?;
        let (rows, values) = (out.get::<i32>("list"), out.get::<i32>("count"));
        let counts = if mask {
            let mut counts = Vec::new();
            for (i, flags) in values.chunks(context).enumerate() {
                let base = self.seq_pages[0][0] * page;
                let selected: Vec<_> =
                    flags.iter().enumerate().filter(|(_, v)| **v != 0).map(|(j, _)| (base + j) as i32).collect();
                if selected != rows[i * top_k..][..selected.len()] {
                    return Err(format!("DSA mask disagrees with compact list at token {i}").into());
                }
                counts.push(selected.len() as i32);
            }
            counts
        } else {
            values.to_vec()
        };
        Ok((rows.to_vec(), counts))
    }

    fn scores(&self, data: &DsaInputs, tok: usize, prefill: bool) -> Vec<f32> {
        let (page, c) = (smqa::PAGE_ROWS, index_scale());
        let (s, window) = (tok / data.window, data.window);
        let position = self.positions[s];
        let length = position + tok % window + 1;
        let q_dq_sc: Vec<(Vec<f32>, f32)> = (0..smqa::INDEX_HEADS)
            .map(|h| {
                let off = (tok * smqa::INDEX_HEADS + h) * smqa::GROUP;
                smqa::fp8_143_group_reference(&data.qi[off..][..smqa::GROUP])
            })
            .collect();
        let w_tok = &data.hw[tok * smqa::INDEX_HEADS..][..smqa::INDEX_HEADS];
        (0..length)
            .map(|p| {
                let k = &data.keys[s][p];
                let mut dots = [0f32; smqa::INDEX_HEADS];
                for h in 0..smqa::INDEX_HEADS {
                    let mut acc = 0f32;
                    for d in 0..smqa::GROUP {
                        acc += q_dq_sc[h].0[d] * k[d];
                    }
                    dots[h] = acc;
                }
                if !(prefill && smqa::pages(self.context) > 1) {
                    return smqa::score_reference(&dots, w_tok, c);
                }
                // Match dsa_reduce_bf: BF16-rounded unscaled MME dots -> ReLU -> BF16*BF16 F32 acc -> BF16 -> exact
                // power-of-two scale.
                let pg = self.seq_pages[s][p / page];
                let sc_k = if p < position {
                    data.cache_scales[pg * page + p % page]
                } else {
                    let tok_k = s * window + (p - position);
                    smqa::fp8_143_group_reference(&data.new_keys[tok_k * smqa::GROUP..][..smqa::GROUP]).1
                };
                let inv_k = if sc_k == 0.0 { 0.0 } else { 1.0 / sc_k };
                let mut acc = 0f32;
                for h in 0..smqa::INDEX_HEADS {
                    let sq = q_dq_sc[h].1;
                    let inv_q = if sq == 0.0 { 0.0 } else { 1.0 / sq };
                    let raw_dot = bf16::from_f32(dots[h] * inv_q * inv_k).to_f32().max(0.0);
                    let wb = bf16::from_f32(w_tok[h].to_f32() * c * sq).to_f32();
                    acc += raw_dot * wb;
                }
                bf16::from_f32(bf16::from_f32(acc).to_f32() * sc_k).to_f32()
            })
            .collect()
    }

    fn check(&self, device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
        let data = self.inputs(rng);
        let (page, top_k, t) = (smqa::PAGE_ROWS, self.top_k, self.positions.len() * data.window);
        let mut failed = false;
        let modes: &[bool] = if self.prefill { &[false, true] } else { &[false] };
        for &prefill in modes {
            let (lists, counts) = self.select(device, stream, &data, prefill)?;
            let mut wrong = 0usize;
            for tok in 0..t {
                let pages = &self.seq_pages[tok / data.window];
                let want: Vec<i32> = smqa::select_reference(&self.scores(&data, tok, prefill), top_k)
                    .iter()
                    .map(|&p| (pages[p as usize / page] * page + p as usize % page) as i32)
                    .collect();
                let n = counts[tok] as usize;
                if n != want.len() || lists[tok * top_k..][..n] != want {
                    if wrong < 4 {
                        let got = &lists[tok * top_k..][..n.min(top_k)];
                        let first_diff = got.iter().zip(&want).position(|(a, b)| a != b);
                        println!(
                            "  MISMATCH tok={tok} n={n} want_len={} first_diff={first_diff:?} got_fd={:?} want_fd={:?}",
                            want.len(),
                            first_diff.map(|i| &got[i..(i + 4).min(got.len())]),
                            first_diff.map(|i| &want[i..(i + 4).min(want.len())]),
                        );
                    }
                    wrong += 1;
                }
            }
            println!(
                "dsa_f8 [{}] {}: {wrong} of {t} tokens differ (counts[0]={})",
                self.label,
                if prefill { "prefill-MME" } else { "fused-TPC" },
                counts[0]
            );
            failed |= wrong != 0;
        }
        Ok(failed)
    }
}

fn indexer_bench(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let page = smqa::PAGE_ROWS;
    for (label, t, context, pos, prefill) in [
        ("fused T=1 @ 256K", 1, 1048576, 262144, false),
        ("fused T=3 @ 256K", 3, 1048576, 262144, false),
        ("fused T=3 @ 384K", 3, 1048576, 393216, false),
        ("fused T=1 @ 32K", 1, 65536, 32768, false),
        ("fused T=3 @ 32K", 3, 65536, 32768, false),
        ("fused T=3 @ 64K", 3, 65536, 65533, false),
        ("fused T=1 @ 1M (pos 524K)", 1usize, 1048576usize, 524288usize, false),
        ("fused T=1 @ 1M (pos 1M)  ", 1, 1048576, 1048570, false),
        ("fused T=3 @ 1M (pos 524K)", 3, 1048576, 524288, false),
        ("fused T=3 @ 1M (pos 1M)  ", 3, 1048576, 1048570, false),
        ("prefill T=512  @ 64K     ", 512, 65536, 32256, true),
        ("prefill T=4096 @ 64K     ", 4096, 65536, 32768, true),
        ("prefill T=8192 @ 64K     ", 8192, 65536, 57344, true),
        ("prefill T=8192 @ 524K    ", 8192, 524288, 516096, true),
    ] {
        let np = smqa::pages(context);
        let mut g = Graph::new(device);
        let iq = g.external("iq", DType::F8E4M3, &[(t * 4) as u64, 128])?;
        let we = g.external("we", DType::F32, &[t as u64, 4])?;
        let cache = smqa::Fp8Cache {
            values: g.external("v", DType::F8E4M3, &[np as u64, (page / 256) as u64, 128, 256])?,
            scales: g.external("s", DType::F32, &[np as u64, page as u64])?,
        };
        let st = g.external("seqs", DType::I32, &[1, (1 + np) as u64])?;
        let list = g.external("list", DType::I32, &[t as u64, 2048])?;
        let count = g.external("count", DType::I32, &[t as u64])?;
        if prefill {
            smqa::dsa_select_prefill(&mut g, iq, we, cache, st, context, list, count)?;
        } else {
            smqa::dsa_select_fused(&mut g, iq, we, cache, st, context, list, count)?;
        }
        let r = g.compile(&format!("bench_dsa_{t}_{context}_{pos}_{}", u8::from(prefill)))?;

        // The prefill kernel gets random queries, weights and keys, so that screening sees real hit rates; they are
        // drawn in the recipe's tensor order. The fused kernel runs on zeros.
        let seqs: Vec<i32> = smqa::seqs_row(pos, 0..np).collect();
        let mut inputs = vec![("seqs", bytes(&seqs).to_vec())];
        for spec in if prefill { r.tensors() } else { &[] } {
            let data: Vec<u8> = match spec.name.as_str() {
                "iq" => (0..spec.bytes()).map(|_| smqa::e4m3_byte(smqa::fp8_143(rng.normal()))).collect(),
                "we" => bytes(&(0..t * 4).map(|_| rng.normal() * 0.25 + 0.5).collect::<Vec<f32>>()).to_vec(),
                "s" => bytes(&vec![1.0f32; np * page]).to_vec(),
                "v" => {
                    // One random page, rotated differently for each page.
                    let base: Vec<u8> =
                        (0..smqa::GROUP * page).map(|_| smqa::e4m3_byte(smqa::fp8_143(rng.normal()))).collect();
                    let mut data = Vec::with_capacity(np * base.len());
                    for pg in 0..np {
                        let rot = (pg * 4099) % base.len();
                        data.extend_from_slice(&base[rot..]);
                        data.extend_from_slice(&base[..rot]);
                    }
                    data
                }
                _ => continue,
            };
            inputs.push((spec.name.as_str(), data));
        }
        let inputs: Vec<(&str, &[u8])> = inputs.iter().map(|(name, data)| (*name, &data[..])).collect();
        let us = r.benchmark_with(stream, 10, &inputs)?.as_secs_f64() * 1e6;
        println!(
            "  bench {label}: {us:6.1} us/layer ({:5.2} ms x8 layers, ws {:.1} MB)",
            us * 8e-3,
            r.workspace_bytes() as f64 / 1e6
        );
    }
    Ok(false)
}

fn softmax_scale() -> f32 {
    ((smqa::HEAD_DIM as f64).powf(-0.5) * std::f64::consts::LOG2_E) as f32
}

/// MME prefill attention against the CPU reference (dense: context <= top_k; sparse: context > top_k).
fn prefill_attention(device: &Device, stream: &Stream, rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let mut failed = false;
    let (scale, width) = (softmax_scale(), smqa::HEADS * smqa::HEAD_DIM);
    for (label, t, context, top_k) in [
        ("dense T=64 L=256 K=256", 64usize, 256usize, 256usize),
        ("sparse T=64 L=512 K=256", 64, 512, 256),
        ("masked T=4 L=8192 K=2048", 4, 8192, 2048),
        ("gather T=4 L=16384 K=2048", 4, 16384, 2048),
        ("gather T=4 L=32768 K=256", 4, 32768, 256),
    ] {
        let page = usize::from(context == 8192);
        let base = page * smqa::PAGE_ROWS;
        let l_cache = base + context;
        let row_w = 2 * smqa::HEAD_DIM;
        let kv_bf16 = rng.bf16s(l_cache * row_w, 1.0);
        let (mut kv_vals, mut kv_scales) = (Vec::new(), Vec::new());
        for row in kv_bf16.chunks(row_w) {
            let (b, s) = smqa::fp8_store_reference(row);
            kv_vals.extend(smqa::to_device_order(&b));
            kv_scales.extend(s);
        }
        let kv_dq: Vec<bf16> = kv_bf16.chunks(row_w).flat_map(smqa::fp8_row_reference).collect();
        let q = rng.bf16s(t * width, 1.0);
        let mut list = vec![0i32; t * top_k];
        let mut count = vec![0i32; t];
        for tok in 0..t {
            let n = if context <= top_k {
                (tok + 1).min(context)
            } else if tok == 0 {
                0
            } else if tok == 1 {
                17
            } else {
                top_k
            };
            count[tok] = n as i32;
            for k in 0..n {
                list[tok * top_k + k] = (base + if context <= top_k { k } else { (tok * 7 + k * 3) % context }) as i32;
            }
        }
        let seqs: Vec<i32> = smqa::seqs_row(0, page..page + smqa::pages(context)).collect();
        let mut g = Graph::new(device);
        let qt = g.external("q", DType::BF16, &[t as u64, width as u64])?;
        let kv = smqa::Fp8Cache {
            values: g.external("values", DType::U8, &[l_cache as u64, row_w as u64])?,
            scales: g.external("scales", DType::F32, &[l_cache as u64, (row_w / smqa::GROUP) as u64])?,
        };
        let st = g.external("seqs", DType::I32, &[1, (1 + smqa::pages(context)) as u64])?;
        let lt = g.external("list", DType::I32, &[t as u64, top_k as u64])?;
        let ct = g.external("count", DType::I32, &[t as u64])?;
        let ot = g.external("out", DType::BF16, &[t as u64, width as u64])?;
        smqa::attend_prefill(&mut g, qt, kv, st, lt, ct, context, ot, scale)?;
        let recipe = g.compile(&format!("attend_prefill_{}", label.replace(' ', "_")))?;
        let out = common::run(
            &recipe,
            stream,
            &[
                ("q", bytes(&q)),
                ("values", &kv_vals),
                ("scales", bytes(&kv_scales)),
                ("seqs", bytes(&seqs)),
                ("list", bytes(&list)),
                ("count", bytes(&count)),
            ],
        )?;
        let got: &[bf16] = out.get("out");
        let mut max_rel_ulps = 0f32;
        let mut sum_rel_ulps = 0f64;
        let mut split_max = 0f32;
        let mut differ = 0usize;
        for tok in 0..t {
            let rows = &list[tok * top_k..][..count[tok] as usize];
            for h in 0..smqa::HEADS {
                let g_h = &got[tok * width + h * smqa::HEAD_DIM..][..smqa::HEAD_DIM];
                let qh = &q[tok * width + h * smqa::HEAD_DIM..][..smqa::HEAD_DIM];
                let w_h = smqa::attend_prefill_reference(qh, &kv_dq, rows, scale);
                let split = smqa::attend_reference(qh, &kv_dq, rows, scale);
                let peak = w_h.iter().fold(0f32, |m, v| m.max(v.to_f32().abs())).max(1e-6);
                let ulp_peak = peak / 128.0;
                for ((a, b), c) in g_h.iter().zip(&w_h).zip(split) {
                    if a != b {
                        differ += 1;
                    }
                    let delta = (a.to_f32() - b.to_f32()).abs() / ulp_peak;
                    sum_rel_ulps += f64::from(delta);
                    max_rel_ulps = max_rel_ulps.max(delta);
                    split_max = split_max.max((a.to_f32() - c.to_f32()).abs() / ulp_peak);
                }
            }
        }
        println!(
            "attend_prefill [{label}]: {differ} of {} differ (mean {:.4}, max {max_rel_ulps:.2}, vs split max \
             {split_max:.2} in units of peak/128, ws {:.1} MB)",
            got.len(),
            sum_rel_ulps / got.len() as f64,
            recipe.workspace_bytes() as f64 / 1e6,
        );
        failed |= max_rel_ulps > 1.5 || split_max > 1.5 || !got.iter().all(|x| x.is_finite());
    }
    Ok(failed)
}

fn prefill_attention_bench(device: &Device, stream: &Stream, _rng: &mut Rng) -> Result<bool, Box<dyn Error>> {
    let width = (smqa::HEADS * smqa::HEAD_DIM) as u64;
    for (label, t, context) in [
        ("attend_prefill T=512  dense 1K ", 512usize, 1024usize),
        ("attend_prefill T=512  sparse 64K", 512, 65536),
        ("attend_prefill T=4096 masked 4K", 4096, 4096),
        ("attend_prefill T=4096 masked 8K", 4096, 8192),
        ("attend_prefill T=4096 16K", 4096, 16384),
        ("attend_prefill T=4096 sparse 64K", 4096, 65536),
    ] {
        let l_cache = context.min(16384);
        let mut g = Graph::new(device);
        let qt = g.external("q", DType::BF16, &[t as u64, width])?;
        let kv = smqa::Fp8Cache {
            values: g.external("values", DType::U8, &[l_cache as u64, 512])?,
            scales: g.external("scales", DType::F32, &[l_cache as u64, 4])?,
        };
        let st = g.external("seqs", DType::I32, &[1, (1 + smqa::pages(context)) as u64])?;
        let lt = g.external("list", DType::I32, &[t as u64, 2048])?;
        // Dense contexts past the list's width take a mask of the selected positions instead of counts.
        let direct = smqa::dense_prefill(context) && context > 2048;
        let mut shape = vec![t as u64];
        if direct {
            shape.push(context as u64);
        }
        let ct = g.external("count", DType::I32, &shape)?;
        let ot = g.external("out", DType::BF16, &[t as u64, width])?;
        smqa::attend_prefill(&mut g, qt, kv, st, lt, ct, context, ot, softmax_scale())?;
        let r = g.compile(&format!("bench_ap_{t}_{context}"))?;
        let counts: Vec<i32> = if direct {
            (0..t * context).map(|i| i32::from(i % context < 2048)).collect()
        } else {
            (0..t).map(|i| if context <= 2048 { (i + 1) as i32 } else { 2048 }).collect()
        };
        let list: Vec<i32> = (0..t * 2048).map(|i| (i % l_cache) as i32).collect();
        let seqs: Vec<i32> = smqa::seqs_row(0, vec![0usize; smqa::pages(context)]).collect();
        let inputs = [("count", bytes(&counts)), ("list", bytes(&list)), ("seqs", bytes(&seqs))];
        let ms = r.benchmark_with(stream, 10, &inputs)?.as_secs_f64() * 1e3;
        println!(
            "  bench {label}: {ms:6.3} ms/layer ({:6.2} ms x8 layers, ws {:.1} MB)",
            ms * 8.0,
            r.workspace_bytes() as f64 / 1e6
        );
    }
    Ok(false)
}

/// Check both sides of page changes with unrelated physical page numbers.
fn draft_window(device: &Device, stream: &Stream, _: &mut Rng) -> Result<bool, Box<dyn Error>> {
    for width in [128, 1024] {
        let mut graph = Graph::new(device);
        let seqs = graph.external("seqs", DType::I32, &[1, 5])?;
        let list = graph.external("list", DType::I32, &[1, width as u64])?;
        let count = graph.external("count", DType::I32, &[1])?;
        yage_kernels::mtp::window(&mut graph, seqs, list, count)?;
        let recipe = graph.compile("draft_window")?;
        let pages = [2, 0, 3, 1];
        let page = smqa::PAGE_ROWS;
        for len in [1, 16, width, width + 1, page + 1, 2 * page, 2 * page + 1, 2 * page + width - 16, 4 * page] {
            let table: Vec<_> = smqa::seqs_row(len - 1, pages).collect();
            let out = common::run(&recipe, stream, &[("seqs", bytes(&table))])?;
            let want: Vec<_> = (0..len)
                .filter(|&i| i < 16 || len - i <= width - 16)
                .map(|i| (pages[i / page] * page + i % page) as i32)
                .collect();
            if out.get::<i32>("count") != [want.len() as i32] || out.get::<i32>("list")[..want.len()] != want {
                return Err(format!("draft window differed at length {len}").into());
            }
        }
    }
    println!("draft window: exact");
    Ok(false)
}
