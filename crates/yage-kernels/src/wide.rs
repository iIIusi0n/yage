//! The wide residual: 3 BF16 streams per token, written with a mixer or FFN update and read back through RMSNorm.
//!
//! One step is an optional write followed by one or two reads, as in the reference's fused kernel
//! (`wide_residual.py:58-237`, see `tpc/wide.h`):
//!
//! ```text
//! write: x_s = bf16(fma(update, 2σ(w_s), x_s · fma(σ(-r_s), -0.1, 1)))     update = fp32(u) [+ fp32(extra)]
//! read:  m   = bf16(Σ_s fma(bf16(σ(l_s)), x_s))                            (fp32 accumulation over s = 0, 1, 2)
//!        out = bf16(m · rsqrt(Σ m² / H + eps) · w)
//! ```
//!
//! Read 0 can also be quantized in-register to continuous per-row native `fp8_143` (device byte order along `H`),
//! replacing its BF16 output (`WIDE_QUANT = 1`), eliminating a separate `act_quant` launch and making quantized
//! inputs immediately available to downstream FP8 MME GEMMs.
//!
//! The per-layer logits become a 16-float coefficient tensor ([`coefficients`]), so one recipe serves every layer.

use bytemuck::{Pod, Zeroable};
use half::bf16;
use hpu::{DType, Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, api};
use crate::sigmoid;

/// Residual streams per token.
pub const STREAMS: usize = 3;
/// Length of the coefficient tensor.
pub const COEFFS: usize = 16;
/// The reference's `max_forget`.
pub const MAX_FORGET: f32 = 0.1;
const MAX_HIDDEN: u64 = 4096;

pub(crate) const KERNELS: [Kernel; 12] = [
    Kernel {
        guid: "yage_wide_r1",
        elf: elfs::WIDE_R1,
        instantiate: instantiate::<false, false, 1, false>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_r2",
        elf: elfs::WIDE_R2,
        instantiate: instantiate::<false, false, 2, false>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_w_r1",
        elf: elfs::WIDE_W_R1,
        instantiate: instantiate::<true, false, 1, false>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_w_r2",
        elf: elfs::WIDE_W_R2,
        instantiate: instantiate::<true, false, 2, false>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_we_r1",
        elf: elfs::WIDE_WE_R1,
        instantiate: instantiate::<true, true, 1, false>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_we_r2",
        elf: elfs::WIDE_WE_R2,
        instantiate: instantiate::<true, true, 2, false>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_r1_q",
        elf: elfs::WIDE_R1_Q,
        instantiate: instantiate::<false, false, 1, true>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_r2_q",
        elf: elfs::WIDE_R2_Q,
        instantiate: instantiate::<false, false, 2, true>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_w_r1_q",
        elf: elfs::WIDE_W_R1_Q,
        instantiate: instantiate::<true, false, 1, true>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_w_r2_q",
        elf: elfs::WIDE_W_R2_Q,
        instantiate: instantiate::<true, false, 2, true>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_we_r1_q",
        elf: elfs::WIDE_WE_R1_Q,
        instantiate: instantiate::<true, true, 1, true>,
        in_place: &[],
    },
    Kernel {
        guid: "yage_wide_we_r2_q",
        elf: elfs::WIDE_WE_R2_Q,
        instantiate: instantiate::<true, true, 2, true>,
        in_place: &[],
    },
];

/// The logits of one wide-residual connection.
#[derive(Clone, Copy, Debug, Default)]
pub struct WriteLogits {
    pub write: [f32; STREAMS],
    pub retention: [f32; STREAMS],
}

/// The coefficient tensor of one step: write factors and retentions (if writing) and the BF16-rounded read factors
/// of up to two reads, in the layout `tpc/wide.h` documents.
pub fn coefficients(
    write: Option<&WriteLogits>,
    read: &[f32; STREAMS],
    read2: Option<&[f32; STREAMS]>,
) -> [f32; COEFFS] {
    let mut c = [0.0; COEFFS];
    if let Some(w) = write {
        for s in 0..STREAMS {
            c[s] = sigmoid(w.write[s]) * 2.0;
            c[3 + s] = sigmoid(-w.retention[s]).mul_add(-MAX_FORGET, 1.0);
        }
    }
    for s in 0..STREAMS {
        c[6 + s] = bf16::from_f32(sigmoid(read[s])).to_f32();
        if let Some(r2) = read2 {
            c[9 + s] = bf16::from_f32(sigmoid(r2[s])).to_f32();
        }
    }
    c
}

#[derive(Clone, Copy, Debug)]
pub struct Write {
    /// bf16 `[T, H]`.
    pub update: TensorId,
    /// bf16 `[T, H]`, added to `update` in fp32.
    pub extra: Option<TensorId>,
    /// bf16 `[T, 3, H]`, the written streams.
    pub new_streams: TensorId,
}

/// A read + RMSNorm of the streams.
#[derive(Clone, Copy, Debug)]
pub struct Read {
    /// bf16 `[H]`.
    pub norm: TensorId,
    pub eps: f32,
    /// bf16 `[T, H]`.
    pub out: TensorId,
}

/// Output tensor(s) of read 0: BF16 or fused per-row native `fp8_143` (device byte order).
#[derive(Clone, Copy, Debug)]
pub enum ReadOut {
    Bf16(TensorId),
    Fp8 { values: TensorId, scales: TensorId },
}

/// Read 0 of a wide step with optional fused per-row FP8 quantization.
#[derive(Clone, Copy, Debug)]
pub struct Read0 {
    /// bf16 `[H]`.
    pub norm: TensorId,
    pub eps: f32,
    pub out: ReadOut,
}

/// Node parameters: the RMSNorm epsilons.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Params {
    eps: f32,
    eps2: f32,
}

/// Adds one step: `streams` bf16 `[T, 3, H]`, `coeffs` f32 `[16]` from [`coefficients`], an optional write, and
/// one or two BF16 reads.
pub fn step(
    graph: &mut Graph,
    streams: TensorId,
    coeffs: TensorId,
    write: Option<Write>,
    reads: &[Read],
) -> hpu::Result<()> {
    let Some((first, rest)) = reads.split_first() else {
        return Err(hpu::Error::Invalid("wide step: 1 or 2 reads".into()));
    };
    if rest.len() > 1 {
        return Err(hpu::Error::Invalid("wide step: 1 or 2 reads".into()));
    }
    let read0 = Read0 { norm: first.norm, eps: first.eps, out: ReadOut::Bf16(first.out) };
    step_quant(graph, streams, coeffs, write, read0, rest.first().copied())
}

/// As [`step`], with optional fused per-row FP8 quantization of read 0 ([`ReadOut`]).
pub fn step_quant(
    graph: &mut Graph,
    streams: TensorId,
    coeffs: TensorId,
    write: Option<Write>,
    read0: Read0,
    read1: Option<Read>,
) -> hpu::Result<()> {
    check_shapes(graph, streams, write, read0, read1)?;
    let quant = matches!(read0.out, ReadOut::Fp8 { .. });
    let reads = 1 + usize::from(read1.is_some());
    let guid = match (write.map(|w| w.extra.is_some()), reads, quant) {
        (None, 1, false) => "yage_wide_r1",
        (None, 2, false) => "yage_wide_r2",
        (Some(false), 1, false) => "yage_wide_w_r1",
        (Some(false), 2, false) => "yage_wide_w_r2",
        (Some(true), 1, false) => "yage_wide_we_r1",
        (Some(true), 2, false) => "yage_wide_we_r2",
        (None, 1, true) => "yage_wide_r1_q",
        (None, 2, true) => "yage_wide_r2_q",
        (Some(false), 1, true) => "yage_wide_w_r1_q",
        (Some(false), 2, true) => "yage_wide_w_r2_q",
        (Some(true), 1, true) => "yage_wide_we_r1_q",
        (Some(true), 2, true) => "yage_wide_we_r2_q",
        _ => unreachable!(),
    };
    let mut inputs = vec![streams];
    let mut outputs = Vec::new();
    if let Some(w) = write {
        inputs.push(w.update);
        inputs.extend(w.extra);
        outputs.push(w.new_streams);
    }
    inputs.push(coeffs);
    inputs.push(read0.norm);
    if let Some(r1) = read1 {
        inputs.push(r1.norm);
    }
    match read0.out {
        ReadOut::Bf16(out) => outputs.push(out),
        ReadOut::Fp8 { values, scales } => outputs.extend([values, scales]),
    }
    if let Some(r1) = read1 {
        outputs.push(r1.out);
    }
    let params = Params { eps: read0.eps, eps2: read1.map_or(0.0, |r| r.eps) };
    graph.node(guid, &inputs, &outputs, bytemuck::bytes_of(&params))
}

fn instantiate<const WRITE: bool, const EXTRA: bool, const READS: usize, const QUANT: bool>(
    node: &Node<'_>,
) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    let mut inputs = vec![T::DATA_BF16];
    if WRITE {
        inputs.push(T::DATA_BF16);
    }
    if EXTRA {
        inputs.push(T::DATA_BF16);
    }
    inputs.push(T::DATA_F32);
    inputs.extend([T::DATA_BF16].repeat(READS));
    let mut outputs = Vec::new();
    if WRITE {
        outputs.push(T::DATA_BF16);
    }
    if QUANT {
        outputs.extend([T::DATA_F8_143, T::DATA_F32]);
    } else {
        outputs.push(T::DATA_BF16);
    }
    if READS == 2 {
        outputs.push(T::DATA_BF16);
    }
    node.expect(&inputs, &outputs)?;
    let params: Params = node.params().ok_or_else(|| Refusal::params("expected the epsilon parameters"))?;

    let streams = node.inputs[0].sizes();
    let &[hidden, streams_n, tokens] = streams else {
        return Err(Refusal::shape(format!("streams {streams:?}, expected [H, 3, T]")));
    };
    let align = if QUANT { 256 } else { 128 };
    if hidden % align != 0 || hidden > MAX_HIDDEN || streams_n != STREAMS as u64 {
        return Err(Refusal::shape(format!("streams {streams:?}: H must be a multiple of {align} up to {MAX_HIDDEN}")));
    }
    let row = [hidden, tokens];
    let scale_row = [tokens];
    let coeffs_at = 1 + usize::from(WRITE) + usize::from(EXTRA);
    for (i, t) in node.inputs.iter().enumerate().skip(1) {
        let want: &[u64] = if i < coeffs_at {
            &row
        } else if i == coeffs_at {
            &[COEFFS as u64]
        } else {
            &[hidden]
        };
        if t.sizes() != want {
            return Err(Refusal::shape(format!("input {i} has sizes {:?}, expected {want:?}", t.sizes())));
        }
    }
    let scale_at = QUANT.then_some(usize::from(WRITE) + 1);
    for (i, t) in node.outputs.iter().enumerate() {
        let want = if WRITE && i == 0 {
            streams
        } else if scale_at == Some(i) {
            &scale_row[..]
        } else {
            &row[..]
        };
        if t.sizes() != want {
            return Err(Refusal::shape(format!("output {i} has sizes {:?}, expected {want:?}", t.sizes())));
        }
    }

    let per_token = |dims: &[u64]| {
        let mut maps: Vec<DimMap> = dims[..dims.len() - 1].iter().map(|&d| DimMap::all(d)).collect();
        maps.push(DimMap::tile(0, 1));
        Access::Tiled(maps)
    };
    let whole = |dims: &[u64]| Access::Tiled(dims.iter().map(|&d| DimMap::all(d)).collect());
    let input_access = node
        .inputs
        .iter()
        .enumerate()
        .map(|(i, t)| if i < coeffs_at { per_token(t.sizes()) } else { whole(t.sizes()) });
    let mut scalars = vec![params.eps.to_bits()];
    if READS == 2 {
        scalars.push(params.eps2.to_bits());
    }
    Ok(Instance {
        index_space: vec![tokens],
        inputs: input_access.collect(),
        outputs: node.outputs.iter().map(|t| per_token(t.sizes())).collect(),
        scalars,
    })
}

/// CPU reference of one step. `streams` is `[T, 3, H]`, `update`/`extra` and the outputs `[T, H]`. Returns the
/// written streams (if writing) and one output per read.
pub fn reference(
    streams: &[bf16],
    hidden: usize,
    coeffs: &[f32; COEFFS],
    write: Option<(&[bf16], Option<&[bf16]>)>,
    reads: &[(&[bf16], f32)],
) -> (Option<Vec<bf16>>, Vec<Vec<bf16>>) {
    let tokens = streams.len() / (STREAMS * hidden);
    let mut new_streams = write.map(|_| streams.to_vec());
    let mut outs = vec![vec![bf16::ZERO; tokens * hidden]; reads.len()];
    for t in 0..tokens {
        let mut mixed = vec![vec![0f32; hidden]; reads.len()];
        for s in 0..STREAMS {
            for h in 0..hidden {
                let i = (t * STREAMS + s) * hidden + h;
                let mut x = streams[i];
                if let (Some((update, extra)), Some(new)) = (write, new_streams.as_mut()) {
                    let u = update[t * hidden + h].to_f32() + extra.map_or(0.0, |e| e[t * hidden + h].to_f32());
                    x = bf16::from_f32(u.mul_add(coeffs[s], x.to_f32() * coeffs[3 + s]));
                    new[i] = x;
                }
                for (r, mix) in mixed.iter_mut().enumerate() {
                    mix[h] = coeffs[6 + 3 * r + s].mul_add(x.to_f32(), mix[h]);
                }
            }
        }
        for ((mix, (norm, eps)), out) in mixed.iter().zip(reads).zip(&mut outs) {
            let m: Vec<f32> = mix.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
            // The squares are exact; summing them in f64 gives the correctly rounded total, which the reference's
            // tree reduction approximates to within a few ulps.
            let variance = (m.iter().map(|v| f64::from(v * v)).sum::<f64>() as f32) / hidden as f32;
            let rstd = (1.0 / f64::from(variance + eps).sqrt()) as f32;
            for h in 0..hidden {
                out[t * hidden + h] = bf16::from_f32(m[h] * rstd * norm[h].to_f32());
            }
        }
    }
    (new_streams, outs)
}

/// Checks a step's tensor shapes on the graph side, so mistakes surface before compilation.
fn check_shapes(
    graph: &Graph,
    streams: TensorId,
    write: Option<Write>,
    read0: Read0,
    read1: Option<Read>,
) -> hpu::Result<()> {
    let s = graph.spec(streams);
    let bad = |what: &str| hpu::Error::Invalid(format!("wide step: {what}"));
    let &[tokens, n, hidden] = &s.shape[..] else { return Err(bad("streams must be [T, 3, H]")) };
    if s.dtype != DType::BF16 || n != STREAMS as u64 {
        return Err(bad("streams must be bf16 [T, 3, H]"));
    }
    let (r0_bf, r0_f8, r0_s) = match read0.out {
        ReadOut::Bf16(b) => (Some(b), None, None),
        ReadOut::Fp8 { values, scales } => (None, Some(values), Some(scales)),
    };
    let rows = write
        .iter()
        .flat_map(|w| [Some(w.update), w.extra])
        .flatten()
        .chain(r0_bf)
        .chain(r0_f8)
        .chain(read1.map(|r| r.out));
    for id in rows {
        if graph.spec(id).shape != [tokens, hidden] {
            return Err(bad(&format!("{} must be [T, H]", graph.spec(id).name)));
        }
    }
    if let Some(scales) = r0_s
        && graph.spec(scales).shape != [tokens]
    {
        return Err(bad(&format!("{} must be [T]", graph.spec(scales).name)));
    }
    Ok(())
}
