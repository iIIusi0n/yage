//! The GDP (gated DeltaProduct) mixer's TPC kernels (`docs/nemochonk/notes/gdp.md`, `tpc/gdp_*.c`): the front (short
//! convolution and gates) and the token-by-token core fused with the output gate and group RMSNorm.
//!
//! Both take `B` sequences of `W` tokens and update per-sequence state pools in place: conv state `[S, 3, C]` bf16
//! (raw projection rows) and recurrent state `[S, H, 128, 64]` f32 (each head's `S^T`, key-major). `slots` `[B, 2]`
//! gives each sequence the slot it starts from (zeroed if fresh) and the first slot written: the states after the
//! window's last `min(W, snapshots)` tokens go to consecutive slots, so speculative decoding can resume at any token.

use bytemuck::{Pod, Zeroable};
use half::bf16;
use hpu::{DType, Graph, TensorId};

use crate::elfs;
use crate::glue::{Access, DimMap, Instance, Kernel, Node, Refusal, TPCS, api, expect_sizes};
use crate::sigmoid;

/// Key (q and k) head dimension.
pub const DK: usize = 128;
/// Value head dimension.
pub const DV: usize = 64;
/// Householder steps per token.
pub const STEPS: usize = 3;
/// Convolution width.
pub const TAPS: usize = 4;
pub const CONV_STATE: usize = TAPS - 1;
/// Tokens per member of the conv kernel (`TILE` in tpc/gdp_conv.c).
const CONV_TILE: u64 = 32;
/// The q/k L2-norm epsilon, added to the sum of squares.
pub const QK_EPS: f32 = 1e-6;

/// Width of the gates tensor: [0, 128) the sigmoid of the decay and beta logits, so beta `j` of head `h` is at
/// `H + 3h + j` (the first `H` unused); alpha of head `h` at [`ALPHA`] + `h`. Separate vectors, so that three conv
/// members compute them in parallel.
pub const GATES: usize = 192;
/// Column of head 0's alpha in the gates.
pub const ALPHA: usize = 128;
/// Unexponentiated decay for FLA chunk sums.
pub const LOG_DECAY: usize = 160;

/// Channels of the convolved q|k|v block for `heads` heads.
pub const fn conv_channels(heads: usize) -> usize {
    heads * (DK + STEPS * DK + STEPS * DV)
}

pub(crate) const KERNELS: [Kernel; 9] = [
    Kernel {
        guid: "yage_gdp_conv_decode",
        elf: elfs::GDP_CONV_DECODE,
        instantiate: instantiate_conv_decode,
        in_place: &[(2, 3)],
    },
    Kernel { guid: "yage_gdp_conv", elf: elfs::GDP_CONV, instantiate: instantiate_conv, in_place: &[(2, 3)] },
    Kernel {
        guid: "yage_gdp_recurrent",
        elf: elfs::GDP_RECURRENT,
        instantiate: instantiate_recurrent,
        in_place: &[(1, 5)],
    },
    Kernel { guid: "yage_gdp_chunk_prep", elf: elfs::GDP_CHUNK_PREP, instantiate: instantiate_prep, in_place: &[] },
    Kernel { guid: "yage_gdp_chunk_solve", elf: elfs::GDP_CHUNK_SOLVE, instantiate: instantiate_solve, in_place: &[] },
    Kernel {
        guid: "yage_gdp_solve_pack32",
        elf: elfs::GDP_SOLVE_PACK32,
        instantiate: instantiate_solve_pack32,
        in_place: &[],
    },
    Kernel {
        guid: "yage_gdp_solve_pack64",
        elf: elfs::GDP_SOLVE_PACK64,
        instantiate: instantiate_solve_pack64,
        in_place: &[],
    },
    Kernel {
        guid: "yage_gdp_chunk_state",
        elf: elfs::GDP_CHUNK_STATE,
        instantiate: instantiate_state,
        in_place: &[(2, 6)],
    },
    Kernel { guid: "yage_gdp_chunk_out", elf: elfs::GDP_CHUNK_OUT, instantiate: instantiate_out, in_place: &[] },
];

/// Tensors and constants of [`front`].
#[derive(Clone, Copy, Debug)]
pub struct Front {
    /// bf16 `[B, W, P]`: the projection output, with the raw q|k|v in its first `C` channels.
    pub proj: TensorId,
    /// Column of the `H` decay logits in `proj`, followed by the `3H` beta logits.
    pub logit_col: usize,
    /// bf16 `[4, C]`: the convolution taps.
    pub weight: TensorId,
    /// f32 `[H]`.
    pub a_log: TensorId,
    /// f32 `[H]`.
    pub dt_bias: TensorId,
    /// i32 `[B, 2]`: the slot read and the first slot written.
    pub slots: TensorId,
    /// bf16 `[S, 3, C]`, external: updated in place (see [`front`]).
    pub state: TensorId,
    /// Trailing tokens whose states are written.
    pub snapshots: usize,
    /// bf16 `[B, W, C]`: the convolved q|k|v.
    pub qkv: TensorId,
    /// f32 `[B, W, 192]`: alpha and beta, see [`GATES`].
    pub gates: TensorId,
}

/// The short convolution with SiLU, and the gates. Returns the updated conv state (`<state>.updated`).
pub fn front(graph: &mut Graph, f: &Front) -> hpu::Result<TensorId> {
    let params = [column(f.logit_col)?, snapshots(f.snapshots)?];
    let name = format!("{}.updated", graph.spec(f.state).name);
    let updated = graph.updated(f.state, &name)?;
    graph.node(
        if matches!(graph.spec(f.qkv).shape.as_slice(), [_, 1..=3, _]) {
            "yage_gdp_conv_decode"
        } else {
            "yage_gdp_conv"
        },
        &[f.proj, f.weight, f.slots, f.state, f.a_log, f.dt_bias],
        &[f.qkv, f.gates, updated],
        bytemuck::cast_slice(&params),
    )?;
    Ok(updated)
}

fn column(c: usize) -> hpu::Result<u32> {
    u32::try_from(c).map_err(|_| hpu::Error::Invalid(format!("gdp: column {c} out of range")))
}

fn snapshots(n: usize) -> hpu::Result<u32> {
    match u32::try_from(n) {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(hpu::Error::Invalid(format!("gdp: {n} snapshots"))),
    }
}

/// Tensors and constants of [`recurrent`].
#[derive(Clone, Copy, Debug)]
pub struct Recurrent {
    /// bf16 `[B, W, C]`: the conv output.
    pub qkv: TensorId,
    /// bf16 `[B, W, P]`: the projection output with the output gate.
    pub proj: TensorId,
    /// Column of the gate (`H * 64` channels) in `proj`.
    pub gate_col: usize,
    /// f32 `[B, W, 192]`: from [`front`].
    pub gates: TensorId,
    /// bf16 `[H * 64]`: the output norm's weight.
    pub norm: TensorId,
    pub eps: f32,
    /// i32 `[B, 2]`: the slot read and the first slot written.
    pub slots: TensorId,
    /// f32 `[S, H, 128, 64]` (transposed), external: updated in place (see [`recurrent`]).
    pub state: TensorId,
    /// Trailing tokens whose states are written.
    pub snapshots: usize,
    /// bf16 `[B, W, H * 64]`.
    pub out: TensorId,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RecurrentParams {
    gate_col: u32,
    eps: f32,
    snapshots: u32,
}

/// The core recurrence fused with the output gate and norm. Returns the updated state (`<state>.updated`).
pub fn recurrent(graph: &mut Graph, r: &Recurrent) -> hpu::Result<TensorId> {
    let params = RecurrentParams { gate_col: column(r.gate_col)?, eps: r.eps, snapshots: snapshots(r.snapshots)? };
    let name = format!("{}.updated", graph.spec(r.state).name);
    let updated = graph.updated(r.state, &name)?;
    graph.node(
        "yage_gdp_recurrent",
        &[r.qkv, r.proj, r.gates, r.norm, r.slots, r.state],
        &[r.out, updated],
        bytemuck::bytes_of(&params),
    )?;
    Ok(updated)
}

/// Hopper FLA prefill, one sequence of complete 64-step chunks. Only the final snapshot is valid.
/// Verification and partial chunks use [`recurrent`] to preserve every possible resume point.
pub fn prefill(graph: &mut Graph, r: &Recurrent) -> hpu::Result<TensorId> {
    let &[1, window, channels] = graph.spec(r.qkv).shape.as_slice() else {
        return Err(hpu::Error::Invalid("GDP prefill requires one sequence".into()));
    };
    let heads = channels / conv_channels(1) as u64;
    if window == 0 || !window.is_multiple_of(64) || r.snapshots as u64 > window {
        return Err(hpu::Error::Invalid(format!("GDP prefill: window {window}, snapshots {}", r.snapshots)));
    }
    let chunks = window / 64 * STEPS as u64;
    let prefix = graph.spec(r.out).name.clone();
    let tmp = |g: &mut Graph, tag: &str, dtype, dims: &[u64]| g.internal(&format!("{prefix}.{tag}"), dtype, dims);
    let (dk, dv) = (DK as u64, DV as u64);
    let keys = &[heads, chunks, 64, dk];
    let square = &[heads, chunks, 64, 64];
    let scalars = &[heads, chunks, 64];
    let q = tmp(graph, "qn", DType::BF16, keys)?;
    let k = tmp(graph, "kn", DType::BF16, keys)?;
    let kb = tmp(graph, "kb", DType::BF16, keys)?;
    let vb = tmp(graph, "vb", DType::BF16, square)?;
    let gamma = tmp(graph, "gamma", DType::F32, scalars)?;
    let beta = tmp(graph, "beta", DType::F32, scalars)?;
    let decay = tmp(graph, "decay", DType::F32, scalars)?;
    let kk = tmp(graph, "kk", DType::F32, square)?;
    let qk = tmp(graph, "qk", DType::F32, square)?;
    let aqk = tmp(graph, "aqk", DType::BF16, square)?;
    let ai = tmp(graph, "ai", DType::BF16, square)?;
    let u = tmp(graph, "u", DType::BF16, square)?;
    let wt = tmp(graph, "wt", DType::BF16, &[heads, chunks, dk, 64])?;
    let sb = tmp(graph, "sb", DType::BF16, &[heads, chunks, dk, dv])?;
    let vn = tmp(graph, "v_new", DType::BF16, square)?;
    let os = tmp(graph, "o_state", DType::F32, square)?;
    let oi = tmp(graph, "o_intra", DType::F32, square)?;
    let updated = graph.updated(r.state, &format!("{}.updated", graph.spec(r.state).name))?;

    graph.node("yage_gdp_chunk_prep", &[r.qkv, r.gates], &[q, k, kb, vb, gamma, beta, decay], &[])?;
    graph.batch_gemm(k, k, kk, false, true)?;
    graph.batch_gemm(q, k, qk, false, true)?;

    // Stage 3: the four 16x16 diagonal blocks of the inverse on the TPC, then two FP32 Schur merges (16 -> 32 -> 64)
    // on the MME.
    let b16 = &[heads, chunks, 2, 16, 16];
    let b32 = &[heads, chunks, 32, 32];
    let inv_even = tmp(graph, "inv_even", DType::F32, b16)?;
    let inv_odd = tmp(graph, "inv_odd", DType::F32, b16)?;
    let a10 = tmp(graph, "a10", DType::F32, b16)?;
    let a_bl = tmp(graph, "a_bl", DType::F32, b32)?;
    graph.node("yage_gdp_chunk_solve", &[kk, qk, gamma, beta], &[aqk, inv_even, inv_odd, a10, a_bl], &[])?;
    let t10 = tmp(graph, "t10", DType::F32, b16)?;
    let x10 = tmp(graph, "x10", DType::F32, b16)?;
    graph.batch_gemm(inv_odd, a10, t10, false, false)?;
    graph.batch_gemm(t10, inv_even, x10, false, false)?;
    let b0 = tmp(graph, "b0", DType::F32, b32)?;
    let b1 = tmp(graph, "b1", DType::F32, b32)?;
    graph.node("yage_gdp_solve_pack32", &[inv_even, inv_odd, x10], &[b0, b1], &[])?;
    let t_bl = tmp(graph, "t_bl", DType::F32, b32)?;
    let x_bl = tmp(graph, "x_bl", DType::F32, b32)?;
    graph.batch_gemm(b1, a_bl, t_bl, false, false)?;
    graph.batch_gemm(t_bl, b0, x_bl, false, false)?;
    graph.node("yage_gdp_solve_pack64", &[b0, b1, x_bl], &[ai], &[])?;

    // Stage 4: u = ai @ vb, and w = ai @ kb transposed, so that Stage 5 reads its coefficients in memory order.
    graph.batch_gemm(ai, vb, u, false, false)?;
    graph.batch_gemm(kb, ai, wt, true, true)?;

    // Stage 5 broadcasts BF16 coefficient pairs with 32-bit loads: FP32 views of K and w^T.
    let k_pairs = tmp(graph, "kn.pairs", DType::F32, &[heads, chunks, 64, dk / 2])?;
    let wt_pairs = tmp(graph, "wt.pairs", DType::F32, &[heads, chunks, dk, 32])?;
    graph.reinterpret(k, k_pairs)?;
    graph.reinterpret(wt, wt_pairs)?;
    graph.node(
        "yage_gdp_chunk_state",
        &[k_pairs, u, wt_pairs, gamma, decay, r.slots, r.state],
        &[sb, vn, updated],
        bytemuck::bytes_of(&snapshots(r.snapshots)?),
    )?;

    graph.batch_gemm(q, sb, os, false, false)?;
    graph.batch_gemm(aqk, vn, oi, false, false)?;
    let params = [column(r.gate_col)?, r.eps.to_bits()];
    graph.node("yage_gdp_chunk_out", &[os, oi, gamma, r.proj, r.norm], &[r.out], bytemuck::cast_slice(&params))?;
    Ok(updated)
}

fn chunk_access(width: u64) -> Access {
    let mut dims = vec![DimMap::all(64), DimMap::tile(0, 1), DimMap::tile(1, 1)];
    if width != 0 {
        dims.insert(0, DimMap::all(width));
    }
    Access::Tiled(dims)
}

fn instantiate_prep(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    let (b, f) = (T::DATA_BF16, T::DATA_F32);
    node.expect(&[b, f], &[b, b, b, b, f, f, f])?;
    let &[128, 64, c, h] = node.outputs[0].sizes() else { return Err(Refusal::shape("invalid GDP chunks")) };
    if !(1..=32).contains(&h) || c % 3 != 0 {
        return Err(Refusal::shape("invalid GDP heads or chunks"));
    }
    let window = c / 3 * 64;
    expect_sizes("qkv", node.inputs[0].sizes(), &[conv_channels(h as usize) as u64, window, 1])?;
    expect_sizes("gates", node.inputs[1].sizes(), &[GATES as u64, window, 1])?;
    let widths = [128, 128, 128, 64, 0, 0, 0];
    for (tensor, width) in node.outputs.iter().zip(widths) {
        let shape = [width, 64, c, h];
        expect_sizes("prep output", tensor.sizes(), &shape[usize::from(width == 0)..])?;
    }
    Ok(Instance {
        index_space: vec![c, h],
        inputs: vec![Access::Whole; 2],
        outputs: widths.map(chunk_access).to_vec(),
        scalars: vec![],
    })
}

fn instantiate_solve(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    let (b, f) = (T::DATA_BF16, T::DATA_F32);
    node.expect(&[f; 4], &[b, f, f, f, f])?;
    let &[64, 64, c, h] = node.inputs[0].sizes() else { return Err(Refusal::shape("invalid GDP KK")) };
    expect_sizes("qk", node.inputs[1].sizes(), &[64, 64, c, h])?;
    expect_sizes("gamma", node.inputs[2].sizes(), &[64, c, h])?;
    expect_sizes("beta", node.inputs[3].sizes(), &[64, c, h])?;
    expect_sizes("aqk", node.outputs[0].sizes(), &[64, 64, c, h])?;
    for t in &node.outputs[1..4] {
        expect_sizes("block16", t.sizes(), &[16, 16, 2, c, h])?;
    }
    expect_sizes("a_bl", node.outputs[4].sizes(), &[32, 32, c, h])?;
    let b16_acc =
        Access::Tiled(vec![DimMap::all(16), DimMap::all(16), DimMap::all(2), DimMap::tile(0, 1), DimMap::tile(1, 1)]);
    let b32_acc = Access::Tiled(vec![DimMap::all(32), DimMap::all(32), DimMap::tile(0, 1), DimMap::tile(1, 1)]);
    Ok(Instance {
        index_space: vec![c, h],
        inputs: [64, 64, 0, 0].map(chunk_access).to_vec(),
        outputs: vec![chunk_access(64), b16_acc.clone(), b16_acc.clone(), b16_acc, b32_acc],
        scalars: vec![],
    })
}

fn instantiate_solve_pack32(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32; 3], &[T::DATA_F32; 2])?;
    let &[16, 16, 2, c, h] = node.inputs[0].sizes() else { return Err(Refusal::shape("invalid inv_even")) };
    expect_sizes("inv_odd", node.inputs[1].sizes(), &[16, 16, 2, c, h])?;
    expect_sizes("x10", node.inputs[2].sizes(), &[16, 16, 2, c, h])?;
    expect_sizes("b0", node.outputs[0].sizes(), &[32, 32, c, h])?;
    expect_sizes("b1", node.outputs[1].sizes(), &[32, 32, c, h])?;
    let b16_acc =
        Access::Tiled(vec![DimMap::all(16), DimMap::all(16), DimMap::all(2), DimMap::tile(0, 1), DimMap::tile(1, 1)]);
    let b32_acc = Access::Tiled(vec![DimMap::all(32), DimMap::all(32), DimMap::tile(0, 1), DimMap::tile(1, 1)]);
    Ok(Instance { index_space: vec![c, h], inputs: vec![b16_acc; 3], outputs: vec![b32_acc; 2], scalars: vec![] })
}

fn instantiate_solve_pack64(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(&[T::DATA_F32; 3], &[T::DATA_BF16])?;
    let &[32, 32, c, h] = node.inputs[0].sizes() else { return Err(Refusal::shape("invalid b0")) };
    expect_sizes("b1", node.inputs[1].sizes(), &[32, 32, c, h])?;
    expect_sizes("x_bl", node.inputs[2].sizes(), &[32, 32, c, h])?;
    expect_sizes("ai", node.outputs[0].sizes(), &[64, 64, c, h])?;
    let b32_acc = Access::Tiled(vec![DimMap::all(32), DimMap::all(32), DimMap::tile(0, 1), DimMap::tile(1, 1)]);
    Ok(Instance { index_space: vec![c, h], inputs: vec![b32_acc; 3], outputs: vec![chunk_access(64)], scalars: vec![] })
}

fn instantiate_state(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    let (b, f) = (T::DATA_BF16, T::DATA_F32);
    node.expect(&[f, b, f, f, f, T::DATA_I32, f], &[b, b, f])?;
    let snapshots: u32 = node.params().ok_or_else(|| Refusal::params("missing snapshots"))?;
    let &[64, 64, c, h] = node.inputs[0].sizes() else { return Err(Refusal::shape("invalid GDP key pairs")) };
    let &[64, 128, heads, pool] = node.inputs[6].sizes() else { return Err(Refusal::shape("invalid GDP state")) };
    if heads != h || snapshots == 0 || u64::from(snapshots) > pool {
        return Err(Refusal::shape("invalid GDP pool"));
    }
    expect_sizes("u", node.inputs[1].sizes(), &[64, 64, c, h])?;
    expect_sizes("w pairs", node.inputs[2].sizes(), &[32, 128, c, h])?;
    expect_sizes("gamma", node.inputs[3].sizes(), &[64, c, h])?;
    expect_sizes("decay", node.inputs[4].sizes(), &[64, c, h])?;
    expect_sizes("slots", node.inputs[5].sizes(), &[2, 1])?;
    expect_sizes("sb", node.outputs[0].sizes(), &[64, 128, c, h])?;
    expect_sizes("v_new", node.outputs[1].sizes(), &[64, 64, c, h])?;
    expect_sizes("updated", node.outputs[2].sizes(), &[64, 128, h, pool])?;
    let head = |x, y| Access::Tiled(vec![DimMap::all(x), DimMap::all(y), DimMap::all(c), DimMap::tile(0, 1)]);
    let steps = || Access::Tiled(vec![DimMap::all(64), DimMap::all(c), DimMap::tile(0, 1)]);
    let state = Access::Tiled(vec![DimMap::all(64), DimMap::all(128), DimMap::tile(0, 1), DimMap::all(pool)]);
    Ok(Instance {
        index_space: vec![h],
        inputs: vec![head(64, 64), head(64, 64), head(32, 128), steps(), steps(), Access::Whole, state.clone()],
        outputs: vec![head(64, 128), head(64, 64), state],
        scalars: vec![snapshots],
    })
}

fn instantiate_out(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    let (b, f) = (T::DATA_BF16, T::DATA_F32);
    node.expect(&[f, f, f, b, b], &[b])?;
    let params: [u32; 2] = node.params().ok_or_else(|| Refusal::params("missing gate column and epsilon"))?;
    let &[64, 64, c, h] = node.inputs[0].sizes() else { return Err(Refusal::shape("invalid GDP output chunks")) };
    let &[p, w, 1] = node.inputs[3].sizes() else { return Err(Refusal::shape("invalid GDP projection")) };
    if c * 64 != 3 * w || u64::from(params[0]) + h * 64 > p {
        return Err(Refusal::shape("incompatible GDP projection"));
    }
    expect_sizes("o_intra", node.inputs[1].sizes(), &[64, 64, c, h])?;
    expect_sizes("gamma", node.inputs[2].sizes(), &[64, c, h])?;
    expect_sizes("norm", node.inputs[4].sizes(), &[h * 64])?;
    expect_sizes("out", node.outputs[0].sizes(), &[h * 64, w, 1])?;
    Ok(Instance {
        index_space: vec![h, w],
        inputs: vec![Access::Whole; 5],
        outputs: vec![Access::Tiled(vec![DimMap::tile(0, 64), DimMap::tile(1, 1), DimMap::all(1)])],
        scalars: params.to_vec(),
    })
}

fn instantiate_conv_decode(node: &Node<'_>) -> Result<Instance, Refusal> {
    let mut inst = instantiate_conv(node)?;
    inst.index_space = vec![TPCS];
    inst.inputs = vec![Access::Whole; 6];
    inst.outputs = vec![Access::Whole; 3];
    inst.scalars.push(TPCS as u32);
    Ok(inst)
}

fn instantiate_conv(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(
        &[T::DATA_BF16, T::DATA_BF16, T::DATA_I32, T::DATA_BF16, T::DATA_F32, T::DATA_F32],
        &[T::DATA_BF16, T::DATA_F32, T::DATA_BF16],
    )?;
    let [logit_col, snapshots]: [u32; 2] =
        node.params().ok_or_else(|| Refusal::params("expected the logit column and snapshots"))?;
    let &[heads] = node.inputs[4].sizes() else { return Err(Refusal::shape("a_log must be [H]")) };
    let out = node.outputs[0].sizes();
    let &[channels, window, batch] = out else { return Err(Refusal::shape("out must be [B, W, C]")) };
    if channels != conv_channels(heads as usize) as u64 || heads * (1 + STEPS as u64) > ALPHA as u64 || heads > 64 {
        return Err(Refusal::shape(format!("{channels} channels for {heads} heads")));
    }
    let x = node.inputs[0].sizes();
    let logits_end = u64::from(logit_col) + heads * (1 + STEPS as u64);
    if x.len() != 3 || x[0] < channels || x[0] < logits_end || x[1..] != [window, batch] {
        return Err(Refusal::shape(format!(
            "proj has sizes {x:?}, expected {:?}",
            [channels.max(logits_end), window, batch]
        )));
    }
    expect_sizes("weight", node.inputs[1].sizes(), &[channels, TAPS as u64])?;
    expect_sizes("slots", node.inputs[2].sizes(), &[2, batch])?;
    let state = node.inputs[3].sizes();
    let &[_, _, pool] = state else { return Err(Refusal::shape("state must be [S, 3, C]")) };
    expect_sizes("state", state, &[channels, CONV_STATE as u64, pool])?;
    expect_sizes("updated state", node.outputs[2].sizes(), state)?;
    expect_sizes("dt_bias", node.inputs[5].sizes(), &[heads])?;
    expect_sizes("gates", node.outputs[1].sizes(), &[GATES as u64, window, batch])?;

    // Members (channel tile, token tile, sequence); three extra channel tiles compute the gates (tpc/gdp_conv.c), so
    // channels map as a whole (Synapse refuses a member whose tile lies outside a tensor). A token tile reads the
    // CONV_STATE rows before it; tile 0 also writes the snapshots of the last tokens.
    let tokens =
        |halo: f32| DimMap { index_dim: 1, step: CONV_TILE as f32, first: -halo, last: CONV_TILE as f32 - 1.0 };
    let channel = || DimMap::all(channels);
    let whole = |n| Access::Tiled(vec![DimMap::all(n)]);
    let state = || Access::Tiled(vec![channel(), DimMap::all(CONV_STATE as u64), DimMap::all(pool)]);
    Ok(Instance {
        index_space: vec![channels / 128 + 3, window.div_ceil(CONV_TILE), batch],
        inputs: vec![
            Access::Tiled(vec![DimMap::all(x[0]), DimMap::all(window), DimMap::tile(2, 1)]),
            Access::Tiled(vec![channel(), DimMap::all(TAPS as u64)]),
            Access::Tiled(vec![DimMap::all(2), DimMap::tile(2, 1)]),
            state(),
            whole(heads),
            whole(heads),
        ],
        outputs: vec![
            Access::Tiled(vec![channel(), tokens(0.0), DimMap::tile(2, 1)]),
            Access::Tiled(vec![DimMap::all(GATES as u64), tokens(0.0), DimMap::tile(2, 1)]),
            state(),
        ],
        scalars: vec![logit_col, snapshots],
    })
}

fn instantiate_recurrent(node: &Node<'_>) -> Result<Instance, Refusal> {
    use api::TensorDataType as T;
    node.expect(
        &[T::DATA_BF16, T::DATA_BF16, T::DATA_F32, T::DATA_BF16, T::DATA_I32, T::DATA_F32],
        &[T::DATA_BF16, T::DATA_F32],
    )?;
    let params: RecurrentParams = node.params().ok_or_else(|| Refusal::params("expected the gdp parameters"))?;
    let &[gates] = node.inputs[3].sizes() else { return Err(Refusal::shape("norm must be [H * 64]")) };
    let heads = gates / DV as u64;
    let qkv = node.inputs[0].sizes();
    let &[channels, window, batch] = qkv else { return Err(Refusal::shape("qkv must be [B, W, C]")) };
    expect_sizes("qkv", qkv, &[conv_channels(heads as usize) as u64, window, batch])?;
    let proj = node.inputs[1].sizes();
    let gate_col = u64::from(params.gate_col);
    if proj.len() != 3 || proj[1..] != [window, batch] || gate_col + gates > proj[0] {
        return Err(Refusal::shape(format!("proj {proj:?} does not hold the gate at {gate_col}")));
    }
    expect_sizes("gates", node.inputs[2].sizes(), &[GATES as u64, window, batch])?;
    expect_sizes("slots", node.inputs[4].sizes(), &[2, batch])?;
    let state = node.inputs[5].sizes();
    let &[_, _, _, pool] = state else { return Err(Refusal::shape("state must be [S, H, 128, 64]")) };
    expect_sizes("state", state, &[DV as u64, DK as u64, heads, pool])?;
    expect_sizes("updated state", node.outputs[1].sizes(), state)?;
    expect_sizes("out", node.outputs[0].sizes(), &[gates, window, batch])?;

    let per_sequence = |width: u64| Access::Tiled(vec![DimMap::all(width), DimMap::all(window), DimMap::tile(1, 1)]);
    let state =
        || Access::Tiled(vec![DimMap::all(DV as u64), DimMap::all(DK as u64), DimMap::tile(0, 1), DimMap::all(pool)]);
    Ok(Instance {
        index_space: vec![heads, batch],
        inputs: vec![
            per_sequence(channels),
            per_sequence(proj[0]),
            per_sequence(GATES as u64),
            Access::Tiled(vec![DimMap::tile(0, DV as u64)]),
            Access::Tiled(vec![DimMap::all(2), DimMap::tile(1, 1)]),
            state(),
        ],
        outputs: vec![
            Access::Tiled(vec![DimMap::tile(0, DV as u64), DimMap::all(window), DimMap::tile(1, 1)]),
            state(),
        ],
        scalars: vec![params.gate_col, params.eps.to_bits(), params.snapshots],
    })
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { f64::from(x).exp().ln_1p() as f32 }
}

fn silu(x: f32) -> f32 {
    (f64::from(x) / (1.0 + (-f64::from(x)).exp())) as f32
}

/// CPU reference of [`front`]'s convolution for one sequence: `x` `[W, cx]`, `weight` `[4, C]`, `state` `[3, C]`.
pub fn conv_reference(x: &[bf16], cx: usize, weight: &[bf16], state: &mut [bf16]) -> Vec<bf16> {
    let channels = weight.len() / TAPS;
    let window = x.len() / cx;
    let mut rows: Vec<&[bf16]> = state.chunks(channels).collect();
    rows.extend(x.chunks(cx).map(|row| &row[..channels]));
    let mut out = Vec::with_capacity(window * channels);
    for t in 0..window {
        for c in 0..channels {
            let mut acc = 0f32;
            for tap in 0..TAPS {
                acc = rows[t + tap][c].to_f32().mul_add(weight[tap * channels + c].to_f32(), acc);
            }
            out.push(bf16::from_f32(silu(acc)));
        }
    }
    let tail: Vec<bf16> = rows[window..].concat();
    state.copy_from_slice(&tail);
    out
}

/// CPU reference of [`front`]'s gates for one sequence: `proj` `[W, width]` into `[W, GATES]` (unused entries 0).
pub fn gates_reference(proj: &[bf16], width: usize, logit_col: usize, a_log: &[f32], dt_bias: &[f32]) -> Vec<f32> {
    let heads = a_log.len();
    let mut out = Vec::with_capacity(proj.len() / width * GATES);
    for row in proj.chunks(width) {
        let logits = &row[logit_col..][..heads * (1 + STEPS)];
        let mut g = [0f32; GATES];
        for h in 0..heads {
            let decay = -(f64::from(a_log[h]).exp() as f32) * softplus(logits[h].to_f32() + dt_bias[h]);
            g[LOG_DECAY + h] = decay;
            g[ALPHA + h] = f64::from(decay).exp() as f32;
        }
        for (i, l) in logits[heads..].iter().enumerate() {
            g[heads + i] = sigmoid(l.to_f32());
        }
        out.extend_from_slice(&g);
    }
    out
}

fn l2_inv(x: &[f32]) -> f32 {
    let sum: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (1.0 / (sum + f64::from(QK_EPS)).sqrt()) as f32
}

/// CPU reference of [`recurrent`] for one sequence: `qkv` `[W, C]`, `proj` `[W, width]`, `gates` `[W, GATES]`,
/// `state` `[H, 128, 64]` (transposed, updated). Dots are summed in f64, so the device differs by its fp32 rounding.
#[expect(clippy::too_many_arguments, reason = "mirrors the kernel's tensors and constants")]
pub fn recurrent_reference(
    qkv: &[bf16],
    proj: &[bf16],
    width: usize,
    gate_col: usize,
    gates: &[f32],
    norm: &[bf16],
    eps: f32,
    state: &mut [f32],
) -> Vec<bf16> {
    let heads = norm.len() / DV;
    let channels = conv_channels(heads);
    let window = qkv.len() / channels;
    let (k_col, v_col) = (heads * DK, heads * DK * 4);
    let q_scale = (DK as f64).powf(-0.5) as f32;
    let f = |s: &[bf16]| -> Vec<f32> { s.iter().map(|v| v.to_f32()).collect() };
    let mut out = vec![bf16::ZERO; window * heads * DV];
    for t in 0..window {
        let (row, pr, g) =
            (&qkv[t * channels..][..channels], &proj[t * width..][..width], &gates[t * GATES..][..GATES]);
        for h in 0..heads {
            // st[k * DV + r] = S[r, k].
            let st = &mut state[h * DK * DV..][..DK * DV];
            st.iter_mut().for_each(|v| *v *= g[ALPHA + h]);
            for j in 0..STEPS {
                let k = f(&row[k_col + (h * STEPS + j) * DK..][..DK]);
                let inv = l2_inv(&k);
                let k: Vec<f32> = k.iter().map(|v| v * inv).collect();
                let v = f(&row[v_col + (h * STEPS + j) * DV..][..DV]);
                let beta = g[heads + h * STEPS + j];
                for r in 0..DV {
                    let dot: f64 = (0..DK).map(|c| f64::from(st[c * DV + r]) * f64::from(k[c])).sum();
                    let delta = (v[r] - dot as f32) * beta;
                    for c in 0..DK {
                        st[c * DV + r] = k[c].mul_add(delta, st[c * DV + r]);
                    }
                }
            }
            let q = f(&row[h * DK..][..DK]);
            let inv = l2_inv(&q) * q_scale;
            let core: Vec<f32> = (0..DV)
                .map(|r| {
                    let dot: f64 = (0..DK).map(|c| f64::from(st[c * DV + r]) * f64::from(q[c] * inv)).sum();
                    bf16::from_f32(dot as f32).to_f32()
                })
                .collect();
            let gate = f(&pr[gate_col + h * DV..][..DV]);
            let x: Vec<f32> = core.iter().zip(&gate).map(|(&o, &z)| o * (z * sigmoid(z))).collect();
            let variance = (x.iter().map(|&v| f64::from(v * v)).sum::<f64>() as f32) / DV as f32;
            let rstd = (1.0 / f64::from(variance + eps).sqrt()) as f32;
            for (c, &v) in x.iter().enumerate() {
                out[(t * heads + h) * DV + c] = bf16::from_f32((v * rstd) * norm[h * DV + c].to_f32());
            }
        }
    }
    out
}

/// CPU emulation of the Hopper FLA rounding points (gdp.md §9). State is key-major, as in
/// [`recurrent_reference`]. Unlike a decode replay, the chunk-start state used in dots is BF16.
#[expect(clippy::too_many_arguments, reason = "same arguments as recurrent_reference")]
pub fn prefill_reference(
    qkv: &[bf16],
    proj: &[bf16],
    width: usize,
    gate_col: usize,
    gates: &[f32],
    norm: &[bf16],
    eps: f32,
    state: &mut [f32],
) -> Vec<bf16> {
    const BT: usize = 64;
    fn round(x: f32) -> f32 {
        bf16::from_f32(x).to_f32()
    }
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum()
    }
    fn normalized(row: &[bf16]) -> Vec<f32> {
        let mut x: Vec<_> = row.iter().map(|x| x.to_f32()).collect();
        let inv = l2_inv(&x);
        x.iter_mut().for_each(|v| *v = round(*v * inv));
        x
    }
    fn add(dst: &mut [f32], scale: f32, src: &[f32]) {
        for (x, &y) in dst.iter_mut().zip(src) {
            *x += scale * y;
        }
    }
    let heads = norm.len() / DV;
    let channels = conv_channels(heads);
    let window = qkv.len() / channels;
    assert!(window.is_multiple_of(BT));
    let mut out = vec![bf16::ZERO; window * heads * DV];
    assert_eq!(state.len(), heads * DK * DV);
    for (h, st) in state.chunks_mut(DK * DV).enumerate() {
        for base in (0..window * STEPS).step_by(BT) {
            let sb: Vec<_> = st.iter().copied().map(round).collect();
            let mut gamma = [0.; BT];
            let mut k = Vec::with_capacity(BT);
            let mut kb = Vec::with_capacity(BT);
            let mut vb = Vec::with_capacity(BT);
            let mut ai = Vec::<[f32; BT]>::with_capacity(BT);
            let mut vn = Vec::with_capacity(BT);
            let mut g = 0.;
            for i in 0..BT {
                let (t, j) = ((base + i) / STEPS, (base + i) % STEPS);
                let row = &qkv[t * channels..];
                let gate = &gates[t * GATES..];
                if j == 0 {
                    g += gate[LOG_DECAY + h];
                }
                gamma[i] = g;
                let step = h * STEPS + j;
                let beta = gate[heads + step];
                let key = normalized(&row[(heads + step) * DK..][..DK]);
                let val = &row[4 * heads * DK + step * DV..][..DV];
                kb.push(key.iter().map(|v| round(v * beta * g.exp())).collect::<Vec<_>>());
                vb.push(val.iter().map(|v| round(v.to_f32() * beta)).collect::<Vec<_>>());
                k.push(key);
                // Forward substitution uses unrounded previous rows until the entire inverse is ready.
                let mut inv = [0.; BT];
                inv[i] = 1.;
                for r in 0..i {
                    add(&mut inv, -dot(&k[i], &k[r]) * (g - gamma[r]).exp() * beta, &ai[r]);
                }
                ai.push(inv);
                let mut u = [0.; DV];
                let mut w = [0.; DK];
                for r in 0..=i {
                    add(&mut u, round(inv[r]), &vb[r]);
                    add(&mut w, round(inv[r]), &kb[r]);
                }
                let mut pred = [0.; DV];
                for (a, s) in w.into_iter().zip(sb.chunks(DV)) {
                    add(&mut pred, round(a), s);
                }
                vn.push(std::array::from_fn::<_, DV, _>(|d| round(u[d]) - pred[d]));
                if j == STEPS - 1 {
                    let q = normalized(&row[h * DK..][..DK]);
                    let mut os = [0.; DV];
                    for (a, s) in q.iter().zip(sb.chunks(DV)) {
                        add(&mut os, *a, s);
                    }
                    let mut oi = [0.; DV];
                    for r in 0..=i {
                        add(&mut oi, round(dot(&q, &k[r]) * (g - gamma[r]).exp()), &vn[r].map(round));
                    }
                    let z = &proj[t * width + gate_col + h * DV..];
                    let scale = (DK as f32).sqrt().recip();
                    let x = std::array::from_fn::<_, DV, _>(|d| {
                        round(os[d] * g.exp() * scale + oi[d] * scale) * silu(z[d].to_f32())
                    });
                    let inv_rms = (dot(&x, &x) / DV as f32 + eps).sqrt().recip();
                    for d in 0..DV {
                        out[(t * heads + h) * DV + d] = bf16::from_f32(x[d] * inv_rms * norm[h * DV + d].to_f32());
                    }
                }
            }
            let mut update = vec![0.; DK * DV];
            for r in 0..BT {
                let decay = (g - gamma[r]).exp();
                let vd = vn[r].map(|v| round(v * decay));
                for (s, &a) in update.chunks_mut(DV).zip(&k[r]) {
                    add(s, a, &vd);
                }
            }
            let decay = g.exp();
            for (s, u) in st.iter_mut().zip(update) {
                *s = *s * decay + u;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_decay_crosses_token_boundaries() {
        // Exact powers of two with a single active key. Chunk boundaries fall on all three steps.
        let mut qkv = vec![bf16::ZERO; 64 * conv_channels(1)];
        let mut gates = vec![0.; 64 * GATES];
        for (t, row) in qkv.chunks_mut(conv_channels(1)).enumerate() {
            row[0] = bf16::from_f32(16.);
            for j in 0..STEPS {
                row[(1 + j) * DK] = bf16::from_f32(16.);
                row[4 * DK + j * DV + j] = bf16::from_f32(1.);
                gates[t * GATES + 1 + j] = 0.5;
            }
            gates[t * GATES + ALPHA] = 0.5;
            gates[t * GATES + LOG_DECAY] = 0.5f32.ln();
        }
        let mut s = vec![0.; DK * DV];
        s[3] = 1.;
        let mut r = s.clone();
        let z = vec![bf16::ONE; 64 * DV];
        let a = prefill_reference(&qkv, &z, DV, 0, &gates, &z[..DV], 1e-5, &mut s);
        let b = recurrent_reference(&qkv, &z, DV, 0, &gates, &z[..DV], 1e-5, &mut r);
        assert!(s.iter().zip(&r).all(|(a, b)| (a - b).abs() < 0.005));
        assert!(a.iter().zip(&b).all(|(a, b)| (a.to_f32() - b.to_f32()).abs() < 0.07));
    }
}
