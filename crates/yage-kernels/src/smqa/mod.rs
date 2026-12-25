//! Sparse MQA's TPC kernels (`docs/nemochonk/notes/sparse_mqa.md`): the e4m3 caches ([`fp8`]), the DSA indexer's
//! scores, threshold and top-k positions ([`dsa`]), and attention over the selected positions ([`attend`]).
//!
//! The K/V cache stores e4m3fn bytes in device order and FP32 scales per 128 values.
//! The indexer uses native fp8_143 in 256-position blocks, with FP32 dots on TPC or MME.

pub(crate) mod attend;
pub(crate) mod dsa;
pub(crate) mod fp8;

use hpu::{Graph, TensorId};

use crate::glue::{Access, DimMap, Refusal};

pub use attend::{
    ATTEND, KV_GATHER, KV_SPLIT, MERGE, SOFTMAX, attend, attend_prefill, attend_prefill_reference, attend_reference,
};
pub use dsa::{
    DSA_PAGE_FIRST, DSA_REDUCE, DSA_REDUCE_BF, DSA_SCORE_FUSED, DSA_SCORES_FIRST_BF, DSA_SCORES_MERGE4_BF,
    DSA_SCORES_SQZ_BF, INDEX_GATHER_PAGE, INDEX_Q_QUANT, INDEX_STORE, dsa_select_fused, dsa_select_prefill,
    index_q_quant, index_q_quant_slice, index_store, order_key, score_reference, select_reference,
};
pub use fp8::{
    FP8_LOAD, FP8_ROWS, FP8_STORE, Fp8Cache, cache_element_at, e4m3, e4m3_byte, e4m3_value, fp8_143,
    fp8_143_group_reference, fp8_143_scale, fp8_load, fp8_row_reference, fp8_rows, fp8_store, fp8_store_reference,
    pow2_scale, to_device_order,
};

/// Values per e4m3 scale group.
pub const GROUP: usize = 128;
/// Query heads and head dimension the attention kernel is built for.
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 256;
/// Indexer heads.
pub const INDEX_HEADS: usize = 4;
/// Cache rows per page: page `i` of a sequence holds its positions `i * PAGE_ROWS ..` at consecutive rows.
pub const PAGE_ROWS: usize = 16384;
/// Slices of a token's selected positions that attention computes apart and merges: Hopper's decode split for up to
/// 16 tokens (sparse_mqa.md §5.4), fixed so that results do not depend on how tokens are batched.
pub const SPLITS: usize = 16;
/// Largest e4m3fn magnitude.
pub const E4M3_MAX: f32 = 448.0;
/// Largest Gaudi2 native fp8_143 magnitude.
pub const FP8_143_MAX: f32 = 240.0;

/// The pages a step reaching `context` positions addresses: `P` in `seqs` `[B, 1 + P]`.
pub fn pages(context: usize) -> usize {
    context.div_ceil(PAGE_ROWS)
}

/// The row of the per-sequence input of a batched step, `seqs` i32 `[B, 1 + P]`, for a sequence whose tokens in the
/// step start at `position`, with its pages: the position, then each page's first cache row (tpc/seqs.h). The step's
/// `T` tokens are `B` windows of `T / B` consecutive tokens, sequence by sequence. Panics past 2^31 cache rows.
pub fn seqs_row(position: usize, pages: impl IntoIterator<Item = usize>) -> impl Iterator<Item = i32> {
    let row = |page: usize| i32::try_from(page * PAGE_ROWS).expect("cache rows fit i32");
    std::iter::once(i32::try_from(position).expect("position fits i32")).chain(pages.into_iter().map(row))
}

/// Share K/V across queries for aligned contexts shorter than a page. At 16K,
/// gathering the selected rows is faster than masking a full page per query.
pub fn dense_prefill(context: usize) -> bool {
    (1..PAGE_ROWS).contains(&context) && context.is_multiple_of(256)
}

pub(crate) fn prefill_mask(
    graph: &Graph,
    count: TensorId,
    tokens: u64,
    context: usize,
    top_k: u64,
) -> hpu::Result<bool> {
    let shape = &graph.spec(count).shape;
    if shape.as_slice() == [tokens] {
        Ok(false)
    } else if dense_prefill(context) && context as u64 > top_k && shape.as_slice() == [tokens, context as u64] {
        Ok(true)
    } else {
        Err(hpu::Error::Invalid(format!("invalid prefill counts or membership mask {shape:?} for context {context}")))
    }
}

/// The access of every member to `seqs` `[B, 1 + P]`, checked against a step of `tokens` tokens.
pub(crate) fn seqs_access(sizes: &[u64], tokens: u64) -> Result<Access, Refusal> {
    match *sizes {
        [entries, sequences] if entries >= 2 && sequences > 0 && tokens.is_multiple_of(sequences) => {
            Ok(Access::Tiled(vec![DimMap::all(entries), DimMap::all(sequences)]))
        }
        _ => Err(Refusal::shape(format!("seqs has sizes {sizes:?}: [B, 1 + P] with B dividing {tokens} tokens"))),
    }
}
