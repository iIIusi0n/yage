//! The model configuration from `params.json`, and the block structure of `hybrid_layer_pattern`.

use std::path::Path;

use serde::Deserialize;

use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// Gated DeltaProduct (`M`).
    Gdp,
    /// Sparse multi-query attention with the DSA indexer (`*`).
    SparseMqa,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ffn {
    None,
    /// Clamped-ReLU² FFN with MXFP8 weights (`-`).
    Dense,
    /// Latent MoE with MXFP4 experts and a shared expert (`E`).
    Moe,
}

/// One decoder block: a mixer and at most one FFN, made of one or two checkpoint sublayers (`layers.<i>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub index: usize,
    pub mixer: Mixer,
    pub ffn: Ffn,
    /// Checkpoint sublayer indices; the mixer's comes first.
    pub sublayers: Vec<usize>,
}

/// Splits `hybrid_layer_pattern` into blocks: `M` and `*` open a block, a following `-` or `E` is its FFN.
pub fn parse_blocks(pattern: &str) -> Result<Vec<Block>> {
    let mut blocks: Vec<Block> = Vec::new();
    for (sublayer, symbol) in pattern.chars().enumerate() {
        let mixer = match symbol {
            'M' => Some(Mixer::Gdp),
            '*' => Some(Mixer::SparseMqa),
            _ => None,
        };
        let ffn = match symbol {
            '-' => Some(Ffn::Dense),
            'E' => Some(Ffn::Moe),
            _ => None,
        };
        match (mixer, ffn, blocks.last_mut()) {
            (Some(mixer), _, _) => {
                blocks.push(Block { index: blocks.len(), mixer, ffn: Ffn::None, sublayers: vec![sublayer] })
            }
            (None, Some(ffn), Some(last)) if last.ffn == Ffn::None => {
                last.ffn = ffn;
                last.sublayers.push(sublayer);
            }
            _ => return Err(Error::Config(format!("unexpected {symbol:?} at {sublayer} in {pattern:?}"))),
        }
    }
    Ok(blocks)
}

#[derive(Deserialize)]
struct Params {
    dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    head_dim: usize,
    n_kv_heads: usize,
    norm_eps: f32,
    vocab_size: usize,
    hybrid_layer_pattern: String,
    squared_relu_tanh_clamp_scale: f32,
    gdp: GdpParams,
    moe: MoeParams,
    dsa: DsaParams,
    residual: ResidualParams,
    mtp: Option<MtpParams>,
    vision_encoder: Option<VisionParams>,
}

#[derive(Deserialize)]
struct VisionParams {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_channels: usize,
    patch_size: usize,
    max_image_size: usize,
    spatial_merge_size: usize,
    rope_theta: f64,
    mm_projector_id: String,
    add_pre_mm_projector_layer_norm: bool,
    adapter_bias: bool,
    projector_gelu_tanh_approximate: bool,
}

#[derive(Deserialize)]
struct MtpParams {
    n_layers: usize,
    depth: usize,
    norm_strategy: String,
    is_moe: bool,
    shortcut_moe: bool,
    dsa: DsaParams,
}

#[derive(Deserialize)]
struct GdpParams {
    n_qk_heads: usize,
    n_v_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    conv_kernel_size: usize,
    num_householder: usize,
}

#[derive(Deserialize)]
struct MoeParams {
    num_experts: usize,
    num_experts_per_tok: usize,
    routed_scale: f32,
    expert_hidden_dim: usize,
    expert_latent_dim: usize,
}

#[derive(Deserialize, PartialEq)]
struct DsaParams {
    topk: usize,
    n_heads: usize,
    head_dim: usize,
    norm_eps: f32,
}

#[derive(Deserialize)]
struct ResidualParams {
    wide_residual: WideParams,
}

#[derive(Deserialize)]
struct WideParams {
    num_residuals: usize,
    retention: RetentionParams,
}

#[derive(Deserialize)]
struct RetentionParams {
    max_forget: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct GdpConfig {
    pub heads: usize,
    pub qk_dim: usize,
    pub v_dim: usize,
    pub householder: usize,
    pub conv: usize,
}

impl GdpConfig {
    /// Width of the convolved q|k|v block.
    pub fn conv_channels(&self) -> usize {
        self.heads * (self.qk_dim + self.householder * (self.qk_dim + self.v_dim))
    }

    /// Width of the gate (the core output).
    pub fn gate_channels(&self) -> usize {
        self.heads * self.v_dim
    }

    /// Width of the fused projection: q|k|v, gate, decay logits, beta logits.
    pub fn proj_channels(&self) -> usize {
        self.conv_channels() + self.gate_channels() + self.heads * (1 + self.householder)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MoeConfig {
    pub experts: usize,
    pub experts_per_token: usize,
    pub routed_scale: f32,
    pub expert_hidden: usize,
    pub latent: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionConfig {
    pub heads: usize,
    pub head_dim: usize,
    pub index_topk: usize,
    pub index_heads: usize,
    pub index_head_dim: usize,
    pub index_norm_eps: f32,
}

/// The multi-token-prediction draft layer (mtp_tokenizer_api.md §A): one sparse-MQA + latent-MoE layer, run `depth`
/// times per step, each pass drafting one token.
#[derive(Clone, Copy, Debug)]
pub struct MtpConfig {
    pub depth: usize,
}

/// The Pixtral vision encoder and its patch-merge projector (vision.md §3, §4).
#[derive(Clone, Copy, Debug)]
pub struct VisionConfig {
    pub hidden: usize,
    pub ffn_hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub rope_theta: f64,
}

/// The most heads the GDP kernels take.
const MAX_GDP_HEADS: usize = 64;

/// The text model's configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub dim: usize,
    pub ffn_hidden: usize,
    pub norm_eps: f32,
    pub vocab: usize,
    pub clamp_scale: f32,
    pub streams: usize,
    pub max_forget: f32,
    pub gdp: GdpConfig,
    pub moe: MoeConfig,
    pub attention: AttentionConfig,
    pub blocks: Vec<Block>,
    pub mtp: Option<MtpConfig>,
    pub vision: Option<VisionConfig>,
}

impl Config {
    /// Reads `params.json` in a checkpoint directory and checks that Yage's kernels support it.
    pub fn load(dir: impl AsRef<Path>) -> Result<Config> {
        let path = dir.as_ref().join("params.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io { path: path.clone(), source })?;
        let p: Params = serde_json::from_str(&text).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let config = Config {
            dim: p.dim,
            ffn_hidden: p.hidden_dim,
            norm_eps: p.norm_eps,
            vocab: p.vocab_size,
            clamp_scale: p.squared_relu_tanh_clamp_scale,
            streams: p.residual.wide_residual.num_residuals,
            max_forget: p.residual.wide_residual.retention.max_forget,
            gdp: GdpConfig {
                heads: p.gdp.n_qk_heads,
                qk_dim: p.gdp.qk_head_dim,
                v_dim: p.gdp.v_head_dim,
                householder: p.gdp.num_householder,
                conv: p.gdp.conv_kernel_size,
            },
            moe: MoeConfig {
                experts: p.moe.num_experts,
                experts_per_token: p.moe.num_experts_per_tok,
                routed_scale: p.moe.routed_scale,
                expert_hidden: p.moe.expert_hidden_dim,
                latent: p.moe.expert_latent_dim,
            },
            attention: AttentionConfig {
                heads: p.n_heads,
                head_dim: p.head_dim,
                index_topk: p.dsa.topk,
                index_heads: p.dsa.n_heads,
                index_head_dim: p.dsa.head_dim,
                index_norm_eps: p.dsa.norm_eps,
            },
            blocks: parse_blocks(&p.hybrid_layer_pattern)?,
            mtp: p.mtp.as_ref().map(|m| MtpConfig { depth: m.depth }),
            vision: p.vision_encoder.as_ref().map(|v| VisionConfig {
                hidden: v.hidden_size,
                ffn_hidden: v.intermediate_size,
                layers: v.num_hidden_layers,
                heads: v.num_attention_heads,
                rope_theta: v.rope_theta,
            }),
        };
        let unsupported = |what: &str| Err(Error::Config(format!("unsupported {what} in {}", path.display())));
        let g = &config.gdp;
        use yage_kernels::{gdp, smqa, wide};
        if (g.qk_dim, g.v_dim, g.householder, g.conv) != (gdp::DK, gdp::DV, gdp::STEPS, gdp::TAPS)
            || p.gdp.n_v_heads != g.heads
            || g.heads * (1 + g.householder) > gdp::ALPHA
            || g.heads > MAX_GDP_HEADS
        {
            return unsupported("GDP geometry");
        }
        if config.streams != wide::STREAMS || config.max_forget != wide::MAX_FORGET || !config.dim.is_multiple_of(128) {
            return unsupported("wide residual");
        }
        if p.n_kv_heads != 1 {
            return unsupported("attention layout");
        }
        let a = &config.attention;
        if (a.heads, a.head_dim) != (smqa::HEADS, smqa::HEAD_DIM) || a.index_head_dim != smqa::GROUP {
            return Err(Error::Config(format!("sparse MQA kernels need 16 x 256 heads, index keys of 128: {a:?}")));
        }
        // The draft layer is built from the text model's sparse-MQA and MoE parts.
        if let Some(m) = &p.mtp
            && (m.n_layers != 1 || m.norm_strategy != "megatron" || !m.is_moe || !m.shortcut_moe || m.dsa != p.dsa)
        {
            return unsupported("MTP layer");
        }
        // The encoder's kernels and the host preprocessing are built for Pixtral's geometry.
        if let Some(v) = &p.vision_encoder {
            use crate::image::{MAX_SIZE, MERGE, PATCH};
            let geometry = (v.patch_size, v.max_image_size, v.spatial_merge_size, v.num_channels);
            if geometry != (PATCH, MAX_SIZE, MERGE, 3)
                || v.hidden_size != v.num_attention_heads * yage_kernels::vit::HEAD
                || !v.intermediate_size.is_multiple_of(128)
                || v.mm_projector_id != "patch_merge"
                || !v.add_pre_mm_projector_layer_norm
                || v.adapter_bias
                || !v.projector_gelu_tanh_approximate
            {
                return unsupported("vision encoder");
            }
        }
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nano_pattern() {
        let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let blocks = parse_blocks(pattern).unwrap();
        assert_eq!(blocks.len(), 40);
        assert_eq!(blocks[0], Block { index: 0, mixer: Mixer::Gdp, ffn: Ffn::Dense, sublayers: vec![0, 1] });
        assert_eq!(blocks[2], Block { index: 2, mixer: Mixer::Gdp, ffn: Ffn::None, sublayers: vec![4] });
        assert_eq!(blocks[3], Block { index: 3, mixer: Mixer::SparseMqa, ffn: Ffn::Moe, sublayers: vec![5, 6] });
        assert_eq!(blocks.iter().filter(|b| b.ffn == Ffn::Moe).count(), 28);
        assert!(parse_blocks("-M").is_err());
        assert!(parse_blocks("M--").is_err());
    }
}
