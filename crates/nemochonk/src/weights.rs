//! Host-side preparation of a block's weights in Yage's device layouts, and the device-resident tensor registry.
//!
//! Layouts (outermost first):
//! - GDP projection `[P, D]`: the rows of `wq`, `wk`, `wv`, `wo_gate`, `w_decay`, `w_beta`, so one GEMM yields q|k|v,
//!   the gate and both logits; conv taps `[4, C]` (transposed `q|k|v_conv1d`); `A_log` and `dt_bias` as f32.
//! - MXFP8 linears: the effective BF16 weights `W_eff = Q(W / s) · s` (load-time rounding, `yage_kernels::mxfp8`).

use std::collections::HashMap;

use checkpoint::{Checkpoint, Dtype};
use half::bf16;
use hpu::{DeviceBuffer, Stream, Transfer};
use yage_kernels::{mxfp4, mxfp8, wide};

use crate::config::{Block, Config};
use crate::{Error, Result};

/// A block's checkpoint tensors by per-sublayer name (`attention.wq.weight`), found under any of its sublayers.
#[derive(Clone, Debug)]
pub struct BlockTensors<'a> {
    ckpt: &'a Checkpoint,
    /// `layers.<i>.` for each sublayer.
    prefixes: Vec<String>,
    index: usize,
}

impl<'a> BlockTensors<'a> {
    pub fn new(ckpt: &'a Checkpoint, block: &'a Block) -> BlockTensors<'a> {
        let prefixes = block.sublayers.iter().map(|i| format!("layers.{i}.")).collect();
        BlockTensors { ckpt, prefixes, index: block.index }
    }

    /// The MTP draft layer (`mtp_layers.0.`), numbered `index` after the text model's blocks.
    pub fn mtp(ckpt: &'a Checkpoint, index: usize) -> BlockTensors<'a> {
        BlockTensors { ckpt, prefixes: vec!["mtp_layers.0.".into()], index }
    }

    /// The full checkpoint name of `sub`, which must exist under exactly one of the block's sublayers.
    pub fn name(&self, sub: &str) -> Result<String> {
        let mut found = self.prefixes.iter().map(|p| format!("{p}{sub}")).filter(|n| self.ckpt.contains(n));
        match (found.next(), found.next()) {
            (Some(name), None) => Ok(name),
            (None, _) => Err(Error::Weight { name: format!("block {} {sub}", self.index), reason: "missing".into() }),
            (Some(_), Some(_)) => {
                Err(Error::Weight { name: format!("block {} {sub}", self.index), reason: "ambiguous".into() })
            }
        }
    }

    pub fn bf16(&self, sub: &str) -> Result<Vec<bf16>> {
        Ok(self.ckpt.read(&self.name(sub)?, Dtype::BF16)?)
    }

    pub fn f32(&self, sub: &str) -> Result<Vec<f32>> {
        Ok(self.ckpt.read(&self.name(sub)?, Dtype::F32)?)
    }

    /// A BF16 tensor widened to f32 (exact).
    pub fn bf16_as_f32(&self, sub: &str) -> Result<Vec<f32>> {
        Ok(self.bf16(sub)?.iter().map(|v| v.to_f32()).collect())
    }

    pub fn logits(&self, sub: &str) -> Result<[f32; wide::STREAMS]> {
        let v = self.bf16_as_f32(sub)?;
        v.try_into().map_err(|v: Vec<f32>| Error::Weight { name: sub.into(), reason: format!("{} logits", v.len()) })
    }

    /// The effective weights of the MXFP8 linear `prefix` (`prefix.weight`, `prefix.qscale_weight`).
    pub fn mxfp8(&self, prefix: &str) -> Result<Vec<bf16>> {
        mxfp8_weights(
            self.ckpt,
            &self.name(&format!("{prefix}.weight"))?,
            &self.name(&format!("{prefix}.qscale_weight"))?,
        )
    }
}

/// The effective weights of an MXFP8 linear: its BF16 `weight` `[N, K]` rounded per its power-of-two `qscale`.
pub(crate) fn mxfp8_weights(ckpt: &Checkpoint, weight: &str, qscale: &str) -> Result<Vec<bf16>> {
    let info = ckpt.info(weight)?;
    let &[n, k] = &info.shape[..] else {
        return Err(Error::Weight { name: weight.into(), reason: format!("shape {:?}", info.shape) });
    };
    let values: Vec<bf16> = ckpt.read(weight, Dtype::BF16)?;
    let scales: Vec<f32> = ckpt.read(qscale, Dtype::F32)?;
    mxfp8::effective_weights(&values, &scales, n as usize, k as usize)
        .map_err(|e| Error::Weight { name: weight.into(), reason: e.to_string() })
}

/// A read of the wide residual: logits and the RMSNorm weight.
#[derive(Clone, Debug)]
pub(crate) struct Reader {
    pub logits: [f32; wide::STREAMS],
    pub norm: Vec<bf16>,
}

/// A write into the wide residual: its logits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Writer(pub wide::WriteLogits);

impl Reader {
    fn load(t: &BlockTensors<'_>, logits: &str, norm: &str) -> Result<Reader> {
        Ok(Reader { logits: t.logits(logits)?, norm: t.bf16(norm)? })
    }

    pub fn attention(t: &BlockTensors<'_>) -> Result<Reader> {
        Reader::load(t, "attention_connection.reader.read_logit", "attention_norm.weight")
    }

    /// MoE blocks only.
    pub fn shortcut(t: &BlockTensors<'_>) -> Result<Reader> {
        Reader::load(t, "shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm.weight")
    }

    pub fn ffn(t: &BlockTensors<'_>) -> Result<Reader> {
        Reader::load(t, "ffn_connection.reader.read_logit", "ffn_norm.weight")
    }

    pub fn readout(ckpt: &Checkpoint) -> Result<Reader> {
        let logits: Vec<bf16> = ckpt.read("wide_residual_readout.read_logit", Dtype::BF16)?;
        let logits: Vec<f32> = logits.iter().map(|v| v.to_f32()).collect();
        let logits = logits.try_into().map_err(|_| Error::Weight {
            name: "wide_residual_readout.read_logit".into(),
            reason: "expected 3 logits".into(),
        })?;
        Ok(Reader { logits, norm: ckpt.read("norm.weight", Dtype::BF16)? })
    }
}

impl Writer {
    fn load(t: &BlockTensors<'_>, connection: &str) -> Result<Writer> {
        Ok(Writer(wide::WriteLogits {
            write: t.logits(&format!("{connection}.writer.write_logit"))?,
            retention: t.logits(&format!("{connection}.writer.discount.retention_logit"))?,
        }))
    }

    pub fn attention(t: &BlockTensors<'_>) -> Result<Writer> {
        Writer::load(t, "attention_connection")
    }

    pub fn ffn(t: &BlockTensors<'_>) -> Result<Writer> {
        Writer::load(t, "ffn_connection")
    }
}

/// A GDP mixer's weights in device layout: `proj` `[P, D]`, `conv` `[4, C]`, `o_norm` `[H * 64]`, `wo` `[D, H * 64]`.
#[derive(Clone, Debug)]
pub(crate) struct GdpWeights {
    pub proj: Vec<bf16>,
    pub conv: Vec<bf16>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub o_norm: Vec<bf16>,
    pub wo: Vec<bf16>,
}

impl GdpWeights {
    pub fn load(cfg: &Config, t: &BlockTensors<'_>) -> Result<GdpWeights> {
        let a = "attention.";
        let mut proj = Vec::with_capacity(cfg.gdp.proj_channels() * cfg.dim);
        for part in ["wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"] {
            proj.extend(t.bf16(&format!("{a}{part}.weight"))?);
        }
        if proj.len() != cfg.gdp.proj_channels() * cfg.dim {
            return Err(Error::Weight { name: format!("{a}w*"), reason: format!("{} projection values", proj.len()) });
        }
        let taps = cfg.gdp.conv;
        let mut rows = Vec::with_capacity(cfg.gdp.conv_channels() * taps);
        for part in ["q", "k", "v"] {
            rows.extend(t.bf16(&format!("{a}{part}_conv1d.weight"))?);
        }
        let channels = rows.len() / taps;
        if channels != cfg.gdp.conv_channels() {
            return Err(Error::Weight { name: format!("{a}*_conv1d"), reason: format!("{channels} channels") });
        }
        let conv = (0..taps).flat_map(|tap| rows.iter().skip(tap).step_by(taps).copied()).collect();
        Ok(GdpWeights {
            proj,
            conv,
            a_log: t.bf16_as_f32(&format!("{a}decay.A_log"))?,
            dt_bias: t.bf16_as_f32(&format!("{a}decay.dt_bias"))?,
            o_norm: t.bf16(&format!("{a}o_norm.weight"))?,
            wo: t.bf16(&format!("{a}wo.weight"))?,
        })
    }
}

/// A dense (or shared-expert) FFN: effective MXFP8 weights `w1` `[F, D]` and `w2` `[D, F]`.
#[derive(Clone, Debug)]
pub(crate) struct DenseWeights {
    pub w1: Vec<bf16>,
    pub w2: Vec<bf16>,
}

impl DenseWeights {
    pub fn load(t: &BlockTensors<'_>, prefix: &str) -> Result<DenseWeights> {
        Ok(DenseWeights { w1: t.mxfp8(&format!("{prefix}w1"))?, w2: t.mxfp8(&format!("{prefix}w2"))? })
    }
}

/// A sparse-MQA layer (sparse_mqa.md §1, §3). Effective MXFP8: `wq` `[H·DH, D]`, `wkv` `[2·DH, D]` (K and V stacked:
/// one GEMM for both), `wo` `[D, H·DH]` and the indexer's `wq_b` `[HI·DI, D]`. BF16: the indexer's `index_wk`
/// `[DI, D]`, head weights `index_weights` `[HI, D]`, and LayerNorms (weight, bias) of the query `[D]` and key `[DI]`.
#[derive(Clone, Debug)]
pub(crate) struct SparseMqaWeights {
    pub wq: Vec<bf16>,
    pub wkv: Vec<bf16>,
    pub wo: Vec<bf16>,
    pub q_norm: (Vec<bf16>, Vec<bf16>),
    pub wq_b: Vec<bf16>,
    pub index_wk: Vec<bf16>,
    pub index_weights: Vec<bf16>,
    pub k_norm: (Vec<bf16>, Vec<bf16>),
}

impl SparseMqaWeights {
    pub fn load(t: &BlockTensors<'_>) -> Result<SparseMqaWeights> {
        let (a, i) = ("attention.", "attention.indexer.");
        let mut wkv = t.mxfp8(&format!("{a}wk"))?;
        wkv.extend(t.mxfp8(&format!("{a}wv"))?);
        let pair = |n: &str| -> Result<(Vec<bf16>, Vec<bf16>)> {
            Ok((t.bf16(&format!("{i}{n}.weight"))?, t.bf16(&format!("{i}{n}.bias"))?))
        };
        Ok(SparseMqaWeights {
            wq: t.mxfp8(&format!("{a}wq"))?,
            wkv,
            wo: t.mxfp8(&format!("{a}wo"))?,
            q_norm: pair("q_input_norm")?,
            wq_b: t.mxfp8(&format!("{i}wq_b"))?,
            index_wk: t.bf16(&format!("{i}wk.weight"))?,
            index_weights: t.bf16(&format!("{i}weights_proj.weight"))?,
            k_norm: pair("k_norm")?,
        })
    }
}

/// The routed experts of one MoE layer in the device layout of `yage_kernels::mxfp4`: `w1` `[E, L/2, F]` with
/// `w1_scales` `[E, L/32, F]`, and `w2` `[E, F/2, L]` with `w2_scales` `[E, F/32, L]`.
#[derive(Clone, Debug)]
pub(crate) struct ExpertWeights {
    pub w1: Vec<u8>,
    pub w1_scales: Vec<u8>,
    pub w2: Vec<u8>,
    pub w2_scales: Vec<u8>,
}

/// Threads reading a layer's experts.
const EXPERT_READERS: usize = 8;

impl ExpertWeights {
    /// Reads and repacks all `cfg.moe.experts` experts of a block, on [`EXPERT_READERS`] threads.
    pub fn load(cfg: &Config, t: &BlockTensors<'_>) -> Result<ExpertWeights> {
        let (experts, latent, hidden) = (cfg.moe.experts, cfg.moe.latent, cfg.moe.expert_hidden);
        let (w_bytes, s_bytes) = (hidden * latent / 2, hidden * latent / mxfp4::BLOCK);
        let mut out = ExpertWeights {
            w1: vec![0; experts * w_bytes],
            w1_scales: vec![0; experts * s_bytes],
            w2: vec![0; experts * w_bytes],
            w2_scales: vec![0; experts * s_bytes],
        };
        let per_thread = experts.div_ceil(EXPERT_READERS);
        std::thread::scope(|scope| -> Result<()> {
            let chunks = out
                .w1
                .chunks_mut(per_thread * w_bytes)
                .zip(out.w1_scales.chunks_mut(per_thread * s_bytes))
                .zip(out.w2.chunks_mut(per_thread * w_bytes).zip(out.w2_scales.chunks_mut(per_thread * s_bytes)));
            let handles: Vec<_> = chunks
                .enumerate()
                .map(|(i, ((w1, s1), (w2, s2)))| {
                    scope.spawn(move || -> Result<()> {
                        for (j, e) in (i * per_thread..experts.min((i + 1) * per_thread)).enumerate() {
                            let raw = |part: &str| -> Result<Vec<u8>> {
                                let name = t.name(&format!("experts.{e}.{part}"))?;
                                Ok(t.ckpt.read(&name, Dtype::U8)?)
                            };
                            let pack = |part: &str, n, k, w: &mut [u8], s: &mut [u8]| -> Result<()> {
                                mxfp4::pack(
                                    &raw(&format!("{part}.weight"))?,
                                    &raw(&format!("{part}.weight_scale"))?,
                                    n,
                                    k,
                                    w,
                                    s,
                                )
                                .map_err(|err| Error::Weight {
                                    name: format!("experts.{e}.{part}"),
                                    reason: err.to_string(),
                                })
                            };
                            let (w1, s1) = (&mut w1[j * w_bytes..][..w_bytes], &mut s1[j * s_bytes..][..s_bytes]);
                            pack("w1", hidden, latent, w1, s1)?;
                            let (w2, s2) = (&mut w2[j * w_bytes..][..w_bytes], &mut s2[j * s_bytes..][..s_bytes]);
                            pack("w2", latent, hidden, w2, s2)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            handles.into_iter().try_for_each(|h| h.join().expect("expert reader panicked"))
        })?;
        Ok(out)
    }
}

/// The rest of a latent MoE layer: the router `gate` `[E, D]` and its `bias` `[E]` (added in score space), `down`
/// `[L, D]`, `latent_norm` `[L]`, `up` `[D, L]` and the shared expert.
#[derive(Clone, Debug)]
pub(crate) struct MoeWeights {
    pub gate: Vec<bf16>,
    pub bias: Vec<f32>,
    pub down: Vec<bf16>,
    pub latent_norm: Vec<bf16>,
    pub up: Vec<bf16>,
    pub shared: DenseWeights,
}

impl MoeWeights {
    pub fn load(t: &BlockTensors<'_>) -> Result<MoeWeights> {
        Ok(MoeWeights {
            gate: t.bf16("gate.weight")?,
            bias: t.f32("router_biases")?,
            down: t.bf16("routed_expert_down_proj.weight")?,
            latent_norm: t.bf16("routed_expert_norm.weight")?,
            up: t.bf16("routed_expert_up_proj.weight")?,
            shared: DenseWeights::load(t, "shared_experts.")?,
        })
    }
}

/// Device-resident tensors by graph tensor name; a launch binds a recipe's external tensors to them by name.
#[derive(Debug, Default)]
pub struct Resident {
    tensors: HashMap<String, DeviceBuffer>,
    bytes: u64,
}

impl Resident {
    pub fn new() -> Resident {
        Resident::default()
    }

    pub fn get(&self, name: &str) -> Option<&DeviceBuffer> {
        self.tensors.get(name)
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn insert(&mut self, name: impl Into<String>, buffer: DeviceBuffer) {
        self.bytes += buffer.size();
        if let Some(old) = self.tensors.insert(name.into(), buffer) {
            self.bytes -= old.size();
        }
    }

    /// A zeroed device buffer of `bytes` as the tensor `name` (zeroed on `stream`).
    pub fn zeroed(&mut self, stream: &Stream, name: impl Into<String>, bytes: u64) -> Result<()> {
        let buffer = DeviceBuffer::new(stream.device(), bytes.max(1))?;
        stream.zero(&buffer, 0, bytes)?;
        self.insert(name, buffer);
        Ok(())
    }

    pub fn upload<T: bytemuck::Pod>(
        &mut self,
        transfer: &mut Transfer,
        stream: &Stream,
        name: impl Into<String>,
        data: &[T],
    ) -> Result<()> {
        let buffer = transfer.to_device(stream, bytemuck::cast_slice(data))?;
        self.insert(name, buffer);
        Ok(())
    }
}
