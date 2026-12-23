//! NemoChonk's geometry, for the examples that run at the model's shapes.

/// Scale of the clamped squared ReLU (FFN and routed experts).
pub const CLAMP: f32 = 16.0;

/// The GDP mixer and the columns of its projection: the conv input, then the gate and the decay logits.
pub mod gdp {
    use yage_kernels::gdp::{DV, conv_channels};

    pub const HEADS: usize = 24;
    pub const CONV: usize = conv_channels(HEADS);
    pub const GATE_COL: usize = CONV;
    pub const DECAY_COL: usize = GATE_COL + HEADS * DV;
    pub const PROJ: usize = DECAY_COL + HEADS * 4;
    pub const EPS: f32 = 1e-5;
}

pub mod moe {
    pub const EXPERTS: usize = 512;
    pub const SLOTS: usize = 10;
    pub const SCALE: f32 = 3.16;
    pub const LATENT: usize = 768;
    pub const HIDDEN: usize = 4096;
}
