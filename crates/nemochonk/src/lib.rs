//! NemoChonk Nano on Gaudi2: configuration, weights in device layout, and the forward pass as an `hpu::Graph`.

pub mod config;
mod error;
pub mod forward;
pub mod image;
mod loader;
pub mod vision;
pub mod weights;

pub use config::{Block, Config, Ffn, Mixer, VisionConfig};
pub use error::{Error, Result};
pub use forward::{Forward, Logits, Pool, StepShape, Taps};
pub use loader::{
    CACHE_TILE, cache_rows, load_blocks, load_caches, load_head, load_mtp, page_bytes, reset_sequence, state_ranges,
};
pub use vision::Vision;
pub use weights::Resident;
