//! Generation on the device: [`Model`] runs NemoChonk's forward pass for a pool of sequences, [`Sampler`] picks
//! tokens, and [`Engine`] serves requests from a dedicated thread.

mod engine;
#[cfg(feature = "failpoints")]
mod failpoints;
mod model;
mod prefix;
mod sampler;
mod staging;

pub use engine::{Engine, Event, FinishReason, GenerateRequest, Usage};
pub use model::{
    CHUNKS, CONTEXTS, DEFAULT_DRAFT_DEPTH, DEFAULT_MAX_CONTEXT, DEFAULT_SEQUENCES, Entry, Model, PREFILL_CONTEXTS,
    Preparing, Snapshot, context_for_step,
};
pub use nemochonk::image::{self, Pixels};
pub use sampler::{Sampler, SamplingParams};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Hpu(#[from] hpu::Error),
    #[error(transparent)]
    Model(#[from] nemochonk::Error),
    #[error(transparent)]
    Checkpoint(#[from] checkpoint::Error),
    #[error("{0}")]
    Request(String),
    #[error("the engine has stopped")]
    Stopped,
}

pub type Result<T> = std::result::Result<T, Error>;
