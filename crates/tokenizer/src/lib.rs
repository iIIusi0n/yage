//! Text in and out of NemoChonk: the tekken byte-level BPE (`tekken.json`), the mistral v15 chat format
//! (`docs/nemochonk/notes/mtp_tokenizer_api.md` part B) and incremental detokenization.

pub mod chat;
pub mod pyjson;
mod tekken;

pub use tekken::{Decoder, Special, Tekken};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io { path: String, source: std::io::Error },
    #[error("tekken.json: {0}")]
    Format(String),
    #[error("invalid request: {0}")]
    Request(String),
}

pub type Result<T> = std::result::Result<T, Error>;
