use std::borrow::Cow;
use std::ffi::{CStr, c_char};

use synapse_sys as sys;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{op}: {description} (Synapse status {code})")]
    Synapse { op: Cow<'static, str>, code: u32, description: String },
    #[error("a Gaudi2 device is already acquired by this process")]
    AlreadyAcquired,
    #[error("{what} out of range: offset {offset} + {bytes} bytes > size {size}")]
    OutOfRange { what: &'static str, offset: u64, bytes: u64, size: u64 },
    #[error("device memory limit of {limit} bytes exceeded: {used} in use, {bytes} more requested")]
    MemoryLimit { bytes: u64, used: u64, limit: u64 },
    /// A graph, recipe or launch that the caller described inconsistently.
    #[error("{0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Turns a Synapse status into a `Result`, with the SDK's description of failures.
pub(crate) fn check(status: sys::synStatus, op: &'static str) -> Result<()> {
    check_with(status, || op.into())
}

/// [`check`] with an operation name that is only built on failure.
pub(crate) fn check_with(status: sys::synStatus, op: impl FnOnce() -> Cow<'static, str>) -> Result<()> {
    if status == sys::synStatus::synSuccess {
        return Ok(());
    }
    let mut buf = [0 as c_char; 256];
    // SAFETY: `buf` is writable for its full length, which is what we pass.
    unsafe { sys::synStatusGetBriefDescription(status, buf.as_mut_ptr(), buf.len() as u64) };
    // SAFETY: the SDK writes a NUL-terminated string into `buf`, and `buf` ends with a zeroed byte either way.
    let description = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
    Err(Error::Synapse { op: op(), code: status.0, description })
}

/// Logs a failed release call; used in `Drop`, where errors cannot propagate.
pub(crate) fn log_failure(status: sys::synStatus, op: &'static str) {
    if let Err(err) = check(status, op) {
        tracing::error!("{err}");
    }
}

pub(crate) fn check_range(what: &'static str, size: u64, offset: u64, bytes: u64) -> Result<()> {
    match offset.checked_add(bytes) {
        Some(end) if end <= size => Ok(()),
        _ => Err(Error::OutOfRange { what, offset, bytes, size }),
    }
}
