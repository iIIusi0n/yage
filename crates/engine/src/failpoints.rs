//! Failures on request, for tests of the paths they take (feature `failpoints`, off in release builds).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{Error, Result};

/// Fails the step numbered `YAGE_FAIL_STEP` (from 1) of the engine's decode and speculative steps.
pub(crate) fn step() -> Result<()> {
    static FAILING: OnceLock<usize> = OnceLock::new();
    static STEPS: AtomicUsize = AtomicUsize::new(0);
    let failing =
        *FAILING.get_or_init(|| std::env::var("YAGE_FAIL_STEP").ok().and_then(|n| n.parse().ok()).unwrap_or(0));
    if STEPS.fetch_add(1, Ordering::Relaxed) + 1 == failing {
        return Err(Error::Request("failpoint: step".into()));
    }
    Ok(())
}
