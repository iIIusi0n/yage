use std::ffi::{CStr, c_char, c_int};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use synapse_sys as sys;

use crate::error::{Error, Result, check, log_failure};

/// Synapse allows one acquired device per process.
static ACQUIRED: AtomicBool = AtomicBool::new(false);

/// Colon-separated TPC kernel libraries that Synapse loads when it initializes.
const KERNEL_PATH_VAR: &str = "GC_KERNEL_PATH";
/// The SDK's own kernel library, which must stay on the path.
const SDK_KERNELS: &str = "/usr/lib/habanalabs/libtpc_kernels.so";

/// Adds TPC kernel libraries to `GC_KERNEL_PATH`, which Synapse reads in [`Device::acquire`]. Keeps the SDK's
/// library (adding it if the variable is unset) and skips libraries already listed.
///
/// # Safety
/// Modifies the process environment: call it at the start of `main`, before any other thread exists.
pub unsafe fn add_kernel_libraries(libraries: &[impl AsRef<Path>]) {
    let mut path = kernel_libraries();
    if path.is_empty() {
        path.push(PathBuf::from(SDK_KERNELS));
    }
    for library in libraries {
        let library = library.as_ref();
        if !path.iter().any(|p| p == library) {
            path.push(library.to_path_buf());
        }
    }
    let joined = std::env::join_paths(&path).expect("kernel library paths must not contain ':'");
    // SAFETY: the caller guarantees exclusive access to the environment.
    unsafe { std::env::set_var(KERNEL_PATH_VAR, joined) };
}

/// The TPC kernel libraries Synapse loads (or will load), from `GC_KERNEL_PATH`.
pub fn kernel_libraries() -> Vec<PathBuf> {
    std::env::var_os(KERNEL_PATH_VAR)
        .map(|value| std::env::split_paths(&value).filter(|p| !p.as_os_str().is_empty()).collect())
        .unwrap_or_default()
}

/// The process's Gaudi2. Cheap to clone; the device is released when the last clone (including those held by
/// buffers and streams) is dropped.
#[derive(Clone, Debug)]
pub struct Device {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    id: sys::synDeviceId,
    /// Device memory that [`Device::limit_memory`] keeps free.
    reserved: AtomicU64,
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub driver: String,
    /// What can still be allocated, within the limit of [`Device::limit_memory`].
    pub free_bytes: u64,
    pub total_bytes: u64,
}

impl Device {
    /// Initializes Synapse and acquires the Gaudi2; [`Error::AlreadyAcquired`] if this process already holds it.
    pub fn acquire() -> Result<Device> {
        if ACQUIRED.swap(true, Ordering::AcqRel) {
            return Err(Error::AlreadyAcquired);
        }
        let acquired = (|| {
            // SAFETY: plain SDK initialization; undone by `synDestroy` below or in `Inner::drop`.
            check(unsafe { sys::synInitialize() }, "synInitialize")?;
            let mut id = 0;
            // SAFETY: `id` is a valid out-pointer for the call's duration.
            let status = unsafe { sys::synDeviceAcquireByDeviceType(&mut id, sys::synDeviceType::synDeviceGaudi2) };
            if let Err(err) = check(status, "synDeviceAcquireByDeviceType(Gaudi2)") {
                // SAFETY: balances the successful `synInitialize` above.
                log_failure(unsafe { sys::synDestroy() }, "synDestroy");
                return Err(err);
            }
            Ok(id)
        })();
        match acquired {
            Ok(id) => Ok(Device { inner: Arc::new(Inner { id, reserved: AtomicU64::new(0) }) }),
            Err(err) => {
                ACQUIRED.store(false, Ordering::Release);
                Err(err)
            }
        }
    }

    pub(crate) fn id(&self) -> sys::synDeviceId {
        self.inner.id
    }

    pub fn info(&self) -> Result<DeviceInfo> {
        let mut name = [0 as c_char; 256];
        let mut driver = [0 as c_char; 256];
        // SAFETY: every out-pointer is valid and the buffers' lengths are what we pass.
        unsafe {
            check(sys::synDeviceGetName(name.as_mut_ptr(), name.len() as c_int, self.id()), "synDeviceGetName")?;
            check(sys::synDriverGetVersion(driver.as_mut_ptr(), driver.len() as c_int), "synDriverGetVersion")?;
        }
        let (free, total_bytes) = self.memory()?;
        let free_bytes = free.saturating_sub(self.reserved());
        Ok(DeviceInfo { name: c_string(&name), driver: c_string(&driver), free_bytes, total_bytes })
    }

    /// Limits the memory in use to `ratio` (above 0, at most 1) of the total: a [`crate::DeviceBuffer`] that would
    /// exceed it fails with [`Error::MemoryLimit`], as does this call when more is in use already. Both amounts are
    /// what `synDeviceGetMemoryInfo` reports: memory the SDK holds outside that pool is neither counted nor limited.
    pub fn limit_memory(&self, ratio: f64) -> Result<()> {
        let (free, total) = self.memory()?;
        self.inner.reserved.store(reserved_bytes(free, total, ratio)?, Ordering::Relaxed);
        Ok(())
    }

    /// Checks that `bytes` more device memory stay within the limit, if one is set.
    pub(crate) fn check_memory(&self, bytes: u64) -> Result<()> {
        let reserved = self.reserved();
        if reserved == 0 {
            return Ok(());
        }
        let (free, total) = self.memory()?;
        check_reserve(free, total, reserved, bytes)
    }

    fn reserved(&self) -> u64 {
        self.inner.reserved.load(Ordering::Relaxed)
    }

    /// The device's (free, total) bytes, whatever the limit.
    fn memory(&self) -> Result<(u64, u64)> {
        let (mut free, mut total) = (0, 0);
        // SAFETY: both out-pointers are valid for the call's duration.
        check(unsafe { sys::synDeviceGetMemoryInfo(self.id(), &mut free, &mut total) }, "synDeviceGetMemoryInfo")?;
        Ok((free, total))
    }

    /// Waits until all work on every stream of the device has finished.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the device id is valid while `self` exists.
        check(unsafe { sys::synDeviceSynchronize(self.id()) }, "synDeviceSynchronize")
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: last user of the acquired device: drain it, release it and tear the SDK down.
        unsafe {
            log_failure(sys::synDeviceSynchronize(self.id), "synDeviceSynchronize");
            log_failure(sys::synDeviceRelease(self.id), "synDeviceRelease");
            log_failure(sys::synDestroy(), "synDestroy");
        }
        ACQUIRED.store(false, Ordering::Release);
    }
}

/// The bytes of `total` to keep free so that at most `ratio` of it is used; fails when fewer are free.
fn reserved_bytes(free: u64, total: u64, ratio: f64) -> Result<u64> {
    if !(ratio > 0.0 && ratio <= 1.0) {
        return Err(Error::Invalid(format!("a memory limit of {ratio} of the device: above 0 and at most 1")));
    }
    let reserved = total.saturating_sub((total as f64 * ratio) as u64);
    check_reserve(free, total, reserved, 0)?;
    Ok(reserved)
}

fn check_reserve(free: u64, total: u64, reserved: u64, bytes: u64) -> Result<()> {
    if reserved.checked_add(bytes).is_some_and(|needed| needed <= free) {
        return Ok(());
    }
    Err(Error::MemoryLimit { bytes, used: total.saturating_sub(free), limit: total - reserved })
}

fn c_string(buf: &[c_char]) -> String {
    // SAFETY: the SDK NUL-terminates; the buffers were zero-initialized, so a terminator always exists.
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    #[test]
    fn utilization_reserves_the_rest_of_the_device() {
        let total = 96 * GB;
        assert_eq!(reserved_bytes(total, total, 1.0).unwrap(), 0);
        assert_eq!(reserved_bytes(total, total, 0.75).unwrap(), 24 * GB);
        // The limit rounds down, so the reserve never comes out short.
        assert_eq!(reserved_bytes(101, 101, 0.5).unwrap(), 51);
        for bad in [0.0, -0.5, 1.01, f64::NAN, f64::INFINITY] {
            assert!(matches!(reserved_bytes(total, total, bad), Err(Error::Invalid(_))), "{bad}");
        }
        // 24 GB in use already: a limit of exactly that holds, a lower one is refused.
        assert_eq!(reserved_bytes(72 * GB, total, 0.25).unwrap(), 72 * GB);
        assert!(matches!(reserved_bytes(72 * GB, total, 0.2), Err(Error::MemoryLimit { .. })));
    }

    #[test]
    fn allocations_stay_out_of_the_reserve() {
        let (total, reserved) = (96 * GB, 24 * GB);
        // 70 GB in use whoever took them, 72 GB allowed.
        let free = 26 * GB;
        assert!(check_reserve(free, total, reserved, 2 * GB).is_ok());
        let err = check_reserve(free, total, reserved, 2 * GB + 1).unwrap_err();
        assert!(matches!(err, Error::MemoryLimit { used, limit, .. } if used == 70 * GB && limit == 72 * GB), "{err}");
        // Already past the limit: even nothing more is too much.
        assert!(check_reserve(reserved, total, reserved, 0).is_ok());
        assert!(check_reserve(reserved - 1, total, reserved, 0).is_err());
        assert!(check_reserve(free, total, reserved, u64::MAX).is_err());
    }
}
