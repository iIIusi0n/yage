use std::ffi::{CStr, c_char, c_int};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub driver: String,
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
            Ok(id) => Ok(Device { inner: Arc::new(Inner { id }) }),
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
        let (mut free_bytes, mut total_bytes) = (0, 0);
        // SAFETY: every out-pointer is valid and the buffers' lengths are what we pass.
        unsafe {
            check(sys::synDeviceGetName(name.as_mut_ptr(), name.len() as c_int, self.id()), "synDeviceGetName")?;
            check(sys::synDriverGetVersion(driver.as_mut_ptr(), driver.len() as c_int), "synDriverGetVersion")?;
            check(sys::synDeviceGetMemoryInfo(self.id(), &mut free_bytes, &mut total_bytes), "synDeviceGetMemoryInfo")?;
        }
        Ok(DeviceInfo { name: c_string(&name), driver: c_string(&driver), free_bytes, total_bytes })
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

fn c_string(buf: &[c_char]) -> String {
    // SAFETY: the SDK NUL-terminates; the buffers were zero-initialized, so a terminator always exists.
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}
