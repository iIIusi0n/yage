use std::ffi::c_void;
use std::sync::Arc;

use synapse_sys as sys;

use crate::device::Device;
use crate::error::{Result, check, log_failure};

/// Device memory (HBM). Clones share one allocation so prepared recipes can retain it safely.
#[derive(Clone, Debug)]
pub struct DeviceBuffer(Arc<Allocation>);

#[derive(Debug)]
struct Allocation {
    device: Device,
    address: u64,
    bytes: u64,
}

impl DeviceBuffer {
    pub fn new(device: &Device, bytes: u64) -> Result<DeviceBuffer> {
        let mut address = 0;
        if bytes > 0 {
            device.check_memory(bytes)?;
            // SAFETY: `address` is a valid out-pointer; reqAddr 0 lets the SDK choose.
            check(unsafe { sys::synDeviceMalloc(device.id(), bytes, 0, 0, &mut address) }, "synDeviceMalloc")?;
        }
        let buffer = DeviceBuffer(Arc::new(Allocation { device: device.clone(), address, bytes }));
        // The SDK may take more than `bytes`: past the limit, dropping `buffer` gives them back.
        device.check_memory(0)?;
        Ok(buffer)
    }

    pub(crate) fn address(&self) -> u64 {
        self.0.address
    }

    pub fn size(&self) -> u64 {
        self.0.bytes
    }

    pub fn device(&self) -> &Device {
        &self.0.device
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if self.address == 0 {
            return;
        }
        // SAFETY: wait for in-flight work that may still use the buffer, then free it exactly once.
        unsafe {
            log_failure(sys::synDeviceSynchronize(self.device.id()), "synDeviceSynchronize");
            log_failure(sys::synDeviceFree(self.device.id(), self.address, 0), "synDeviceFree");
        }
    }
}

/// Pinned, device-mapped host memory: the host side of every DMA copy.
#[derive(Debug)]
pub struct HostBuffer {
    device: Device,
    data: *mut c_void,
    bytes: u64,
}

// SAFETY: the buffer is plain memory owned by this value; access goes through `&self`/`&mut self`.
unsafe impl Send for HostBuffer {}
// SAFETY: shared access only hands out `&[u8]`. The one writer through `&HostBuffer` is the device, after
// `Stream::download`, whose contract forbids a live `as_bytes()` slice until that copy has completed.
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    pub fn new(device: &Device, bytes: u64) -> Result<HostBuffer> {
        let mut data = std::ptr::null_mut();
        // SAFETY: `data` is a valid out-pointer; a zero-byte request is rounded up to one byte.
        check(unsafe { sys::synHostMalloc(device.id(), bytes.max(1), 0, &mut data) }, "synHostMalloc")?;
        Ok(HostBuffer { device: device.clone(), data, bytes })
    }

    pub fn size(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn address(&self) -> u64 {
        self.data as u64
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `data` points to `bytes` bytes owned by `self`.
        unsafe { std::slice::from_raw_parts(self.data.cast(), self.bytes as usize) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.data.cast(), self.bytes as usize) }
    }

    /// Typed view; panics if the size is not a multiple of `T` (the SDK's allocations are page aligned).
    pub fn as_slice<T: bytemuck::Pod>(&self) -> &[T] {
        bytemuck::cast_slice(self.as_bytes())
    }

    pub fn as_mut_slice<T: bytemuck::Pod>(&mut self) -> &mut [T] {
        bytemuck::cast_slice_mut(self.as_bytes_mut())
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // SAFETY: wait for in-flight DMA that may still read or write the buffer, then free it exactly once.
        unsafe {
            log_failure(sys::synDeviceSynchronize(self.device.id()), "synDeviceSynchronize");
            log_failure(sys::synHostFree(self.device.id(), self.data, 0), "synHostFree");
        }
    }
}
