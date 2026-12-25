use synapse_sys as sys;

use crate::device::Device;
use crate::error::{Result, check, check_range, log_failure};
use crate::memory::{DeviceBuffer, HostBuffer};

/// An in-order queue of copies and launches on the device.
#[derive(Debug)]
pub struct Stream {
    device: Device,
    handle: sys::synStreamHandle,
}

// SAFETY: a Synapse stream handle may be used from any thread; `Stream` is not `Sync`, so one thread at a time.
unsafe impl Send for Stream {}

impl Stream {
    pub fn new(device: &Device) -> Result<Stream> {
        let mut handle = std::ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer.
        check(unsafe { sys::synStreamCreateGeneric(&mut handle, device.id(), 0) }, "synStreamCreateGeneric")?;
        Ok(Stream { device: device.clone(), handle })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn raw(&self) -> sys::synStreamHandle {
        self.handle
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: valid handle owned by `self`.
        check(unsafe { sys::synStreamSynchronize(self.handle) }, "synStreamSynchronize")
    }

    /// Makes later work on this stream wait for `event`.
    pub fn wait(&self, event: &Event) -> Result<()> {
        // SAFETY: both handles are valid for the call.
        check(unsafe { sys::synStreamWaitEvent(self.handle, event.handle, 0) }, "synStreamWaitEvent")
    }

    /// Asynchronous host-to-device copy.
    pub fn upload(
        &self,
        src: &HostBuffer,
        src_offset: u64,
        dst: &DeviceBuffer,
        dst_offset: u64,
        bytes: u64,
    ) -> Result<()> {
        check_range("host source", src.size(), src_offset, bytes)?;
        check_range("device target", dst.size(), dst_offset, bytes)?;
        self.memcpy(src.address() + src_offset, dst.address() + dst_offset, bytes, sys::synDmaDir::HOST_TO_DRAM)
    }

    /// Asynchronous device-to-host copy. The device writes `dst` until the copy has completed (synchronize the
    /// stream to wait for it): no `as_bytes()` slice of `dst` may be live in that time.
    pub fn download(
        &self,
        src: &DeviceBuffer,
        src_offset: u64,
        dst: &HostBuffer,
        dst_offset: u64,
        bytes: u64,
    ) -> Result<()> {
        check_range("device source", src.size(), src_offset, bytes)?;
        check_range("host target", dst.size(), dst_offset, bytes)?;
        self.memcpy(src.address() + src_offset, dst.address() + dst_offset, bytes, sys::synDmaDir::DRAM_TO_HOST)
    }

    /// Asynchronous device-to-device copy.
    pub fn copy(
        &self,
        src: &DeviceBuffer,
        src_offset: u64,
        dst: &DeviceBuffer,
        dst_offset: u64,
        bytes: u64,
    ) -> Result<()> {
        check_range("device source", src.size(), src_offset, bytes)?;
        check_range("device target", dst.size(), dst_offset, bytes)?;
        self.memcpy(src.address() + src_offset, dst.address() + dst_offset, bytes, sys::synDmaDir::DRAM_TO_DRAM)
    }

    /// Asynchronous fill with zero bytes.
    pub fn zero(&self, dst: &DeviceBuffer, offset: u64, bytes: u64) -> Result<()> {
        check_range("device target", dst.size(), offset, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let address = dst.address() + offset;
        // SAFETY: the range was checked against a live allocation; the buffer outlives the work (its drop syncs).
        let status = unsafe {
            if address.is_multiple_of(4) && bytes.is_multiple_of(4) {
                sys::synMemsetD32Async(address, 0, bytes / 4, self.handle)
            } else {
                sys::synMemsetD8Async(address, 0, bytes, self.handle)
            }
        };
        check(status, "synMemsetAsync")
    }

    fn memcpy(&self, src: u64, dst: u64, bytes: u64, direction: sys::synDmaDir) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: callers checked both ranges against live allocations, which outlive the copy (their drops sync).
        check(unsafe { sys::synMemCopyAsync(self.handle, src, bytes, dst, direction) }, "synMemCopyAsync")
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: drain, then destroy the handle exactly once.
        unsafe {
            log_failure(sys::synStreamSynchronize(self.handle), "synStreamSynchronize");
            log_failure(sys::synStreamDestroy(self.handle), "synStreamDestroy");
        }
    }
}

/// A marker in a stream's work, for cross-stream ordering and device-side timing.
#[derive(Debug)]
pub struct Event {
    _device: Device,
    handle: sys::synEventHandle,
}

// SAFETY: a Synapse event handle may be used from any thread; `Event` is not `Sync`, so one thread at a time.
unsafe impl Send for Event {}

impl Event {
    pub fn new(device: &Device) -> Result<Event> {
        let mut handle = std::ptr::null_mut();
        let flags = sys::eventCreateFlags::EVENT_COLLECT_TIME.0;
        // SAFETY: `handle` is a valid out-pointer.
        check(unsafe { sys::synEventCreate(&mut handle, device.id(), flags) }, "synEventCreate")?;
        Ok(Event { _device: device.clone(), handle })
    }

    /// A synchronization-only event (no device timestamp collection).
    pub fn new_sync(device: &Device) -> Result<Event> {
        let mut handle = std::ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer.
        check(unsafe { sys::synEventCreate(&mut handle, device.id(), 0) }, "synEventCreate")?;
        Ok(Event { _device: device.clone(), handle })
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        // SAFETY: both handles are valid for the call.
        check(unsafe { sys::synEventRecord(self.handle, stream.handle) }, "synEventRecord")
    }

    /// Whether all work captured by this event has completed on the device.
    pub fn is_complete(&self) -> Result<bool> {
        // SAFETY: valid handle owned by `self`.
        let status = unsafe { sys::synEventQuery(self.handle) };
        if status == sys::synStatus::synSuccess {
            Ok(true)
        } else if status == sys::synStatus::synBusy {
            Ok(false)
        } else {
            check(status, "synEventQuery").map(|()| false)
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: valid handle owned by `self`.
        check(unsafe { sys::synEventSynchronize(self.handle) }, "synEventSynchronize")
    }

    /// Device time between two completed events, in milliseconds.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f64> {
        let mut ns = 0;
        // SAFETY: valid handles and out-pointer.
        check(unsafe { sys::synEventElapsedTime(&mut ns, start.handle, end.handle) }, "synEventElapsedTime")?;
        Ok(ns as f64 / 1e6)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: destroys the handle exactly once.
        log_failure(unsafe { sys::synEventDestroy(self.handle) }, "synEventDestroy");
    }
}
