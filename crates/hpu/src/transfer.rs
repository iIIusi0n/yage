//! Copies between host slices of any size and device memory, staged through pinned buffers: synchronous chunked
//! copies, and queued small uploads (a step's token ids and positions) that keep the stream running.

use crate::error::{Result, check_range};
use crate::{Device, DeviceBuffer, HostBuffer, Stream};

/// Pinned staging for copies on one stream. [`Transfer::upload`] and [`Transfer::download`] return once the data
/// has arrived; [`Transfer::upload_queued`] only queues its copy.
#[derive(Debug)]
pub struct Transfer {
    device: Device,
    staging: HostBuffer,
    /// Source bytes of queued uploads, used front to back; reused after the stream has caught up.
    ring: HostBuffer,
    ring_used: usize,
}

/// Bytes of the queued-upload ring, and the alignment of each upload in it.
const RING_BYTES: u64 = 1 << 20;
const RING_ALIGN: usize = 64;

impl Transfer {
    pub fn new(device: &Device, staging_bytes: u64) -> Result<Transfer> {
        Ok(Transfer {
            device: device.clone(),
            staging: HostBuffer::new(device, staging_bytes.max(1))?,
            ring: HostBuffer::new(device, RING_BYTES)?,
            ring_used: 0,
        })
    }

    /// Queues a copy of `data` to `dst` at `dst_offset` behind the work already on `stream`, without waiting (data
    /// larger than the ring is uploaded synchronously). Every queued upload must use the same stream.
    pub fn upload_queued(&mut self, stream: &Stream, data: &[u8], dst: &DeviceBuffer, dst_offset: u64) -> Result<()> {
        check_range("device target", dst.size(), dst_offset, data.len() as u64)?;
        let ring = self.ring.size() as usize;
        if data.len() > ring {
            return self.upload(stream, data, dst, dst_offset);
        }
        if self.ring_used + data.len() > ring {
            // Every queued copy reading the ring has run once the stream is idle.
            stream.synchronize()?;
            self.ring_used = 0;
        }
        let start = self.ring_used;
        self.ring.as_bytes_mut()[start..start + data.len()].copy_from_slice(data);
        stream.upload(&self.ring, start as u64, dst, dst_offset, data.len() as u64)?;
        self.ring_used = (start + data.len()).next_multiple_of(RING_ALIGN);
        Ok(())
    }

    pub fn upload(&mut self, stream: &Stream, data: &[u8], dst: &DeviceBuffer, dst_offset: u64) -> Result<()> {
        check_range("device target", dst.size(), dst_offset, data.len() as u64)?;
        let chunk = self.staging.size() as usize;
        for (i, piece) in data.chunks(chunk).enumerate() {
            self.staging.as_bytes_mut()[..piece.len()].copy_from_slice(piece);
            stream.upload(&self.staging, 0, dst, dst_offset + (i * chunk) as u64, piece.len() as u64)?;
            stream.synchronize()?;
            self.ring_used = 0;
        }
        Ok(())
    }

    /// Copies multiple host slices to device buffers through the pinned staging buffer, synchronizing once per
    /// staging-buffer full (once total when all parts fit in the staging buffer).
    pub fn upload_many(&mut self, stream: &Stream, parts: &[(&[u8], &DeviceBuffer, u64)]) -> Result<()> {
        let room = self.staging.size() as usize;
        let mut used = 0usize;
        for &(data, dst, offset) in parts {
            check_range("device target", dst.size(), offset, data.len() as u64)?;
            for (i, piece) in data.chunks(room).enumerate() {
                let mut start = used.next_multiple_of(RING_ALIGN);
                if start + piece.len() > room {
                    stream.synchronize()?;
                    self.ring_used = 0;
                    start = 0;
                }
                self.staging.as_bytes_mut()[start..start + piece.len()].copy_from_slice(piece);
                used = start + piece.len();
                if let Err(e) =
                    stream.upload(&self.staging, start as u64, dst, offset + (i * room) as u64, piece.len() as u64)
                {
                    stream.synchronize()?;
                    self.ring_used = 0;
                    return Err(e);
                }
            }
        }
        if used > 0 {
            stream.synchronize()?;
            self.ring_used = 0;
        }
        Ok(())
    }

    /// A new device buffer holding `data`.
    pub fn to_device(&mut self, stream: &Stream, data: &[u8]) -> Result<DeviceBuffer> {
        let buffer = DeviceBuffer::new(&self.device, (data.len() as u64).max(1))?;
        self.upload(stream, data, &buffer, 0)?;
        Ok(buffer)
    }

    /// Read two small results in one stream synchronization, using disjoint staging regions.
    pub fn download_pair(
        &mut self,
        stream: &Stream,
        a: &DeviceBuffer,
        first: &mut [u8],
        b: &DeviceBuffer,
        second: &mut [u8],
    ) -> Result<()> {
        let offset = first.len().next_multiple_of(RING_ALIGN);
        let n = first.len() as u64;
        let m = second.len() as u64;
        check_range("device source", a.size(), 0, n)?;
        check_range("device source", b.size(), 0, m)?;
        check_range("host target", self.staging.size(), offset as u64, m)?;
        stream.download(a, 0, &self.staging, 0, n)?;
        let queued = stream.download(b, 0, &self.staging, offset as u64, m);
        stream.synchronize()?;
        self.ring_used = 0;
        queued?;
        first.copy_from_slice(&self.staging.as_bytes()[..first.len()]);
        second.copy_from_slice(&self.staging.as_bytes()[offset..][..second.len()]);
        Ok(())
    }

    pub fn download(&mut self, stream: &Stream, src: &DeviceBuffer, src_offset: u64, out: &mut [u8]) -> Result<()> {
        check_range("device source", src.size(), src_offset, out.len() as u64)?;
        let chunk = self.staging.size() as usize;
        for (i, piece) in out.chunks_mut(chunk).enumerate() {
            stream.download(src, src_offset + (i * chunk) as u64, &self.staging, 0, piece.len() as u64)?;
            stream.synchronize()?;
            self.ring_used = 0;
            piece.copy_from_slice(&self.staging.as_bytes()[..piece.len()]);
        }
        Ok(())
    }
}
