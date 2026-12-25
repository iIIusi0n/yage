//! Copies of many device ranges at once through one pinned buffer: the cache rows and recurrent state of a sequence
//! are dozens of small ranges, and each wait on the stream costs more than their bytes.

use hpu::{Device, DeviceBuffer, HostBuffer, Stream};

/// Staging bytes: a block of cache rows fits with room to spare.
const BYTES: u64 = 64 << 20;
const ALIGN: usize = 64;

#[derive(Debug)]
pub(crate) struct Staging {
    buffer: HostBuffer,
}

impl Staging {
    pub fn new(device: &Device) -> hpu::Result<Staging> {
        Ok(Staging { buffer: HostBuffer::new(device, BYTES)? })
    }

    /// Copies the device ranges `parts` (buffer, offset, bytes) into `out` one after another, waiting on the stream
    /// once per staging buffer of data.
    pub fn download(
        &mut self,
        stream: &Stream,
        parts: &[(&DeviceBuffer, u64, u64)],
        out: &mut [u8],
    ) -> hpu::Result<()> {
        let room = self.buffer.size();
        let (mut used, mut done) = (0u64, 0usize);
        let mut queued: Vec<(usize, usize)> = Vec::new();
        let mut pieces = parts.iter().flat_map(|&(src, offset, bytes)| {
            (0..bytes.div_ceil(room)).map(move |i| (src, offset + i * room, room.min(bytes - i * room)))
        });
        loop {
            let piece = pieces.next();
            if piece.is_none_or(|p| used.next_multiple_of(ALIGN as u64) + p.2 > room) {
                stream.synchronize()?;
                for (at, n) in queued.drain(..) {
                    out[done..done + n].copy_from_slice(&self.buffer.as_bytes()[at..at + n]);
                    done += n;
                }
                used = 0;
            }
            let Some((src, offset, bytes)) = piece else { return Ok(()) };
            let start = used.next_multiple_of(ALIGN as u64);
            if let Err(e) = stream.download(src, offset, &self.buffer, start, bytes) {
                // Copies already queued write the staging buffer: let them finish.
                stream.synchronize()?;
                return Err(e);
            }
            queued.push((start as usize, bytes as usize));
            used = start + bytes;
        }
    }

    /// Queues all `parts` into the staging buffer on `stream` without waiting, when their aligned total fits in one
    /// staging buffer. Returns the `(staging_offset, bytes)` slices to pass to [`Staging::copy_out`] after the stream
    /// (or an event recorded on it) completes, or `None` if `parts` do not fit at once.
    pub fn queue_download(
        &mut self,
        stream: &Stream,
        parts: &[(&DeviceBuffer, u64, u64)],
    ) -> hpu::Result<Option<Vec<(usize, usize)>>> {
        let room = self.buffer.size();
        let mut used = 0u64;
        for &(_, _, bytes) in parts {
            used = used.next_multiple_of(ALIGN as u64) + bytes;
            if used > room {
                return Ok(None);
            }
        }
        let mut queued = Vec::with_capacity(parts.len());
        used = 0;
        for &(src, offset, bytes) in parts {
            let start = used.next_multiple_of(ALIGN as u64);
            if let Err(e) = stream.download(src, offset, &self.buffer, start, bytes) {
                stream.synchronize()?;
                return Err(e);
            }
            queued.push((start as usize, bytes as usize));
            used = start + bytes;
        }
        Ok(Some(queued))
    }

    /// Copies previously queued slices out of the staging buffer once the transfer has finished.
    pub fn copy_out(&self, queued: &[(usize, usize)], out: &mut [u8]) {
        let src = self.buffer.as_bytes();
        let mut done = 0;
        for &(at, n) in queued {
            out[done..done + n].copy_from_slice(&src[at..at + n]);
            done += n;
        }
    }

    /// Copies each of `parts` (host bytes, buffer, offset) to the device, waiting as [`Staging::download`] does.
    pub fn upload(&mut self, stream: &Stream, parts: &[(&[u8], &DeviceBuffer, u64)]) -> hpu::Result<()> {
        let room = self.buffer.size() as usize;
        let mut used = 0usize;
        let pieces = parts.iter().flat_map(|&(data, dst, offset)| {
            data.chunks(room).enumerate().map(move |(i, piece)| (piece, dst, offset + (i * room) as u64))
        });
        for (piece, dst, offset) in pieces {
            let mut start = used.next_multiple_of(ALIGN);
            if start + piece.len() > room {
                stream.synchronize()?;
                start = 0;
            }
            self.buffer.as_bytes_mut()[start..start + piece.len()].copy_from_slice(piece);
            used = start + piece.len();
            if let Err(e) = stream.upload(&self.buffer, start as u64, dst, offset, piece.len() as u64) {
                stream.synchronize()?;
                return Err(e);
            }
        }
        stream.synchronize()
    }
}
