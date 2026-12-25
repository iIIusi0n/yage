//! What a sequence needs to go on from a position later: snapshots of its recurrent state and its cache rows.

use std::ops::Range;

use hpu::{Device, DeviceBuffer};
use nemochonk::forward::PAGE_ROWS;
use nemochonk::{CACHE_TILE, Resident, state_ranges};

use super::{Model, Pending};
use crate::staging::Staging;
use crate::{Error, Result};

/// A sequence's recurrent state after its first `position` tokens ([`Model::snapshot`], [`Model::resume`]). With the
/// cache rows of those positions it is all a sequence needs to go on from there.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub position: usize,
    pub state: Vec<u8>,
    /// The final hidden row of the last token: what the MTP layer's row of that position is computed from.
    pub hidden: Vec<u8>,
    pub logits: Option<Vec<f32>>,
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.state.len() + self.hidden.len() + self.logits.as_ref().map_or(0, |l| 4 * l.len())
    }
}

/// Where the cache rows `rows` of cache page `page` live: each tensor of `layout` with their offset and bytes.
fn row_ranges<'r>(
    layout: &[(String, u64)],
    resident: &'r Resident,
    page: usize,
    rows: Range<usize>,
) -> Vec<(&'r DeviceBuffer, u64, u64)> {
    let first = (page * PAGE_ROWS + rows.start % PAGE_ROWS) as u64;
    let caches = layout.iter().map(|(name, each)| (resident.get(name).expect("caches loaded with the model"), each));
    caches.map(|(buffer, each)| (buffer, first * each, rows.len() as u64 * each)).collect()
}

pub(super) fn staging<'s>(slot: &'s mut Option<Staging>, device: &Device) -> Result<&'s mut Staging> {
    if slot.is_none() {
        *slot = Some(Staging::new(device)?);
    }
    Ok(slot.as_mut().expect("just made"))
}

impl Model {
    /// Bytes of one position's cache rows in every sparse layer.
    pub fn row_bytes(&self) -> usize {
        self.rows.iter().map(|(_, each)| *each as usize).sum()
    }

    /// Bytes [`Model::download_rows`] gives for `rows` positions: the rows of the whole [`CACHE_TILE`]s they take.
    pub fn rows_bytes(&self, rows: usize) -> usize {
        rows.next_multiple_of(CACHE_TILE) * self.row_bytes()
    }

    /// Reads sequence `seq`'s recurrent state after its last target step. Call it before that step's MTP pass and
    /// before any other target step. `logits` keeps the logits after the last token of a single-sequence step too.
    pub fn snapshot(&mut self, seq: usize, logits: bool) -> Result<Snapshot> {
        self.check_seq(seq)?;
        let s = &self.sequences[seq];
        let no_step = || Error::Request(format!("snapshot: no target step of sequence {seq} to read"));
        let pending = s.pending.as_ref().ok_or_else(no_step)?;
        let last = (pending.row + pending.next.len()) as u64;
        let position = pending.position + pending.next.len() + 1;
        let mut parts = state_ranges(0..self.cfg.blocks.len(), self.pool, seq, s.state, &self.resident);
        let state: u64 = parts.iter().map(|p| p.2).sum();
        let hidden = 2 * self.cfg.dim as u64;
        parts.push((self.scratch.get("final.hidden").ok_or_else(no_step)?, last * hidden, hidden));
        if logits {
            parts.push((&self.scratch["final.logits"], 0, 4 * self.cfg.vocab as u64));
        }
        let mut bytes = vec![0u8; parts.iter().map(|p| p.2 as usize).sum()];
        staging(&mut self.staging, &self.device)?.download(&self.stream, &parts, &mut bytes)?;
        let tail = bytes.split_off((state + hidden) as usize);
        let hidden = bytes.split_off(state as usize);
        let logits = logits.then(|| tail.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect());
        Ok(Snapshot { position, state: bytes, hidden, logits })
    }

    /// Puts sequence `seq`, which must hold the cache rows of the snapshot's positions, where `snapshot` was taken. As
    /// after a target step, [`Model::catch_up`] or [`Model::draft`] comes next, and other sequences lose their drafts.
    pub fn resume(&mut self, seq: usize, snapshot: &Snapshot) -> Result<()> {
        self.check_seq(seq)?;
        let parts = state_ranges(0..self.cfg.blocks.len(), self.pool, seq, 0, &self.resident);
        let position = snapshot.position;
        if parts.iter().map(|p| p.2).sum::<u64>() != snapshot.state.len() as u64
            || position == 0
            || position > self.max_context()
            || self.pages_needed(seq, position) != 0
        {
            return Err(Error::Request(format!("resume: sequence {seq} cannot take a snapshot at {position}")));
        }
        let mut state = snapshot.state.as_slice();
        let mut parts: Vec<_> = parts
            .into_iter()
            .map(|(buffer, offset, bytes)| {
                let (part, rest) = state.split_at(bytes as usize);
                state = rest;
                (part, buffer, offset)
            })
            .collect();
        let hidden_ok =
            snapshot.hidden.len() == 2 * self.cfg.dim && self.scratch.contains_key("final.hidden");
        if hidden_ok {
            parts.push((&snapshot.hidden, &self.scratch["final.hidden"], 0));
        }
        staging(&mut self.staging, &self.device)?.upload(&self.stream, &parts)?;
        // The hidden row replaces the last target step's.
        for s in &mut self.sequences {
            s.pending = None;
        }
        self.drafted = None;
        self.sequences[seq].state = 0;
        if hidden_ok {
            self.sequences[seq].pending = Some(Pending { position: position - 1, next: Vec::new(), row: 0 });
        }
        Ok(())
    }

    /// Reads the cache rows of positions `rows` of sequence `seq`, which start a [`CACHE_TILE`] and lie in one cache
    /// page, to the end of their last tile: the index cache is only contiguous by the tile.
    pub fn download_rows(&mut self, seq: usize, rows: Range<usize>, out: &mut [u8]) -> Result<()> {
        self.check_seq(seq)?;
        match self.sequences[seq].pages.get(rows.start / PAGE_ROWS) {
            Some(&page) => self.download_page(page, rows, out),
            None => Err(Error::Request(format!("sequence {seq} holds no cache rows {rows:?}"))),
        }
    }

    /// As [`Model::download_rows`], from cache page `page` whoever holds it.
    pub fn download_page(&mut self, page: usize, rows: Range<usize>, out: &mut [u8]) -> Result<()> {
        let rows = rows.start..rows.end.next_multiple_of(CACHE_TILE);
        self.check_rows(page, &rows, out.len())?;
        let parts = row_ranges(&self.rows, &self.resident, page, rows);
        Ok(staging(&mut self.staging, &self.device)?.download(&self.stream, &parts, out)?)
    }

    /// Starts downloading cache rows `rows` of `page` asynchronously on the dedicated eviction stream, ordered after
    /// prior compute-stream writes via an event so decode continues without stalling. Returns `Ok(false)` when the
    /// block does not fit in one staging buffer (caller should fall back to [`Model::download_page`]).
    pub(crate) fn start_download_page(&mut self, page: usize, rows: Range<usize>) -> Result<bool> {
        debug_assert!(self.evict_inflight.is_none());
        let rows = rows.start..rows.end.next_multiple_of(CACHE_TILE);
        let bytes = rows.len() * self.row_bytes();
        self.check_rows(page, &rows, bytes)?;
        let parts = row_ranges(&self.rows, &self.resident, page, rows);
        let evict_staging = staging(&mut self.evict_staging, &self.device)?;
        self.evict_ready.record(&self.stream)?;
        self.evict_stream.wait(&self.evict_ready)?;
        let Some(queued) = evict_staging.queue_download(&self.evict_stream, &parts)? else {
            return Ok(false);
        };
        if let Err(e) = self.evict_done.record(&self.evict_stream) {
            let _ = self.evict_stream.synchronize();
            return Err(e.into());
        }
        self.evict_inflight = Some(queued);
        Ok(true)
    }

    /// Whether the in-flight async page download on the eviction stream has finished on the device.
    pub(crate) fn poll_download_page(&self) -> Result<bool> {
        Ok(self.evict_done.is_complete()?)
    }

    /// Waits for the in-flight async page download and copies its bytes into `out`.
    pub(crate) fn finish_download_page(&mut self, out: &mut [u8]) -> Result<()> {
        let queued = self.evict_inflight.take().expect("no async page download in flight");
        self.evict_done.synchronize()?;
        let evict_staging = self.evict_staging.as_ref().expect("evict staging exists");
        evict_staging.copy_out(&queued, out);
        Ok(())
    }

    /// Waits for any in-flight async page download and discards its staging state before releasing the page.
    pub(crate) fn cancel_download_page(&mut self) -> Result<()> {
        if self.evict_inflight.take().is_some() {
            self.evict_done.synchronize()?;
        }
        Ok(())
    }

    /// Writes the first `count` rows of `data`, as [`Model::download_rows`] gave it, to positions `first..` of
    /// sequence `seq`, which holds their page itself; with them the rest of their last tile.
    pub fn upload_rows(&mut self, seq: usize, first: usize, data: &[u8], count: usize) -> Result<()> {
        self.check_seq(seq)?;
        let held = data.len() / self.row_bytes().max(1);
        let sequence = &self.sequences[seq];
        let own = (first / PAGE_ROWS >= sequence.lent).then(|| sequence.pages.get(first / PAGE_ROWS)).flatten();
        let Some(&page) = own else {
            return Err(Error::Request(format!("sequence {seq} has no cache page of its own for row {first}")));
        };
        self.check_rows(page, &(first..first + held), data.len())?;
        let count = count.next_multiple_of(CACHE_TILE);
        if count == 0 || count > held {
            return Err(Error::Request(format!("{count} cache rows of {held}")));
        }
        let mut rest = data;
        let parts: Vec<_> = row_ranges(&self.rows, &self.resident, page, first..first + count)
            .into_iter()
            .zip(&self.rows)
            .map(|((buffer, offset, bytes), (_, each))| {
                let (part, tail) = rest.split_at(held * *each as usize);
                rest = tail;
                (&part[..bytes as usize], buffer, offset)
            })
            .collect();
        Ok(staging(&mut self.staging, &self.device)?.upload(&self.stream, &parts)?)
    }

    fn check_rows(&self, page: usize, rows: &Range<usize>, bytes: usize) -> Result<()> {
        if rows.is_empty()
            || !rows.start.is_multiple_of(CACHE_TILE)
            || !rows.end.is_multiple_of(CACHE_TILE)
            || (rows.end - 1) / PAGE_ROWS != rows.start / PAGE_ROWS
            || page >= self.pool.pages
            || bytes != rows.len() * self.row_bytes()
        {
            return Err(Error::Request(format!("cache rows {rows:?} of page {page} in {bytes} bytes")));
        }
        Ok(())
    }
}
