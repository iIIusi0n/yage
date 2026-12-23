//! Cache pages for the requests: the prefix cache's entries on the device move their rows to host memory, oldest first.

use std::sync::Arc;
use std::time::Instant;

use nemochonk::forward::PAGE_ROWS;

use super::FinishReason;
use super::scheduler::Scheduler;
use crate::Model;
use crate::prefix::{BLOCK_ROWS, Block};

/// An entry of the prefix cache whose cache rows are moving from the device to host memory.
pub(super) struct Moving {
    id: u64,
    blocks: Vec<Block>,
    /// Positions whose rows were read from the device (the others had copies in host memory).
    read: usize,
    started: Instant,
}

impl Scheduler {
    /// Frees cache pages until `want` are free: the least recently used entry moves its rows to host memory, or is
    /// dropped if they do not fit. Without `all` it stops after one block of rows and returns true: more to do.
    pub(super) fn evict(&mut self, model: &mut Model, want: usize, all: bool, log: fn(&str)) -> bool {
        loop {
            model.return_pages(self.cache.returned());
            if model.free_pages() >= want {
                return false;
            }
            let (id, end, pages) = match self.moving.as_ref().and_then(|m| self.cache.on_device(m.id)) {
                Some(entry) => entry,
                None => {
                    self.moving = None;
                    let Some(entry) = self.cache.oldest_on_device() else { return false };
                    if !self.cache.fits_host(entry.0, model.row_bytes()) {
                        self.cache.remove(entry.0);
                        log(&format!("prefix cache: dropped {} tokens, for which host memory has no room", entry.1));
                        continue;
                    }
                    self.moving = Some(Moving { id: entry.0, blocks: Vec::new(), read: 0, started: Instant::now() });
                    entry
                }
            };
            let job = self.moving.as_mut().expect("the entry being moved");
            let mut failed = None;
            while job.blocks.len() * BLOCK_ROWS < end {
                let block = job.blocks.len();
                let first = block * BLOCK_ROWS;
                let page = &pages[first / PAGE_ROWS];
                if let Some(copy) = page.copy(block) {
                    job.blocks.push(copy);
                    continue;
                }
                let rows = first..end.min(first + BLOCK_ROWS);
                let mut data = vec![0u8; model.rows_bytes(rows.len())];
                if let Err(e) = model.download_page(page.index, rows.clone(), &mut data) {
                    failed = Some(e);
                    break;
                }
                let data = Arc::new(data);
                page.set_copy(block, &data);
                job.blocks.push(data);
                job.read += rows.len();
                if !all && job.blocks.len() * BLOCK_ROWS < end {
                    return true;
                }
            }
            let Moving { blocks, read, started, .. } = self.moving.take().expect("the entry being moved");
            drop(pages);
            match failed {
                Some(e) => {
                    self.cache.remove(id);
                    log(&format!("prefix cache: dropped {end} tokens: {e}"));
                }
                None => {
                    self.cache.moved(id, blocks);
                    log(&format!(
                        "prefix cache: moved {end} tokens to host memory ({read} read) in {:.0} ms; {}",
                        started.elapsed().as_secs_f64() * 1e3,
                        self.holds(),
                    ));
                }
            }
        }
    }

    /// Makes every running request hold the cache page its next token needs; those left without end as at length.
    pub(super) fn make_room(&mut self, model: &mut Model, log: fn(&str)) {
        let needed: usize = self.running.iter().map(|r| model.pages_needed(r.seq, r.position + 1)).sum();
        self.evict(model, needed, true, log);
        // A page ahead for each, freed a block of rows at a time while they decode.
        self.evict(model, needed + self.running.len(), false, log);
        for r in &mut self.running {
            if model.reserve(r.seq, r.position + 1).is_err() {
                log(&format!("request ended at {} tokens: no cache pages left", r.position));
                r.finished = Some(FinishReason::Length);
            }
        }
        self.end_finished(model, log);
    }

    /// Checks, with nothing running, that every cache page is free or held by the prefix cache.
    pub(super) fn audit(&mut self, model: &mut Model, log: fn(&str)) {
        model.return_pages(self.cache.returned());
        let unaccounted = model.cache_pages().abs_diff(model.free_pages() + self.cache.pages());
        if unaccounted != self.unaccounted {
            log(&format!(
                "cache pages: {unaccounted} of {} are neither free nor in the prefix cache",
                model.cache_pages()
            ));
            self.unaccounted = unaccounted;
        }
    }

    pub(super) fn holds(&self) -> String {
        format!(
            "{} entries, {} cache pages, {:.2} GB of host memory",
            self.cache.entries(),
            self.cache.pages(),
            self.cache.bytes() as f64 / 1e9
        )
    }
}
