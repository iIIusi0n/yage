//! The request loop: each turn runs one step of the running requests (a speculative step when one sequence runs
//! alone, else one decode step of them all) with the MTP layer after it. Prompts run a piece at a time, the one with
//! the fewest tokens left first; while requests are running, they get the device after a piece for as long as it took.
//! A piece is one full step, or at most 1,024 tokens while requests are running.

use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::Instant;

use nemochonk::forward::{PAGE_ROWS, SAMPLE_ROW_WORDS};

use super::eviction::Moving;
use super::prefill::Prefill;
use super::request::{Kept, Running};
use super::{Event, GenerateRequest};
use crate::prefix::{BLOCK_ROWS, PrefixCache, Rows};
use crate::sampler::{FilteredRow, VerifyPick};
use crate::{Entry, Model, Result};

/// One cache page in so many is freed of prefix cache entries while idle, so the next prompts need not wait for it.
const SPARE_PAGES: usize = 16;

pub(super) struct Scheduler {
    waiting: VecDeque<GenerateRequest>,
    prefills: Vec<Prefill>,
    pub(super) running: Vec<Running>,
    free: Vec<usize>,
    /// Until then the running requests have the device: no prompt piece.
    decode_until: Instant,
    pub(super) cache: PrefixCache,
    pub(super) moving: Option<Moving>,
    /// Cache pages found neither free nor held when last idle.
    pub(super) unaccounted: usize,
}

impl Scheduler {
    pub(super) fn new(model: &Model, prefix_cache: usize) -> Scheduler {
        Scheduler {
            waiting: VecDeque::new(),
            prefills: Vec::new(),
            running: Vec::new(),
            free: (0..model.sequences()).rev().collect(),
            decode_until: Instant::now(),
            cache: PrefixCache::new(prefix_cache),
            moving: None,
            unaccounted: 0,
        }
    }

    /// Serves requests until the queue closes and every request has finished.
    pub(super) fn run(mut self, model: &mut Model, queue: &mpsc::Receiver<GenerateRequest>, log: fn(&str)) {
        loop {
            if self.running.is_empty() && self.waiting.is_empty() && self.prefills.is_empty() {
                let spare = (model.cache_pages() / SPARE_PAGES).max(1);
                let mut next = None;
                while next.is_none() && self.evict(model, spare, false, log) {
                    next = queue.try_recv().ok();
                }
                if next.is_none() {
                    self.audit(model, log);
                }
                match next.map_or_else(|| queue.recv(), Ok) {
                    Ok(request) => self.waiting.push_back(request),
                    Err(_) => return,
                }
            }
            self.waiting.extend(queue.try_iter());
            self.make_room(model, log);
            if self.running.is_empty() || Instant::now() >= self.decode_until {
                // The device finishes a piece before more is queued, so a request that arrives waits for one piece
                // at most; the running requests then have the device for as long as the piece took.
                let started = Instant::now();
                if self.admit_piece(model, log) {
                    if let Err(e) = model.synchronize() {
                        log(&format!("prompt piece failed: {e}"));
                    }
                    self.decode_until = Instant::now() + started.elapsed();
                }
            }
            if self.running.is_empty() {
                continue;
            }
            let step = if self.speculates(model) { self.speculative_step(model) } else { self.decode_step(model) };
            #[cfg(feature = "failpoints")]
            let step = step.and_then(|()| crate::failpoints::step());
            if let Err(e) = step {
                log(&format!("step failed: {e}"));
                for running in std::mem::take(&mut self.running) {
                    let mut sink = running.out.request.sink;
                    sink(Event::Error(e.to_string()));
                    self.free_sequence(model, running.seq);
                }
                continue;
            }
            self.end_finished(model, log);
        }
    }

    /// Gives waiting requests the free sequences, then runs one piece of one prompt: the one with an image in the
    /// encoder, else the one with the fewest tokens left that has its cache pages. Returns whether more of it is left.
    fn admit_piece(&mut self, model: &mut Model, log: fn(&str)) -> bool {
        while !self.free.is_empty()
            && let Some(request) = self.waiting.pop_front()
        {
            self.prefills.push(Prefill::new(self.free.pop().expect("free sequence"), request));
        }
        let mut order: Vec<usize> = (0..self.prefills.len()).collect();
        order.sort_by_key(|&i| (self.prefills[i].encoding.is_none(), self.prefills[i].left()));
        for i in order {
            let mut pending = self.prefills.remove(i);
            let seq = pending.seq;
            let busy = !self.running.is_empty();
            let result = match self.reserve(model, &mut pending, log) {
                Ok(false) => {
                    self.prefills.insert(i, pending);
                    continue;
                }
                Ok(true) => pending.advance(model, &self.cache, busy),
                Err(e) => Err(e),
            };
            let alone = !busy && self.waiting.is_empty() && self.prefills.is_empty();
            let result = match result {
                Ok(false) if (pending.request.sink)(Event::Progress) => {
                    self.prefills.insert(i, pending);
                    return true;
                }
                Ok(false) => {
                    log(&format!("request withdrawn after {} prompt tokens", pending.done));
                    self.free_sequence(model, seq);
                    return false;
                }
                Ok(true) => pending.finish(model, alone, self.cache.enabled()),
                Err(e) => Err(Box::new((pending.request, e))),
            };
            match result {
                Ok(r) if r.finished.is_none() => self.running.push(r),
                Ok(r) => self.end(model, r, log),
                Err(failed) => {
                    let (mut request, e) = *failed;
                    log(&format!("request failed: {e}"));
                    (request.sink)(Event::Error(e.to_string()));
                    self.free_sequence(model, seq);
                }
            }
            return false;
        }
        false
    }

    /// Makes a prompt's sequence hold its pages; false while it waits for rows moving to host memory or pages in use.
    fn reserve(&mut self, model: &mut Model, pending: &mut Prefill, log: fn(&str)) -> Result<bool> {
        if !pending.begun {
            pending.begin(model, &mut self.cache)?;
        }
        if pending.reserved {
            return Ok(true);
        }
        let end = pending.request.prompt.len() + 1;
        let busy = !self.running.is_empty();
        let needed = model.pages_needed(pending.seq, end);
        if self.evict(model, needed, !busy, log) {
            return Ok(false);
        }
        // Requests that hold pages give them back when they end; with none, the prompt does not fit.
        if needed > model.free_pages() && (busy || self.prefills.iter().any(|p| p.reserved)) {
            return Ok(false);
        }
        model.reserve(pending.seq, end)?;
        pending.reserved = true;
        Ok(true)
    }

    pub(super) fn end_finished(&mut self, model: &mut Model, log: fn(&str)) {
        let (done, running): (Vec<_>, Vec<_>) = self.running.drain(..).partition(|r| r.finished.is_some());
        self.running = running;
        for running in done {
            self.end(model, running, log);
        }
    }

    /// Ends a request; one worth keeping leaves the prefix cache what the target ran, with its cache pages as they are.
    fn end(&mut self, model: &mut Model, mut running: Running, log: fn(&str)) {
        let reason = running.finished.expect("finished");
        let end = running.position;
        let Kept { images, pages: lent, blocks, snapshots, junctions } = std::mem::take(&mut running.kept);
        let mut tokens = Vec::new();
        if running.keeps(&self.cache) && !snapshots.is_empty() {
            tokens = std::mem::take(&mut running.out.request.prompt);
            tokens.extend_from_slice(&running.generated);
            tokens.truncate(end);
        }
        if tokens.len() == end && end > 0 {
            // The pages lent to the sequence, then its own; the copies in host memory of what was uploaded to them.
            let own = model.take_pages(running.seq).expect("a sequence of the model");
            let first = lent.len() * PAGE_ROWS / BLOCK_ROWS;
            let mut pages = lent;
            pages.extend(own.into_iter().map(|index| self.cache.page(index)));
            pages.truncate(end.div_ceil(PAGE_ROWS));
            for (block, copy) in blocks.iter().enumerate().skip(first) {
                if let Some(page) = pages.get(block * BLOCK_ROWS / PAGE_ROWS) {
                    page.set_copy(block, copy);
                }
            }
            self.cache.insert(tokens, images, Rows::Device(pages), snapshots, junctions);
            self.free.push(running.seq);
            log(&format!("prefix cache: kept {end} tokens; {}", self.holds()));
        } else {
            self.free_sequence(model, running.seq);
        }
        running.out.finish(reason, running.decode_start, log);
    }

    fn free_sequence(&mut self, model: &mut Model, seq: usize) {
        model.release(seq).expect("a sequence of the model");
        self.free.push(seq);
    }

    /// Whether the next step is speculative: one sequence alone, with drafts (or rows to draft from) and room.
    fn speculates(&self, model: &Model) -> bool {
        let depth = model.draft_depth();
        match self.running.as_slice() {
            [r] => {
                depth > 0
                    && r.position + depth < model.max_context()
                    && model.pages_needed(r.seq, r.position + depth + 1) <= model.free_pages()
                    && (model.has_drafts(r.seq) || model.has_pending(r.seq))
            }
            _ => false,
        }
    }

    fn decode_step(&mut self, model: &mut Model) -> Result<()> {
        let batch: Vec<Entry> =
            self.running.iter().map(|r| Entry { seq: r.seq, token: r.token, position: r.position }).collect();
        let mut params = vec![[0.0f32; 4]; self.running.len()];
        let mut filtered = Vec::new();
        let mut full_logits = Vec::new();
        for (i, r) in self.running.iter().enumerate() {
            if r.out.sampler.plain_greedy() {
                continue;
            }
            if let Some(p) = r.out.sampler.device_filter_params(r.out.masked_id()) {
                params[i] = p;
                filtered.push(i);
            } else {
                full_logits.push(i);
            }
        }
        let need_greedy = filtered.len() + full_logits.len() < self.running.len();
        let (greedy, sample, mut logits) = if filtered.is_empty() && full_logits.is_empty() {
            (model.decode(&batch)?, Vec::new(), Vec::new())
        } else {
            model.decode_sampled(&batch, &params, &filtered, &full_logits, need_greedy)?
        };
        let vocab = model.config().vocab;
        let (mut filt_pos, mut full_pos) = (0usize, 0usize);
        for (i, r) in self.running.iter_mut().enumerate() {
            let masked_id = r.out.masked_id();
            let next = if filtered.get(filt_pos) == Some(&i) {
                let row = FilteredRow::from_words(&sample[filt_pos * SAMPLE_ROW_WORDS..][..SAMPLE_ROW_WORDS]);
                filt_pos += 1;
                match r.out.sampler.sample_filtered(row, masked_id) {
                    Some(id) => id,
                    None => {
                        let mut full = model.logits(i)?;
                        r.out.sampler.sample_masked(&mut full, masked_id)
                    }
                }
            } else if full_logits.get(full_pos) == Some(&i) {
                let row = &mut logits[full_pos * vocab..][..vocab];
                full_pos += 1;
                r.out.sampler.sample_masked(row, masked_id)
            } else if r.out.takes(greedy[i]) {
                greedy[i]
            } else {
                let mut row = model.logits(i)?;
                r.out.sampler.sample_masked(&mut row, masked_id)
            };
            r.advance(next, 1);
            if r.finished.is_some() && r.keeps(&self.cache) {
                r.keep_end(model);
            }
        }
        let mut alive = self.running.iter().filter(|r| r.finished.is_none());
        match (alive.next(), alive.next()) {
            (Some(r), None) if self.waiting.is_empty() => model.draft(r.seq, r.token),
            (None, None) => Ok(()),
            _ => model.follow(&self.running.iter().map(|r| r.token).collect::<Vec<_>>()),
        }
    }

    /// One speculative step of the only running sequence: the target keeps the drafts while it agrees with them.
    fn speculative_step(&mut self, model: &mut Model) -> Result<()> {
        let draft_next = self.waiting.is_empty();
        let cache = &self.cache;
        let r = &mut self.running[0];
        // A request that ends here still settles the step when it is kept: the snapshot is of the state after its
        // last accepted token, and the MTP layer's cache needs the rows before it.
        let end = |r: &mut Running, model: &mut Model, position: usize, drafts: &[u32], accepted: usize| {
            if !r.keeps(cache) {
                return Ok(());
            }
            model.settle(r.seq, position, drafts, accepted);
            r.keep_end(model);
            model.catch_up(r.seq, r.token)
        };
        if !model.has_drafts(r.seq) {
            model.draft(r.seq, r.token)?;
        }
        let vocab = model.config().vocab;
        let masked_id = r.out.masked_id();
        let (drafts, greedy, sample, mut logits) = if r.out.sampler.plain_greedy() {
            let (drafts, greedy) = model.verify(r.seq, r.token, r.position)?;
            (drafts, greedy, Vec::new(), Vec::new())
        } else if let Some(p) = r.out.sampler.device_filter_params(masked_id) {
            let (drafts, sample) = model.verify_filtered(r.seq, r.token, r.position, p)?;
            (drafts, Vec::new(), sample, Vec::new())
        } else {
            let (drafts, logits) = model.verify_sampled(r.seq, r.token, r.position)?;
            (drafts, Vec::new(), Vec::new(), logits)
        };
        let mut accepted = 0;
        let next = loop {
            let chosen = if !sample.is_empty() {
                let row = FilteredRow::from_words(&sample[accepted * SAMPLE_ROW_WORDS..][..SAMPLE_ROW_WORDS]);
                match drafts.get(accepted) {
                    Some(&draft) => match r.out.sampler.verify_filtered(row, draft, masked_id) {
                        VerifyPick::Accept => None,
                        VerifyPick::Replace(id) => Some(id),
                        VerifyPick::Fallback => {
                            let mut full = model.logits(accepted)?;
                            r.out.sampler.verify_masked(&mut full, draft, masked_id)
                        }
                    },
                    None => match r.out.sampler.sample_filtered(row, masked_id) {
                        Some(id) => Some(id),
                        None => {
                            let mut full = model.logits(accepted)?;
                            Some(r.out.sampler.sample_masked(&mut full, masked_id))
                        }
                    },
                }
            } else if !logits.is_empty() {
                let row = &mut logits[accepted * vocab..][..vocab];
                match drafts.get(accepted) {
                    Some(&draft) => r.out.sampler.verify_masked(row, draft, masked_id),
                    None => Some(r.out.sampler.sample_masked(row, masked_id)),
                }
            } else if r.out.takes(greedy[accepted]) {
                (greedy[accepted] != drafts.get(accepted).copied().unwrap_or(u32::MAX)).then_some(greedy[accepted])
            } else {
                let mut row = model.logits(accepted)?;
                match drafts.get(accepted) {
                    Some(&draft) => r.out.sampler.verify_masked(&mut row, draft, masked_id),
                    None => Some(r.out.sampler.sample_masked(&mut row, masked_id)),
                }
            };
            match chosen {
                Some(next) => break next,
                None => {
                    r.advance(drafts[accepted], 1);
                    if r.finished.is_some() {
                        let position = r.position - accepted - 1;
                        return end(r, model, position, &drafts, accepted);
                    }
                    accepted += 1;
                }
            }
        };
        let position = r.position - accepted;
        r.advance(next, 1);
        if r.finished.is_none() {
            model.accept(r.seq, position, &drafts, accepted, next, draft_next)
        } else {
            end(r, model, position, &drafts, accepted)
        }
    }
}
