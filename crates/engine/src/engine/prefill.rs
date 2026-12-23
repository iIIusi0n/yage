//! A prompt in progress: the prefix it resumes from the cache, its images, then its tokens a piece at a time.

use std::sync::Arc;
use std::time::Instant;

use half::bf16;
use nemochonk::forward::PAGE_ROWS;
use nemochonk::image::Pixels;
use nemochonk::vision::Encoding;
use tokenizer::Special;

use super::request::{Kept, Output, Running};
use super::{GenerateRequest, Usage};
use crate::prefix::{BLOCK_ROWS, Hit, Image, MIN_TOKENS, PrefixCache, Rows, SNAPSHOT_SPACING};
use crate::{CHUNKS, Error, Model, Result, Sampler, Snapshot};

/// The most prompt tokens run in one piece while requests are decoding; with none decoding it is one full step.
const SHARED_PIECE: usize = 1024;

/// A request whose prompt is being processed. Its sequence holds the pages of the whole prompt before the first
/// piece, so prompts and running requests do not compete for them midway.
pub(super) struct Prefill {
    pub(super) seq: usize,
    pub(super) request: GenerateRequest,
    /// Prompt tokens the sequence stands after.
    pub(super) done: usize,
    pub(super) begun: bool,
    pub(super) reserved: bool,
    /// The cache entry being resumed, and the positions whose cache rows the sequence has so far.
    resume: Option<(Hit, usize)>,
    cached: usize,
    /// The snapshot resumed when it stands after the whole prompt: its logits choose the first token.
    first: Option<Arc<Snapshot>>,
    kept: Kept,
    /// Where the prompt leaves the tokens it shares with cache entries: a chunk ends there with a snapshot. 0: none.
    junction: usize,
    /// The prompt's `[IMG]` positions, and how many of the first lie in images before the resumed position.
    image_positions: Vec<usize>,
    skipped: usize,
    /// Images encoded or skipped so far, the one in the encoder, and the embedding rows of those encoded.
    encoded: usize,
    pub(super) encoding: Option<Encoding>,
    rows: Vec<bf16>,
    started: Instant,
}

impl Prefill {
    pub(super) fn new(seq: usize, request: GenerateRequest) -> Prefill {
        Prefill {
            seq,
            request,
            done: 0,
            begun: false,
            reserved: false,
            resume: None,
            cached: 0,
            first: None,
            kept: Kept::default(),
            junction: 0,
            image_positions: Vec::new(),
            skipped: 0,
            encoded: 0,
            encoding: None,
            rows: Vec::new(),
            started: Instant::now(),
        }
    }

    pub(super) fn left(&self) -> usize {
        let resumed = self.resume.as_ref().map_or(0, |(hit, _)| hit.snapshot.position);
        self.request.prompt.len() - self.done.max(resumed)
    }

    /// Checks the prompt, starts the sequence afresh and looks for an entry of the prefix cache to resume.
    pub(super) fn begin(&mut self, model: &mut Model, cache: &mut PrefixCache) -> Result<()> {
        let prompt = &self.request.prompt;
        if prompt.is_empty() || prompt.len() >= model.max_context() {
            return Err(Error::Request(format!(
                "the prompt has {} tokens; this server holds at most {} per sequence",
                prompt.len(),
                model.max_context()
            )));
        }
        let is_row = |t: &&u32| **t == Special::Img.id();
        let (tokens, rows) = (prompt.iter().filter(is_row).count(), self.request.images.iter().map(Pixels::rows));
        if tokens != rows.sum::<usize>() {
            return Err(Error::Request(format!(
                "the prompt has {tokens} [IMG] tokens, which its {} images do not fill",
                self.request.images.len()
            )));
        }
        model.reset(self.seq)?;
        self.image_positions = (0..prompt.len()).filter(|&i| prompt[i] == Special::Img.id()).collect();
        self.begun = true;
        if !cache.enabled() {
            return Ok(());
        }
        self.kept.images = prompt_images(&self.request.images, &self.image_positions);
        let junction = cache.junction(prompt, &self.kept.images);
        let hit = cache.lookup(prompt, &self.kept.images);
        let resumed = hit.as_ref().map_or(0, |hit| hit.snapshot.position);
        // Nearer a snapshot than that, running the tokens again costs about what a snapshot does.
        if junction >= resumed + MIN_TOKENS && junction < prompt.len() {
            self.junction = junction;
        }
        let Some(hit) = hit else { return Ok(()) };
        let mut present = 0;
        if let Rows::Device(pages) = &hit.rows {
            // The MTP layer writes the row of the snapshot's last position again, and the prompt's rows follow it:
            // the page of that row is copied, those before it are read where they are.
            let lent = &pages[..(hit.snapshot.position - 1) / PAGE_ROWS];
            model.lend(self.seq, &lent.iter().map(|page| page.index).collect::<Vec<_>>())?;
            self.kept.pages = lent.to_vec();
            present = lent.len() * PAGE_ROWS;
        }
        self.resume = Some((hit, present));
        Ok(())
    }

    /// Runs the next part (resumed cache rows, a piece of an image's encoding, or one prompt chunk); true when done.
    pub(super) fn advance(&mut self, model: &mut Model, cache: &PrefixCache, busy: bool) -> Result<bool> {
        let prompt = &self.request.prompt;
        if let Some((hit, present)) = &mut self.resume {
            let end = hit.snapshot.position;
            while *present < end {
                let rows = BLOCK_ROWS.min(end - *present);
                let block = *present / BLOCK_ROWS;
                match &hit.rows {
                    Rows::Host(blocks) => model.upload_rows(self.seq, *present, &blocks[block], rows)?,
                    Rows::Device(pages) => {
                        let page = &pages[*present / PAGE_ROWS];
                        match page.copy(block) {
                            Some(copy) => model.upload_rows(self.seq, *present, &copy, rows)?,
                            None => {
                                let mut data = vec![0u8; model.rows_bytes(rows)];
                                model.download_page(page.index, *present..*present + rows, &mut data)?;
                                model.upload_rows(self.seq, *present, &data, rows)?;
                            }
                        }
                    }
                }
                *present += rows;
                if busy && *present < end {
                    return Ok(false);
                }
            }
            let (hit, _) = self.resume.take().expect("the entry being resumed");
            model.resume(self.seq, &hit.snapshot)?;
            (self.done, self.cached) = (end, end);
            if let Rows::Host(blocks) = &hit.rows {
                // But for the block of the row the MTP layer writes again.
                self.kept.blocks = blocks[..(end - 1) / BLOCK_ROWS].to_vec();
            }
            self.kept.snapshots = hit.snapshots;
            self.kept.junctions = hit.junctions;
            // Images that end before the resumed position are in the cache rows already.
            for pixels in &self.request.images {
                let rows = self.skipped + pixels.rows();
                if rows == 0 || self.image_positions[rows - 1] >= end {
                    break;
                }
                self.skipped = rows;
                self.encoded += 1;
            }
            match prompt.get(end) {
                Some(&next) => model.catch_up(self.seq, next)?,
                None => {
                    self.first = Some(hit.snapshot);
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if let Some(pixels) = self.request.images.get(self.encoded) {
            let mut job = match self.encoding.take() {
                Some(job) => job,
                None => model.begin_image(pixels)?,
            };
            match model.advance_image(&mut job, busy)? {
                None => self.encoding = Some(job),
                Some(rows) => {
                    self.rows.extend(rows);
                    self.encoded += 1;
                }
            }
            if self.encoded == self.request.images.len() {
                let positions = self.image_positions[self.skipped..].to_vec();
                model.set_image_rows(self.seq, positions, std::mem::take(&mut self.rows))?;
            }
            return Ok(false);
        }
        // Long prompts leave snapshots along the way, and one at the junction.
        let junction = self.junction;
        let mut room = if busy { SHARED_PIECE } else { CHUNKS[0] };
        while room > 0 && self.done < prompt.len() {
            let last = self.kept.snapshots.last().map_or(0, |s| s.position);
            let limit = if self.done < junction { room.min(junction - self.done) } else { room };
            let keep = |end: usize| {
                cache.enabled() && end < prompt.len() && (end == junction || end >= last + SNAPSHOT_SPACING)
            };
            let (size, snapshot) = model.prefill_piece(self.seq, &prompt[self.done..], self.done, limit, keep)?;
            self.done += size;
            room -= size;
            if snapshot.is_some() && self.done == junction {
                self.kept.junctions.push(junction);
            }
            self.kept.snapshots.extend(snapshot.map(Arc::new));
        }
        Ok(self.done == prompt.len())
    }

    /// Picks the first token and runs the MTP pass over the last piece's hidden rows, which must happen before any
    /// other step. With `keep`, a snapshot after the prompt goes to the prefix cache with the request.
    pub(super) fn finish(
        self,
        model: &mut Model,
        alone: bool,
        keep: bool,
    ) -> std::result::Result<Running, Box<(GenerateRequest, Error)>> {
        let Self { seq, request, done, cached, first, kept, started, .. } = self;
        let room = model.max_context() - done;
        let max_tokens = request.max_tokens.unwrap_or(room).min(room);
        let sampler = Sampler::new(request.params.clone(), model.config().vocab, &request.prompt);
        let usage = Usage { prompt_tokens: done, cached_tokens: cached, ..Usage::default() };
        let mut out = Output { request, sampler, usage, max_tokens };
        let first = match first.as_ref().and_then(|snapshot| snapshot.logits.clone()) {
            Some(mut row) => Ok(out.sampler.sample(&mut row, out.allowed())),
            None => match out.sampler.plain_greedy().then(|| model.greedy_id()) {
                Some(Ok(id)) if out.takes(id) => Ok(id),
                Some(Err(e)) => Err(e),
                _ => model.logits(0).map(|mut row| out.sampler.sample(&mut row, out.allowed())),
            },
        };
        let token = match first {
            Ok(token) => token,
            Err(e) => return Err(Box::new((out.request, e))),
        };
        out.usage.prefill = started.elapsed();
        let decode_start = Instant::now();
        let mut running =
            Running { seq, out, token, position: done, decode_start, finished: None, kept, generated: Vec::new() };
        running.advance(token, 0);
        let keep = keep && done >= MIN_TOKENS;
        let mut mtp = || {
            if keep && running.kept.snapshots.last().is_none_or(|s| s.position < done) {
                running.kept.snapshots.push(Arc::new(model.snapshot(seq, true)?));
            }
            match running.finished {
                None if alone => model.draft(seq, token),
                // A request that ends at once is kept with the MTP layer's rows of its prompt.
                Some(_) if !keep => Ok(()),
                _ => model.catch_up(seq, token),
            }
        };
        if let Err(e) = mtp() {
            return Err(Box::new((running.out.request, e)));
        }
        Ok(running)
    }
}

/// A prompt's images for the prefix cache; `positions` are those of its `[IMG]` tokens.
fn prompt_images(images: &[Pixels], positions: &[usize]) -> Vec<Image> {
    let mut rows = 0;
    let image = |pixels: &Pixels| {
        let mut hash = blake3::Hasher::new();
        hash.update(&(pixels.ncols as u64).to_le_bytes());
        hash.update(&(pixels.nrows as u64).to_le_bytes());
        hash.update(bytemuck::cast_slice(&pixels.data));
        let start = positions.get(rows).copied().unwrap_or(usize::MAX);
        rows += pixels.rows();
        Image { start, hash: hash.finalize().into() }
    };
    images.iter().map(image).collect()
}
