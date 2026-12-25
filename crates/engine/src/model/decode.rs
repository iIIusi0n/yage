//! Decode steps of a batch, speculative steps of one sequence, and the MTP layer's passes after them.

use nemochonk::forward::VERIFY_ID_STRIDE;

use super::recipes::batch_sizes;
use super::state::staging;
use super::{Entry, Kind, MTP_OUT_B, Model, Pending};
use crate::{Error, Result};

impl Model {
    /// One step of one token for each entry's sequence (each at most once), padded to a power of two. Returns the
    /// target's greedy token after each entry. Follow it with [`Model::follow`], or [`Model::draft`] for one alone.
    pub fn decode(&mut self, batch: &[Entry]) -> Result<Vec<u32>> {
        let size = self.launch_decode(batch)?;
        let mut greedy = self.download_ids("final.ids", size)?;
        greedy.truncate(batch.len());
        Ok(greedy)
    }

    /// As [`Model::decode`], downloading only the requested `sampled` logits rows (and `final.ids` when `need_greedy`)
    /// in a single stream synchronization.
    pub(crate) fn decode_with_logits(
        &mut self,
        batch: &[Entry],
        sampled: &[usize],
        need_greedy: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let _size = self.launch_decode(batch)?;
        let vocab = self.cfg.vocab;
        let row_bytes = (vocab * 4) as u64;
        if !need_greedy && sampled.len() == batch.len() {
            let mut logits = vec![0f32; vocab * sampled.len()];
            self.transfer.download(&self.stream, &self.scratch["final.logits"], 0, bytemuck::cast_slice_mut(&mut logits))?;
            return Ok((Vec::new(), logits));
        }
        let ids_words = if need_greedy { batch.len() } else { 0 };
        let ids_bytes = (4 * ids_words) as u64;
        let mut parts = Vec::with_capacity(usize::from(need_greedy) + sampled.len());
        if need_greedy {
            parts.push((&self.scratch["final.ids"], 0u64, ids_bytes));
        }
        let logits_buf = &self.scratch["final.logits"];
        for &row in sampled {
            parts.push((logits_buf, row as u64 * row_bytes, row_bytes));
        }
        let mut raw = vec![0u32; ids_words + sampled.len() * vocab];
        staging(&mut self.staging, &self.device)?.download(&self.stream, &parts, bytemuck::cast_slice_mut(&mut raw))?;
        let logits = bytemuck::cast_slice::<u32, f32>(&raw[ids_words..]).to_vec();
        raw.truncate(ids_words);
        Ok((raw, logits))
    }

    fn launch_decode(&mut self, batch: &[Entry]) -> Result<usize> {
        if batch.is_empty() || batch.len() > self.sequences() {
            return Err(Error::Request(format!("a decode step of {} sequences", batch.len())));
        }
        for (i, e) in batch.iter().enumerate() {
            self.fit(e.seq, 1, e.position)?;
            if batch[..i].iter().any(|o| o.seq == e.seq) {
                return Err(Error::Request(format!("sequence {} twice in a decode step", e.seq)));
            }
        }
        let pad = Entry { seq: self.pad(), token: 0, position: 0 };
        let size = batch_sizes(self.sequences()).find(|&b| b >= batch.len()).expect("a batch size");
        let mut entries = batch.to_vec();
        entries.resize(size, pad);
        let tokens: Vec<u32> = entries.iter().map(|e| e.token).collect();
        let key = (Kind::Step { tapped: false }, self.shape(&entries, 1));
        self.recipe(key)?;
        self.queue_target(&entries, &tokens, "ids", key.1)?;
        if self.live != batch.len() {
            let live = self.resident.get("live").expect("loaded with the blocks");
            self.transfer.upload_queued(&self.stream, bytemuck::bytes_of(&(batch.len() as i32)), live, 0)?;
            self.live = batch.len();
        }
        self.launch(key, &[])?;
        for (i, e) in batch.iter().enumerate() {
            self.sequences[e.seq].state = 0;
            self.sequences[e.seq].pending = Some(Pending { position: e.position, next: Vec::new(), row: i });
        }
        self.decoded = entries;
        Ok(size)
    }

    /// Brings the MTP layer's caches up to date after [`Model::decode`] with `next[i]`, the token chosen after entry
    /// `i` (any token for a sequence that ended). Without speculation it does nothing.
    pub fn follow(&mut self, next: &[u32]) -> Result<()> {
        if self.depth == 0 {
            return Ok(());
        }
        let entries = std::mem::take(&mut self.decoded);
        if next.len() > entries.len() || entries.get(next.len()).is_some_and(|e| e.seq != self.pad()) {
            return Err(Error::Request("follow: one token per entry of the last decode step".into()));
        }
        for (i, e) in entries.iter().take(next.len()).enumerate() {
            if !self.sequences[e.seq].pending.as_ref().is_some_and(|p| p.row == i && p.next.is_empty()) {
                return Err(Error::Request(format!("follow: sequence {} has run since the decode step", e.seq)));
            }
            self.sequences[e.seq].pending = None;
        }
        let mut ids: Vec<u32> = next.to_vec();
        ids.resize(entries.len(), 0);
        let key = (Kind::Mtp { draft: false }, self.shape(&entries, 1));
        self.recipe(key)?;
        self.queue_seqs("mtp.seqs", &entries, key.1)?;
        self.transfer.upload_queued(&self.stream, bytemuck::cast_slice(&ids), &self.scratch["mtp.ids"], 0)?;
        self.launch(key, &[("mtp.hidden", "final.hidden", 0)])
    }

    /// As [`Model::follow`] for sequence `seq`'s rows of the last target step, with `next` the token chosen after them.
    pub fn catch_up(&mut self, seq: usize, next: u32) -> Result<()> {
        if self.depth == 0 {
            return Ok(());
        }
        self.mtp_passes(seq, next, 1, false).map(drop)
    }

    /// Queues the MTP passes after a target step of sequence `seq`, with `next` the token chosen after it, leaving
    /// [`Model::draft_depth`] drafts on the device for [`Model::verify`]. Without speculation it does nothing.
    pub fn draft(&mut self, seq: usize, next: u32) -> Result<()> {
        match self.draft_depth() {
            0 => Ok(()),
            depth => {
                if self.draft_passes(seq, next, depth)? == depth {
                    self.drafted = Some(seq);
                }
                Ok(())
            }
        }
    }

    /// Whether `verify.ids` holds drafts for sequence `seq` ([`Model::draft`] ran after its last step).
    pub fn has_drafts(&self, seq: usize) -> bool {
        self.drafted == Some(seq)
    }

    pub fn has_pending(&self, seq: usize) -> bool {
        self.sequences.get(seq).is_some_and(|s| s.pending.is_some())
    }

    /// One speculative step of sequence `seq` at `position` (after [`Model::draft`]): the target on `token` and the
    /// drafts. Returns the drafts and the target's greedy token after each of the `depth + 1` tokens.
    pub fn verify(&mut self, seq: usize, token: u32, position: usize) -> Result<(Vec<u32>, Vec<u32>)> {
        let tokens = self.launch_verify(seq, token, position)?;
        let mut greedy = vec![0u32; tokens];
        let mut ids = vec![0u32; tokens * VERIFY_ID_STRIDE];
        self.transfer.download_pair(
            &self.stream,
            &self.scratch["final.ids"],
            bytemuck::cast_slice_mut(&mut greedy),
            &self.scratch["verify.ids"],
            bytemuck::cast_slice_mut(&mut ids),
        )?;
        let drafts = ids.into_iter().step_by(VERIFY_ID_STRIDE).skip(1).collect();
        Ok((drafts, greedy))
    }

    /// As [`Model::verify`] for sampled decoding: downloads `verify.ids` and all `depth + 1` logits rows in one
    /// stream synchronization.
    pub(crate) fn verify_sampled(&mut self, seq: usize, token: u32, position: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let tokens = self.launch_verify(seq, token, position)?;
        let mut ids = vec![0u32; tokens * VERIFY_ID_STRIDE];
        let mut logits = vec![0f32; tokens * self.cfg.vocab];
        self.transfer.download_pair(
            &self.stream,
            &self.scratch["verify.ids"],
            bytemuck::cast_slice_mut(&mut ids),
            &self.scratch["final.logits"],
            bytemuck::cast_slice_mut(&mut logits),
        )?;
        let drafts = ids.into_iter().step_by(VERIFY_ID_STRIDE).skip(1).collect();
        Ok((drafts, logits))
    }

    fn launch_verify(&mut self, seq: usize, token: u32, position: usize) -> Result<usize> {
        let tokens = self.draft_depth() + 1;
        self.fit(seq, tokens, position)?;
        if self.drafted != Some(seq) {
            return Err(Error::Request(format!("verify: no drafts for sequence {seq}")));
        }
        let entries = [Entry { seq, token, position }];
        let key = (Kind::Verify, self.shape(&entries, tokens));
        self.recipe(key)?;
        self.queue_target(&entries, &[token], "verify.ids", key.1)?;
        self.launch(key, &[])?;
        self.sequences[seq].state = tokens - 1;
        Ok(tokens)
    }

    /// Ends a [`Model::verify`] step at `position` that kept `drafts[..accepted]`, then drafts after `next`, the token
    /// chosen after them ([`Model::catch_up`] instead without `draft`).
    pub fn accept(
        &mut self,
        seq: usize,
        position: usize,
        drafts: &[u32],
        accepted: usize,
        next: u32,
        draft: bool,
    ) -> Result<()> {
        self.settle(seq, position, drafts, accepted);
        if draft { self.draft(seq, next) } else { self.catch_up(seq, next) }
    }

    /// As [`Model::accept`] without the MTP pass, which the caller runs.
    pub(crate) fn settle(&mut self, seq: usize, position: usize, drafts: &[u32], accepted: usize) {
        self.sequences[seq].state = accepted;
        self.sequences[seq].pending = Some(Pending { position, next: drafts[..accepted].to_vec(), row: 0 });
    }

    /// Queues `passes` MTP passes of sequence `seq` after `next`; draft `k` lands in row `k` of `verify.ids`. Returns
    /// the passes queued: fewer when the drafts would pass the context or the cache pages left.
    pub fn draft_passes(&mut self, seq: usize, next: u32, passes: usize) -> Result<usize> {
        self.mtp_passes(seq, next, passes, true)
    }

    /// The first pass stores every row's keys in the MTP layer's caches, its only state, and runs just the last row
    /// through the layer: the other rows' outputs are never read.
    fn mtp_passes(&mut self, seq: usize, next: u32, passes: usize, with_head: bool) -> Result<usize> {
        let pending = self.sequences.get_mut(seq).and_then(|s| s.pending.take());
        let Pending { mut position, next: mut tokens, row } =
            pending.ok_or_else(|| Error::Request(format!("draft: no target step of sequence {seq} to follow")))?;
        tokens.push(next);
        self.drafted = None;
        let row_bytes = 2 * self.cfg.dim as u64;
        let rows = tokens.len();
        self.fit(seq, rows, position)?;
        if rows > 1 || !with_head {
            // When drafting after a verify step (rows <= depth + 1), pass 0 already stores the last row (`next`)
            // into the MTP caches, so only catch up the earlier accepted rows (1..=depth, all in serving_keys).
            // After a prompt chunk (rows in CHUNKS), keep `rows` so we reuse the chunk's warmed-up follow recipe.
            let follow_rows = if with_head && rows <= self.depth + 1 { rows - 1 } else { rows };
            let entries = [Entry { seq, token: 0, position }];
            let key = (Kind::Mtp { draft: false }, self.shape(&entries, follow_rows));
            self.recipe(key)?;
            self.queue_seqs("mtp.seqs", &entries, key.1)?;
            self.transfer.upload_queued(
                &self.stream,
                bytemuck::cast_slice(&tokens[..follow_rows]),
                &self.scratch["mtp.ids"],
                0,
            )?;
            self.launch(key, &[("mtp.hidden", "final.hidden", row as u64 * row_bytes)])?;
        }
        if !with_head {
            return Ok(1);
        }
        position += rows - 1;
        for pass in 0..passes {
            // Drafts past the context, or past the cache pages left, are never verified.
            if pass > 0 && (position + 1 > self.max_context() || self.reserve(seq, position + 1).is_err()) {
                return Ok(pass);
            }
            self.fit(seq, 1, position)?;
            let entries = [Entry { seq, token: 0, position }];
            let key = (Kind::Mtp { draft: true }, self.shape(&entries, 1));
            self.recipe(key)?;
            self.queue_seqs("mtp.seqs", &entries, key.1)?;
            // Outputs alternate between two buffers; a pass reads the previous one's row.
            let (out, previous) = if pass % 2 == 0 { ("mtp.out", MTP_OUT_B) } else { (MTP_OUT_B, "mtp.out") };
            let draft = (pass as u64 + 1) * 4 * VERIFY_ID_STRIDE as u64;
            let (hidden, ids) = if pass == 0 {
                self.transfer.upload_queued(&self.stream, bytemuck::bytes_of(&next), &self.scratch["mtp.ids"], 0)?;
                (("mtp.hidden", "final.hidden", (row + rows - 1) as u64 * row_bytes), ("mtp.ids", "mtp.ids", 0))
            } else {
                (("mtp.hidden", previous, 0), ("mtp.ids", "verify.ids", draft - 4 * VERIFY_ID_STRIDE as u64))
            };
            self.launch(key, &[hidden, ids, ("mtp.out", out, 0), ("mtp.draft", "verify.ids", draft)])?;
            position += 1;
        }
        Ok(passes)
    }

    fn download_ids(&mut self, buffer: &str, count: usize) -> Result<Vec<u32>> {
        let mut bytes = vec![0u8; 4 * count];
        self.transfer.download(&self.stream, &self.scratch[buffer], 0, &mut bytes)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}
