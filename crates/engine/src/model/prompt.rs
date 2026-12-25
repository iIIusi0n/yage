//! Prompt steps: a sequence's tokens run in chunks, with or without the MTP layer following.

use nemochonk::forward::STATE_SLOTS;

use super::recipes::chunk;
use super::{Entry, Key, Kind, Model, Pending, Snapshot};
use crate::Result;

impl Model {
    /// Runs `tokens` at positions `position..` of sequence `seq`, in chunks, and returns the logits of the last token.
    pub fn forward(&mut self, seq: usize, tokens: &[u32], position: usize) -> Result<Vec<f32>> {
        self.queue_forward(seq, tokens, position)?;
        self.logits(0)
    }

    /// As [`Model::forward`], returning the target's greedy token instead of the logits.
    pub fn forward_greedy(&mut self, seq: usize, tokens: &[u32], position: usize) -> Result<u32> {
        self.queue_forward(seq, tokens, position)?;
        self.greedy_id()
    }

    fn queue_forward(&mut self, seq: usize, tokens: &[u32], mut position: usize) -> Result<()> {
        self.fit(seq, tokens.len(), position)?;
        let mut rest = tokens;
        while !rest.is_empty() {
            let size = chunk(rest.len());
            let (chunk, tail) = rest.split_at(size);
            self.launch_step(seq, chunk, position, false)?;
            position += size;
            rest = tail;
        }
        Ok(())
    }

    /// As [`Model::forward`] with the MTP layer following each chunk. The last chunk's pass waits for the token chosen
    /// from the returned logits: [`Model::draft`] or [`Model::catch_up`] before the next step of any sequence.
    pub fn prefill(&mut self, seq: usize, tokens: &[u32], position: usize) -> Result<Vec<f32>> {
        self.fit(seq, tokens.len(), position)?;
        let mut done = 0;
        while done < tokens.len() {
            done += self.prefill_piece(seq, &tokens[done..], position + done, usize::MAX, |_| false)?.0;
        }
        self.logits(0)
    }

    /// Runs one prompt chunk of at most `limit` tokens, for which the caller has reserved pages, and its MTP pass
    /// unless it is the last (the caller samples first). `keep` is asked, with the position the chunk ends at,
    /// whether to return a [`Snapshot`] there: it is taken before the MTP pass.
    pub(crate) fn prefill_piece(
        &mut self,
        seq: usize,
        rest: &[u32],
        position: usize,
        limit: usize,
        keep: impl FnOnce(usize) -> bool,
    ) -> Result<(usize, Option<Snapshot>)> {
        let size = chunk(rest.len().min(limit.max(1)));
        self.launch_step(seq, &rest[..size], position, false)?;
        let snapshot = if keep(position + size) { Some(self.snapshot(seq, false)?) } else { None };
        if let Some(&next) = rest.get(size) {
            self.catch_up(seq, next)?;
        }
        Ok((size, snapshot))
    }

    pub(super) fn launch_step(&mut self, seq: usize, tokens: &[u32], position: usize, tapped: bool) -> Result<Key> {
        let entries = [Entry { seq, token: tokens[0], position }];
        let key = (Kind::Step { tapped }, self.shape(&entries, tokens.len()));
        self.recipe(key)?;
        match self.image_ids(seq, tokens, position)? {
            Some(ids) => self.queue_target(&entries, &ids, "ids", key.1)?,
            None => self.queue_target(&entries, tokens, "ids", key.1)?,
        }
        self.set_sample_params(&[[0.0; 4]])?;
        self.launch(key, &[])?;
        let s = &mut self.sequences[seq];
        s.state = tokens.len().min(STATE_SLOTS) - 1;
        s.pending = Some(Pending { position, next: tokens[1..].to_vec(), row: 0 });
        Ok(key)
    }
}
