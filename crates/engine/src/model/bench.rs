//! Timing and debugging entry points of [`Model`] for the examples: single steps timed on the device, steps of any
//! size, and raw reads and writes of device buffers. The server does not use them.

use super::recipes::batch_sizes;
use super::{Entry, Key, Kind, Model, Rebound, VERIFY_ID_STRIDE};
use crate::{Error, Result};

impl Model {
    /// Runs `tokens` of sequence `seq` as one step of any size: for checks against [`Model::forward`]'s chunking.
    pub fn forward_whole(&mut self, seq: usize, tokens: &[u32], position: usize) -> Result<Vec<f32>> {
        self.fit(seq, tokens.len(), position)?;
        self.launch_step(seq, tokens, position, false)?;
        self.logits(0)
    }

    /// Runs `tokens` of sequence 0 as one step with every activation tapped and returns the named tensors' bytes.
    pub fn probe(&mut self, tokens: &[u32], position: usize, names: &[String]) -> Result<Vec<Vec<u8>>> {
        self.fit(0, tokens.len(), position)?;
        let key = self.launch_step(0, tokens, position, true)?;
        let specs = self.recipes[&key].tensors();
        names
            .iter()
            .map(|name| {
                let spec = specs.iter().find(|s| &s.name == name);
                let spec = spec.ok_or_else(|| Error::Request(format!("no tensor {name}")))?;
                let mut bytes = vec![0u8; spec.bytes() as usize];
                self.transfer.download(&self.stream, &self.scratch[name], 0, &mut bytes)?;
                Ok(bytes)
            })
            .collect()
    }

    /// Device time of one step of `tokens` of sequence 0 at `position`, in ms: the mean over `reps` back-to-back
    /// launches (the sequence state is left modified). `verify` times the speculative step instead.
    pub fn time_step(&mut self, tokens: &[u32], position: usize, reps: u32, verify: bool) -> Result<f64> {
        self.fit(0, tokens.len(), position)?;
        let kind = if verify { Kind::Verify } else { Kind::Step { tapped: false } };
        let entries = [Entry { seq: 0, token: tokens[0], position }];
        let key = (kind, self.shape(&entries, tokens.len()));
        self.recipe(key)?;
        self.queue_target(&entries, tokens, if verify { "verify.ids" } else { "ids" }, key.1)?;
        let rows = if verify { tokens.len() } else { 1 };
        self.set_sample_params(&vec![[0.0; 4]; rows])?;
        self.time(key, &[], reps)
    }

    /// As [`Model::time_step`] for one decode step of `batch`; with `follow`, for the MTP pass after it instead.
    pub fn time_decode(&mut self, batch: &[Entry], reps: u32, follow: bool) -> Result<f64> {
        for e in batch {
            self.fit(e.seq, 1, e.position)?;
        }
        let size = batch_sizes(self.sequences()).find(|&b| b >= batch.len()).expect("a batch size");
        let mut entries = batch.to_vec();
        entries.resize(size, Entry { seq: self.pad(), token: 0, position: 0 });
        let tokens: Vec<u32> = entries.iter().map(|e| e.token).collect();
        if follow {
            let key = (Kind::Mtp { draft: false }, self.shape(&entries, 1));
            self.recipe(key)?;
            self.queue_seqs("mtp.seqs", &entries, key.1)?;
            self.transfer.upload_queued(&self.stream, bytemuck::cast_slice(&tokens), &self.scratch["mtp.ids"], 0)?;
            return self.time(key, &[("mtp.hidden", "final.hidden", 0)], reps);
        }
        let key = (Kind::Step { tapped: false }, self.shape(&entries, 1));
        self.recipe(key)?;
        self.queue_target(&entries, &tokens, "ids", key.1)?;
        self.set_sample_params(&vec![[0.0; 4]; size])?;
        self.time(key, &[], reps)
    }

    /// Device time of the first MTP pass after `rows` rows of sequence 0 at `position` (their cache pass, then the
    /// last row's draft), in ms, as [`Model::time_step`].
    pub fn time_draft(&mut self, rows: usize, position: usize, reps: u32) -> Result<f64> {
        self.fit(0, rows, position)?;
        let mut ms = 0.0;
        for (draft, rows, position) in [(false, rows - 1, position), (true, 1, position + rows - 1)] {
            if draft || rows > 0 {
                let entries = [Entry { seq: 0, token: 0, position }];
                let key = (Kind::Mtp { draft }, self.shape(&entries, rows));
                self.recipe(key)?;
                self.queue_seqs("mtp.seqs", &entries, key.1)?;
                ms += self.time(key, &[("mtp.hidden", "final.hidden", 0)], reps)?;
            }
        }
        Ok(ms)
    }

    /// One MTP pass with its head over every row of sequence `seq`'s last target step, `next` the token after it:
    /// `mtp.out` holds every row and row 1 of `verify.ids` the last row's draft. Serving runs only the last row
    /// through the layer; this is for checks against the emulator.
    pub fn draft_every_row(&mut self, seq: usize, next: u32) -> Result<()> {
        let pending = self.sequences.get_mut(seq).and_then(|s| s.pending.take());
        let pending = pending.ok_or_else(|| Error::Request(format!("no target step of sequence {seq} to follow")))?;
        let mut tokens = pending.next;
        tokens.push(next);
        self.fit(seq, tokens.len(), pending.position)?;
        let entries = [Entry { seq, token: 0, position: pending.position }];
        let key = (Kind::Mtp { draft: true }, self.shape(&entries, tokens.len()));
        self.recipe(key)?;
        self.queue_seqs("mtp.seqs", &entries, key.1)?;
        self.transfer.upload_queued(&self.stream, bytemuck::cast_slice(&tokens), &self.scratch["mtp.ids"], 0)?;
        let hidden = pending.row as u64 * 2 * self.cfg.dim as u64;
        let draft = 4 * VERIFY_ID_STRIDE as u64;
        self.launch(key, &[("mtp.hidden", "final.hidden", hidden), ("mtp.draft", "verify.ids", draft)])
    }

    /// The whole device buffer of a resident or step tensor (e.g. `b3.smqa.kv_cache`): for debugging.
    pub fn read(&mut self, name: &str) -> Result<Vec<u8>> {
        let buffer = self.resident.get(name).or_else(|| self.scratch.get(name));
        let buffer = buffer.ok_or_else(|| Error::Request(format!("no buffer {name}")))?;
        let mut bytes = vec![0u8; buffer.size() as usize];
        self.transfer.download(&self.stream, buffer, 0, &mut bytes)?;
        Ok(bytes)
    }

    /// Overwrites the start of a resident tensor or scratch buffer with `bytes`: for debugging.
    pub fn write(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        let buffer = self.resident.get(name).or_else(|| self.scratch.get(name));
        let buffer = buffer.ok_or_else(|| Error::Request(format!("no buffer {name}")))?;
        self.transfer.upload(&self.stream, bytes, buffer, 0)?;
        Ok(())
    }

    fn time(&self, key: Key, rebound: &Rebound<'_>, reps: u32) -> Result<f64> {
        let (start, end) = (hpu::Event::new(&self.device)?, hpu::Event::new(&self.device)?);
        start.record(&self.stream)?;
        for _ in 0..reps.max(1) {
            self.launch(key, rebound)?;
        }
        end.record(&self.stream)?;
        end.synchronize()?;
        Ok(hpu::Event::elapsed_ms(&start, &end)? / f64::from(reps.max(1)))
    }
}
