//! A request once its prompt has run: its output side and what it holds for the prefix cache.

use std::sync::Arc;
use std::time::Instant;

use tokenizer::Special;

use super::{Event, FinishReason, GenerateRequest, Usage};
use crate::prefix::{Block, Image, MIN_TOKENS, Page, PrefixCache};
use crate::{Model, Sampler, Snapshot};

/// A request's output side: sampling state, usage, and the checks that end it.
pub(super) struct Output {
    pub(super) request: GenerateRequest,
    pub(super) sampler: Sampler,
    pub(super) usage: Usage,
    pub(super) max_tokens: usize,
}

impl Output {
    pub(super) fn allowed(&self) -> impl Fn(u32) -> bool + use<> {
        let ignore_eos = self.request.ignore_eos;
        let eos = Special::Eos.id();
        move |t| !(ignore_eos && t == eos)
    }

    pub(super) fn masked_id(&self) -> Option<u32> {
        self.request.ignore_eos.then_some(Special::Eos.id())
    }

    /// Whether `token`, the device's greedy token, is the sampler's choice.
    pub(super) fn takes(&self, token: u32) -> bool {
        self.sampler.plain_greedy() && self.allowed()(token)
    }

    /// Records and sends a generated token; returns why the request ends, if it does.
    fn emit(&mut self, token: u32) -> Option<FinishReason> {
        self.sampler.accept(token);
        self.usage.completion_tokens += 1;
        if token == Special::Eos.id() || self.request.stop_token_ids.contains(&token) {
            return Some(FinishReason::Stop(Some(token)));
        }
        if !(self.request.sink)(Event::Token(token)) {
            return Some(FinishReason::Stop(None));
        }
        (self.usage.completion_tokens == self.max_tokens).then_some(FinishReason::Length)
    }

    pub(super) fn finish(mut self, reason: FinishReason, decode_start: Instant, log: fn(&str)) {
        self.usage.decode = decode_start.elapsed();
        let usage = self.usage;
        log(&format!(
            "request: {} prompt tokens ({} cached) in {:.2} s ({:.0} tok/s), {} generated, TG {:.1} tok/s, {reason:?}",
            usage.prompt_tokens,
            usage.cached_tokens,
            usage.prefill.as_secs_f64(),
            usage.prompt_tokens as f64 / usage.prefill.as_secs_f64().max(1e-9),
            usage.completion_tokens,
            usage.decode_rate(),
        ));
        (self.request.sink)(Event::Finished { reason, usage });
    }
}

/// What a request holds for the prefix cache.
#[derive(Default)]
pub(super) struct Kept {
    pub(super) images: Vec<Image>,
    /// The cache pages lent to its sequence: the first of the entry it resumed from.
    pub(super) pages: Vec<Arc<Page>>,
    /// Copies in host memory of the first blocks of its cache rows: those of the entry it resumed from there.
    pub(super) blocks: Vec<Block>,
    /// The snapshots of that entry up to where it resumed, then its own, ascending.
    pub(super) snapshots: Vec<Arc<Snapshot>>,
    /// The positions of those taken at junctions.
    pub(super) junctions: Vec<usize>,
}

pub(super) struct Running {
    pub(super) seq: usize,
    pub(super) out: Output,
    /// The token to run next (already sent) and its position.
    pub(super) token: u32,
    pub(super) position: usize,
    pub(super) decode_start: Instant,
    pub(super) finished: Option<FinishReason>,
    pub(super) kept: Kept,
    /// Every token sent, `token` last.
    pub(super) generated: Vec<u32>,
}

impl Running {
    pub(super) fn advance(&mut self, token: u32, by: usize) {
        self.position += by;
        self.token = token;
        self.generated.push(token);
        self.finished = self.out.emit(token);
    }

    /// Whether the tokens the target has run are worth keeping once the request ends.
    pub(super) fn keeps(&self, cache: &PrefixCache) -> bool {
        cache.enabled() && self.position >= MIN_TOKENS
    }

    /// Takes a snapshot where the request ended, right after its last target step; a failure only loses it.
    pub(super) fn keep_end(&mut self, model: &mut Model) {
        if self.kept.snapshots.last().is_none_or(|s| s.position < self.position)
            && let Ok(snapshot) = model.snapshot(self.seq, false)
            && snapshot.position == self.position
        {
            self.kept.snapshots.push(Arc::new(snapshot));
        }
    }
}
