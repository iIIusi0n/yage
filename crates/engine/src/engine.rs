//! The engine thread: owns the device and the model, admits requests in arrival order while it has free sequences,
//! and decodes every admitted one together, reporting tokens through each request's callback.

use std::path::PathBuf;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use nemochonk::StepShape;
use nemochonk::forward::PAGE_ROWS;
use nemochonk::image::Pixels;

use crate::{Error, Model, Preparing, Result, SamplingParams};

mod eviction;
mod prefill;
mod request;
mod scheduler;

use scheduler::Scheduler;

/// What a request receives.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The prompt is being processed. A sink that returns false withdraws the request.
    Progress,
    /// A generated token (stop tokens and EOS are not sent).
    Token(u32),
    Finished {
        reason: FinishReason,
        usage: Usage,
    },
    Error(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// EOS or a stop token (given), or the caller stopped it (a stop string).
    Stop(Option<u32>),
    /// `max_tokens`, or the context is full.
    Length,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    /// Prompt tokens resumed from the prefix cache instead of run.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    /// Time through selection of the first completion token.
    pub prefill: Duration,
    /// Elapsed time after prefill, including any MTP draft for the prompt.
    pub decode: Duration,
}

impl Usage {
    /// Generation rate after the first token, which is already included in prefill.
    pub fn decode_rate(&self) -> f64 {
        self.completion_tokens.saturating_sub(1) as f64 / self.decode.as_secs_f64().max(1e-9)
    }
}

/// The callback a request reports through; returning `false` ends the request, which finishes as `Stop(None)`.
pub type Sink = Box<dyn FnMut(Event) -> bool + Send>;

pub struct GenerateRequest {
    pub prompt: Vec<u32>,
    /// The prompt's images in order: each supplies the inputs at its `[IMG]` tokens.
    pub images: Vec<Pixels>,
    pub params: SamplingParams,
    /// Clamped to the context left after the prompt.
    pub max_tokens: Option<usize>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub sink: Sink,
}

impl std::fmt::Debug for GenerateRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenerateRequest").field("prompt", &self.prompt.len()).field("params", &self.params).finish()
    }
}

/// Handle to the engine thread. Dropping it lets queued requests finish, then stops the thread and frees the device.
#[derive(Debug)]
pub struct Engine {
    requests: Option<mpsc::Sender<GenerateRequest>>,
    thread: Option<thread::JoinHandle<()>>,
    max_context: usize,
    vocab: usize,
    vision: bool,
}

impl Drop for Engine {
    fn drop(&mut self) {
        drop(self.requests.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Engine {
    /// Loads the model on a new thread (minutes) and returns once it serves: `sequences` requests at once, each of up
    /// to `max_context` tokens. `draft_depth` is the MTP tokens drafted per step (`None`: the default; 0: none) and
    /// `prefix_cache` the bytes of host memory for prompt prefixes (0: none). `memory_utilization` limits
    /// the device memory allocated ([`hpu::Device::limit_memory`]). Call `yage_kernels::register()` first.
    pub fn start(
        model_dir: PathBuf,
        sequences: usize,
        max_context: usize,
        draft_depth: Option<usize>,
        prefix_cache: usize,
        memory_utilization: f64,
        log: fn(&str),
    ) -> Result<Engine> {
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(usize, usize, bool)>>();
        let (requests, queue) = mpsc::channel::<GenerateRequest>();
        let thread = thread::Builder::new()
            .name("engine".into())
            .spawn(move || {
                let started = Instant::now();
                let model = Model::load_within(&model_dir, sequences, max_context, memory_utilization, |b, n| {
                    if b % 10 == 0 || b == n {
                        log(&format!("loaded {b}/{n} blocks ({:.0} s)", started.elapsed().as_secs_f64()));
                    }
                })
                .and_then(|mut model| {
                    if let Some(depth) = draft_depth {
                        model.set_draft_depth(depth);
                    }
                    log(&format!(
                        "weights and caches {:.1} GB in {:.0} s ({} cache pages of {PAGE_ROWS} tokens); preparing \
                         recipes",
                        model.resident_bytes() as f64 / 1e9,
                        started.elapsed().as_secs_f64(),
                        model.free_pages(),
                    ));
                    let warm = Instant::now();
                    model.warm_up(|step| {
                        let Preparing { index, total, graph, shape, ready } = step;
                        let StepShape { sequences, window, context } = shape;
                        match ready {
                            None if index % 20 == 0 => log(&format!(
                                "recipe {} of {total}: {graph}, {sequences} x {window} tokens, context {context}",
                                index + 1
                            )),
                            Some(seconds) if seconds > 60.0 => log(&format!("  took {seconds:.0} s")),
                            _ => {}
                        }
                    })?;
                    model.warm_up_vision(|recipe, s| {
                        if s > 1.0 {
                            log(&format!("recipe {recipe}: {s:.1} s"));
                        }
                    })?;
                    model.finish_startup();
                    log(&format!("{} recipes ready in {:.2} s", model.recipe_count(), warm.elapsed().as_secs_f64()));
                    Ok(model)
                });
                let mut model = match model {
                    Ok(model) => {
                        let _ = ready_tx.send(Ok((model.max_context(), model.config().vocab, model.has_vision())));
                        model
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                log(&format!(
                    "ready in {:.0} s: {} sequences, {} drafts per step, prefix cache in free cache pages and {:.1} GB \
                     of host memory",
                    started.elapsed().as_secs_f64(),
                    model.sequences(),
                    model.draft_depth(),
                    prefix_cache as f64 / 1e9,
                ));
                Scheduler::new(&model, prefix_cache).run(&mut model, &queue, log);
            })
            .map_err(|e| Error::Request(format!("engine thread: {e}")))?;
        let (max_context, vocab, vision) = ready_rx.recv().map_err(|_| Error::Stopped)??;
        Ok(Engine { requests: Some(requests), thread: Some(thread), max_context, vocab, vision })
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn has_vision(&self) -> bool {
        self.vision
    }

    /// Whether the engine thread still serves requests.
    pub fn alive(&self) -> bool {
        self.thread.as_ref().is_some_and(|thread| !thread.is_finished())
    }

    /// Queues a request; its sink receives the events.
    pub fn submit(&self, request: GenerateRequest) -> Result<()> {
        self.requests.as_ref().ok_or(Error::Stopped)?.send(request).map_err(|_| Error::Stopped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rate_excludes_first_token() {
        let mut usage = Usage::default();
        assert_eq!(usage.decode_rate(), 0.0);
        usage.completion_tokens = 1;
        assert_eq!(usage.decode_rate(), 0.0);
        usage.completion_tokens = 101;
        usage.decode = Duration::from_millis(500);
        assert_eq!(usage.decode_rate(), 200.0);
    }
}
