//! OpenAI-compatible HTTP endpoints (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`).
//!
//! Chat messages may hold images as `image_url` parts with a base64 `data:` URL; remote URLs are not fetched.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use engine::{Engine, Event, FinishReason, GenerateRequest, Pixels, SamplingParams, Usage};
use futures_util::Stream;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};
use tokenizer::{Special, Tekken, chat};
use tokio::sync::mpsc;

use crate::parser::{Delta, Message};
use crate::pipeline::Pipeline;

pub(crate) struct App {
    pub(crate) engine: Engine,
    pub(crate) tekken: Arc<Tekken>,
    pub(crate) model: String,
}

pub(crate) fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        // A million-token text prompt, a JSON array of token IDs or base64 images exceed Axum’s 2 MiB default.
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(app)
}

/// The end of a response.
struct Done {
    deltas: Vec<Delta>,
    message: Message,
    reason: &'static str,
    stop_reason: Value,
    usage: Usage,
}

/// What the engine callback hands to the HTTP side.
enum Output {
    Deltas(Vec<Delta>),
    Done(Box<Done>),
    Error(String),
}

async fn health(State(app): State<Arc<App>>) -> StatusCode {
    if app.engine.alive() { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE }
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": app.model, "object": "model", "created": now(), "owned_by": "yage",
            "root": app.model, "parent": null, "max_model_len": app.engine.max_context(),
        }],
    }))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = match status {
        StatusCode::BAD_REQUEST => "BadRequestError",
        StatusCode::SERVICE_UNAVAILABLE => "ServiceUnavailableError",
        _ => "InternalServerError",
    };
    let body =
        json!({"object": "error", "message": message.into(), "type": kind, "param": null, "code": status.as_u16()});
    (status, Json(body)).into_response()
}

fn bad(message: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, message)
}

fn sse_error(message: String) -> String {
    json!({"error": {"message": message, "type": "InternalServerError", "code": 500}}).to_string()
}

/// Sampling and stopping parameters common to both endpoints.
struct Common {
    params: SamplingParams,
    max_tokens: Option<usize>,
    stop: Vec<String>,
    stop_token_ids: Vec<u32>,
    ignore_eos: bool,
    stream: bool,
    include_usage: bool,
}

/// Field `key` of a request body: `None` when absent or null, a 400 naming `what` it must be when of another type.
fn field<T: DeserializeOwned>(body: &Value, key: &str, what: &str) -> Result<Option<T>, Response> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => T::deserialize(v).map(Some).map_err(|_| bad(format!("`{key}` must be {what}"))),
    }
}

fn common(body: &Value, default_max: Option<usize>) -> Result<Common, Response> {
    let number = |key: &str, default: f32| Ok::<f32, Response>(field(body, key, "a number")?.unwrap_or(default));
    let flag = |key: &str| Ok::<bool, Response>(field(body, key, "true or false")?.unwrap_or(false));
    let params = SamplingParams {
        temperature: number("temperature", 1.0)?,
        top_p: number("top_p", 1.0)?,
        top_k: field(body, "top_k", "an integer")?.unwrap_or(0),
        min_p: number("min_p", 0.0)?,
        presence_penalty: number("presence_penalty", 0.0)?,
        frequency_penalty: number("frequency_penalty", 0.0)?,
        repetition_penalty: number("repetition_penalty", 1.0)?,
        seed: field(body, "seed", "a non-negative integer")?,
    };
    if params.top_p <= 0.0 || params.top_p > 1.0 || params.temperature < 0.0 {
        return Err(bad("`top_p` must be in (0, 1] and `temperature` at least 0"));
    }
    if !(0.0..=1.0).contains(&params.min_p) || params.repetition_penalty <= 0.0 {
        return Err(bad("`min_p` must be in [0, 1] and `repetition_penalty` above 0"));
    }
    if field::<u64>(body, "n", "an integer")?.is_some_and(|n| n != 1) {
        return Err(bad("only `n` = 1 is supported"));
    }
    if body.get("logprobs").is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false))) {
        return Err(bad("`logprobs` is not supported"));
    }
    let mut max_tokens = default_max;
    for key in ["max_tokens", "max_completion_tokens"] {
        match field::<usize>(body, key, "a positive integer")? {
            Some(0) => return Err(bad(format!("`{key}` must be a positive integer"))),
            Some(n) => max_tokens = Some(n),
            None => {}
        }
    }
    let stop = match body.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        _ => field(body, "stop", "a string or a list of strings")?.unwrap_or_default(),
    };
    let include_usage = match body.get("stream_options") {
        None | Some(Value::Null) => false,
        Some(options) => field(options, "include_usage", "true or false")?.unwrap_or(false),
    };
    Ok(Common {
        params,
        max_tokens,
        stop,
        stop_token_ids: field(body, "stop_token_ids", "a list of token ids")?.unwrap_or_default(),
        ignore_eos: flag("ignore_eos")?,
        stream: flag("stream")?,
        include_usage,
    })
}

/// Refuses a prompt that leaves no room for an answer, before it waits in the queue.
fn check_length(tokens: usize, max_context: usize) -> Result<(), Response> {
    if tokens == 0 || tokens >= max_context {
        return Err(bad(format!("the prompt has {tokens} tokens; it must have 1 to {}", max_context - 1)));
    }
    Ok(())
}

/// Submits a request; the receiver yields its outputs.
fn submit(
    app: &App,
    prompt: Vec<u32>,
    images: Vec<Pixels>,
    c: &Common,
    chat: bool,
) -> Result<mpsc::UnboundedReceiver<Output>, Response> {
    check_length(prompt.len(), app.engine.max_context())?;
    let (tx, rx) = mpsc::unbounded_channel();
    let mut pipeline = Some(Pipeline::new(app.tekken.clone(), c.stop.clone(), chat));
    let sink = Box::new(move |event: Event| match event {
        Event::Progress => !tx.is_closed(),
        Event::Token(id) => {
            let Some(p) = pipeline.as_mut() else { return false };
            let (deltas, go_on) = p.token(id);
            (deltas.is_empty() || tx.send(Output::Deltas(deltas)).is_ok()) && go_on && !tx.is_closed()
        }
        Event::Finished { reason, usage } => {
            let Some(p) = pipeline.take() else { return false };
            let stop_reason = match (&p.stopped_by, reason) {
                (Some(s), _) => Value::String(s.clone()),
                (None, FinishReason::Stop(Some(t))) if t != Special::Eos.id() => json!(t),
                _ => Value::Null,
            };
            let (deltas, message) = p.finish();
            let reason = match reason {
                FinishReason::Length => "length",
                _ if !message.tool_calls.is_empty() => "tool_calls",
                FinishReason::Stop(_) => "stop",
            };
            tx.send(Output::Done(Box::new(Done { deltas, message, reason, stop_reason, usage }))).is_ok()
        }
        Event::Error(e) => tx.send(Output::Error(e)).is_ok(),
    });
    let request = GenerateRequest {
        prompt,
        images,
        params: c.params.clone(),
        max_tokens: c.max_tokens,
        stop_token_ids: c.stop_token_ids.clone(),
        ignore_eos: c.ignore_eos,
        sink,
    };
    app.engine.submit(request).map_err(|e| error(StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;
    Ok(rx)
}

/// Drains a non-streaming request channel to its final `Done` result or error response.
async fn collect_done(mut rx: mpsc::UnboundedReceiver<Output>) -> Result<Done, Response> {
    loop {
        match rx.recv().await {
            Some(Output::Deltas(_)) => {}
            Some(Output::Done(done)) => return Ok(*done),
            Some(Output::Error(e)) => return Err(error(StatusCode::INTERNAL_SERVER_ERROR, e)),
            None => return Err(error(StatusCode::INTERNAL_SERVER_ERROR, "the engine dropped the request")),
        }
    }
}

fn usage_json(usage: &Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
    })
}

fn random_id(prefix: &str) -> String {
    use rand::Rng;
    format!("{prefix}-{:032x}", rand::rng().random::<u128>())
}

/// The preprocessed pixels of an image part's URL: a `data:` URL holding a base64 image file.
fn image_pixels(url: &str) -> Result<Pixels, String> {
    let data = url.get(..5).filter(|scheme| scheme.eq_ignore_ascii_case("data:")).map(|_| &url[5..]);
    let Some((media, data)) = data.and_then(|d| d.split_once(',')) else {
        return Err("image_url must be a base64 data: URL; remote images are not fetched".into());
    };
    if !media.to_ascii_lowercase().ends_with(";base64") {
        return Err("image_url must hold base64 data (data:image/png;base64,...)".into());
    }
    let lenient = base64::engine::GeneralPurposeConfig::new()
        .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent);
    let data: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = base64::engine::GeneralPurpose::new(&base64::alphabet::STANDARD, lenient)
        .decode(data)
        .map_err(|e| format!("image_url: invalid base64 ({e})"))?;
    engine::image::load(&bytes).map_err(|e| e.to_string())
}

/// A chat request's prompt tokens and its images in prompt order.
fn encode_chat(app: &App, request: &chat::Request) -> tokenizer::Result<(Vec<u32>, Vec<Pixels>)> {
    let images = std::cell::RefCell::new(Vec::new());
    let image = |url: &str| {
        if !app.engine.has_vision() {
            return Err(tokenizer::Error::Request("this model takes no images".into()));
        }
        let pixels = image_pixels(url).map_err(tokenizer::Error::Request)?;
        let tokens = pixels.tokens();
        images.borrow_mut().push(pixels);
        Ok(tokens)
    };
    let prompt = chat::encode(&app.tekken, request, &image)?;
    Ok((prompt, images.into_inner()))
}

async fn chat_completions(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let mut request = match chat::Request::from_openai(&body) {
        Ok(r) => r,
        Err(e) => return bad(e.to_string()),
    };
    if body.get("continue_final_message").and_then(Value::as_bool).unwrap_or(false) {
        match request.messages.last_mut() {
            Some(chat::Message::Assistant { prefix, .. }) => *prefix = true,
            _ => return bad("continue_final_message needs a final assistant message"),
        }
    }
    // Decoding and resizing images takes a while: let the runtime move other tasks off this thread.
    let (prompt, images) = match tokio::task::block_in_place(|| encode_chat(&app, &request)) {
        Ok(p) => p,
        Err(e) => return bad(e.to_string()),
    };
    let c = match common(&body, None) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let mut rx = match submit(&app, prompt, images, &c, true) {
        Ok(rx) => rx,
        Err(r) => return r,
    };
    let (id, created, model) = (random_id("chatcmpl"), now(), app.model.clone());
    if c.stream {
        let include_usage = c.include_usage;
        let stream = async_stream(move |yield_| async move {
            let chunk = |delta: Value, finish: Value, stop_reason: Value| {
                json!({
                    "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish,
                                 "stop_reason": stop_reason}],
                })
            };
            yield_(chunk(json!({"role": "assistant", "content": ""}), Value::Null, Value::Null).to_string());
            while let Some(output) = rx.recv().await {
                match output {
                    Output::Deltas(deltas) => {
                        for d in deltas {
                            yield_(chunk(delta_json(&d), Value::Null, Value::Null).to_string());
                        }
                    }
                    Output::Done(done) => {
                        let Done { deltas, reason, stop_reason, usage, .. } = *done;
                        for d in deltas {
                            yield_(chunk(delta_json(&d), Value::Null, Value::Null).to_string());
                        }
                        yield_(chunk(json!({}), json!(reason), stop_reason).to_string());
                        if include_usage {
                            let u = json!({"id": id, "object": "chat.completion.chunk", "created": created,
                                           "model": model, "choices": [], "usage": usage_json(&usage)});
                            yield_(u.to_string());
                        }
                        break;
                    }
                    Output::Error(e) => {
                        yield_(sse_error(e));
                        break;
                    }
                }
            }
            yield_("[DONE]".to_string());
        });
        return Sse::new(stream).into_response();
    }
    let Done { message, reason, stop_reason, usage, .. } = match collect_done(rx).await {
        Ok(done) => done,
        Err(r) => return r,
    };
    let tool_calls: Vec<Value> = message
        .tool_calls
        .iter()
        .map(|t| json!({"id": t.id, "type": "function", "function": {"name": t.name, "arguments": t.arguments}}))
        .collect();
    let body = json!({
        "id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": message.content, "reasoning": message.reasoning,
                        "tool_calls": tool_calls},
            "logprobs": null, "finish_reason": reason, "stop_reason": stop_reason,
        }],
        "usage": usage_json(&usage),
    });
    Json(body).into_response()
}

fn delta_json(d: &Delta) -> Value {
    match d {
        Delta::Reasoning(t) => json!({"reasoning": t}),
        Delta::Content(t) => json!({"content": t}),
        Delta::ToolCall { index, id, name } => json!({"tool_calls": [{
            "index": index, "id": id, "type": "function", "function": {"name": name, "arguments": ""},
        }]}),
        Delta::ToolArgs { index, text } => json!({"tool_calls": [{"index": index, "function": {"arguments": text}}]}),
    }
}

async fn completions(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let prompt: Vec<u32> = match body.get("prompt") {
        Some(Value::String(s)) => {
            let mut ids = vec![Special::Bos.id()];
            if let Err(e) = tokio::task::block_in_place(|| app.tekken.encode_into(s, &mut ids)) {
                return bad(e.to_string());
            }
            ids
        }
        Some(Value::Array(a)) if a.iter().all(Value::is_u64) => {
            a.iter().filter_map(Value::as_u64).map(|t| t as u32).collect()
        }
        _ => return bad("`prompt` must be a string or a list of token ids"),
    };
    if prompt.iter().any(|&t| t as usize >= app.tekken.vocab_size()) {
        return bad("prompt token id out of range");
    }
    if prompt.contains(&Special::Img.id()) {
        return bad("[IMG] tokens stand for an image's rows: send the image in a chat request");
    }
    // OpenAI's default for completions is 16 tokens.
    let c = match common(&body, Some(16)) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let mut rx = match submit(&app, prompt, Vec::new(), &c, false) {
        Ok(rx) => rx,
        Err(r) => return r,
    };
    let (id, created, model) = (random_id("cmpl"), now(), app.model.clone());
    let chunk = move |text: &str, finish: Value, usage: Option<Value>| {
        let mut v = json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}],
        });
        if let Some(u) = usage {
            v.as_object_mut().map(|o: &mut Map<String, Value>| o.insert("usage".into(), u));
        }
        v
    };
    let text_of = |deltas: &[Delta]| {
        deltas.iter().map(|d| if let Delta::Content(t) = d { t.as_str() } else { "" }).collect::<String>()
    };
    if c.stream {
        let include_usage = c.include_usage;
        let stream = async_stream(move |yield_| async move {
            while let Some(output) = rx.recv().await {
                match output {
                    Output::Deltas(d) => yield_(chunk(&text_of(&d), Value::Null, None).to_string()),
                    Output::Done(done) => {
                        let Done { deltas, reason, usage, .. } = *done;
                        yield_(
                            chunk(&text_of(&deltas), json!(reason), include_usage.then(|| usage_json(&usage)))
                                .to_string(),
                        );
                        break;
                    }
                    Output::Error(e) => {
                        yield_(sse_error(e));
                        break;
                    }
                }
            }
            yield_("[DONE]".to_string());
        });
        return Sse::new(stream).into_response();
    }
    let Done { message, reason, usage, .. } = match collect_done(rx).await {
        Ok(done) => done,
        Err(r) => return r,
    };
    let text = message.content.unwrap_or_default();
    Json(chunk(&text, json!(reason), Some(usage_json(&usage)))).into_response()
}

/// An SSE stream from a producer that yields `data:` payloads in order. The producer is dropped when the client
/// closes the stream, and with it the request's channel: the engine then ends the request.
fn async_stream<F, Fut>(produce: F) -> impl Stream<Item = Result<SseEvent, Infallible>>
where
    F: FnOnce(Box<dyn Fn(String) + Send + Sync>) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    use futures_util::StreamExt;
    let (tx, rx) = mpsc::unbounded_channel::<String>();
    let client = tx.clone();
    let producer = produce(Box::new(move |data| drop(tx.send(data))));
    tokio::spawn(async move {
        tokio::select! {
            () = producer => {}
            () = client.closed() => {}
        }
    });
    tokio_stream::wrappers::UnboundedReceiverStream::new(rx).map(|data| Ok(SseEvent::default().data(data)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_urls() {
        // A 1 x 1 PNG.
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
        let pixels = image_pixels(&format!("data:image/png;base64,{png}")).unwrap();
        assert_eq!((pixels.ncols, pixels.nrows), (1, 1));
        assert_eq!(pixels.tokens(), [Special::Img.id(), Special::ImgEnd.id()]);
        // Unpadded and wrapped base64 decodes too.
        let wrapped = format!("DATA:image/png;BASE64,{}\n{}", &png[..40], png[40..].trim_end_matches('='));
        assert_eq!(image_pixels(&wrapped).unwrap().data, pixels.data);
        assert!(image_pixels("https://example.com/cat.png").unwrap_err().contains("data: URL"));
        assert!(image_pixels("data:image/png,raw").unwrap_err().contains("base64"));
        assert!(image_pixels("data:image/png;base64,!!!!").unwrap_err().contains("invalid base64"));
        assert!(image_pixels("data:image/png;base64,aGVsbG8=").is_err());
    }

    #[test]
    fn prompt_lengths() {
        assert!(check_length(1, 1024).is_ok() && check_length(1023, 1024).is_ok());
        for tokens in [0, 1024, 5000] {
            assert_eq!(check_length(tokens, 1024).unwrap_err().status(), StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn parameters() {
        let c = common(&json!({"temperature": 0, "max_tokens": 5, "stop": "x", "stream": true}), None).ok().unwrap();
        assert_eq!((c.params.temperature, c.max_tokens, c.stream), (0.0, Some(5), true));
        assert_eq!(c.stop, ["x"]);
        let c = common(&json!({"max_completion_tokens": 7, "stop": ["a", "b"], "seed": null}), Some(3)).ok().unwrap();
        assert_eq!((c.max_tokens, c.stop.len(), c.params.seed), (Some(7), 2, None));
        assert_eq!(common(&json!({}), Some(3)).ok().unwrap().max_tokens, Some(3));
        for body in [
            json!({"max_tokens": 0}),
            json!({"max_tokens": "100"}),
            json!({"temperature": "hot"}),
            json!({"top_p": 0}),
            json!({"stop": [1]}),
            json!({"stream": "yes"}),
            json!({"stop_token_ids": "2"}),
            json!({"n": 2}),
            json!({"logprobs": true}),
        ] {
            let status = common(&body, None).err().map(|r| r.status());
            assert_eq!(status, Some(StatusCode::BAD_REQUEST), "{body}");
        }
    }
}
