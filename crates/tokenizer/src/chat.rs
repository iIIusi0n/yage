//! The mistral v15 chat format: OpenAI-style messages to prompt tokens, as mistral-common's
//! `ChatCompletionRequest.from_openai` → `InstructRequestNormalizerV15` → `InstructTokenizerV15` do it
//! (`docs/nemochonk/notes/mtp_tokenizer_api.md` B.3).
//!
//! ```text
//! <s> [SYSTEM_PROMPT]…[/SYSTEM_PROMPT] [AVAILABLE_TOOLS][…][/AVAILABLE_TOOLS] [MODEL_SETTINGS]{…}[/MODEL_SETTINGS]
//! [INST]…[/INST] [THINK]…[/THINK]answer</s> [INST]…[/INST] [TOOL_CALLS]name[ARGS]{…}</s> [TOOL_RESULTS]…[/TOOL_RESULTS]
//! ```

use serde_json::{Map, Value, json};

use crate::tekken::{Special, Tekken};
use crate::{Error, Result, pyjson};

/// A piece of message content.
#[derive(Clone, Debug, PartialEq)]
pub enum Chunk {
    Text(String),
    /// Reasoning: `[THINK]text[/THINK]` (no closing token when `closed` is false).
    Think {
        text: String,
        closed: bool,
    },
    /// An image by URL; its tokens come from the caller's image function.
    Image(String),
}

/// Message content as mistral-common holds it: a plain string, or chunks.
#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    Text(String),
    Chunks(Vec<Chunk>),
}

impl Content {
    fn is_empty(&self) -> bool {
        match self {
            Content::Text(s) => s.is_empty(),
            Content::Chunks(c) => c.is_empty(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON text, as OpenAI sends it.
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    System(Content),
    User(Content),
    Assistant {
        content: Option<Content>,
        tool_calls: Vec<ToolCall>,
        /// A final assistant message the model continues: no EOS, trailing spaces stripped.
        prefix: bool,
    },
    Tool {
        content: Content,
        tool_call_id: String,
    },
}

/// A chat request: messages, tool definitions and the model settings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Request {
    pub messages: Vec<Message>,
    /// Tool definitions as `{"type": "function", "function": {"name", "description", "parameters"}}`.
    pub tools: Vec<Value>,
    /// `low`, `high` or `max`; `None` means the default, `high`.
    pub reasoning_effort: Option<String>,
    /// From `response_format`: a JSON schema the answer must follow.
    pub json_schema: Option<Value>,
}

pub const REASONING_EFFORTS: [&str; 3] = ["low", "high", "max"];
pub const DEFAULT_REASONING_EFFORT: &str = "high";

impl Request {
    /// The request from OpenAI chat-completion fields: `messages`, `tools`, `reasoning_effort`, `response_format`.
    pub fn from_openai(body: &Value) -> Result<Request> {
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Request("`messages` must be a list".into()))?
            .iter()
            .map(message_from_openai)
            .collect::<Result<Vec<_>>>()?;
        let tools = match body.get("tools") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(tools)) => tools.iter().map(tool_from_openai).collect::<Result<_>>()?,
            Some(_) => return Err(Error::Request("`tools` must be a list".into())),
        };
        let reasoning_effort = match body.get("reasoning_effort") {
            None | Some(Value::Null) => None,
            Some(Value::String(e)) if REASONING_EFFORTS.contains(&e.as_str()) => Some(e.clone()),
            Some(e) => {
                return Err(Error::Request(format!("reasoning_effort {e} is not one of {REASONING_EFFORTS:?}")));
            }
        };
        let json_schema = match body.get("response_format") {
            None | Some(Value::Null) => None,
            Some(format) => match format.get("type").and_then(Value::as_str) {
                Some("text") => None,
                Some("json_object") => Some(json!({"anyOf": [{"type": "object"}, {"type": "array"}]})),
                Some("json_schema") => Some(
                    format
                        .pointer("/json_schema/schema")
                        .cloned()
                        .ok_or_else(|| Error::Request("response_format.json_schema.schema is missing".into()))?,
                ),
                _ => return Err(Error::Request(format!("unsupported response_format {format}"))),
            },
        };
        Ok(Request { messages, tools, reasoning_effort, json_schema })
    }
}

fn content_from_openai(content: Option<&Value>) -> Result<Option<Content>> {
    match content {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(Content::Text(s.clone()))),
        Some(Value::Array(parts)) => {
            let chunks = parts
                .iter()
                .map(|part| match part.get("type").and_then(Value::as_str) {
                    Some("text") => Ok(Chunk::Text(str_field(part, "text")?)),
                    Some("thinking") => Ok(Chunk::Think {
                        text: str_field(part, "thinking")?,
                        closed: part.get("closed").and_then(Value::as_bool).unwrap_or(true),
                    }),
                    Some("image_url") => {
                        let url = part.pointer("/image_url/url").or_else(|| part.get("image_url"));
                        match url.and_then(Value::as_str) {
                            Some(url) => Ok(Chunk::Image(url.to_string())),
                            None => Err(Error::Request("image_url needs a url".into())),
                        }
                    }
                    other => Err(Error::Request(format!("unsupported content part type {other:?}"))),
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Some(Content::Chunks(chunks)))
        }
        Some(other) => Err(Error::Request(format!("content must be a string or a list, got {other}"))),
    }
}

fn str_field(v: &Value, key: &str) -> Result<String> {
    v.get(key).and_then(Value::as_str).map(str::to_string).ok_or_else(|| Error::Request(format!("`{key}` is missing")))
}

fn message_from_openai(m: &Value) -> Result<Message> {
    let role = m.get("role").and_then(Value::as_str).ok_or_else(|| Error::Request("message without role".into()))?;
    let content = content_from_openai(m.get("content"))?;
    let required =
        |content: Option<Content>| content.ok_or_else(|| Error::Request(format!("{role} message needs content")));
    match role {
        "system" | "developer" => Ok(Message::System(required(content)?)),
        "user" => Ok(Message::User(required(content)?)),
        "tool" => Ok(Message::Tool { content: required(content)?, tool_call_id: str_field(m, "tool_call_id")? }),
        "assistant" => {
            let tool_calls = match m.get("tool_calls") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::Array(calls)) => calls
                    .iter()
                    .map(|c| {
                        Ok(ToolCall {
                            id: c.get("id").and_then(Value::as_str).unwrap_or("null").to_string(),
                            name: c
                                .pointer("/function/name")
                                .and_then(Value::as_str)
                                .ok_or_else(|| Error::Request("tool call without a name".into()))?
                                .to_string(),
                            arguments: match c.pointer("/function/arguments") {
                                Some(Value::String(s)) => s.clone(),
                                None | Some(Value::Null) => String::new(),
                                Some(other) => pyjson::dumps(other),
                            },
                        })
                    })
                    .collect::<Result<_>>()?,
                Some(_) => return Err(Error::Request("tool_calls must be a list".into())),
            };
            // `reasoning` (or `reasoning_content`) becomes a closed think chunk in front of the content.
            let reasoning = ["reasoning", "reasoning_content"]
                .iter()
                .filter_map(|k| m.get(*k).and_then(Value::as_str))
                .find(|r| !r.is_empty());
            let content = match (reasoning, content) {
                (None, content) => content,
                (Some(r), content) => {
                    let think = Chunk::Think { text: r.to_string(), closed: true };
                    Some(Content::Chunks(match content {
                        None => vec![think],
                        Some(Content::Text(t)) => vec![think, Chunk::Text(t)],
                        Some(Content::Chunks(mut c)) => {
                            if c.iter().any(|c| matches!(c, Chunk::Think { .. })) {
                                return Err(Error::Request("both thinking chunks and `reasoning`".into()));
                            }
                            c.insert(0, think);
                            c
                        }
                    }))
                }
            };
            let prefix = m.get("prefix").and_then(Value::as_bool).unwrap_or(false);
            Ok(Message::Assistant { content, tool_calls, prefix })
        }
        other => Err(Error::Request(format!("unsupported role {other}"))),
    }
}

/// A tool as mistral-common dumps it: `{"type": "function", "function": {"name", "description", "parameters"}}`.
fn tool_from_openai(tool: &Value) -> Result<Value> {
    let f = tool.get("function").ok_or_else(|| Error::Request("tool without `function`".into()))?;
    let mut function = Map::new();
    function.insert("name".into(), Value::String(str_field(f, "name")?));
    function.insert(
        "description".into(),
        Value::String(f.get("description").and_then(Value::as_str).unwrap_or("").to_string()),
    );
    let parameters = match f.get("parameters") {
        None | Some(Value::Null) => json!({}),
        Some(p) => p.clone(),
    };
    function.insert("parameters".into(), parameters);
    Ok(json!({"type": "function", "function": function}))
}

// ---- Normalisation (InstructRequestNormalizerV15) -----------------------------------------------------------------

const MESSAGE_JOIN: &str = "\n\n";
const CHUNK_JOIN: &str = "";

/// Text of consecutive messages joined (chunks of one message joined by "", messages by "\n\n"), other chunks kept.
fn aggregate_content<'a>(contents: impl IntoIterator<Item = Option<&'a Content>>) -> Content {
    let mut all: Vec<Chunk> = Vec::new();
    let mut text = String::new();
    let mut has_text = false;
    let flush = |all: &mut Vec<Chunk>, text: &mut String, has_text: &mut bool| {
        if *has_text {
            all.push(Chunk::Text(std::mem::take(text)));
            *has_text = false;
        }
    };
    for content in contents {
        let new_message = has_text;
        match content {
            None => {}
            Some(c) if c.is_empty() => {}
            Some(Content::Text(s)) => {
                if new_message {
                    text.push_str(MESSAGE_JOIN);
                }
                text.push_str(s);
                has_text = true;
            }
            Some(Content::Chunks(chunks)) => {
                let mut new_message = new_message;
                for chunk in chunks {
                    match chunk {
                        Chunk::Text(t) if t.is_empty() => {}
                        Chunk::Text(t) => {
                            if has_text {
                                text.push_str(if new_message { MESSAGE_JOIN } else { CHUNK_JOIN });
                            }
                            text.push_str(t);
                            has_text = true;
                            new_message = false;
                        }
                        other => {
                            flush(&mut all, &mut text, &mut has_text);
                            all.push(other.clone());
                        }
                    }
                }
            }
        }
    }
    if all.is_empty() {
        return Content::Text(text);
    }
    flush(&mut all, &mut text, &mut has_text);
    Content::Chunks(all)
}

/// `json.dumps(json.loads(s))`, `{}` for empty, `s` itself when it is not JSON.
fn normalize_json(s: &str) -> String {
    if s.is_empty() {
        return "{}".into();
    }
    serde_json::from_str::<Value>(s).map(|v| pyjson::dumps(&v)).unwrap_or_else(|_| s.to_string())
}

fn normalize(messages: &[Message]) -> Vec<Message> {
    fn role(m: &Message) -> u8 {
        match m {
            Message::System(_) => 0,
            Message::User(_) => 1,
            Message::Assistant { .. } => 2,
            Message::Tool { .. } => 3,
        }
    }
    let mut out = Vec::new();
    let mut latest_call_ids: Vec<String> = Vec::new();
    for group in messages.chunk_by(|a, b| role(a) == role(b)) {
        match &group[0] {
            Message::System(_) => {
                for m in group {
                    if let Message::System(c) = m {
                        out.push(Message::System(aggregate_content([Some(c)])));
                    }
                }
            }
            Message::User(_) => {
                let contents = group.iter().map(|m| if let Message::User(c) = m { Some(c) } else { None });
                out.push(Message::User(aggregate_content(contents)));
            }
            Message::Assistant { .. } => {
                let mut tool_calls = Vec::new();
                let mut prefix = false;
                for m in group {
                    if let Message::Assistant { tool_calls: calls, prefix: p, .. } = m {
                        tool_calls.extend(
                            calls.iter().map(|c| ToolCall { arguments: normalize_json(&c.arguments), ..c.clone() }),
                        );
                        prefix |= p;
                    }
                }
                let contents = group
                    .iter()
                    .map(|m| if let Message::Assistant { content, .. } = m { content.as_ref() } else { None });
                latest_call_ids.extend(tool_calls.iter().map(|c| c.id.clone()));
                out.push(Message::Assistant { content: Some(aggregate_content(contents)), tool_calls, prefix });
            }
            Message::Tool { .. } => {
                let mut tools: Vec<(usize, Message)> = group
                    .iter()
                    .enumerate()
                    .map(|(i, m)| match m {
                        Message::Tool { content, tool_call_id } => (
                            i,
                            Message::Tool {
                                content: aggregate_content([Some(content)]),
                                tool_call_id: tool_call_id.clone(),
                            },
                        ),
                        _ => unreachable!("tool group"),
                    })
                    .collect();
                // Into the order of the latest assistant's calls, then the order given; the result index is that of
                // the last message with the same id, as Python's dict comprehension keeps it.
                let call_index = |id: &str| latest_call_ids.iter().position(|c| c == id).unwrap_or(usize::MAX);
                let result_index = |id: &str| {
                    group.iter().rposition(|m| matches!(m, Message::Tool { tool_call_id, .. } if tool_call_id == id))
                };
                tools.sort_by_key(|(_, m)| match m {
                    Message::Tool { tool_call_id, .. } => (call_index(tool_call_id), result_index(tool_call_id)),
                    _ => unreachable!("tool group"),
                });
                out.extend(tools.into_iter().map(|(_, m)| m));
                latest_call_ids.clear();
            }
        }
    }
    out
}

// ---- Encoding (InstructTokenizerV15) -------------------------------------------------------------------------------

/// Prompt tokens of a request. `image` gives the tokens of an image chunk (from the vision preprocessor).
pub fn encode(tekken: &Tekken, request: &Request, image: &dyn Fn(&str) -> Result<Vec<u32>>) -> Result<Vec<u32>> {
    let messages = normalize(&request.messages);
    if messages.is_empty() {
        return Err(Error::Request("no messages".into()));
    }
    let first_user = messages.iter().position(|m| matches!(m, Message::User(_)));
    let mut tokens = vec![Special::Bos.id()];
    for (i, message) in messages.iter().enumerate() {
        match message {
            Message::System(content) => {
                if content_has(content, |c| matches!(c, Chunk::Think { .. })) {
                    return Err(Error::Request("thinking chunks are not allowed in system messages".into()));
                }
                if content_has(content, |c| matches!(c, Chunk::Image(_))) {
                    return Err(Error::Request("images are not allowed in system messages".into()));
                }
                tokens.push(Special::SystemPrompt.id());
                encode_chunks(tekken, &as_chunks(content), &mut tokens, image)?;
                tokens.push(Special::EndSystemPrompt.id());
            }
            Message::User(content) => {
                if Some(i) == first_user {
                    if !request.tools.is_empty() {
                        tokens.push(Special::AvailableTools.id());
                        tekken.encode_into(&pyjson::dumps(&Value::Array(request.tools.clone())), &mut tokens)?;
                        tokens.push(Special::EndAvailableTools.id());
                    }
                    encode_settings(tekken, request, &mut tokens)?;
                }
                tokens.push(Special::Inst.id());
                match content {
                    Content::Text(s) => tekken.encode_into(s, &mut tokens)?,
                    Content::Chunks(chunks) => encode_chunks(tekken, &image_first(chunks), &mut tokens, image)?,
                }
                tokens.push(Special::EndInst.id());
            }
            Message::Assistant { content, tool_calls, prefix } => {
                let content = content.as_ref().filter(|c| !c.is_empty());
                if content.is_none() && tool_calls.is_empty() {
                    return Err(Error::Request("assistant message needs content or tool calls".into()));
                }
                match content {
                    Some(Content::Text(s)) => {
                        tekken.encode_into(if *prefix { s.trim_end_matches(' ') } else { s }, &mut tokens)?
                    }
                    Some(Content::Chunks(chunks)) => {
                        if chunks.iter().any(|c| matches!(c, Chunk::Image(_))) {
                            return Err(Error::Request("images are not allowed in assistant messages".into()));
                        }
                        encode_chunks(tekken, &image_first(chunks), &mut tokens, image)?;
                    }
                    None => {}
                }
                for call in tool_calls {
                    if call.id.is_empty() || call.id == "null" {
                        return Err(Error::Request("tool calls need an id".into()));
                    }
                    tokens.push(Special::ToolCalls.id());
                    tekken.encode_into(&call.name, &mut tokens)?;
                    tokens.push(Special::Args.id());
                    let arguments = serde_json::from_str::<Value>(&call.arguments)
                        .unwrap_or_else(|_| Value::String(call.arguments.clone()));
                    tekken.encode_into(&pyjson::dumps(&arguments), &mut tokens)?;
                }
                if !prefix {
                    tokens.push(Special::Eos.id());
                } else if i + 1 != messages.len() {
                    return Err(Error::Request("only the last message can be a prefix".into()));
                }
            }
            Message::Tool { content, .. } => {
                tokens.push(Special::ToolResults.id());
                match content {
                    Content::Text(s) => tekken.encode_into(s, &mut tokens)?,
                    Content::Chunks(chunks) => encode_chunks(tekken, &image_first(chunks), &mut tokens, image)?,
                }
                tokens.push(Special::EndToolResults.id());
            }
        }
    }
    Ok(tokens)
}

fn content_has(content: &Content, f: impl Fn(&Chunk) -> bool) -> bool {
    matches!(content, Content::Chunks(c) if c.iter().any(f))
}

fn as_chunks(content: &Content) -> Vec<Chunk> {
    match content {
        Content::Text(s) => vec![Chunk::Text(s.clone())],
        Content::Chunks(c) => image_first(c),
    }
}

/// `[text…, image]` becomes `[image, text…]` (mistral-common's `_maybe_put_image_first`).
fn image_first(chunks: &[Chunk]) -> Vec<Chunk> {
    match chunks.split_last() {
        Some((last @ Chunk::Image(_), rest))
            if !rest.is_empty() && rest.iter().all(|c| matches!(c, Chunk::Text(_))) =>
        {
            std::iter::once(last.clone()).chain(rest.iter().cloned()).collect()
        }
        _ => chunks.to_vec(),
    }
}

fn encode_chunks(
    tekken: &Tekken,
    chunks: &[Chunk],
    tokens: &mut Vec<u32>,
    image: &dyn Fn(&str) -> Result<Vec<u32>>,
) -> Result<()> {
    for chunk in chunks {
        match chunk {
            Chunk::Text(t) => tekken.encode_into(t, tokens)?,
            Chunk::Think { text, closed } => {
                tokens.push(Special::Think.id());
                tekken.encode_into(text, tokens)?;
                if *closed {
                    tokens.push(Special::EndThink.id());
                }
            }
            Chunk::Image(url) => tokens.extend(image(url)?),
        }
    }
    Ok(())
}

/// `[MODEL_SETTINGS]{"json_schema": …, "reasoning_effort": "high"}[/MODEL_SETTINGS]`, keys sorted, nulls left out.
fn encode_settings(tekken: &Tekken, request: &Request, tokens: &mut Vec<u32>) -> Result<()> {
    let mut settings = Map::new();
    if let Some(schema) = &request.json_schema {
        settings.insert("json_schema".into(), schema.clone());
    }
    let effort = request.reasoning_effort.as_deref().unwrap_or(DEFAULT_REASONING_EFFORT);
    settings.insert("reasoning_effort".into(), Value::String(effort.into()));
    tokens.push(Special::ModelSettings.id());
    tekken.encode_into(&pyjson::dumps(&Value::Object(settings)), tokens)?;
    tokens.push(Special::EndModelSettings.id());
    Ok(())
}
