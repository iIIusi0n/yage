//! The Mistral output parser (reasoning + tool calls) as vLLM's `MistralParser` runs it
//! (`docs/nemochonk/notes/mtp_tokenizer_api.md` C.4): `[THINK]…[/THINK]` becomes `reasoning`, each
//! `[TOOL_CALLS]name[ARGS]{…}` a tool call, the rest `content`. It works incrementally, so streaming and complete
//! responses share it: a complete response is the sum of the stream's deltas.

use serde_json::Value;
use tokenizer::Special;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Content,
    Reasoning,
    ToolName,
    ToolArgs,
}

/// One piece of streamed output.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Delta {
    Reasoning(String),
    Content(String),
    /// A tool call begins: its index, id and name.
    ToolCall {
        index: usize,
        id: String,
        name: String,
    },
    /// More argument text of tool call `index`.
    ToolArgs {
        index: usize,
        text: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ToolCall {
    pub(crate) id: String,
    pub(crate) name: String,
    /// JSON text: the first JSON value of the generated arguments, `{}` if there were none.
    pub(crate) arguments: String,
}

/// The complete result.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Message {
    pub(crate) reasoning: Option<String>,
    pub(crate) content: Option<String>,
    pub(crate) tool_calls: Vec<ToolCall>,
}

#[derive(Debug)]
pub(crate) struct Parser {
    state: State,
    /// Whitespace held back until something else follows: trailing reasoning whitespace is dropped, and so is
    /// whitespace-only content before a tool call.
    held: String,
    name: String,
    calls: Vec<ToolCall>,
    raw_args: Vec<String>,
    reasoning: String,
    content: String,
    id: fn() -> String,
}

impl Parser {
    pub(crate) fn new(id: fn() -> String) -> Parser {
        Parser {
            state: State::Content,
            held: String::new(),
            name: String::new(),
            calls: Vec::new(),
            raw_args: Vec::new(),
            reasoning: String::new(),
            content: String::new(),
            id,
        }
    }

    /// Feeds a special token; returns the deltas it completes.
    pub(crate) fn special(&mut self, id: u32) -> Vec<Delta> {
        let mut out = Vec::new();
        match id {
            t if t == Special::Think.id() => {
                if self.state == State::Content {
                    self.flush_held(&mut out);
                    self.state = State::Reasoning;
                }
            }
            t if t == Special::EndThink.id() => {
                if self.state == State::Reasoning {
                    self.held.clear();
                    self.state = State::Content;
                }
            }
            t if t == Special::ToolCalls.id() => {
                match self.state {
                    State::Content | State::Reasoning => self.held.clear(),
                    State::ToolName => self.start_call(&mut out),
                    State::ToolArgs => {}
                }
                self.name.clear();
                self.state = State::ToolName;
            }
            t if t == Special::Args.id() && self.state == State::ToolName => {
                self.start_call(&mut out);
                self.state = State::ToolArgs;
            }
            _ => {} // other specials are not part of the text (skip_special_tokens)
        }
        out
    }

    /// Feeds text; returns the deltas it completes.
    pub(crate) fn text(&mut self, text: &str) -> Vec<Delta> {
        let mut out = Vec::new();
        match self.state {
            State::Reasoning | State::Content => {
                let trimmed = text.trim_end();
                if trimmed.is_empty() {
                    self.held.push_str(text);
                } else {
                    let mut piece = std::mem::take(&mut self.held);
                    piece.push_str(trimmed);
                    self.held.push_str(&text[trimmed.len()..]);
                    self.emit(piece, &mut out);
                }
            }
            State::ToolName => match text.find('{') {
                // The name ends at `{` when the model leaves out [ARGS]; the brace belongs to the arguments.
                Some(brace) => {
                    self.name.push_str(&text[..brace]);
                    self.start_call(&mut out);
                    self.state = State::ToolArgs;
                    self.args(&text[brace..], &mut out);
                }
                None => self.name.push_str(text),
            },
            State::ToolArgs => self.args(text, &mut out),
        }
        out
    }

    fn emit(&mut self, piece: String, out: &mut Vec<Delta>) {
        match self.state {
            State::Reasoning => {
                self.reasoning.push_str(&piece);
                out.push(Delta::Reasoning(piece));
            }
            _ => {
                self.content.push_str(&piece);
                out.push(Delta::Content(piece));
            }
        }
    }

    fn flush_held(&mut self, out: &mut Vec<Delta>) {
        if !self.held.is_empty() && self.calls.is_empty() {
            let held = std::mem::take(&mut self.held);
            self.emit(held, out);
        }
        self.held.clear();
    }

    fn start_call(&mut self, out: &mut Vec<Delta>) {
        let name = self.name.trim().to_string();
        let id = (self.id)();
        out.push(Delta::ToolCall { index: self.calls.len(), id: id.clone(), name: name.clone() });
        self.calls.push(ToolCall { id, name, arguments: String::new() });
        self.raw_args.push(String::new());
        self.name.clear();
    }

    fn args(&mut self, text: &str, out: &mut Vec<Delta>) {
        let index = self.calls.len() - 1;
        self.raw_args[index].push_str(text);
        if !text.is_empty() {
            out.push(Delta::ToolArgs { index, text: text.to_string() });
        }
    }

    /// Ends the output: the last deltas and the complete message.
    pub(crate) fn finish(mut self) -> (Vec<Delta>, Message) {
        let mut out = Vec::new();
        match self.state {
            State::Content if self.calls.is_empty() && !self.held.is_empty() => {
                let held = std::mem::take(&mut self.held);
                self.emit(held, &mut out);
            }
            State::ToolName if !self.name.trim().is_empty() => self.start_call(&mut out),
            _ => {}
        }
        let mut calls = self.calls;
        for (call, raw) in calls.iter_mut().zip(&self.raw_args) {
            call.arguments = first_json_value(raw);
        }
        let reasoning = Some(self.reasoning).filter(|r| !r.is_empty());
        let content = if calls.is_empty() {
            Some(self.content)
        } else {
            Some(self.content.trim().to_string()).filter(|c| !c.is_empty())
        };
        (out, Message { reasoning, content, tool_calls: calls })
    }
}

/// The first JSON value in `text` (Python's `raw_decode` after leading whitespace), trailing text dropped; `{}` when
/// empty; the text itself when it does not start with valid JSON.
fn first_json_value(text: &str) -> String {
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return "{}".into();
    }
    let mut values = serde_json::Deserializer::from_str(trimmed).into_iter::<Value>();
    match values.next() {
        Some(Ok(value)) => tokenizer::pyjson::dumps(&value),
        _ => trimmed.trim_end().to_string(),
    }
}

/// 9 random alphanumerics, the reference's tool-call id.
pub(crate) fn tool_call_id() -> String {
    use rand::Rng;
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut rng = rand::rng();
    (0..9).map(|_| CHARS[rng.random_range(0..CHARS.len())] as char).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const THINK: u32 = Special::Think.id();
    const END_THINK: u32 = Special::EndThink.id();
    const TOOL_CALLS: u32 = Special::ToolCalls.id();
    const ARGS: u32 = Special::Args.id();

    fn run(parts: &[Result<u32, &str>]) -> Message {
        let mut p = Parser::new(|| "id".into());
        for part in parts {
            match part {
                Ok(id) => drop(p.special(*id)),
                Err(text) => drop(p.text(text)),
            }
        }
        p.finish().1
    }

    #[test]
    fn reasoning_and_content() {
        let m = run(&[Ok(THINK), Err("Let me think. "), Err("\n"), Ok(END_THINK), Err("Paris"), Err(".")]);
        assert_eq!(m.reasoning.as_deref(), Some("Let me think."));
        assert_eq!(m.content.as_deref(), Some("Paris."));
        assert!(m.tool_calls.is_empty());
    }

    #[test]
    fn tool_calls() {
        let m = run(&[
            Ok(THINK),
            Err("need weather"),
            Ok(END_THINK),
            Err("\n\n"),
            Ok(TOOL_CALLS),
            Err("get_weather"),
            Ok(ARGS),
            Err("{\"city\":"),
            Err(" \"Paris\"} trailing"),
            Ok(TOOL_CALLS),
            Err("get_weather"),
            Err("{\"city\": \"Lyon\"}"),
        ]);
        assert_eq!(m.reasoning.as_deref(), Some("need weather"));
        assert_eq!(m.content, None);
        assert_eq!(m.tool_calls.len(), 2);
        assert_eq!(m.tool_calls[0].name, "get_weather");
        assert_eq!(m.tool_calls[0].arguments, r#"{"city": "Paris"}"#);
        assert_eq!(m.tool_calls[1].arguments, r#"{"city": "Lyon"}"#);
    }
}
