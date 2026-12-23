//! Engine tokens to response pieces for one request: detokenization, stop strings and (for chat) the output parser.

use std::sync::Arc;

use tokenizer::{Decoder, Special, Tekken};

use crate::parser::{Delta, Message, Parser, tool_call_id};

/// Specials that stay in the text with `skip_special_tokens` (the parsers rely on them).
const KEPT_SPECIALS: [Special; 4] = [Special::ToolCalls, Special::Args, Special::Think, Special::EndThink];

#[derive(Debug)]
pub(crate) struct Pipeline {
    tekken: Arc<Tekken>,
    decoder: Decoder,
    stop: Vec<String>,
    /// Text not yet released: the longest stop string minus one character could still begin in it.
    pending: String,
    /// The stop string that ended the output.
    pub(crate) stopped_by: Option<String>,
    /// Chat: the output parser; completions: plain text.
    parser: Option<Parser>,
    text: String,
}

impl Pipeline {
    pub(crate) fn new(tekken: Arc<Tekken>, stop: Vec<String>, chat: bool) -> Pipeline {
        Pipeline {
            tekken,
            decoder: Decoder::default(),
            stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
            pending: String::new(),
            stopped_by: None,
            parser: chat.then(|| Parser::new(tool_call_id)),
            text: String::new(),
        }
    }

    /// Feeds a generated token. Returns the deltas it releases, and false once a stop string ended the output.
    pub(crate) fn token(&mut self, id: u32) -> (Vec<Delta>, bool) {
        if self.stopped_by.is_some() {
            return (Vec::new(), false);
        }
        let mut out = Vec::new();
        if self.tekken.bytes(id).is_none() {
            // A special: text before it is complete; kept specials go to the parser (or into completion text).
            let text = self.decoder.finish();
            self.push_text(&text, &mut out);
            if self.stopped_by.is_none() && KEPT_SPECIALS.iter().any(|s| s.id() == id) {
                let pending = std::mem::take(&mut self.pending);
                self.release(&pending, &mut out);
                match &mut self.parser {
                    Some(p) => out.extend(p.special(id)),
                    None => {
                        let text = self.tekken.special(id).unwrap_or("").to_string();
                        self.release(&text, &mut out);
                    }
                }
            }
        } else {
            let text = self.decoder.push(&self.tekken, id, |_| false);
            self.push_text(&text, &mut out);
        }
        (out, self.stopped_by.is_none())
    }

    fn push_text(&mut self, text: &str, out: &mut Vec<Delta>) {
        if text.is_empty() {
            return;
        }
        if self.stop.is_empty() {
            self.release(text, out);
            return;
        }
        self.pending.push_str(text);
        if let Some((at, stop)) = self.stop.iter().filter_map(|s| self.pending.find(s.as_str()).map(|i| (i, s))).min() {
            let stop = stop.clone();
            let before = self.pending[..at].to_string();
            self.pending.clear();
            self.release(&before, out);
            self.stopped_by = Some(stop);
            return;
        }
        // Keep what a stop string could still start in.
        let keep = self.stop.iter().map(|s| s.chars().count()).max().unwrap_or(1) - 1;
        let split = self.pending.char_indices().rev().nth(keep.saturating_sub(1)).map_or(0, |(i, _)| i);
        let split = if keep == 0 { self.pending.len() } else { split };
        let released: String = self.pending.drain(..split).collect();
        self.release(&released, out);
    }

    fn release(&mut self, text: &str, out: &mut Vec<Delta>) {
        if text.is_empty() {
            return;
        }
        match &mut self.parser {
            Some(p) => out.extend(p.text(text)),
            None => {
                self.text.push_str(text);
                out.push(Delta::Content(text.to_string()));
            }
        }
    }

    /// Ends the output: the last deltas and the complete message (for completions, the text as content).
    pub(crate) fn finish(mut self) -> (Vec<Delta>, Message) {
        let mut out = Vec::new();
        if self.stopped_by.is_none() {
            let rest = self.decoder.finish();
            self.push_text(&rest, &mut out);
            let pending = std::mem::take(&mut self.pending);
            self.release(&pending, &mut out);
        }
        match self.parser.take() {
            Some(p) => {
                let (last, message) = p.finish();
                out.extend(last);
                (out, message)
            }
            None => (out, Message { content: Some(self.text), ..Message::default() }),
        }
    }
}
