//! tekken: tiktoken-style byte-level BPE. Text is split by the pattern, each piece is merged by rank, and every id is
//! offset by the 1,000 special tokens (`mistral_common/tokens/tokenizers/tekken.py`).

use std::path::Path;

use base64::Engine;
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde::Deserialize;

use crate::{Error, Result};

macro_rules! specials {
    ($($name:ident = $id:literal => $text:literal,)*) => {
        /// The special tokens the chat format and the parsers use, by id.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u32)]
        pub enum Special {
            $($name = $id,)*
        }

        impl Special {
            const ALL: &[Special] = &[$(Special::$name,)*];

            pub const fn id(self) -> u32 {
                self as u32
            }

            /// The token's text, which [`Tekken::open`] checks against `tekken.json`.
            pub const fn text(self) -> &'static str {
                match self {
                    $(Special::$name => $text,)*
                }
            }
        }
    };
}

specials! {
    Bos = 1 => "<s>",
    Eos = 2 => "</s>",
    Inst = 3 => "[INST]",
    EndInst = 4 => "[/INST]",
    AvailableTools = 5 => "[AVAILABLE_TOOLS]",
    EndAvailableTools = 6 => "[/AVAILABLE_TOOLS]",
    ToolResults = 7 => "[TOOL_RESULTS]",
    EndToolResults = 8 => "[/TOOL_RESULTS]",
    ToolCalls = 9 => "[TOOL_CALLS]",
    Img = 10 => "[IMG]",
    Pad = 11 => "<pad>",
    ImgBreak = 12 => "[IMG_BREAK]",
    ImgEnd = 13 => "[IMG_END]",
    SystemPrompt = 17 => "[SYSTEM_PROMPT]",
    EndSystemPrompt = 18 => "[/SYSTEM_PROMPT]",
    Args = 32 => "[ARGS]",
    Think = 34 => "[THINK]",
    EndThink = 35 => "[/THINK]",
    ModelSettings = 36 => "[MODEL_SETTINGS]",
    EndModelSettings = 37 => "[/MODEL_SETTINGS]",
}

#[derive(Deserialize)]
struct File {
    config: Config,
    vocab: Vec<VocabEntry>,
    special_tokens: Vec<SpecialEntry>,
}

#[derive(Deserialize)]
struct Config {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct VocabEntry {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct SpecialEntry {
    rank: usize,
    token_str: String,
}

/// The tokenizer of one `tekken.json`.
#[derive(Debug)]
pub struct Tekken {
    pattern: Regex,
    /// The bytes of each rank.
    bytes: Vec<Vec<u8>>,
    ranks: FxHashMap<Vec<u8>, u32>,
    specials: Vec<String>,
}

impl Tekken {
    pub fn open(path: impl AsRef<Path>) -> Result<Tekken> {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.display().to_string(), source })?;
        let file: File = serde_json::from_str(&text).map_err(|e| Error::Format(e.to_string()))?;
        let num_special = file.config.default_num_special_tokens;
        let inner = file
            .config
            .default_vocab_size
            .checked_sub(num_special)
            .ok_or_else(|| Error::Format("more special tokens than vocabulary".into()))?;
        let decoder = base64::engine::general_purpose::STANDARD;
        let mut bytes = vec![Vec::new(); inner];
        for entry in file.vocab.iter().filter(|e| e.rank < inner) {
            bytes[entry.rank] = decoder.decode(&entry.token_bytes).map_err(|e| Error::Format(e.to_string()))?;
        }
        let ranks: FxHashMap<Vec<u8>, u32> =
            bytes.iter().enumerate().map(|(rank, b)| (b.clone(), rank as u32)).collect();
        // Every text splits into single bytes at worst.
        if let Some(byte) = (0..=u8::MAX).find(|&b| !ranks.contains_key(&[b][..])) {
            return Err(Error::Format(format!("no token for byte {byte:#04x}")));
        }
        // Missing specials are filled as <SPECIAL_n> (tekken.py).
        let mut specials: Vec<String> = (0..num_special).map(|i| format!("<SPECIAL_{i}>")).collect();
        for entry in file.special_tokens.iter().filter(|e| e.rank < num_special) {
            specials[entry.rank] = entry.token_str.clone();
        }
        for special in Special::ALL {
            let (id, text) = (special.id(), special.text());
            let found = specials.get(id as usize).map_or("missing", String::as_str);
            if found != text {
                return Err(Error::Format(format!("special token {id} is {found}, not {text}")));
            }
        }
        let pattern = Regex::new(&file.config.pattern).map_err(|e| Error::Format(e.to_string()))?;
        Ok(Tekken { pattern, bytes, ranks, specials })
    }

    /// Ids of all tokens, specials included.
    pub fn vocab_size(&self) -> usize {
        self.specials.len() + self.bytes.len()
    }

    pub fn num_special(&self) -> u32 {
        self.specials.len() as u32
    }

    /// `text` as token ids, special-token strings treated as plain text (`encode_ordinary`); no BOS or EOS.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        self.encode_into(text, &mut ids)?;
        Ok(ids)
    }

    /// Appends the tokens of `text`. The pattern covers every character; matching fails only on text that takes it
    /// past the regex engine's backtracking limit.
    pub fn encode_into(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        let offset = self.num_special();
        for piece in self.pattern.find_iter(text) {
            let piece = piece.map_err(|e| Error::Request(format!("the text cannot be tokenized: {e}")))?;
            let piece = piece.as_str().as_bytes();
            match self.ranks.get(piece) {
                Some(&rank) => ids.push(rank + offset),
                None => self.merge(piece, offset, ids),
            }
        }
        Ok(())
    }

    /// tiktoken's byte-pair merge: repeatedly join the adjacent pair whose concatenation has the lowest rank.
    fn merge(&self, piece: &[u8], offset: u32, ids: &mut Vec<u32>) {
        let rank_of = |a: usize, b: usize| self.ranks.get(&piece[a..b]).copied().unwrap_or(u32::MAX);
        // Boundaries of the current parts; parts[i] = (start, rank of merging part i with part i + 1).
        let mut parts: Vec<(usize, u32)> = (0..piece.len()).map(|i| (i, u32::MAX)).collect();
        parts.push((piece.len(), u32::MAX));
        for i in 0..parts.len() - 2 {
            parts[i].1 = rank_of(parts[i].0, parts[i + 2].0);
        }
        while parts.len() > 2 {
            let (i, &(_, rank)) =
                parts[..parts.len() - 2].iter().enumerate().min_by_key(|(_, (_, r))| *r).expect("parts left");
            if rank == u32::MAX {
                break;
            }
            parts.remove(i + 1);
            if i + 2 < parts.len() {
                parts[i].1 = rank_of(parts[i].0, parts[i + 2].0);
            } else {
                parts[i].1 = u32::MAX;
            }
            if i > 0 {
                parts[i - 1].1 = rank_of(parts[i - 1].0, parts[i + 1].0);
            }
        }
        for w in parts.windows(2) {
            let rank = self.ranks[&piece[w[0].0..w[1].0]];
            ids.push(rank + offset);
        }
    }

    /// The bytes of a normal token, or `None` for a special one.
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        id.checked_sub(self.num_special()).and_then(|r| self.bytes.get(r as usize)).map(Vec::as_slice)
    }

    /// The text of a special token (`[THINK]`, `</s>`, ...).
    pub fn special(&self, id: u32) -> Option<&str> {
        self.specials.get(id as usize).map(String::as_str)
    }

    /// `ids` as text; specials are kept as their text if `keep(id)`, dropped otherwise. Invalid UTF-8 becomes U+FFFD.
    pub fn decode(&self, ids: &[u32], keep: impl Fn(u32) -> bool) -> String {
        let mut decoder = Decoder::default();
        let mut text = String::new();
        for &id in ids {
            text.push_str(&decoder.push(self, id, &keep));
        }
        text.push_str(&decoder.finish());
        text
    }
}

/// Incremental detokenization: returns text only once its UTF-8 is complete, as a stream needs.
#[derive(Debug, Default)]
pub struct Decoder {
    pending: Vec<u8>,
}

impl Decoder {
    /// The text that `id` completes (possibly empty).
    pub fn push(&mut self, tekken: &Tekken, id: u32, keep: impl Fn(u32) -> bool) -> String {
        match tekken.bytes(id) {
            Some(bytes) => {
                self.pending.extend_from_slice(bytes);
                self.drain()
            }
            None => {
                let mut text = self.finish();
                if keep(id) {
                    text.push_str(tekken.special(id).unwrap_or(""));
                }
                text
            }
        }
    }

    /// Whatever is pending, invalid sequences replaced.
    pub fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }

    fn drain(&mut self) -> String {
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            // An incomplete sequence at the end waits for more bytes; anything else is replaced now.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.pending.len(),
        };
        let rest = self.pending.split_off(valid);
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending = rest;
        text
    }
}
