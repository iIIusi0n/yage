//! What the examples share.
#![allow(dead_code)]

use serde_json::json;
use tokenizer::{Tekken, chat};

/// Questions with answers of different lengths.
pub const QUESTIONS: [&str; 4] = [
    "Explain how a bicycle stays upright, then list three common misconceptions about it.",
    "Write a Python function that merges overlapping intervals, with a short explanation and two test cases.",
    "What is the capital of France?",
    "Summarize the causes of the French Revolution in five bullet points, each with one supporting fact, and \
     finish with a sentence on which cause historians weigh most.",
];

/// A question with a one-line answer.
pub const SHORT_QUESTION: &str = "What is the capital of France? Answer in one sentence.";

/// The greedy token of a logits row: the first of the largest, as the device picks it.
pub fn argmax(logits: &[f32]) -> u32 {
    yage_kernels::sample::argmax_reference(logits) as u32
}

/// The prompt of a chat with one user message, `text`.
pub fn question(tekken: &Tekken, text: &str, effort: Option<&str>) -> tokenizer::Result<Vec<u32>> {
    let mut body = json!({"messages": [{"role": "user", "content": text}]});
    if let Some(effort) = effort {
        body["reasoning_effort"] = json!(effort);
    }
    let request = chat::Request::from_openai(&body)?;
    chat::encode(tekken, &request, &|_| Err(tokenizer::Error::Request("no images".into())))
}
