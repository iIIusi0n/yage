//! Compares the tokenizer with mistral-common's goldens (`reference/nemochonk_ref/chat_golden.py`).
//!
//! `cargo run --release -p tokenizer --example chat_golden -- <tekken.json> <chat.jsonl>`

use std::error::Error;

use serde_json::Value;
use tokenizer::{Tekken, chat};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: chat_golden <tekken.json> <chat.jsonl>";
    let tekken = Tekken::open(args.next().ok_or(usage)?)?;
    let lines = std::fs::read_to_string(args.next().ok_or(usage)?)?;
    let no_images = |_: &str| Err(tokenizer::Error::Request("images not supported".into()));
    let (mut passed, mut failed) = (0, 0);
    for line in lines.lines() {
        let case: Value = serde_json::from_str(line)?;
        let want: Option<Vec<u32>> = case.get("tokens").map(|t| serde_json::from_value(t.clone())).transpose()?;
        let (label, got) = if let Some(text) = case.get("text").and_then(Value::as_str) {
            (format!("text {:?}", text.chars().take(40).collect::<String>()), tekken.encode(text))
        } else {
            let body = &case["chat"];
            let mut request = chat::Request::from_openai(body);
            if let (Ok(r), Some(true)) = (&mut request, body.get("continue_final_message").and_then(Value::as_bool))
                && let Some(chat::Message::Assistant { prefix, .. }) = r.messages.last_mut()
            {
                *prefix = true;
            }
            let label =
                format!("chat {}", serde_json::to_string(&body["messages"])?.chars().take(60).collect::<String>());
            (label, request.and_then(|r| chat::encode(&tekken, &r, &no_images)))
        };
        let ok = match (&got, &want) {
            (Ok(got), Some(want)) => got == want,
            (Err(_), None) => true,
            _ => false,
        };
        if ok {
            passed += 1;
            continue;
        }
        failed += 1;
        println!("FAIL {label}");
        match (&got, &want) {
            (Ok(got), Some(want)) => {
                let first = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                println!("  lengths {} vs {}, first difference at {first}", got.len(), want.len());
                let window = |t: &[u32]| t[first.saturating_sub(3)..(first + 6).min(t.len())].to_vec();
                println!("  got  {:?} {:?}", window(got), tekken.decode(&window(got), |_| true));
                println!("  want {:?} {:?}", window(want), tekken.decode(&window(want), |_| true));
            }
            (Err(e), Some(_)) => println!("  error {e}, expected tokens"),
            (Ok(_), None) => println!("  expected an error: {}", case["error"]),
            _ => {}
        }
    }
    println!("tokenizer golden: {passed} passed, {failed} failed");
    if failed > 0 {
        return Err("tokenizer differs from mistral-common".into());
    }
    Ok(())
}
