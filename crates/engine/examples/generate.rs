//! Generates a chat answer from the command line: the end-to-end path without the server.
//!
//! `cargo run --release -p engine --example generate -- <model dir> "question" [--image FILE] [--max N] [--greedy]
//! [--effort low]`

use std::error::Error;
use std::io::Write;
use std::path::PathBuf;
use std::sync::mpsc;

use engine::{Engine, Event, GenerateRequest, SamplingParams};
use serde_json::json;
use tokenizer::{Decoder, Tekken, chat};

fn main() -> Result<(), Box<dyn Error>> {
    // SAFETY: first thing in `main`, no other threads yet.
    unsafe { yage_kernels::register()? };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: generate <model dir> <question> [--image FILE] [--max N] [--greedy] [--effort low|high|max]";
    let dir = PathBuf::from(args.first().ok_or(usage)?);
    let question = args.get(1).ok_or(usage)?;
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let max_tokens: usize = flag("--max").map_or(Ok(256), |s| s.parse())?;
    let greedy = args.iter().any(|a| a == "--greedy");
    let effort = flag("--effort").cloned();

    let tekken = Tekken::open(dir.join("tekken.json"))?;
    let content = match flag("--image") {
        Some(file) => json!([{"type": "image_url", "image_url": {"url": file}}, {"type": "text", "text": question}]),
        None => json!(question),
    };
    let body = json!({"messages": [{"role": "user", "content": content}], "reasoning_effort": effort});
    let request = chat::Request::from_openai(&body)?;
    // An image's URL is its file's path here.
    let images = std::cell::RefCell::new(Vec::new());
    let image = |file: &str| {
        let bytes = std::fs::read(file).map_err(|e| tokenizer::Error::Request(format!("{file}: {e}")))?;
        let pixels = engine::image::load(&bytes).map_err(|e| tokenizer::Error::Request(e.to_string()))?;
        let tokens = pixels.tokens();
        images.borrow_mut().push(pixels);
        Ok(tokens)
    };
    let prompt = chat::encode(&tekken, &request, &image)?;
    let images = images.into_inner();
    println!("prompt: {} tokens, {} images", prompt.len(), images.len());

    let engine = Engine::start(dir, 1, engine::DEFAULT_MAX_CONTEXT, None, 0, 1.0, |line| eprintln!("[engine] {line}"))?;
    let (tx, rx) = mpsc::channel();
    let params = if greedy {
        SamplingParams { temperature: 0.0, ..Default::default() }
    } else {
        SamplingParams { min_p: 0.005, ..Default::default() }
    };
    engine.submit(GenerateRequest {
        prompt,
        images,
        params,
        max_tokens: Some(max_tokens),
        stop_token_ids: Vec::new(),
        ignore_eos: false,
        sink: Box::new(move |event| tx.send(event).is_ok()),
    })?;
    let mut decoder = Decoder::default();
    for event in rx {
        match event {
            Event::Progress => {}
            Event::Token(t) => {
                print!("{}", decoder.push(&tekken, t, |_| true));
                std::io::stdout().flush()?;
            }
            Event::Finished { reason, usage } => {
                println!("{}", decoder.finish());
                println!(
                    "\n[{reason:?}] prompt {} tokens in {:.2} s, {} generated, TG {:.1} tok/s",
                    usage.prompt_tokens,
                    usage.prefill.as_secs_f64(),
                    usage.completion_tokens,
                    usage.decode_rate()
                );
                break;
            }
            Event::Error(e) => return Err(e.into()),
        }
    }
    Ok(())
}
