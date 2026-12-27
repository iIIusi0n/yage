//! `yage`: an OpenAI-compatible server for NemoChonk on one Gaudi2 (`/v1/chat/completions`, `/v1/completions`,
//! `/v1/models`, `/health`), behaving like the reference `vllm serve` command (docs/nemochonk/REFERENCE.md §4).
//! `yage --help` lists its options.

mod api;
mod parser;
mod pipeline;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use engine::{DEFAULT_DRAFT_DEPTH, DEFAULT_MAX_CONTEXT, DEFAULT_SEQUENCES, Engine};
use serde_json::Value;
use tokenizer::Tekken;

use crate::api::App;

fn usage() -> String {
    format!(
        "\
Usage: yage --model <dir> [OPTIONS]

Options:
  --model <dir>                 Checkpoint directory (required)
  --host <addr>                 Bind address [default: 127.0.0.1]
  --port <port>                 Bind port [default: 8000]
  --served-model-name <name>    Model name exposed by /v1/models [default: the checkpoint directory's name]
  --max-num-seqs <n>            Maximum concurrent sequences [default: {DEFAULT_SEQUENCES}]
  --max-model-len <n>           Maximum context length [default: {DEFAULT_MAX_CONTEXT}]
  --speculative-config <json>   MTP config, e.g. '{{\"method\":\"mtp\",\"num_speculative_tokens\":2}}'
                                [default: {DEFAULT_DRAFT_DEPTH} drafted tokens]
  --prefix-cache-gb <n>         Host memory for prompt prefixes to resume from, 0 for none
                                [default: a quarter of the host's memory]
  --gpu-memory-utilization <ratio>
                                Limit on the device memory allocated, as a fraction of the total [default: 1.0]
  -h, --help                    Print this help message
  -V, --version                 Print version",
    )
}

#[derive(Debug, PartialEq)]
enum Action {
    Help,
    Version,
    Run(Args),
}

#[derive(Debug, PartialEq)]
struct Args {
    model_dir: PathBuf,
    host: String,
    port: u16,
    name: String,
    draft_depth: Option<usize>,
    sequences: usize,
    max_context: usize,
    /// Bytes of host memory for the prefix cache.
    prefix_cache: usize,
    /// The most of the device's memory to allocate, as a fraction.
    memory_utilization: f64,
}

impl Args {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Action, Box<dyn std::error::Error>> {
        let mut iter = args.into_iter();
        let mut model_dir: Option<PathBuf> = None;
        let mut host = String::from("127.0.0.1");
        let mut port: u16 = 8000;
        let mut name: Option<String> = None;
        let mut draft_depth: Option<usize> = None;
        let mut sequences = DEFAULT_SEQUENCES;
        let mut max_context = DEFAULT_MAX_CONTEXT;
        let mut prefix_cache: Option<usize> = None;
        let mut memory_utilization = 1.0;

        while let Some(arg) = iter.next() {
            if arg == "-h" || arg == "--help" {
                return Ok(Action::Help);
            }
            if arg == "-V" || arg == "--version" {
                return Ok(Action::Version);
            }
            let (flag, inline_val) = match arg.split_once('=') {
                Some((k, v)) => (k.to_string(), Some(v.to_string())),
                None => (arg, None),
            };
            let mut value = || -> Result<String, Box<dyn std::error::Error>> {
                inline_val.clone().or_else(|| iter.next()).ok_or_else(|| format!("missing value for `{flag}`").into())
            };
            match flag.as_str() {
                "--model" => model_dir = Some(PathBuf::from(value()?)),
                "--host" => host = value()?,
                "--port" => port = number(&flag, &value()?)?,
                "--served-model-name" => name = Some(value()?),
                "--speculative-config" => draft_depth = Some(parse_draft_depth(&value()?)?),
                "--max-num-seqs" => sequences = number(&flag, &value()?)?,
                "--max-model-len" => max_context = number(&flag, &value()?)?,
                "--prefix-cache-gb" => prefix_cache = Some(gigabytes(&value()?)?),
                "--gpu-memory-utilization" => memory_utilization = utilization(&value()?)?,
                other => return Err(format!("unknown argument `{other}` (run with --help for usage)").into()),
            }
        }

        let model_dir = model_dir.ok_or("missing required `--model <dir>` (run with --help for usage)")?;
        let name = name.unwrap_or_else(|| {
            model_dir.file_name().map_or_else(|| "nemochonk".into(), |n| n.to_string_lossy().into_owned())
        });
        let prefix_cache = prefix_cache.unwrap_or_else(|| host_memory() / 4);
        Ok(Action::Run(Args {
            model_dir,
            host,
            port,
            name,
            draft_depth,
            sequences,
            max_context,
            prefix_cache,
            memory_utilization,
        }))
    }
}

fn number<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value.parse().map_err(|_| format!("`{flag}`: `{value}` is not a valid number"))
}

/// A size given in gigabytes (2^30 bytes), fractions allowed.
fn gigabytes(value: &str) -> Result<usize, String> {
    match value.parse::<f64>() {
        Ok(gb) if (0.0..=65536.0).contains(&gb) => Ok((gb * (1u64 << 30) as f64) as usize),
        _ => Err(format!("`--prefix-cache-gb`: `{value}` is not a size in gigabytes")),
    }
}

/// A fraction of the device's memory: more than 0, at most 1.
fn utilization(value: &str) -> Result<f64, String> {
    match value.parse::<f64>() {
        Ok(ratio) if ratio > 0.0 && ratio <= 1.0 => Ok(ratio),
        _ => Err(format!("`--gpu-memory-utilization`: `{value}` is not a ratio above 0 and at most 1")),
    }
}

/// Bytes of memory the host has, 0 when unknown.
fn host_memory() -> usize {
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let total = meminfo.lines().find_map(|line| line.strip_prefix("MemTotal:")?.trim().strip_suffix("kB"));
    total.and_then(|kb| kb.trim().parse::<usize>().ok()).map_or(0, |kb| kb * 1024)
}

fn log(line: &str) {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    eprintln!("[yage {now}] {line}");
}

/// The draft depth of a vLLM `--speculative-config`: only the MTP method is supported.
fn parse_draft_depth(config: &str) -> Result<usize, Box<dyn std::error::Error>> {
    let config: Value = serde_json::from_str(config)?;
    if config.get("method").and_then(Value::as_str) != Some("mtp") {
        return Err("--speculative-config: only {\"method\": \"mtp\"} is supported".into());
    }
    let depth = config.get("num_speculative_tokens").and_then(Value::as_u64);
    Ok(depth.ok_or("--speculative-config: num_speculative_tokens missing")? as usize)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("yage: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = match Args::parse(std::env::args().skip(1))? {
        Action::Help => {
            println!("{}", usage());
            return Ok(());
        }
        Action::Version => {
            println!("yage {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Action::Run(cfg) => cfg,
    };
    // SAFETY: before starting Tokio or the engine thread, no other threads exist yet.
    unsafe { yage_kernels::register()? };

    let tekken = Arc::new(Tekken::open(cfg.model_dir.join("tekken.json"))?);
    log(&format!("loading {} ...", cfg.model_dir.display()));
    let engine = Engine::start(
        cfg.model_dir,
        cfg.sequences,
        cfg.max_context,
        cfg.draft_depth,
        cfg.prefix_cache,
        cfg.memory_utilization,
        log,
    )?;
    if tekken.vocab_size() > engine.vocab() {
        return Err(format!("tekken.json has {} tokens, the model {}", tekken.vocab_size(), engine.vocab()).into());
    }
    let app = Arc::new(App { engine, tekken, model: cfg.name });
    let router = api::router(app);
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind((cfg.host.as_str(), cfg.port)).await?;
        log(&format!("serving on http://{}:{}", cfg.host, cfg.port));
        axum::serve(listener, router).with_graceful_shutdown(shutdown_signal()).await
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Action, Box<dyn std::error::Error>> {
        Args::parse(args.iter().map(|s| (*s).to_string()))
    }

    #[test]
    fn cli_parses_defaults_and_inline_values() {
        assert_eq!(parse(&["--help"]).unwrap(), Action::Help);
        assert_eq!(parse(&["-V"]).unwrap(), Action::Version);
        let Action::Run(cfg) = parse(&[
            "--model=/models/NemoChonk",
            "--port",
            "9000",
            "--max-num-seqs=8",
            "--prefix-cache-gb=1.5",
            "--speculative-config",
            r#"{"method":"mtp","num_speculative_tokens":2}"#,
        ])
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(cfg.model_dir, PathBuf::from("/models/NemoChonk"));
        assert_eq!(cfg.name, "NemoChonk");
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.port, 9000);
        assert_eq!(cfg.sequences, 8);
        assert_eq!(cfg.draft_depth, Some(2));
        assert_eq!(cfg.prefix_cache, 3 << 29);
        assert!(parse(&["--model", "/m", "--prefix-cache-gb", "-1"]).is_err());
    }

    #[test]
    fn cli_parses_gpu_memory_utilization() {
        let ratio = |args: &[&str]| match parse(args) {
            Ok(Action::Run(cfg)) => Ok(cfg.memory_utilization),
            Ok(other) => panic!("expected Run, got {other:?}"),
            Err(e) => Err(e.to_string()),
        };
        assert_eq!(ratio(&["--model", "/m"]), Ok(1.0));
        assert_eq!(ratio(&["--model", "/m", "--gpu-memory-utilization", "0.85"]), Ok(0.85));
        assert_eq!(ratio(&["--model", "/m", "--gpu-memory-utilization=1"]), Ok(1.0));
        for bad in ["0", "-0.5", "1.01", "85", "nan", "inf", "", "most"] {
            let err = ratio(&["--model", "/m", "--gpu-memory-utilization", bad]).unwrap_err();
            assert!(err.contains("--gpu-memory-utilization"), "{bad}: {err}");
        }
        assert!(ratio(&["--model", "/m", "--gpu-memory-utilization"]).is_err());
        assert!(usage().contains("--gpu-memory-utilization <ratio>"));
    }

    #[test]
    fn cli_rejects_unknown_or_missing_flags() {
        assert!(parse(&[]).is_err());
        assert!(parse(&["--model", "/m", "--unknown-flag", "1"]).is_err());
        assert!(parse(&["--model"]).is_err());
    }
}
