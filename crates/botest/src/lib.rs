//! The botest command line, HTTP server and MCP server.

use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::Context;
use botest_core::features::{Analyzer, FAMILIES, Format, Lang};
use botest_core::{Calibration, Engine, Options, Scorer};
use clap::{Args, Parser, Subcommand};

pub mod app;
pub mod copy;
pub mod mcp;
pub mod model;
pub mod render;
pub mod serve;

/// Exit codes. Stable: scripts and CI depend on them.
pub const EXIT_OK: u8 = 0;
pub const EXIT_GATE_FAILED: u8 = 1;
pub const EXIT_BAD_INPUT: u8 = 2;
pub const EXIT_MODEL: u8 = 3;

#[derive(Parser)]
#[command(name = "botest", version, about = copy::ABOUT)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
pub struct EngineArgs {
    /// Language tag. Guessed from the text when left out.
    #[arg(long, global = true)]
    pub lang: Option<String>,
    /// Input format: markdown or plain. Defaults to plain for .txt files, markdown otherwise.
    #[arg(long, global = true)]
    pub format: Option<Format>,
    /// Model directory. Defaults to the cache directory used by `model fetch`.
    #[arg(long, env = "BOTEST_MODEL_DIR", global = true)]
    pub model_dir: Option<PathBuf>,
    /// Use the rule layer alone, without the model.
    #[arg(long, global = true)]
    pub no_model: bool,
    /// Directory of rules/<lang>/*.toml that replace or add to the built-in rules.
    #[arg(long, env = "BOTEST_RULES_DIR", global = true)]
    pub rules_dir: Option<PathBuf>,
    /// Calibration JSON that replaces the built-in one.
    #[arg(long, env = "BOTEST_CALIBRATION", global = true)]
    pub calibration: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Score a text for generated writing and print the JSON report.
    Score {
        /// File to read, or - for stdin (the default).
        file: Option<PathBuf>,
        #[command(flatten)]
        e: EngineArgs,
    },
    /// Print a readable report with the sentences that read as generated.
    #[command(alias = "candidly")]
    Report {
        file: Option<PathBuf>,
        /// Print the JSON report instead.
        #[arg(long)]
        json: bool,
        /// Leave out the full text with highlights.
        #[arg(long)]
        brief: bool,
        #[arg(long)]
        no_color: bool,
        #[command(flatten)]
        e: EngineArgs,
    },
    /// Data hygiene: exit 1 when the document score is above --max.
    Gate {
        file: Option<PathBuf>,
        #[arg(long, default_value_t = 0.4)]
        max: f32,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        no_color: bool,
        #[command(flatten)]
        e: EngineArgs,
    },
    /// Compare a draft with its revision: edit ratios and both scores.
    Diff {
        a: PathBuf,
        b: PathBuf,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        no_color: bool,
        #[command(flatten)]
        e: EngineArgs,
    },
    /// Serve the same JSON over HTTP, and the page at /. Texts are never stored.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8177")]
        bind: String,
        /// Requests per minute per client IP. 0 turns the limit off.
        #[arg(long, default_value_t = 60)]
        rate_limit: u32,
        /// Take the client IP from the first X-Forwarded-For entry. Only behind a proxy you control.
        #[arg(long)]
        trust_forwarded_for: bool,
        /// Serve to a network rather than to this machine: binds 0.0.0.0:8177 unless
        /// --bind says otherwise, keeps the rate limit on, and caps how much text one
        /// request may carry. Binding a port to the world is a decision, so it has to
        /// be asked for rather than arrived at by editing a default.
        #[arg(long)]
        public: bool,
        /// Largest text a single request may carry, in kilobytes. Public mode defaults
        /// to 64; the local default is whatever the core allows.
        #[arg(long)]
        max_kb: Option<usize>,
        #[command(flatten)]
        e: EngineArgs,
    },
    /// Run an MCP server on stdio with the score and gate tools.
    Mcp {
        #[command(flatten)]
        e: EngineArgs,
    },
    /// Manage the model files.
    Model {
        #[command(subcommand)]
        cmd: ModelCmd,
    },
    /// List the signal families and the languages with rules.
    Signals {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ModelCmd {
    /// Download the pinned model and check every file's hash.
    Fetch {
        #[arg(long, env = "BOTEST_MODEL_DIR")]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        quiet: bool,
    },
    /// Use a local model directory: verify its files against the pinned hashes and
    /// point the cache's `default` at it.
    Install {
        /// A directory holding model.safetensors, config.json, head.json,
        /// tokenizer.json and calibration.json.
        dir: PathBuf,
        /// Point the cache at `dir` itself instead of copying into the cache. For
        /// development: a checkpoint directory that is retrained in place.
        #[arg(long)]
        link: bool,
        #[arg(long)]
        quiet: bool,
    },
    /// Print the model directory and whether its files match the pinned hashes.
    Path {
        #[arg(long, env = "BOTEST_MODEL_DIR")]
        model_dir: Option<PathBuf>,
    },
}

/// A failure with its exit code.
pub struct Fail {
    pub code: u8,
    pub err: anyhow::Error,
}

impl Fail {
    pub fn input(err: impl Into<anyhow::Error>) -> Fail {
        Fail { code: EXIT_BAD_INPUT, err: err.into() }
    }
    pub fn model(err: impl Into<anyhow::Error>) -> Fail {
        Fail { code: EXIT_MODEL, err: err.into() }
    }
}

impl From<botest_core::Error> for Fail {
    fn from(e: botest_core::Error) -> Fail {
        match e {
            botest_core::Error::Input(_) => Fail::input(e),
            botest_core::Error::Model(_) => Fail::model(e),
        }
    }
}

/// Entry point of the `botest` binary.
pub fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(f) => {
            eprintln!("botest: {:#}", f.err);
            ExitCode::from(f.code)
        }
    }
}

pub fn build_engine(e: &EngineArgs) -> Result<Engine, Fail> {
    let analyzer = match &e.rules_dir {
        Some(d) => Analyzer::with_rules_dir(d),
        None => Analyzer::new(),
    }
    .map_err(Fail::input)?;
    let calibration = match &e.calibration {
        Some(p) => {
            let s =
                std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display())).map_err(Fail::input)?;
            Calibration::from_json(&s).map_err(Fail::input)?
        }
        // A model directory may carry the calibration fitted for it.
        None => match std::fs::read_to_string(model::resolve_dir(e.model_dir.as_deref()).join("calibration.json")) {
            Ok(s) if !e.no_model => Calibration::from_json(&s).map_err(Fail::model)?,
            _ => Calibration::placeholder(),
        },
    };
    let scorer = if e.no_model { None } else { Some(load_scorer(e.model_dir.as_deref())?) };
    Ok(Engine::new(analyzer, scorer, calibration))
}

/// Picks the scorer from `model.toml`: `format = "candle-modernbert-token"` loads the
/// Candle token model, anything else the ONNX placeholder.
fn load_scorer(dir: Option<&Path>) -> Result<Box<dyn Scorer>, Fail> {
    let dir = model::resolve_dir(dir);
    let manifest = dir.join("model.toml");
    let body = std::fs::read_to_string(&manifest)
        .map_err(|_| Fail::model(anyhow::anyhow!("{} ({})", copy::NO_MODEL, dir.display())))?;
    let table: toml::Table =
        toml::from_str(&body).map_err(|e| Fail::model(anyhow::anyhow!("{}: {e}", manifest.display())))?;
    match table.get("format").and_then(|v| v.as_str()) {
        Some("candle-modernbert-token") => {
            load_candle(&dir, table.get("quant").and_then(|v| v.as_str()).unwrap_or("q8_0"))
        }
        _ => load_onnx(&dir),
    }
}

#[cfg(feature = "candle")]
fn load_candle(dir: &Path, quant: &str) -> Result<Box<dyn Scorer>, Fail> {
    use botest_core::candle::{CandleScorer, Precision};
    let quant = std::env::var("BOTEST_QUANT").unwrap_or_else(|_| quant.to_string());
    let p = match quant.as_str() {
        "f32" => Precision::F32,
        "q8_0" => Precision::Q8_0,
        other => return Err(Fail::model(anyhow::anyhow!("unknown quant `{other}`, expected f32 or q8_0"))),
    };
    Ok(Box::new(CandleScorer::load(dir, p).map_err(Fail::model)?))
}

#[cfg(not(feature = "candle"))]
fn load_candle(_dir: &Path, _quant: &str) -> Result<Box<dyn Scorer>, Fail> {
    Err(Fail::model(anyhow::anyhow!("built without the candle feature")))
}

#[cfg(feature = "onnx")]
fn load_onnx(dir: &Path) -> Result<Box<dyn Scorer>, Fail> {
    Ok(Box::new(botest_core::onnx::OnnxScorer::load(dir).map_err(Fail::model)?))
}

#[cfg(not(feature = "onnx"))]
fn load_onnx(_dir: &Path) -> Result<Box<dyn Scorer>, Fail> {
    Err(Fail::model(anyhow::anyhow!("built without the onnx feature; pass --no-model")))
}

fn read_input(file: Option<&Path>) -> Result<String, Fail> {
    let mut s = String::new();
    match file {
        None => {
            std::io::stdin().read_to_string(&mut s).context("reading stdin").map_err(Fail::input)?;
        }
        Some(p) if p == Path::new("-") => {
            std::io::stdin().read_to_string(&mut s).context("reading stdin").map_err(Fail::input)?;
        }
        Some(p) => {
            s = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display())).map_err(Fail::input)?;
        }
    }
    Ok(s)
}

fn options(e: &EngineArgs, file: Option<&Path>) -> Options {
    let format = e.format.unwrap_or_else(|| match file.and_then(|p| p.extension()).and_then(|x| x.to_str()) {
        Some("txt") | Some("text") => Format::Plain,
        _ => Format::Markdown,
    });
    Options { lang: e.lang.as_deref().map(Lang::new), format }
}

fn print_json<T: serde::Serialize>(v: &T) {
    println!("{}", serde_json::to_string_pretty(v).expect("serialisable"));
}

fn style(no_color: bool) -> render::Style {
    render::Style { color: !no_color && std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none() }
}

fn run(cli: Cli) -> Result<u8, Fail> {
    match cli.cmd {
        Cmd::Score { file, e } => {
            let text = read_input(file.as_deref())?;
            let r = build_engine(&e)?.score(&text, &options(&e, file.as_deref()))?;
            print_json(&r);
            Ok(EXIT_OK)
        }
        Cmd::Report { file, json, brief, no_color, e } => {
            let text = read_input(file.as_deref())?;
            let r = build_engine(&e)?.score(&text, &options(&e, file.as_deref()))?;
            if json {
                print_json(&r);
            } else {
                print!("{}", render::report(&text, &r, &style(no_color), !brief));
            }
            Ok(EXIT_OK)
        }
        Cmd::Gate { file, max, json, no_color, e } => {
            let text = read_input(file.as_deref())?;
            let g = build_engine(&e)?.gate(&text, max, &options(&e, file.as_deref()))?;
            if json {
                print_json(&g);
            } else {
                print!("{}", render::gate(&g, &style(no_color)));
            }
            Ok(if g.pass { EXIT_OK } else { EXIT_GATE_FAILED })
        }
        Cmd::Diff { a, b, json, no_color, e } => {
            let (ta, tb) = (read_input(Some(&a))?, read_input(Some(&b))?);
            let d = build_engine(&e)?.diff(&ta, &tb, &options(&e, Some(&a)))?;
            if json {
                print_json(&d);
            } else {
                print!("{}", render::diff(&d, &style(no_color)));
            }
            Ok(EXIT_OK)
        }
        Cmd::Serve { bind, rate_limit, trust_forwarded_for, public, max_kb, e } => {
            let engine = build_engine(&e)?;
            let bind = if public && bind == "127.0.0.1:8177" { "0.0.0.0:8177".to_string() } else { bind };
            if public && rate_limit == 0 {
                return Err(Fail::input(anyhow::anyhow!(
                    "--public with --rate-limit 0 would serve a model to the internet with no limit at all"
                )));
            }
            let limit_kb = max_kb.unwrap_or(if public { 64 } else { botest_core::MAX_INPUT_BYTES / 1024 });
            serve::run(engine, &bind, rate_limit, trust_forwarded_for, limit_kb * 1024).map_err(Fail::input)?;
            Ok(EXIT_OK)
        }
        Cmd::Mcp { e } => {
            let engine = build_engine(&e)?;
            mcp::run(engine).map_err(Fail::input)?;
            Ok(EXIT_OK)
        }
        Cmd::Model { cmd } => match cmd {
            ModelCmd::Fetch { model_dir, quiet } => {
                let dir = model::resolve_dir(model_dir.as_deref());
                model::fetch(&dir, quiet).map_err(Fail::model)?;
                Ok(EXIT_OK)
            }
            ModelCmd::Install { dir, link, quiet } => {
                model::install(&dir, link, quiet).map_err(Fail::model)?;
                Ok(EXIT_OK)
            }
            ModelCmd::Path { model_dir } => {
                let dir = model::resolve_dir(model_dir.as_deref());
                let bad = model::verify(&dir, &model::manifest());
                println!("{}", dir.display());
                if bad.is_empty() {
                    eprintln!("all pinned files present and verified");
                    Ok(EXIT_OK)
                } else {
                    eprintln!("missing or changed: {}", bad.join(", "));
                    Ok(EXIT_MODEL)
                }
            }
        },
        Cmd::Signals { json } => {
            let a = Analyzer::new().map_err(Fail::input)?;
            let langs: Vec<String> = a.languages().iter().map(|l| l.to_string()).collect();
            if json {
                print_json(&serde_json::json!({ "families": FAMILIES, "languages": langs }));
            } else {
                for f in FAMILIES {
                    println!("{f}");
                }
                println!("languages with rules: {}", langs.join(", "));
            }
            Ok(EXIT_OK)
        }
    }
}
