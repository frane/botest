//! The bloat-clearing command line, HTTP server and MCP server.

use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::Context;
use bloat_clearing_core::features::{Analyzer, FAMILIES, Format, Lang};
use bloat_clearing_core::{Calibration, Candidate, Engine, Options, Scorer};
use clap::{Args, Parser, Subcommand};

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
#[command(name = "bloat-clearing", version, about = copy::ABOUT)]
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
    #[arg(long, env = "BLOAT_CLEARING_MODEL_DIR", global = true)]
    pub model_dir: Option<PathBuf>,
    /// Use the rule layer alone, without the model.
    #[arg(long, global = true)]
    pub no_model: bool,
    /// Directory of rules/<lang>/*.toml that replace or add to the built-in rules.
    #[arg(long, env = "BLOAT_CLEARING_RULES_DIR", global = true)]
    pub rules_dir: Option<PathBuf>,
    /// Calibration JSON that replaces the built-in one.
    #[arg(long, env = "BLOAT_CLEARING_CALIBRATION", global = true)]
    pub calibration: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Score a text and print the JSON report.
    Score {
        /// File to read, or - for stdin (the default).
        file: Option<PathBuf>,
        #[command(flatten)]
        e: EngineArgs,
    },
    /// Print a readable report with the flagged spans.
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
    /// Exit 1 when the document score is above --max.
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
    /// Rank candidate texts from least to most generic.
    ///
    /// Pass files, or JSON on stdin: an array of {"id", "text", "quality"}, an object
    /// with a "candidates" array, or one candidate object per line.
    Rerank {
        files: Vec<PathBuf>,
        /// Quality score per file, comma-separated, 0 to 1.
        #[arg(long, value_delimiter = ',')]
        quality: Vec<f32>,
        /// Weight of the quality score in the ranking, 0 to 1.
        #[arg(long, default_value_t = 0.0)]
        quality_weight: f32,
        /// Candidates below this quality rank after all others.
        #[arg(long)]
        min_quality: Option<f32>,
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
    /// Serve the same JSON over HTTP. Texts are never stored.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8177")]
        bind: String,
        /// Requests per minute per client IP. 0 turns the limit off.
        #[arg(long, default_value_t = 60)]
        rate_limit: u32,
        /// Take the client IP from the first X-Forwarded-For entry. Only behind a proxy you control.
        #[arg(long)]
        trust_forwarded_for: bool,
        #[command(flatten)]
        e: EngineArgs,
    },
    /// Run an MCP server on stdio with score, gate and rerank tools.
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
    /// Download the pinned placeholder model and check every file's hash.
    Fetch {
        #[arg(long, env = "BLOAT_CLEARING_MODEL_DIR")]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        quiet: bool,
    },
    /// Print the model directory and whether its files match the pinned hashes.
    Path {
        #[arg(long, env = "BLOAT_CLEARING_MODEL_DIR")]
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

impl From<bloat_clearing_core::Error> for Fail {
    fn from(e: bloat_clearing_core::Error) -> Fail {
        match e {
            bloat_clearing_core::Error::Input(_) => Fail::input(e),
            bloat_clearing_core::Error::Model(_) => Fail::model(e),
        }
    }
}

/// Entry point of the `bloat-clearing` binary.
pub fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(f) => {
            eprintln!("bloat-clearing: {:#}", f.err);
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
    use bloat_clearing_core::candle::{CandleScorer, Precision};
    let quant = std::env::var("BLOAT_CLEARING_QUANT").unwrap_or_else(|_| quant.to_string());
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
    Ok(Box::new(bloat_clearing_core::onnx::OnnxScorer::load(dir).map_err(Fail::model)?))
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
        Cmd::Rerank { files, quality, quality_weight, min_quality, json, no_color, e } => {
            let (candidates, labels) = if files.is_empty() {
                (parse_candidates(&read_input(None)?)?, Vec::new())
            } else {
                if !quality.is_empty() && quality.len() != files.len() {
                    return Err(Fail::input(anyhow::anyhow!(
                        "--quality has {} values for {} files",
                        quality.len(),
                        files.len()
                    )));
                }
                let mut c = Vec::new();
                for (i, f) in files.iter().enumerate() {
                    c.push(Candidate {
                        id: Some(f.display().to_string()),
                        text: read_input(Some(f))?,
                        quality: quality.get(i).copied(),
                    });
                }
                (c, files.iter().map(|f| f.display().to_string()).collect())
            };
            let out = build_engine(&e)?.rerank(
                &candidates,
                quality_weight,
                min_quality,
                &options(&e, files.first().map(|p| p.as_path())),
            )?;
            if json {
                print_json(&out);
            } else {
                print!("{}", render::rerank(&out, &labels, &style(no_color)));
            }
            Ok(EXIT_OK)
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
        Cmd::Serve { bind, rate_limit, trust_forwarded_for, e } => {
            let engine = build_engine(&e)?;
            serve::run(engine, &bind, rate_limit, trust_forwarded_for).map_err(Fail::input)?;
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
            ModelCmd::Path { model_dir } => {
                let dir = model::resolve_dir(model_dir.as_deref());
                let bad = model::verify(&dir, &model::placeholder());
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

/// Candidates from JSON: an array, an object with "candidates", or one object per line.
pub fn parse_candidates(s: &str) -> Result<Vec<Candidate>, Fail> {
    #[derive(serde::Deserialize)]
    struct Wrapped {
        candidates: Vec<Candidate>,
    }
    let t = s.trim();
    if t.starts_with('[') {
        return serde_json::from_str(t).context("parsing candidate array").map_err(Fail::input);
    }
    if let Ok(w) = serde_json::from_str::<Wrapped>(t) {
        return Ok(w.candidates);
    }
    t.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).with_context(|| format!("parsing candidate on line {}", i + 1)).map_err(Fail::input)
        })
        .collect()
}
