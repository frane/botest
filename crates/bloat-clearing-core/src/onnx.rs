//! Stage 1 placeholder scorer: an ONNX sequence classifier run over sentence windows.
//!
//! The model scores whole sequences, not tokens. Each sentence is scored inside a
//! window made of itself and its neighbours in the same paragraph, and every token
//! of that sentence receives the window's logit. The trained token-level model
//! replaces this in slice 3.
//!
//! Everything shape-related comes from the model directory: label order from
//! `config.json`, sequence length from `tokenizer_config.json` and `config.json`,
//! input names from the ONNX graph.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, bail};
use bloat_clearing_features::{Analyzer, Format, Lang, segment};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::Deserialize;
use tokenizers::{Tokenizer, TruncationParams};

use crate::scorer::{ModelInfo, Scorer, TokenScore, TokenScores};

/// `model.toml` in the model directory, written by `bloat-clearing model fetch`.
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub name: String,
    pub repo: String,
    pub revision: String,
    pub quant: String,
    pub languages: Vec<String>,
    pub onnx: String,
    /// ONNX Runtime graph optimisation: "disable", "basic", "extended" or "all".
    /// Int8 graphs give different logits per level, so the level is pinned with the model.
    #[serde(default = "default_optimization")]
    pub optimization: String,
    #[serde(default)]
    pub files: Vec<ManifestFile>,
}

fn default_optimization() -> String {
    "basic".into()
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestFile {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
struct HfConfig {
    id2label: std::collections::BTreeMap<String, String>,
    max_position_embeddings: usize,
    #[serde(default)]
    pad_token_id: Option<i64>,
    #[serde(default)]
    model_type: String,
}

#[derive(Debug, Deserialize)]
struct HfTokenizerConfig {
    #[serde(default)]
    model_max_length: Option<f64>,
}

pub struct OnnxScorer {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    info: ModelInfo,
    analyzer: Analyzer,
    /// Index of the label that means generated text; the other label is its complement.
    positive: usize,
    labels: usize,
    pad_id: i64,
    max_len: usize,
    inputs: Vec<String>,
    batch: usize,
}

/// Words the generated-text label may be called in `id2label`.
const POSITIVE_LABELS: &[&str] = &["ai", "machine", "generated", "fake", "llm", "label_1"];

impl OnnxScorer {
    pub fn load(dir: &Path) -> anyhow::Result<OnnxScorer> {
        let read = |p: &str| -> anyhow::Result<String> {
            let path = dir.join(p);
            std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
        };
        let manifest: Manifest = toml::from_str(&read("model.toml")?).context("parsing model.toml")?;
        let config: HfConfig = serde_json::from_str(&read("config.json")?).context("parsing config.json")?;
        let tok_config: Option<HfTokenizerConfig> =
            read("tokenizer_config.json").ok().and_then(|s| serde_json::from_str(&s).ok());

        let labels = config.id2label.len();
        let positive = config
            .id2label
            .iter()
            .find(|(_, name)| POSITIVE_LABELS.contains(&name.to_lowercase().as_str()))
            .map(|(id, _)| id.parse::<usize>())
            .transpose()?
            .context("config.json id2label has no label for generated text")?;
        if labels == 0 || positive >= labels {
            bail!("config.json id2label is inconsistent: {} labels, positive index {positive}", labels);
        }

        // RoBERTa reserves pad_token_id + 1 positions before the first real one.
        let reserved = if config.model_type == "roberta" { config.pad_token_id.unwrap_or(1) as usize + 1 } else { 0 };
        let mut max_len = config.max_position_embeddings - reserved;
        if let Some(m) = tok_config.and_then(|t| t.model_max_length)
            && m >= 1.0
            && (m as usize) < max_len
        {
            max_len = m as usize;
        }

        let mut tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams { max_length: max_len, ..Default::default() }))
            .map_err(|e| anyhow::anyhow!("tokenizer truncation: {e}"))?;
        tokenizer.with_padding(None);
        let pad_id = config.pad_token_id.unwrap_or(0);

        let onnx_path: PathBuf = dir.join(&manifest.onnx);
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let level = match manifest.optimization.as_str() {
            "disable" => GraphOptimizationLevel::Disable,
            "basic" => GraphOptimizationLevel::Level1,
            "extended" => GraphOptimizationLevel::Level2,
            "all" => GraphOptimizationLevel::Level3,
            other => bail!("model.toml: unknown optimization `{other}`"),
        };
        let session = Session::builder()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_optimization_level(level)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(&onnx_path)
            .with_context(|| format!("loading {}", onnx_path.display()))?;
        let inputs: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
        for name in &inputs {
            if !["input_ids", "attention_mask", "token_type_ids"].contains(&name.as_str()) {
                bail!("model input `{name}` is not supported");
            }
        }

        Ok(OnnxScorer {
            session: Mutex::new(session),
            tokenizer,
            info: ModelInfo {
                name: manifest.name,
                revision: manifest.revision,
                quant: manifest.quant,
                languages: manifest.languages,
            },
            analyzer: Analyzer::new()?,
            positive,
            labels,
            pad_id,
            max_len,
            inputs,
            // Dynamic int8 quantisation computes activation scales over the whole
            // input tensor, so padding and neighbouring rows change every row's
            // logits. One sequence per run keeps scores independent of batching.
            batch: 1,
        })
    }

    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Log-odds of the generated-text label for each input string.
    pub fn logits(&self, texts: &[&str]) -> anyhow::Result<Vec<f32>> {
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(self.batch) {
            let enc =
                self.tokenizer.encode_batch(chunk.to_vec(), true).map_err(|e| anyhow::anyhow!("tokenizing: {e}"))?;
            let width = enc.iter().map(|e| e.len()).max().unwrap_or(1).max(1);
            let n = enc.len();
            let mut ids = vec![self.pad_id; n * width];
            let mut mask = vec![0i64; n * width];
            for (row, e) in enc.iter().enumerate() {
                for (col, &id) in e.get_ids().iter().enumerate() {
                    ids[row * width + col] = id as i64;
                    mask[row * width + col] = 1;
                }
            }
            let shape = [n as i64, width as i64];
            let mut inputs: Vec<(std::borrow::Cow<'_, str>, ort::session::SessionInputValue<'_>)> = Vec::new();
            for name in &self.inputs {
                let data = match name.as_str() {
                    "input_ids" => ids.clone(),
                    "attention_mask" => mask.clone(),
                    _ => vec![0i64; n * width],
                };
                inputs.push((name.clone().into(), Tensor::from_array((shape, data))?.into()));
            }
            let mut session = self.session.lock().map_err(|_| anyhow::anyhow!("model session poisoned"))?;
            let outputs = session.run(inputs)?;
            let (dims, data) = outputs[0].try_extract_tensor::<f32>()?;
            if dims.len() != 2 || dims[0] as usize != n || dims[1] as usize != self.labels {
                bail!("unexpected output shape {dims:?}, wanted [{n}, {}]", self.labels);
            }
            for row in 0..n {
                let r = &data[row * self.labels..(row + 1) * self.labels];
                let logit = if self.labels == 1 {
                    r[0]
                } else {
                    // Log-odds of the positive label against all others, from the softmax.
                    let pos = r[self.positive];
                    let max = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let rest: f32 =
                        r.iter().enumerate().filter(|(i, _)| *i != self.positive).map(|(_, x)| (x - max).exp()).sum();
                    (pos - max) - rest.ln()
                };
                out.push(logit);
            }
        }
        Ok(out)
    }
}

impl Scorer for OnnxScorer {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn score(&self, text: &str, lang: &Lang) -> anyhow::Result<TokenScores> {
        let rules = self.analyzer.rules(lang);
        let doc = segment::segment(text, Format::Plain, &rules.segmentation);
        let mut windows: Vec<&str> = Vec::new();
        let mut centres = Vec::new();
        for u in &doc.units {
            let ss = &doc.sentences[u.sentences.clone()];
            for (i, s) in ss.iter().enumerate() {
                let lo = ss[i.saturating_sub(1)].start;
                let hi = ss[(i + 1).min(ss.len() - 1)].end;
                windows.push(&text[lo..hi]);
                centres.push(s.start..s.end);
            }
        }
        let logits = self.logits(&windows)?;
        let mut tokens = Vec::new();
        for (r, logit) in centres.into_iter().zip(logits) {
            let enc = self.tokenizer.encode(&text[r.clone()], false).map_err(|e| anyhow::anyhow!("tokenizing: {e}"))?;
            for &(a, b) in enc.get_offsets() {
                if a < b {
                    tokens.push(TokenScore { start: r.start + a, end: r.start + b, logit });
                }
            }
        }
        tokens.sort_by_key(|t| t.start);
        Ok(TokenScores { tokens })
    }
}
