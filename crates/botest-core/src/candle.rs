//! Token-level scorer: a ModernBERT encoder (mmBERT) with a token classification
//! head, run with Candle in pure Rust.
//!
//! Every dimension, epsilon, activation, bias flag, rope theta and attention
//! pattern is read from `config.json`. Linear layers can run as Q8_0 through
//! `QMatMul`; embeddings, layer norms, rotary tables and attention scores stay f32.
//! The parity tests in `tests/parity.rs` compare this code with PyTorch.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, bail};
use botest_features::Lang;
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{D, DType, Device, IndexOp, Module, Tensor};
use candle_nn::{Embedding, LayerNorm, VarBuilder};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::scorer::{ModelInfo, Scorer, TokenScore, TokenScores};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    Q8_0,
    /// Q8_0-rounded weights expanded back to f32, with f32 activations. Isolates
    /// weight rounding from activation quantisation; used by the parity tests.
    Q8_0Weights,
}

/// The fields of a Hugging Face ModernBERT config that change the computation.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub norm_eps: Option<f64>,
    #[serde(default)]
    pub layer_norm_eps: Option<f64>,
    #[serde(default)]
    pub norm_bias: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default)]
    pub classifier_bias: bool,
    #[serde(default = "gelu")]
    pub hidden_activation: String,
    #[serde(default = "gelu")]
    pub classifier_activation: String,
    pub local_attention: usize,
    #[serde(default)]
    pub global_attn_every_n_layers: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub global_rope_theta: Option<f64>,
    #[serde(default)]
    pub local_rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<BTreeMap<String, RopeParams>>,
    pub max_position_embeddings: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub id2label: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParams {
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: Option<String>,
}

fn gelu() -> String {
    "gelu".into()
}

impl Config {
    fn eps(&self) -> f64 {
        self.norm_eps.or(self.layer_norm_eps).unwrap_or(1e-5)
    }

    /// Whether layer `i` uses sliding-window attention.
    fn is_local(&self, i: usize) -> anyhow::Result<bool> {
        if let Some(t) = &self.layer_types {
            return match t.get(i).map(String::as_str) {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                other => bail!("config.json layer_types[{i}] is {other:?}"),
            };
        }
        let n = self
            .global_attn_every_n_layers
            .context("config.json has neither layer_types nor global_attn_every_n_layers")?;
        Ok(!i.is_multiple_of(n))
    }

    fn theta(&self, local: bool) -> anyhow::Result<f64> {
        let key = if local { "sliding_attention" } else { "full_attention" };
        if let Some(p) = self.rope_parameters.as_ref().and_then(|m| m.get(key)) {
            if let Some(t) = &p.rope_type
                && t != "default"
            {
                bail!("rope_type `{t}` is not supported");
            }
            return Ok(p.rope_theta);
        }
        let t = if local { self.local_rope_theta } else { self.global_rope_theta };
        t.context("config.json has no rope theta")
    }
}

/// The meaning of the head's output columns, from `head.json`: one logit per level,
/// clean to heavy. The genericness score is the expected level over the levels'
/// softmax, divided by the top level index.
#[derive(Debug, Clone, Deserialize)]
pub struct Head {
    pub outputs: usize,
    pub levels: Vec<String>,
    pub score: String,
}

impl Head {
    fn check(&self) -> anyhow::Result<()> {
        if self.levels.len() != self.outputs || self.outputs < 2 {
            bail!("head.json: {} levels for {} outputs", self.levels.len(), self.outputs);
        }
        if self.score != "expected_level" {
            bail!("head.json: score `{}` is not supported", self.score);
        }
        Ok(())
    }

    /// Log-odds of the genericness score for one token's level logits.
    pub fn score_logit(&self, row: &[f32]) -> f32 {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = row.iter().map(|x| (x - m).exp()).collect();
        let z: f32 = e.iter().sum();
        let top = (row.len() - 1) as f32;
        let s = e.iter().enumerate().map(|(k, p)| k as f32 * p).sum::<f32>() / z / top;
        let s = s.clamp(1e-6, 1.0 - 1e-6);
        (s / (1.0 - s)).ln()
    }
}

#[derive(Debug, Clone, Deserialize)]
struct Manifest {
    name: String,
    revision: String,
    languages: Vec<String>,
    #[serde(default = "weights")]
    weights: String,
    /// Weight names (substring match) kept f32 when the rest runs Q8_0.
    #[serde(default)]
    f32_layers: Vec<String>,
}

fn weights() -> String {
    "model.safetensors".into()
}

/// A model directory's small files, as text. The weights travel separately: from a
/// memory map on disk, or as bytes in the browser.
pub struct ModelFiles {
    pub model_toml: String,
    pub config: String,
    pub head: String,
    pub tokenizer: Vec<u8>,
}

impl ModelFiles {
    pub fn read_text(dir: &Path) -> anyhow::Result<ModelFiles> {
        Ok(ModelFiles {
            model_toml: std::fs::read_to_string(dir.join("model.toml")).context("model.toml")?,
            config: std::fs::read_to_string(dir.join("config.json")).context("config.json")?,
            head: std::fs::read_to_string(dir.join("head.json")).context("head.json")?,
            tokenizer: std::fs::read(dir.join("tokenizer.json")).context("tokenizer.json")?,
        })
    }
}

/// Which linear layers run quantised.
struct Quant {
    precision: Precision,
    keep_f32: Vec<String>,
}

impl Quant {
    fn for_layer(&self, name: &str) -> Precision {
        if self.keep_f32.iter().any(|k| name.contains(k.as_str())) { Precision::F32 } else { self.precision }
    }
}

enum Lin {
    F32 { w: Tensor, b: Option<Tensor> },
    Q { w: QMatMul, b: Option<Tensor> },
}

impl Lin {
    fn load(vb: &VarBuilder, name: &str, out: usize, inp: usize, bias: bool, p: Precision) -> anyhow::Result<Lin> {
        let w = vb.get((out, inp), &format!("{name}.weight")).with_context(|| format!("weight {name}"))?;
        let b = if bias { Some(vb.get(out, &format!("{name}.bias"))?) } else { None };
        let blocks = inp.is_multiple_of(GgmlDType::Q8_0.block_size());
        Ok(match p {
            Precision::Q8_0 if blocks => {
                Lin::Q { w: QMatMul::from_qtensor(QTensor::quantize(&w, GgmlDType::Q8_0)?)?, b }
            }
            Precision::Q8_0Weights if blocks => {
                Lin::F32 { w: QTensor::quantize(&w, GgmlDType::Q8_0)?.dequantize(vb.device())?, b }
            }
            _ => Lin::F32 { w, b },
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (y, b) = match self {
            Lin::F32 { w, b } => (x.broadcast_matmul(&w.t()?)?, b),
            Lin::Q { w, b } => (w.forward(x)?, b),
        };
        match b {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

fn act(name: &str, x: &Tensor) -> anyhow::Result<Tensor> {
    Ok(match name {
        "gelu" => x.gelu_erf()?,
        "gelu_pytorch_tanh" | "gelu_new" => x.gelu()?,
        "silu" | "swish" => x.silu()?,
        "relu" => x.relu()?,
        other => bail!("activation `{other}` is not supported"),
    })
}

fn norm(vb: &VarBuilder, name: &str, size: usize, bias: bool, eps: f64) -> anyhow::Result<LayerNorm> {
    let w = vb.get(size, &format!("{name}.weight")).with_context(|| format!("norm {name}"))?;
    let b = if bias { vb.get(size, &format!("{name}.bias"))? } else { Tensor::zeros(size, DType::F32, vb.device())? };
    Ok(LayerNorm::new(w, b, eps))
}

struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(head_dim: usize, theta: f64, max_len: usize, dev: &Device) -> anyhow::Result<Rope> {
        let inv: Vec<f32> =
            (0..head_dim).step_by(2).map(|i| (1.0 / theta.powf(i as f64 / head_dim as f64)) as f32).collect();
        let n = inv.len();
        let inv = Tensor::from_vec(inv, (1, n), dev)?;
        let t = Tensor::arange(0u32, max_len as u32, dev)?.to_dtype(DType::F32)?.reshape((max_len, 1))?;
        let f = t.matmul(&inv)?;
        Ok(Rope { cos: f.cos()?, sin: f.sin()? })
    }
}

struct Layer {
    attn_norm: Option<LayerNorm>,
    wqkv: Lin,
    wo: Lin,
    mlp_norm: LayerNorm,
    wi: Lin,
    mlp_wo: Lin,
    local: bool,
}

pub struct ModernBertTokens {
    cfg: Config,
    emb: Embedding,
    emb_norm: LayerNorm,
    layers: Vec<Layer>,
    final_norm: LayerNorm,
    head_dense: Lin,
    head_norm: LayerNorm,
    classifier: Lin,
    rope_global: Rope,
    rope_local: Rope,
    device: Device,
}

impl ModernBertTokens {
    pub fn load(dir: &Path, precision: Precision, device: &Device) -> anyhow::Result<(ModernBertTokens, Head)> {
        let files = ModelFiles::read_text(dir)?;
        let m: Manifest = toml::from_str(&files.model_toml).context("model.toml")?;
        // SAFETY: the file is memory-mapped read-only and not modified while mapped.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join(&m.weights)], DType::F32, device)? };
        Self::build(&files, vb, precision)
    }

    /// The same model from bytes already in memory: the browser build has no files.
    pub fn from_bytes(
        files: &ModelFiles,
        weights: Vec<u8>,
        precision: Precision,
        device: &Device,
    ) -> anyhow::Result<(ModernBertTokens, Head)> {
        let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, device)?;
        Self::build(files, vb, precision)
    }

    fn build(files: &ModelFiles, vb: VarBuilder, precision: Precision) -> anyhow::Result<(ModernBertTokens, Head)> {
        let device = &vb.device().clone();
        let m: Manifest = toml::from_str(&files.model_toml).context("model.toml")?;
        let mut keep_f32 = m.f32_layers.clone();
        if let Ok(extra) = std::env::var("BOTEST_F32_LAYERS") {
            keep_f32 = extra.split(',').filter(|s| !s.is_empty()).map(String::from).collect();
        }
        let q = Quant { precision, keep_f32 };
        let cfg: Config = serde_json::from_str(&files.config).context("config.json")?;
        let head: Head = serde_json::from_str(&files.head).context("head.json")?;
        head.check()?;
        if !cfg.id2label.is_empty() && cfg.id2label.len() != head.outputs {
            bail!("config.json has {} labels, head.json says {}", cfg.id2label.len(), head.outputs);
        }
        if !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads) {
            bail!("hidden_size {} is not divisible by {} heads", cfg.hidden_size, cfg.num_attention_heads);
        }
        let (h, i, eps) = (cfg.hidden_size, cfg.intermediate_size, cfg.eps());
        let emb = Embedding::new(vb.get((cfg.vocab_size, h), "model.embeddings.tok_embeddings.weight")?, h);
        let emb_norm = norm(&vb, "model.embeddings.norm", h, cfg.norm_bias, eps)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            // Layer 0 has no attention norm: the embedding norm precedes it.
            let attn_norm = if vb.contains_tensor(&format!("{p}.attn_norm.weight")) {
                Some(norm(&vb, &format!("{p}.attn_norm"), h, cfg.norm_bias, eps)?)
            } else {
                None
            };
            layers.push(Layer {
                attn_norm,
                wqkv: Lin::load(
                    &vb,
                    &format!("{p}.attn.Wqkv"),
                    3 * h,
                    h,
                    cfg.attention_bias,
                    q.for_layer(&format!("{p}.attn.Wqkv")),
                )?,
                wo: Lin::load(
                    &vb,
                    &format!("{p}.attn.Wo"),
                    h,
                    h,
                    cfg.attention_bias,
                    q.for_layer(&format!("{p}.attn.Wo")),
                )?,
                mlp_norm: norm(&vb, &format!("{p}.mlp_norm"), h, cfg.norm_bias, eps)?,
                wi: Lin::load(
                    &vb,
                    &format!("{p}.mlp.Wi"),
                    2 * i,
                    h,
                    cfg.mlp_bias,
                    q.for_layer(&format!("{p}.mlp.Wi")),
                )?,
                mlp_wo: Lin::load(
                    &vb,
                    &format!("{p}.mlp.Wo"),
                    h,
                    i,
                    cfg.mlp_bias,
                    q.for_layer(&format!("{p}.mlp.Wo")),
                )?,
                local: cfg.is_local(l)?,
            });
        }
        let final_norm = norm(&vb, "model.final_norm", h, cfg.norm_bias, eps)?;
        let head_dense = Lin::load(&vb, "head.dense", h, h, cfg.classifier_bias, q.for_layer("head.dense"))?;
        let head_norm = norm(&vb, "head.norm", h, cfg.norm_bias, eps)?;
        // The classifier is tiny; it stays f32 at every precision.
        let classifier = Lin::load(&vb, "classifier", head.outputs, h, true, Precision::F32)?;
        let hd = h / cfg.num_attention_heads;
        let rope_global = Rope::new(hd, cfg.theta(false)?, cfg.max_position_embeddings, device)?;
        let rope_local = Rope::new(hd, cfg.theta(true)?, cfg.max_position_embeddings, device)?;

        Ok((
            ModernBertTokens {
                cfg,
                emb,
                emb_norm,
                layers,
                final_norm,
                head_dense,
                head_norm,
                classifier,
                rope_global,
                rope_local,
                device: device.clone(),
            },
            head,
        ))
    }

    pub fn max_len(&self) -> usize {
        self.cfg.max_position_embeddings
    }

    /// Logits for one unpadded sequence of token ids: shape (len, outputs).
    pub fn forward(&self, ids: &[u32]) -> anyhow::Result<Tensor> {
        let n = ids.len();
        if n == 0 || n > self.cfg.max_position_embeddings {
            bail!("sequence length {n} outside 1..={}", self.cfg.max_position_embeddings);
        }
        let (h, heads) = (self.cfg.hidden_size, self.cfg.num_attention_heads);
        let hd = h / heads;
        let x = Tensor::new(ids, &self.device)?.unsqueeze(0)?;
        let mut x = self.emb_norm.forward(&self.emb.forward(&x)?)?;

        // Sliding window: a token sees others within local_attention / 2 positions.
        let half = self.cfg.local_attention / 2;
        let local_mask: Vec<f32> = (0..n)
            .flat_map(|i| (0..n).map(move |j| if i.abs_diff(j) > half { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let local_mask = Tensor::from_vec(local_mask, (1, 1, n, n), &self.device)?;
        let scale = 1.0 / (hd as f64).sqrt();

        for layer in &self.layers {
            let residual = x.clone();
            let y = match &layer.attn_norm {
                Some(nm) => nm.forward(&x)?,
                None => x.clone(),
            };
            let qkv = layer.wqkv.forward(&y)?.reshape((1, n, 3, heads, hd))?.permute((2, 0, 3, 1, 4))?;
            let (q, k, v) = (qkv.i(0)?.contiguous()?, qkv.i(1)?.contiguous()?, qkv.i(2)?.contiguous()?);
            let rope = if layer.local { &self.rope_local } else { &self.rope_global };
            let q = candle_nn::rotary_emb::rope(&q, &rope.cos, &rope.sin)?;
            let k = candle_nn::rotary_emb::rope(&k, &rope.cos, &rope.sin)?;
            let mut att = (q.matmul(&k.t()?)? * scale)?;
            if layer.local {
                att = att.broadcast_add(&local_mask)?;
            }
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            let o = att.matmul(&v)?.transpose(1, 2)?.reshape((1, n, h))?;
            x = (residual + layer.wo.forward(&o)?)?;

            let y = layer.mlp_norm.forward(&x)?;
            let y = layer.wi.forward(&y)?;
            let parts = y.chunk(2, D::Minus1)?;
            let y = (act(&self.cfg.hidden_activation, &parts[0])? * &parts[1])?;
            x = (x + layer.mlp_wo.forward(&y)?)?;
        }
        let x = self.final_norm.forward(&x)?;
        let x = act(&self.cfg.classifier_activation, &self.head_dense.forward(&x)?)?;
        let x = self.head_norm.forward(&x)?;
        Ok(self.classifier.forward(&x)?.squeeze(0)?)
    }
}

/// The slice 3 scorer: whole-text token classification.
pub struct CandleScorer {
    model: ModernBertTokens,
    head: Head,
    tokenizer: Tokenizer,
    info: ModelInfo,
    bos: Option<u32>,
    eos: Option<u32>,
    /// Longest chunk fed to the encoder, special tokens included.
    chunk: usize,
}

impl CandleScorer {
    pub fn load(dir: &Path, precision: Precision) -> anyhow::Result<CandleScorer> {
        let device = default_device()?;
        let (model, head) = ModernBertTokens::load(dir, precision, &device)?;
        Self::assemble(model, head, &ModelFiles::read_text(dir)?, precision)
    }

    /// The scorer from bytes in memory, on the CPU: what the browser build loads.
    pub fn from_bytes(files: &ModelFiles, weights: Vec<u8>, precision: Precision) -> anyhow::Result<CandleScorer> {
        let (model, head) = ModernBertTokens::from_bytes(files, weights, precision, &Device::Cpu)?;
        Self::assemble(model, head, files, precision)
    }

    fn assemble(
        model: ModernBertTokens,
        head: Head,
        files: &ModelFiles,
        precision: Precision,
    ) -> anyhow::Result<CandleScorer> {
        let manifest: Manifest = toml::from_str(&files.model_toml)?;
        // What ran, not what the manifest asked for: BOTEST_F32_LAYERS overrides it.
        let kept_f32: Vec<String> = match std::env::var("BOTEST_F32_LAYERS") {
            Ok(v) => v.split(',').filter(|s| !s.is_empty()).map(String::from).collect(),
            Err(_) => manifest.f32_layers.clone(),
        };
        let mut tokenizer =
            Tokenizer::from_bytes(&files.tokenizer).map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
        tokenizer.with_truncation(None).map_err(|e| anyhow::anyhow!("{e}"))?;
        tokenizer.with_padding(None);
        let chunk = model.max_len().min(1024);
        Ok(CandleScorer {
            bos: model.cfg.bos_token_id,
            eos: model.cfg.eos_token_id,
            model,
            head,
            tokenizer,
            info: ModelInfo {
                name: manifest.name,
                revision: manifest.revision,
                // The exception list is part of the answer to "what precision ran":
                // "q8_0" alone would overstate it when the whole feed-forward is f32.
                quant: {
                    let base = match precision {
                        Precision::F32 => "f32",
                        Precision::Q8_0 => "q8_0",
                        Precision::Q8_0Weights => "q8_0-weights",
                    };
                    match (precision, kept_f32.as_slice()) {
                        (Precision::F32, _) | (_, []) => base.to_string(),
                        (_, keep) => format!("{base} except {}", keep.join(", ")),
                    }
                },
                languages: manifest.languages,
            },
            chunk,
        })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Full logits for a sequence of ids, special tokens included, as rows.
    pub fn logits_for_ids(&self, ids: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(self.model.forward(ids)?.to_vec2::<f32>()?)
    }
}

fn default_device() -> anyhow::Result<Device> {
    #[cfg(feature = "metal")]
    if let Ok(d) = Device::new_metal(0) {
        return Ok(d);
    }
    Ok(Device::Cpu)
}

impl Scorer for CandleScorer {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn score(&self, text: &str, _lang: &Lang) -> anyhow::Result<TokenScores> {
        let enc = self.tokenizer.encode(text, false).map_err(|e| anyhow::anyhow!("tokenizing: {e}"))?;
        let (ids, offsets) = (enc.get_ids(), enc.get_offsets());
        let specials = self.bos.is_some() as usize + self.eos.is_some() as usize;
        let body = self.chunk - specials;
        // Chunks overlap; each token is taken from the chunk where it sits farthest
        // from an edge, so the emitted ranges tile the text exactly once.
        let overlap = body / 4;
        let first = self.bos.is_some() as usize;
        let mut tokens: Vec<TokenScore> = Vec::with_capacity(ids.len());
        let mut start = 0;
        loop {
            let end = (start + body).min(ids.len());
            let mut seq = Vec::with_capacity(end - start + specials);
            seq.extend(self.bos);
            seq.extend_from_slice(&ids[start..end]);
            seq.extend(self.eos);
            let rows = if end > start { self.logits_for_ids(&seq)? } else { Vec::new() };
            let emit_from = if start == 0 { 0 } else { start + overlap / 2 };
            let emit_to = if end == ids.len() { end } else { end - overlap / 2 };
            for t in emit_from..emit_to {
                let (a, b) = offsets[t];
                if a < b {
                    tokens.push(TokenScore {
                        start: a,
                        end: b,
                        logit: self.head.score_logit(&rows[t - start + first]),
                    });
                }
            }
            if end == ids.len() {
                break;
            }
            start = end - overlap;
        }
        Ok(TokenScores { tokens })
    }
}
