//! The JSON contract. The CLI, the HTTP server and the MCP server all emit these types.

use bloat_clearing_features::Lang;
use serde::{Deserialize, Serialize};

use crate::Level;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelOut {
    pub name: String,
    pub revision: String,
    pub quant: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocOut {
    pub score: f32,
    pub level: Level,
    /// A heuristic from text length, model use and calibration state. Not a probability.
    pub confidence: f32,
    pub low_confidence: bool,
    pub words: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HitOut {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub signal: String,
    pub reason: String,
}

/// A sentence that carries at least one signal or scores above `clean`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanOut {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub score: f32,
    pub level: Level,
    pub signals: Vec<String>,
    /// Mean model probability over the sentence's tokens, when the model ran.
    pub model: Option<f32>,
    /// Noisy-OR of the feature hits touching this sentence.
    pub features: f32,
    pub hits: Vec<HitOut>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParagraphOut {
    pub start: usize,
    pub end: usize,
    pub score: f32,
    pub level: Level,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummaryOut {
    /// Signal families ordered by hit count, most frequent first.
    pub top_signals: Vec<String>,
    /// Indices into `spans`, highest score first.
    pub worst_spans: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationOut {
    pub version: String,
    pub calibrated: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub model: ModelOut,
    pub lang: Lang,
    pub doc: DocOut,
    pub spans: Vec<SpanOut>,
    pub summary: SummaryOut,
    pub paragraphs: Vec<ParagraphOut>,
    pub calibration: CalibrationOut,
    pub rules: String,
    /// Plain statements about what ran and what did not.
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateOut {
    pub pass: bool,
    pub max: f32,
    pub score: f32,
    pub level: Level,
    pub report: Report,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    #[serde(default)]
    pub id: Option<String>,
    pub text: String,
    /// A second score from the caller, 0 to 1, higher is better.
    #[serde(default)]
    pub quality: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ranked {
    /// Position of the candidate in the input list.
    pub index: usize,
    pub id: Option<String>,
    pub score: f32,
    pub level: Level,
    pub quality: Option<f32>,
    /// (1 - w) * (1 - score) + w * quality. Higher is better.
    pub combined: f32,
    pub clears_bar: bool,
    pub top_signals: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankOut {
    pub model: ModelOut,
    pub quality_weight: f32,
    pub min_quality: Option<f32>,
    /// Index into the input list of the first entry in `ranking`.
    pub winner: usize,
    pub ranking: Vec<Ranked>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditOut {
    pub chars_a: usize,
    pub chars_b: usize,
    pub words_a: usize,
    pub words_b: usize,
    /// Character Levenshtein distance divided by the longer text's length.
    /// Omitted above the size limit, where word-level is used alone.
    pub char_levenshtein_ratio: Option<f32>,
    /// Word Levenshtein distance divided by the longer text's word count.
    pub word_levenshtein_ratio: f32,
    /// 1 - |A ∩ B| / |A ∪ B| over lowercase word sets.
    pub jaccard_distance: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffOut {
    pub edit: EditOut,
    pub a: Report,
    pub b: Report,
    /// b.doc.score - a.doc.score.
    pub score_delta: f32,
}
