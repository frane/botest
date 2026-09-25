//! The JSON contract. The CLI, the HTTP server and the MCP server all emit these types.

use botest_features::Lang;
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
    /// None when the text cannot be assessed: no calibration for its language, or too
    /// short. A missing score is not a clean score.
    pub score: Option<f32>,
    pub level: Option<Level>,
    /// A heuristic from text length, model use and calibration state. Not a probability.
    pub confidence: Option<f32>,
    pub low_confidence: bool,
    pub words: usize,
    /// False when this version cannot judge the text. `reason` says why, in one sentence.
    pub assessable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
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
    pub level: Option<Level>,
    pub report: Report,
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
    /// b.doc.score - a.doc.score, when both could be assessed.
    pub score_delta: Option<f32>,
}
