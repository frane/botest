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
    ///
    /// Kept because other tools read it, but nothing should be shown to a reader from
    /// it: it is a function of length alone and never looks at the score, so a long
    /// document reads 1.00 whether it landed at 0.02 or on the threshold. Use
    /// `accuracy_at_this_length`, which is a measurement.
    pub confidence: Option<f32>,
    pub low_confidence: bool,
    pub words: usize,
    /// How often this version gets documents of this length right, measured.
    ///
    /// Document AUROC on the round 10 Latin-script held-out sets, 66,000 documents, by
    /// word count: 0.85 below 50, 0.93 to 75, 0.96 to 100, 0.97 to 500, 1.00 above.
    /// This is a property of the length band and not of the document in hand - it does
    /// not say this answer is right, it says how often answers like it are - and that
    /// is the strongest honest claim available. A real per-document certainty needs the
    /// score's distance from the threshold and has not been validated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accuracy_at_this_length: Option<f32>,
    /// False when this version cannot judge the text. `reason` says why, in one sentence.
    pub assessable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// How much of the text reads as machine-worked: the token head's mean expected level,
    /// 0 (untouched) to 3 (generated), with no temperature. `score` answers "generated or
    /// not" and is built to sit near 0 or near 1; this one keeps the middle, which is
    /// where polished text lands. See `eval/levels/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grade_score: Option<f32>,
    /// `grade_score` read through this language's fitted cuts. None when the model did not
    /// run or the calibration carries no cuts for the language.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grade: Option<Grade>,
    /// Calibrated chance (0-1) that a text with this score and length is machine-written,
    /// at equal priors: the share of generated texts among those in the fit set that score
    /// like it. None when no table was fitted for this calibration version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_likelihood: Option<f32>,
    /// Share of the graded words in passages coloured ai: how much of the text reads as
    /// generated. None when there are no graded passages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_share: Option<f32>,
    /// Share of the graded words in passages coloured polished.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polished_share: Option<f32>,
}

/// Three colours and no more, because that is what the measurement carries.
///
/// Held out, in all nine shipped languages: about three texts in four land in the right
/// one of these. A fourth step for light edits (5-20% of words changed) pulled that down
/// to 52-62%: the model reads light edits as human, so `human` here means "human, or
/// touched so lightly it cannot be told apart". `polished` is a human text a model
/// reworked (more than 20% of words changed); `ai` is generated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Grade {
    Human,
    Polished,
    Ai,
}

/// A run of three to five sentences inside one paragraph, scored on its own.
///
/// On its own, not inside the document: a generated passage cut out and scored alone
/// separated from equally long human runs at AUROC 0.93, against 0.86 scored in place
/// (eval/PREREGISTERED_R15.md). Passage colours are less reliable than the document's;
/// `eval/levels/fit_colours.py` prints both.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassageOut {
    pub start: usize,
    pub end: usize,
    pub words: usize,
    pub grade_score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grade: Option<Grade>,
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
    #[serde(default)]
    pub passages: Vec<PassageOut>,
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
