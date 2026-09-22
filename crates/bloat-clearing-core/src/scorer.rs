//! The model boundary. Everything behind [`Scorer`] can be swapped without
//! touching aggregation, the CLI, the server or the MCP surface.

use bloat_clearing_features::Lang;
use serde::{Deserialize, Serialize};

/// One model token with its byte span in the scored text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenScore {
    pub start: usize,
    pub end: usize,
    /// Log-odds that this token belongs to generic text, before temperature scaling.
    pub logit: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TokenScores {
    /// Sorted by `start`. Tokens may leave gaps (whitespace, markup); they never overlap.
    pub tokens: Vec<TokenScore>,
}

/// What a scorer reports about itself. Shown in every output and in `/health`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub revision: String,
    pub quant: String,
    /// Languages the model was trained on. Other languages skip the model.
    pub languages: Vec<String>,
}

impl ModelInfo {
    pub fn supports(&self, lang: &Lang) -> bool {
        self.languages.iter().any(|l| l == lang.as_str())
    }
}

pub trait Scorer: Send + Sync {
    fn info(&self) -> &ModelInfo;
    fn score(&self, text: &str, lang: &Lang) -> anyhow::Result<TokenScores>;
}

/// A scorer that returns the same logit for every word. For tests and for
/// exercising the contract without a model file.
pub struct ConstantScorer {
    pub info: ModelInfo,
    pub logit: f32,
}

impl ConstantScorer {
    pub fn new(logit: f32) -> ConstantScorer {
        ConstantScorer {
            info: ModelInfo {
                name: "constant".into(),
                revision: "0".into(),
                quant: "none".into(),
                languages: vec!["en".into(), "de".into()],
            },
            logit,
        }
    }
}

impl Scorer for ConstantScorer {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn score(&self, text: &str, _lang: &Lang) -> anyhow::Result<TokenScores> {
        use unicode_segmentation::UnicodeSegmentation;
        let tokens = text
            .unicode_word_indices()
            .map(|(o, w)| TokenScore { start: o, end: o + w.len(), logit: self.logit })
            .collect();
        Ok(TokenScores { tokens })
    }
}
