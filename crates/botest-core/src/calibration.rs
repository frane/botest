//! Per-language temperature, fusion weight and level thresholds, read from JSON.

use std::collections::BTreeMap;

use botest_features::Lang;
use serde::{Deserialize, Serialize};

use crate::Level;

pub const PLACEHOLDER: &str = include_str!("../calibration/placeholder-0.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub version: String,
    #[serde(default)]
    pub note: String,
    pub fusion: Fusion,
    pub default: LangCalibration,
    #[serde(default)]
    pub languages: BTreeMap<String, LangCalibration>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fusion {
    /// γ in docs/scoring.md.
    pub worst_decile_bonus: f32,
    /// Below this many words the model is skipped.
    pub min_words_for_model: usize,
    /// When false, rule hits still mark and explain spans but do not raise scores
    /// while the model runs. Scores fall back to the rules whenever the model is skipped.
    #[serde(default = "yes")]
    pub features_in_score: bool,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LangCalibration {
    pub calibrated: bool,
    /// Words below which this version will not judge a text, when the language needs
    /// a different floor from `Fusion::min_words_for_model`. Word counting follows
    /// UAX #29, which makes every Han character a word, so a language written without
    /// spaces needs a much higher number to mean the same amount of text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_words_for_model: Option<usize>,
    /// Words below which a sentence is a fragment, when the language needs a different
    /// floor from `MIN_SENTENCE_WORDS`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_sentence_words: Option<usize>,
    /// T in docs/scoring.md: token probability is sigmoid(logit / T).
    pub temperature: f32,
    /// λ in docs/scoring.md.
    pub model_weight: f32,
    pub thresholds: Thresholds,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thresholds {
    pub light: f32,
    pub moderate: f32,
    pub heavy: f32,
}

impl Thresholds {
    pub fn level(&self, score: f32) -> Level {
        if score >= self.heavy {
            Level::Heavy
        } else if score >= self.moderate {
            Level::Moderate
        } else if score >= self.light {
            Level::Light
        } else {
            Level::Clean
        }
    }
}

impl Calibration {
    pub fn placeholder() -> Calibration {
        serde_json::from_str(PLACEHOLDER).expect("embedded calibration parses")
    }

    pub fn from_json(s: &str) -> anyhow::Result<Calibration> {
        let c: Calibration = serde_json::from_str(s)?;
        for (lang, l) in c.languages.iter().chain([(&"default".to_string(), &c.default)]) {
            let t = &l.thresholds;
            anyhow::ensure!(
                0.0 < t.light && t.light < t.moderate && t.moderate < t.heavy && t.heavy <= 1.0,
                "calibration {lang}: thresholds must satisfy 0 < light < moderate < heavy <= 1"
            );
            anyhow::ensure!(l.temperature > 0.0, "calibration {lang}: temperature must be positive");
            anyhow::ensure!(
                (0.0..=1.0).contains(&l.model_weight),
                "calibration {lang}: model_weight must be in [0, 1]"
            );
        }
        Ok(c)
    }

    pub fn for_lang(&self, lang: &Lang) -> &LangCalibration {
        self.languages.get(lang.as_str()).unwrap_or(&self.default)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_calibration_is_valid() {
        Calibration::from_json(PLACEHOLDER).unwrap();
    }

    #[test]
    fn levels() {
        let c = Calibration::placeholder();
        let t = &c.for_lang(&Lang::new("en")).thresholds;
        assert_eq!(t.level(0.0), Level::Clean);
        assert_eq!(t.level(t.light), Level::Light);
        assert_eq!(t.level(t.moderate), Level::Moderate);
        assert_eq!(t.level(1.0), Level::Heavy);
    }
}
