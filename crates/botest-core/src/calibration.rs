//! Per-language temperature, fusion weight and level thresholds, read from JSON.

use std::collections::BTreeMap;

use botest_features::Lang;
use serde::{Deserialize, Serialize};

use crate::{Grade, Level};

pub const PLACEHOLDER: &str = include_str!("../calibration/placeholder-0.json");

/// Sentence marking cuts fitted after the shipped calibration was built.
///
/// The model's own `calibration.json` carries no `sentence_mark`, because the measurement
/// that showed one cut is all the signal supports came after it was published, and editing
/// a downloaded file would break the sha256 the manifest verifies it against. So the cuts
/// live here, in a tracked file with the run that produced them written inside it, and are
/// applied only to the calibration version they were fitted against. Any other calibration
/// falls through to the previous behaviour untouched. They move into `calibration.json`
/// itself at the next model release, and this file goes away.
const SENTENCE_MARK: &str = include_str!("../calibration/sentence-mark-r12.json");

/// Colour cuts for the text and its passages, fitted after the shipped calibration was
/// built, for the same reason as `SENTENCE_MARK`: the downloaded `calibration.json` is
/// sha256-verified and cannot be edited. Produced by `eval/levels/fit_colours.py` on the
/// release binary's own scores; each applied only to the calibration version named inside,
/// so a model whose version none of them names gets no colours rather than wrong ones.
const GRADES: &[&str] = &[
    include_str!("../calibration/grade-r12.json"),
    include_str!("../calibration/grade-r17.json"),
    include_str!("../calibration/grade-r18.json"),
];

/// Calibrated AI likelihood tables, fitted by `eval/realuse/fit_confidence.py` on data held
/// out of every test set; each applies only to the calibration version named inside.
const LIKELIHOODS: &[&str] =
    &[include_str!("../calibration/confidence-r12.json"), include_str!("../calibration/confidence-r17.json")];

#[derive(Debug, Deserialize)]
struct LikelihoodFile {
    for_calibration: String,
    bands: Vec<usize>,
    cuts: Vec<f32>,
    table: Vec<Vec<f32>>,
}

/// Of the texts in the fit set with this length band and score bin, the share that were
/// machine-written, at equal priors (0-1). None when no table was fitted for `version`
/// or the text is below the shortest band.
pub fn ai_likelihood(version: &str, grade_score: f32, words: usize) -> Option<f32> {
    static TABLES: std::sync::OnceLock<Vec<LikelihoodFile>> = std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(|| LIKELIHOODS.iter().filter_map(|t| serde_json::from_str(t).ok()).collect());
    let t = tables.iter().find(|t| t.for_calibration == version)?;
    let band = t.bands.iter().filter(|&&b| words >= b).count().checked_sub(1)?;
    let bin = t.cuts.iter().filter(|&&c| grade_score >= c).count();
    t.table.get(band)?.get(bin).copied()
}

#[derive(Debug, Clone, Deserialize)]
struct GradeFile {
    for_calibration: String,
    grade: BTreeMap<String, GradeCuts>,
}

/// Two cuts on `grade_score` (0-3): at or above `polished`, at or above `ai`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cuts {
    pub polished: f32,
    pub ai: f32,
}

impl Cuts {
    pub fn grade(&self, score: f32) -> Grade {
        if score >= self.ai {
            Grade::Ai
        } else if score >= self.polished {
            Grade::Polished
        } else {
            Grade::Human
        }
    }
}

/// Separate cuts for a whole text and for a passage: a passage is short, and short text
/// scores differently, so one set fitted on documents would misread passages.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradeCuts {
    pub text: Cuts,
    pub passage: Cuts,
}

#[derive(Debug, Clone, Deserialize)]
struct SentenceMarkFile {
    for_calibration: String,
    sentence_mark: BTreeMap<String, f32>,
}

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
    /// Levels for a single sentence, when they differ from the document's.
    ///
    /// They should. `thresholds` is set by what the document may claim: at most 5% of
    /// human documents reaching moderate. A document score is the mean of its sentences,
    /// so a threshold tuned on documents marks far more than 5% of sentences, and with
    /// the three levels within 0.05 of each other every marked sentence landed in `heavy`
    /// and the three intensities on the page meant nothing. These are set from how often
    /// each level marks a sentence of ordinary human prose: light 10%, moderate 5%,
    /// heavy 1%. Absent, the document thresholds are used, so older calibrations load
    /// unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sentence_thresholds: Option<Thresholds>,
    /// The one score at or above which a sentence is marked. Not three levels: one cut.
    ///
    /// Measured 2026-11-15 on fixtures/splice_ontopic, where the inserted passage shares
    /// the host document's subject: generated sentences have a median score of 0.00867 and
    /// human ones 0.00712, and the two distributions overlap almost completely. A gap
    /// 0.0016 wide does not carry three intensities, and `sentence_thresholds` fitted at
    /// the rule above produced three cuts within 0.00001 of each other in five of nine
    /// languages. So a sentence is marked or it is not, and the number here is set by one
    /// validation target: at most 1% of human validation sentences carry a mark. Fitted
    /// on the validation split, never on a set a gate measures. On the frozen held-out
    /// human set, four of nine languages meet that target and five exceed it. The
    /// target is not a guarantee for unseen text or a measure of localisation recall.
    ///
    /// Absent, `sentence_thresholds` then `thresholds` decide, so older calibrations load
    /// and behave exactly as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sentence_mark: Option<f32>,
    /// Colour cuts on `grade_score`. Absent, no colour is given, only the score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grade: Option<GradeCuts>,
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

impl LangCalibration {
    /// The level of one sentence. With a single cut a sentence is marked or it is not,
    /// because the measurement behind `sentence_mark` says the three intensities were
    /// never there to report. Without one, the old order applies.
    pub fn sentence_level(&self, score: f32) -> Level {
        match self.sentence_mark {
            Some(cut) if score >= cut => Level::Heavy,
            Some(_) => Level::Clean,
            None => self.sentence_thresholds.as_ref().unwrap_or(&self.thresholds).level(score),
        }
    }
}

impl Calibration {
    /// Fill in `sentence_mark` from the tracked fit when this calibration is the one it was
    /// fitted against and does not carry cuts of its own. A calibration that already has
    /// them, or is a different version, is left exactly as it was.
    fn apply_sentence_marks(&mut self) {
        let f: SentenceMarkFile = match serde_json::from_str(SENTENCE_MARK) {
            Ok(f) => f,
            Err(_) => return,
        };
        if self.version != f.for_calibration {
            return;
        }
        for (lang, cal) in self.languages.iter_mut() {
            if cal.sentence_mark.is_none() {
                cal.sentence_mark = f.sentence_mark.get(lang).copied();
            }
        }
    }

    /// Fill in `grade` from the tracked fit, under the same rule as `apply_sentence_marks`.
    fn apply_grade(&mut self) {
        let Some(f) = GRADES
            .iter()
            .filter_map(|g| serde_json::from_str::<GradeFile>(g).ok())
            .find(|f| f.for_calibration == self.version)
        else {
            return;
        };
        for (lang, cal) in self.languages.iter_mut() {
            if cal.grade.is_none() {
                cal.grade = f.grade.get(lang).copied();
            }
        }
    }

    pub fn placeholder() -> Calibration {
        serde_json::from_str(PLACEHOLDER).expect("embedded calibration parses")
    }

    pub fn from_json(s: &str) -> anyhow::Result<Calibration> {
        let mut c: Calibration = serde_json::from_str(s)?;
        c.apply_sentence_marks();
        c.apply_grade();
        for (lang, l) in c.languages.iter().chain([(&"default".to_string(), &c.default)]) {
            let t = &l.thresholds;
            anyhow::ensure!(
                0.0 < t.light && t.light < t.moderate && t.moderate < t.heavy && t.heavy <= 1.0,
                "calibration {lang}: thresholds must satisfy 0 < light < moderate < heavy <= 1"
            );
            anyhow::ensure!(l.temperature > 0.0, "calibration {lang}: temperature must be positive");
            if let Some(m) = l.sentence_mark {
                anyhow::ensure!(0.0 < m && m <= 1.0, "calibration {lang}: sentence_mark must be in (0, 1]");
            }
            if let Some(g) = l.grade {
                for (what, c) in [("text", g.text), ("passage", g.passage)] {
                    anyhow::ensure!(
                        0.0 <= c.polished && c.polished < c.ai && c.ai <= 3.0,
                        "calibration {lang}: grade {what} cuts must satisfy 0 <= polished < ai <= 3"
                    );
                }
            }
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
    fn likelihood_applies_only_to_its_version_and_rises_with_score() {
        assert_eq!(ai_likelihood("v1-r0", 2.9, 200), None);
        assert!(ai_likelihood("v1-r12-refit", 2.9, 200).unwrap() > 0.9);
        assert_eq!(ai_likelihood("v1-r17", 2.9, 20), None);
        let floor = ai_likelihood("v1-r17", 0.04, 200).unwrap();
        let high = ai_likelihood("v1-r17", 2.9, 200).unwrap();
        assert!(floor < 0.2 && high > 0.9, "{floor} {high}");
    }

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
