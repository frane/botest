//! Scoring core for botest.
//!
//! Text goes in, the feature layer and an optional [`Scorer`] run over it, and
//! [`Engine`] fuses both into the report described in docs/scoring.md.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub use botest_features as features;
use botest_features::{Analyzer, FeatureReport, Format, Lang};

pub mod calibration;
#[cfg(feature = "candle")]
pub mod candle;
pub mod edit;
#[cfg(feature = "onnx")]
pub mod onnx;
pub mod report;
pub mod scorer;

pub use calibration::Calibration;
pub use report::*;
pub use scorer::{ModelInfo, Scorer, TokenScore, TokenScores};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Clean,
    Light,
    Moderate,
    Heavy,
}

impl Level {
    pub fn as_str(self) -> &'static str {
        match self {
            Level::Clean => "clean",
            Level::Light => "light",
            Level::Moderate => "moderate",
            Level::Heavy => "heavy",
        }
    }
}

impl std::fmt::Display for Level {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("bad input: {0}")]
    Input(String),
    #[error("model: {0}")]
    Model(anyhow::Error),
}

/// Unrounded scores of one sentence, as used inside the fusion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SentenceScore {
    pub start: usize,
    pub end: usize,
    pub words: usize,
    pub model: Option<f32>,
    pub features: f32,
    pub score: f32,
}

#[derive(Debug, Clone, Default)]
pub struct Options {
    /// None asks the engine to guess, falling back to English.
    pub lang: Option<Lang>,
    pub format: Format,
}

pub struct Engine {
    analyzer: Analyzer,
    scorer: Option<Box<dyn Scorer>>,
    calibration: Calibration,
}

/// Inputs above this size are refused. Scoring is linear, but a server needs a ceiling.
/// A sentence shorter than this is a fragment: a heading, a list label, a signature.
/// The rules still see it, but it is never given a level of its own: it is scored with
/// the sentence next to it inside its own unit, and a unit that is nothing but a
/// fragment carries no mark at all.
pub const MIN_SENTENCE_WORDS: usize = 5;

/// What `resolve_lang` reports when the text gives it nothing to go on.
pub const UNKNOWN_LANG: &str = "und";

pub const MAX_INPUT_BYTES: usize = 1 << 20;

/// The sentences the scorer works on: the segmenter's sentences with fragments folded
/// into the neighbour they belong to, never across a paragraph, heading or list item.
/// The rule layer still sees the original sentences, so a signal that needs a fragment
/// ("The result? Faster builds.") keeps firing.
///
/// `min_words` is the fragment floor for the language: word counting follows UAX #29,
/// which makes every Han character a word of its own, so a language written without
/// spaces between words needs a higher floor to mean the same amount of text.
fn scoring_sentences_with(f: &FeatureReport, min_words: usize) -> Vec<botest_features::Sentence> {
    let mut out: Vec<botest_features::Sentence> = Vec::with_capacity(f.sentences.len());
    for s in &f.sentences {
        match out.last_mut() {
            Some(p) if p.unit == s.unit && (p.words < min_words || s.words < min_words) => {
                p.end = s.end;
                p.words += s.words;
            }
            _ => out.push(s.clone()),
        }
    }
    out
}

/// Language name for a message, so a refusal reads as a sentence rather than a code.
fn lang_name(code: &str) -> &str {
    match code {
        UNKNOWN_LANG => "an unrecognised language",
        "en" => "English",
        "de" => "German",
        "fr" => "French",
        "es" => "Spanish",
        "it" => "Italian",
        "nl" => "Dutch",
        "pt" => "Portuguese",
        other => other,
    }
}

impl Engine {
    pub fn new(analyzer: Analyzer, scorer: Option<Box<dyn Scorer>>, calibration: Calibration) -> Engine {
        Engine { analyzer, scorer, calibration }
    }

    pub fn analyzer(&self) -> &Analyzer {
        &self.analyzer
    }

    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    pub fn model_info(&self) -> Option<&ModelInfo> {
        self.scorer.as_ref().map(|s| s.info())
    }

    pub fn model_out(&self) -> ModelOut {
        match self.model_info() {
            Some(i) => ModelOut { name: i.name.clone(), revision: i.revision.clone(), quant: i.quant.clone() },
            None => ModelOut { name: "none".into(), revision: String::new(), quant: "none".into() },
        }
    }

    /// The language to score in: the caller's, or one the stop words actually support.
    ///
    /// When the guess has no evidence this used to fall back to English, which meant a
    /// German product sheet with almost no function words in it was scored by an
    /// English-only model and called heavy at 0.99. Unknown is not English: it gets the
    /// same refusal as any language this version cannot judge.
    pub fn resolve_lang(&self, text: &str, lang: Option<&Lang>) -> Lang {
        match lang {
            Some(l) => l.clone(),
            None => self.analyzer.guess_lang(text).unwrap_or_else(|| Lang::new(UNKNOWN_LANG)),
        }
    }

    pub fn score(&self, text: &str, opts: &Options) -> Result<Report, Error> {
        self.score_with_sentences(text, opts).map(|(r, _)| r)
    }

    /// The report plus the score of every sentence, flagged or not. For evaluation.
    pub fn score_with_sentences(&self, text: &str, opts: &Options) -> Result<(Report, Vec<SentenceScore>), Error> {
        // Surface attacks (confusables, zero-width characters, odd spacing) are
        // normalised away before anything is measured, and every offset is mapped
        // back so the caller still gets spans into the text it sent.
        let norm = botest_features::normalize(text);
        if norm.changed {
            let (mut report, sents) = self.score_inner(norm.as_str(), opts)?;
            for span in &mut report.spans {
                let r = norm.range_to_original(span.start..span.end);
                span.start = r.start;
                span.end = r.end;
                span.text = text[r].to_string();
                for hit in &mut span.hits {
                    let hr = norm.range_to_original(hit.start..hit.end);
                    hit.start = hr.start;
                    hit.end = hr.end;
                    hit.text = text[hr].to_string();
                }
            }
            for p in &mut report.paragraphs {
                let r = norm.range_to_original(p.start..p.end);
                p.start = r.start;
                p.end = r.end;
            }
            let sents = sents
                .into_iter()
                .map(|mut sc| {
                    let r = norm.range_to_original(sc.start..sc.end);
                    sc.start = r.start;
                    sc.end = r.end;
                    sc
                })
                .collect();
            report.notes.push("normalised the input: confusable letters, invisible characters or odd spacing".into());
            return Ok((report, sents));
        }
        self.score_inner(text, opts)
    }

    /// Whether this version may judge the text at all. A language without a fitted
    /// calibration and a text below the length floor both get no verdict: a missing
    /// level is honest, a clean level would be a claim we cannot support.
    /// The fragment floor for a language: its own when the calibration sets one.
    fn min_sentence_words(&self, lang: &Lang) -> usize {
        self.calibration.for_lang(lang).min_sentence_words.unwrap_or(MIN_SENTENCE_WORDS)
    }

    /// The length floor for a language: its own when the calibration sets one.
    fn min_words_for_model(&self, lang: &Lang) -> usize {
        self.calibration.for_lang(lang).min_words_for_model.unwrap_or(self.calibration.fusion.min_words_for_model)
    }

    fn assessable(&self, lang: &Lang, words: usize) -> Option<String> {
        // Length first. A four-word fragment cannot be identified by language either,
        // but "too short to judge" is the useful half of that truth: the language guess
        // is unreliable *because* the text is short, and more text fixes both.
        if words < self.min_words_for_model(lang) {
            return Some(format!(
                "Too short to judge: this version needs at least {} words in full sentences.",
                self.min_words_for_model(lang)
            ));
        }
        if !self.calibration.for_lang(lang).calibrated {
            let langs: Vec<&str> =
                self.calibration.languages.iter().filter(|(_, c)| c.calibrated).map(|(k, _)| k.as_str()).collect();
            let names: Vec<&str> = langs.iter().map(|c| lang_name(c)).collect();
            let supported = match names.len() {
                0 => "No language is supported in this version.".to_string(),
                1 => format!("Only {} is supported in this version.", names[0]),
                _ => format!("Only {} are supported in this version.", names.join(" and ")),
            };
            return Some(if lang.as_str() == UNKNOWN_LANG {
                format!("The language of this text could not be identified, so it is not assessed. {supported}")
            } else {
                format!("{supported} No assessment.")
            });
        }
        None
    }

    fn score_inner(&self, text: &str, opts: &Options) -> Result<(Report, Vec<SentenceScore>), Error> {
        if text.len() > MAX_INPUT_BYTES {
            return Err(Error::Input(format!("text is {} bytes, the limit is {MAX_INPUT_BYTES}", text.len())));
        }
        let lang = self.resolve_lang(text, opts.lang.as_ref());
        let features = self.analyzer.analyze(text, &lang, opts.format);
        let cal = self.calibration.for_lang(&lang);
        let mut notes = Vec::new();
        if opts.lang.is_none() {
            notes.push(format!("language guessed as {lang}"));
        }
        if !features.rules_known {
            notes.push(format!("no rules for {lang}, structural signals only"));
        }

        // Only sentences long enough to judge count towards the length floor, and both
        // floors come from the language's own calibration when it sets them.
        let min_sentence = self.min_sentence_words(&lang);
        let scored_words: usize = scoring_sentences_with(&features, min_sentence)
            .iter()
            .filter(|s| s.words >= min_sentence)
            .map(|s| s.words)
            .sum();
        if let Some(reason) = self.assessable(&lang, scored_words) {
            notes.push(reason.clone());
            return Ok((
                Report {
                    model: self.model_out(),
                    doc: DocOut {
                        score: None,
                        level: None,
                        confidence: None,
                        low_confidence: true,
                        words: features.word_count,
                        assessable: false,
                        reason: Some(reason),
                    },
                    spans: vec![],
                    summary: SummaryOut { top_signals: vec![], worst_spans: vec![] },
                    paragraphs: vec![],
                    calibration: CalibrationOut { version: self.calibration.version.clone(), calibrated: false },
                    rules: features.rules_digest,
                    lang,
                    notes,
                },
                vec![],
            ));
        }
        let model_tokens = match &self.scorer {
            None => {
                notes.push("no model loaded, feature layer only".into());
                None
            }
            Some(s) if !s.info().supports(&lang) => {
                notes.push(format!("model {} does not cover {lang}, feature layer only", s.info().name));
                None
            }
            Some(_) if features.word_count < self.min_words_for_model(&lang) => {
                let n = features.word_count;
                notes.push(format!(
                    "{n} {} below the {}-word minimum, model skipped",
                    if n == 1 { "word is" } else { "words are" },
                    self.min_words_for_model(&lang)
                ));
                None
            }
            Some(s) => Some(s.score(text, &lang).map_err(Error::Model)?),
        };
        if !cal.calibrated {
            notes.push(format!("calibration {} is not fitted for {lang}", self.calibration.version));
        }
        Ok(self.fuse(text, lang, features, model_tokens.as_ref(), notes))
    }

    fn fuse(
        &self,
        text: &str,
        lang: Lang,
        f: FeatureReport,
        tokens: Option<&TokenScores>,
        notes: Vec<String>,
    ) -> (Report, Vec<SentenceScore>) {
        let cal = self.calibration.for_lang(&lang);
        let t = cal.temperature;
        let probs: Option<Vec<(usize, usize, f32)>> =
            tokens.map(|ts| ts.tokens.iter().map(|k| (k.start, k.end, sigmoid(k.logit / t))).collect());

        struct S {
            start: usize,
            end: usize,
            unit: usize,
            words: usize,
            model: Option<f32>,
            features: f32,
            score: f32,
            hits: Vec<usize>,
            /// False for a fragment: too short to carry a level of its own.
            judged: bool,
        }

        let min_sentence = self.min_sentence_words(&lang);
        let scoring = scoring_sentences_with(&f, min_sentence);
        let mut sents: Vec<S> = Vec::with_capacity(scoring.len());
        for s in &scoring {
            let hits: Vec<usize> = f
                .hits
                .iter()
                .enumerate()
                .filter(|(_, h)| overlaps(h.start, h.end, s.start, s.end))
                .map(|(i, _)| i)
                .collect();
            let feat = 1.0 - hits.iter().map(|&i| 1.0 - f.hits[i].weight.clamp(0.0, 1.0)).product::<f32>();
            let model = probs.as_ref().and_then(|p| {
                // A token belongs to the sentence that contains its midpoint.
                let inside: Vec<f32> =
                    p.iter().filter(|(a, b, _)| (a + b) / 2 >= s.start && (a + b) / 2 < s.end).map(|x| x.2).collect();
                (!inside.is_empty()).then(|| inside.iter().sum::<f32>() / inside.len() as f32)
            });
            let score = match model {
                Some(m) if self.calibration.fusion.features_in_score => {
                    1.0 - (1.0 - feat) * (1.0 - cal.model_weight * m)
                }
                Some(m) => cal.model_weight * m,
                None => feat,
            };
            sents.push(S {
                start: s.start,
                end: s.end,
                unit: s.unit,
                words: s.words.max(1),
                judged: s.words >= min_sentence,
                model,
                features: feat,
                score,
                hits,
            });
        }

        // Document: length-weighted mean plus a share of the gap to the worst decile,
        // over the sentences long enough to judge.
        let judged: Vec<&S> = sents.iter().filter(|s| s.judged).collect();
        let total_words: usize = judged.iter().map(|s| s.words).sum();
        let mean = if total_words == 0 {
            0.0
        } else {
            judged.iter().map(|s| s.score * s.words as f32).sum::<f32>() / total_words as f32
        };
        let mut sorted: Vec<f32> = judged.iter().map(|s| s.score).collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let k = sorted.len().div_ceil(10).max(1).min(sorted.len());
        let worst = if k == 0 { 0.0 } else { sorted[..k].iter().sum::<f32>() / k as f32 };
        let doc_score = (mean + self.calibration.fusion.worst_decile_bonus * (worst - mean).max(0.0)).clamp(0.0, 1.0);

        let paragraphs = f
            .units
            .iter()
            .enumerate()
            .filter_map(|(i, u)| {
                let ss: Vec<&S> = sents.iter().filter(|s| s.unit == i && s.judged).collect();
                let w: usize = ss.iter().map(|s| s.words).sum();
                if w == 0 {
                    return None;
                }
                let score = ss.iter().map(|s| s.score * s.words as f32).sum::<f32>() / w as f32;
                Some(ParagraphOut {
                    start: u.start,
                    end: u.end,
                    score: round(score),
                    level: cal.thresholds.level(score),
                })
            })
            .collect();

        let mut spans: Vec<SpanOut> = Vec::new();
        for s in &sents {
            if !s.judged {
                continue;
            }
            let level = cal.thresholds.level(s.score);
            if level == Level::Clean && s.hits.is_empty() {
                continue;
            }
            let mut signals: Vec<String> = s.hits.iter().map(|&i| f.hits[i].signal.clone()).collect();
            signals.sort();
            signals.dedup();
            spans.push(SpanOut {
                start: s.start,
                end: s.end,
                text: text[s.start..s.end].to_string(),
                score: round(s.score),
                level,
                signals,
                model: s.model.map(round),
                features: round(s.features),
                hits: s
                    .hits
                    .iter()
                    .map(|&i| {
                        let h = &f.hits[i];
                        HitOut {
                            start: h.start,
                            end: h.end,
                            text: h.text.clone(),
                            signal: h.signal.clone(),
                            reason: h.reason.clone(),
                        }
                    })
                    .collect(),
            });
        }

        let mut worst_spans: Vec<usize> = (0..spans.len()).collect();
        worst_spans.sort_by(|&a, &b| spans[b].score.total_cmp(&spans[a].score).then(a.cmp(&b)));
        worst_spans.truncate(3);

        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for h in &f.hits {
            *counts.entry(h.family()).or_default() += 1;
        }
        let mut top: Vec<(&str, usize)> = counts.into_iter().collect();
        top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));

        let model_used = probs.is_some();
        let low_confidence = !model_used || f.word_count < self.calibration.fusion.min_words_for_model;
        let confidence = (f.word_count as f32 / 150.0).min(1.0).sqrt()
            * if model_used { 1.0 } else { 0.6 }
            * if cal.calibrated { 1.0 } else { 0.8 };

        let sentence_scores = sents
            .iter()
            .map(|s| SentenceScore {
                start: s.start,
                end: s.end,
                words: s.words,
                model: s.model,
                features: s.features,
                score: s.score,
            })
            .collect();
        let report = Report {
            model: self.model_out(),
            doc: DocOut {
                score: Some(round(doc_score)),
                level: Some(cal.thresholds.level(doc_score)),
                confidence: Some(round(confidence)),
                low_confidence,
                words: f.word_count,
                assessable: true,
                reason: None,
            },
            spans,
            summary: SummaryOut { top_signals: top.into_iter().map(|(k, _)| k.to_string()).collect(), worst_spans },
            paragraphs,
            calibration: CalibrationOut { version: self.calibration.version.clone(), calibrated: cal.calibrated },
            rules: f.rules_digest,
            lang,
            notes,
        };
        (report, sentence_scores)
    }

    pub fn gate(&self, text: &str, max: f32, opts: &Options) -> Result<GateOut, Error> {
        if !(0.0..=1.0).contains(&max) {
            return Err(Error::Input(format!("max must be between 0 and 1, got {max}")));
        }
        let report = self.score(text, opts)?;
        let Some(score) = report.doc.score else {
            return Err(Error::Input(report.doc.reason.unwrap_or_else(|| "cannot assess this text".into())));
        };
        Ok(GateOut { pass: score <= max, max, score, level: report.doc.level, report })
    }

    pub fn diff(&self, a: &str, b: &str, opts: &Options) -> Result<DiffOut, Error> {
        let ra = self.score(a, opts)?;
        let rb = self.score(b, opts)?;
        let score_delta = match (ra.doc.score, rb.doc.score) {
            (Some(x), Some(y)) => Some(round(y - x)),
            _ => None,
        };
        Ok(DiffOut { edit: edit::edit_ratios(a, b), score_delta, a: ra, b: rb })
    }
}

fn overlaps(a0: usize, a1: usize, b0: usize, b1: usize) -> bool {
    a0 < b1 && b0 < a1
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn round(x: f32) -> f32 {
    (x * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests;
