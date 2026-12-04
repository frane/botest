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
    /// Alternative aggregations of the same token logits this sentence covers.
    ///
    /// `model` is the mean of `sigmoid(logit / T)`: it squashes each token first and then
    /// averages, which flattens the few confident tokens a short generated run actually
    /// carries. These are the same tokens combined without that loss, so a sentence-level
    /// discriminant can be chosen on measurement rather than on the one aggregation that
    /// happened to be written first. `None` when the model did not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agg: Option<SentenceAgg>,
}

/// Token-logit aggregations for one sentence, before any temperature or threshold.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SentenceAgg {
    /// Tokens whose midpoint lies in the sentence.
    pub tokens: usize,
    /// Mean of the raw logits: the same average, taken before the squash instead of after.
    pub mean_logit: f32,
    /// The single most machine-like token.
    pub max_logit: f32,
    /// Mean of the three highest logits, or of all of them when there are fewer.
    pub top3_logit: f32,
    /// Share of tokens whose logit is above zero.
    pub share_positive: f32,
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

/// How often this version judges a document of this length correctly.
///
/// Document AUROC on the round 10 Latin-script held-out sets, 66,000 documents, by word
/// count. Published rather than computed so that what the product tells a reader is the
/// number a script in this repository produced, and so that it is obviously stale when
/// the model changes: `eval/accuracy_by_length.py` regenerates it.
///
/// This is a property of the length band, not of the document in hand. It does not say
/// this answer is right; it says how often answers like it are. That is the strongest
/// honest claim available, and it is not what the old `confidence` field offered - that
/// was `sqrt(words / 150)`, a length gauge with a name that implied certainty.
pub const ACCURACY_BY_LENGTH: &[(usize, f32)] =
    &[(50, 0.85), (75, 0.93), (100, 0.96), (150, 0.97), (500, 0.97), (usize::MAX, 1.00)];

/// The measured accuracy for a document of `words` words.
pub fn accuracy_at_length(words: usize) -> f32 {
    ACCURACY_BY_LENGTH.iter().find(|(upto, _)| words < *upto).map_or(1.00, |(_, a)| *a)
}

/// Below this many words a score is returned but marked low confidence.
///
/// Not a guess. Document AUROC on the round 10 Latin-script held-out sets, 66,000
/// documents, is 0.850 for texts of 30-50 words against 0.975 at 100-150 and 1.000
/// past 500. The 30-word floor in the calibration decides whether the model runs at
/// all; this decides whether the answer should be presented as a firm one.
pub const SHORT_TEXT_WORDS: usize = 50;

/// Below this many words a text is never graded human: an uncoloured short text has no
/// grade, and reads "too short to judge", not "human-written".
///
/// Measured on everyday email, 2026-12-02 (`eval/realuse/auroc.py`): separating 1,304
/// held-out human emails from 1,177 generated messages, AUROC is 0.84 under 60 words and
/// 0.98 at 60-120, the same for rounds 12, 17 and 18. Under 60 words most generated
/// messages score like human ones, so "human" there is a guess. Orange and red stay: they
/// are fitted to colour about 3% of human texts at any length.
pub const UNDECIDED_HUMAN_WORDS: usize = 60;

/// Smallest window a passage is scored in. See `passages` in `Engine::report`.
pub const WINDOW_WORDS: usize = 60;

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
/// The English name of a language, for the one line a reader gets when their text is
/// not assessed. An unknown code is returned unchanged rather than guessed at: a code
/// in the message is honest, an invented name is not.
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
        "ru" => "Russian",
        "ja" => "Japanese",
        "zh" => "Chinese",
        "ko" => "Korean",
        "ar" => "Arabic",
        "pl" => "Polish",
        "tr" => "Turkish",
        "id" => "Indonesian",
        "hi" => "Hindi",
        "sv" => "Swedish",
        "da" => "Danish",
        "no" | "nb" => "Norwegian",
        "fi" => "Finnish",
        "cs" => "Czech",
        "uk" => "Ukrainian",
        "el" => "Greek",
        "he" => "Hebrew",
        "ro" => "Romanian",
        "hu" => "Hungarian",
        "vi" => "Vietnamese",
        "th" => "Thai",
        other => other,
    }
}

/// "English", "English and German", "English, German and Spanish". The two-item case
/// takes no comma and the longer one does, which is the difference between a sentence a
/// person wrote and a list a program printed.
fn list(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [one] => one.to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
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
            for p in &mut report.passages {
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
            // Sorted by the name that is printed, not by the code behind it: the codes
            // put German before English, which is correct and reads like a mistake.
            let mut names: Vec<&str> = self
                .calibration
                .languages
                .iter()
                .filter(|(_, c)| c.calibrated)
                .map(|(k, _)| lang_name(k.as_str()))
                .collect();
            names.sort_unstable();
            let supported = match names.len() {
                0 => "No language is supported in this version.".to_string(),
                _ => format!("Supported: {}.", list(&names)),
            };
            // Naming the language that was detected matters: a reader who is told only
            // that their language is unsupported cannot tell a correct refusal from a
            // detector that guessed wrong, and the second is the one worth complaining
            // about.
            return Some(match (lang.as_str(), lang_name(lang.as_str())) {
                (UNKNOWN_LANG, _) => {
                    format!("The language of this text could not be identified, so it is not assessed. {supported}")
                }
                (code, name) if name == code => {
                    format!("This version does not assess this language ({code}). {supported}")
                }
                (_, name) => format!("This version does not assess {name}. {supported}"),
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
                        // No score, so no accuracy to quote for it. A refusal that
                        // carried one would read as a judgement with a number on it.
                        accuracy_at_this_length: None,
                        low_confidence: true,
                        words: features.word_count,
                        assessable: false,
                        reason: Some(reason),
                        grade_score: None,
                        grade: None,
                        ai_likelihood: None,
                        ai_share: None,
                        polished_share: None,
                    },
                    spans: vec![],
                    summary: SummaryOut { top_signals: vec![], worst_spans: vec![] },
                    paragraphs: vec![],
                    passages: vec![],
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
        // The same tokens, unsquashed. Kept separately so that `model` and therefore every
        // document score stays bit-for-bit what it was while alternatives are measured.
        let raw: Option<Vec<(usize, usize, f32)>> =
            tokens.map(|ts| ts.tokens.iter().map(|k| (k.start, k.end, k.logit)).collect());

        struct S {
            start: usize,
            end: usize,
            unit: usize,
            words: usize,
            model: Option<f32>,
            features: f32,
            score: f32,
            agg: Option<SentenceAgg>,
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
            let agg = raw.as_ref().and_then(|p| {
                let mut inside: Vec<f32> =
                    p.iter().filter(|(a, b, _)| (a + b) / 2 >= s.start && (a + b) / 2 < s.end).map(|x| x.2).collect();
                if inside.is_empty() {
                    return None;
                }
                let n = inside.len();
                let mean_logit = inside.iter().sum::<f32>() / n as f32;
                let share_positive = inside.iter().filter(|x| **x > 0.0).count() as f32 / n as f32;
                inside.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                let max_logit = inside[0];
                let k = n.min(3);
                let top3_logit = inside[..k].iter().sum::<f32>() / k as f32;
                Some(SentenceAgg { tokens: n, mean_logit, max_logit, top3_logit, share_positive })
            });
            sents.push(S {
                start: s.start,
                end: s.end,
                unit: s.unit,
                words: s.words.max(1),
                agg,
                judged: s.words >= min_sentence && is_prose(&text[s.start..s.end]),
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

        // Grade: the head's mean expected level over every token, 0 (untouched) to 3
        // (generated), unsquashed by the temperature, so the middle survives.
        let grade_score: Option<f32> = raw
            .as_ref()
            .and_then(|p| (!p.is_empty()).then(|| p.iter().map(|x| 3.0 * sigmoid(x.2)).sum::<f32>() / p.len() as f32));

        // Passages from overlapping windows. Every run of neighbouring judged sentences that
        // reaches WINDOW_WORDS is scored on its own (the shortest such run from each
        // sentence, and the next longer one), and each sentence takes the strongest score of
        // any window it sits in. One fixed cut into blocks of about four sentences averaged a
        // strong line with weak ones: in a real generated email the same sentences scored
        // 0.04 in one block and 2.76 grouped differently. Neighbouring sentences with the same
        // colour then form one passage.
        // Windows of at least WINDOW_WORDS: at the model's 30-word floor a window spiked to
        // the top score on a third of human German emails and on a news report; at 60 words
        // those stayed at the floor and the generated emails stayed flagged. A text shorter
        // than that is one window.
        let js: Vec<&S> = sents.iter().filter(|s| s.judged).collect();
        let total: usize = js.iter().map(|s| s.words).sum();
        let floor = WINDOW_WORDS.max(self.min_words_for_model(&lang)).min(total.max(1));
        let mut best = vec![f32::NEG_INFINITY; js.len()];
        if let (Some(sc), true) = (&self.scorer, tokens.is_some()) {
            let mut seen = std::collections::HashSet::new();
            for i in 0..js.len() {
                let mut words = 0;
                let mut j = i;
                while j < js.len() && words < floor {
                    words += js[j].words;
                    j += 1;
                }
                if words < floor {
                    break;
                }
                for end in [j, (j + 1).min(js.len())] {
                    if !seen.insert((i, end)) {
                        continue;
                    }
                    let Ok(ts) = sc.score(&text[js[i].start..js[end - 1].end], &lang) else { continue };
                    if ts.tokens.is_empty() {
                        continue;
                    }
                    let g = ts.tokens.iter().map(|k| 3.0 * sigmoid(k.logit)).sum::<f32>() / ts.tokens.len() as f32;
                    for b in &mut best[i..end] {
                        *b = b.max(g);
                    }
                }
            }
        }
        let mut passages: Vec<PassageOut> = Vec::new();
        for (s, &g) in js.iter().zip(&best) {
            if !g.is_finite() {
                continue;
            }
            let grade = cal.grade.map(|c| c.passage.grade(g));
            match passages.last_mut() {
                Some(p) if p.grade == grade && p.end <= s.start => {
                    p.end = s.end;
                    p.words += s.words;
                    p.grade_score = p.grade_score.max(g);
                }
                _ => passages.push(PassageOut { start: s.start, end: s.end, words: s.words, grade_score: g, grade }),
            }
        }
        // The text reads at its strongest passage, not only at its average: a passage well
        // above the human floor is a signal, and averaging it with the rest of the text threw
        // it away. A short email with one strongly generated paragraph scored 0.04 as a whole
        // and 0.86 in that paragraph.
        let grade_score = grade_score.map(|g| passages.iter().map(|p| p.grade_score).fold(g, f32::max));
        let grade = grade_score.and_then(|g| cal.grade.map(|c| c.text.grade(g)));
        let mut passages = passages;
        if let (Some(c), Some(g)) = (cal.grade, grade) {
            // A passage that lifts the text carries the text's colour, so the mark is on the page.
            for p in &mut passages {
                let pg = c.text.grade(p.grade_score);
                if pg > Grade::Human && p.grade.map_or(true, |x| x < pg) && pg <= g {
                    p.grade = Some(pg);
                }
            }
        }
        // Share of the graded words in each colour: how much of the text reads as generated.
        let share = |want: Grade| -> Option<f32> {
            let total: usize = passages.iter().map(|p| p.words).sum();
            (total > 0 && cal.grade.is_some()).then(|| {
                passages.iter().filter(|p| p.grade == Some(want)).map(|p| p.words).sum::<usize>() as f32 / total as f32
            })
        };
        let (ai_share, polished_share) = (share(Grade::Ai), share(Grade::Polished));
        // The whole text never reads cleaner than its own passages: red when red passages
        // hold half its graded words, at least polished when coloured ones do. The text cuts
        // are fitted on texts of one kind throughout; a text that is half generated sits
        // between them and the passages are what see it.
        let floor = match (ai_share, polished_share) {
            (Some(a), _) if a >= 0.5 => Some(Grade::Ai),
            (Some(a), Some(p)) if a + p >= 0.5 => Some(Grade::Polished),
            _ => None,
        };
        let grade = match (grade, floor) {
            (Some(g), Some(f)) => Some(g.max(f)),
            (g, _) => g,
        };
        // In a text that reads as AI-written, a passage the model already finds polished is
        // part of that text, not a separate lighter one: it shows red, so the colours on the
        // page never contradict the verdict above them. Human passages stay unmarked.
        let grade = if grade == Some(Grade::Human) && f.word_count < UNDECIDED_HUMAN_WORDS { None } else { grade };
        let mut passages = passages;
        if grade == Some(Grade::Ai) {
            for p in &mut passages {
                if p.grade == Some(Grade::Polished) {
                    p.grade = Some(Grade::Ai);
                }
            }
        }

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
                Some(ParagraphOut { start: u.start, end: u.end, score: round(score), level: cal.sentence_level(score) })
            })
            .collect();

        let mut spans: Vec<SpanOut> = Vec::new();
        for s in &sents {
            if !s.judged {
                continue;
            }
            let level = cal.sentence_level(s.score);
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
        // Accuracy is a function of length, and the drop below SHORT_TEXT_WORDS is not
        // gentle. Measured on the round 10 Latin-script held-out documents, 66,000 of
        // them, document AUROC by length:
        //
        //    30-50 words   0.850      100-150   0.975
        //    50-75         0.932      150-250   0.969
        //    75-100        0.955      500+      1.000
        //
        // A text just over the floor is twelve points below the bar a language has to
        // clear to ship at all, so answering with the same confidence as a 600-word
        // essay misrepresents it. The score is still returned - refusing twice over
        // would be worse - but it is marked low confidence and says why.
        let short = f.word_count < SHORT_TEXT_WORDS;
        let low_confidence = !model_used || f.word_count < self.calibration.fusion.min_words_for_model || short;
        let mut notes = notes;
        if short && model_used {
            notes.push(format!(
                "short text: {} words. Below {SHORT_TEXT_WORDS} this version is markedly less \
                 reliable - document AUROC 0.85 at 30-50 words against 0.97 above 100 - so read \
                 this as a weak signal, not a finding.",
                f.word_count
            ));
        }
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
                agg: s.agg,
            })
            .collect();
        let report = Report {
            model: self.model_out(),
            doc: DocOut {
                // Full precision, not three decimals. The level below is decided on the
                // unrounded score, so rounding here only ever degraded what a reader -
                // including our own evaluator - could see. Near zero, where every human
                // document sits, three decimals is not resolution at all: on a German
                // held-out sample 1,075 of 1,200 human documents printed as exactly
                // 0.002, and 28% of Dutch ones as exactly 0.003 - the same value as that
                // language's flagging threshold. Every false-positive rate we have
                // published for the low-threshold languages was therefore decided by
                // which side of a rounding step a document happened to land on, which is
                // why the same threshold measured 5% on one human pool and 34% on
                // another. Display rounds; the number does not.
                score: Some(doc_score),
                level: Some(cal.thresholds.level(doc_score)),
                confidence: Some(round(confidence)),
                accuracy_at_this_length: model_used.then(|| accuracy_at_length(f.word_count)),
                low_confidence,
                words: f.word_count,
                assessable: true,
                reason: None,
                grade_score,
                grade,
                ai_likelihood: grade_score
                    .and_then(|g| calibration::ai_likelihood(&self.calibration.version, g, f.word_count))
                    .map(round),
                ai_share,
                polished_share,
            },
            spans,
            summary: SummaryOut { top_signals: top.into_iter().map(|(k, _)| k.to_string()).collect(), worst_spans },
            paragraphs,
            passages,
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

/// Whether a segment is prose - something a reader wrote in sentences - rather than the
/// furniture around it: a quoted mail header, a contact block, a separator rule, an
/// address, a signature line.
///
/// This exists because the window marked a fax number as strongly machine-written. It
/// had to: the segment was long enough to pass the word floor, so it was scored, and
/// the scorer has no way to say "this is not writing". Nothing about `+49 (0)30 3901
/// 7438` is evidence either way, and reporting a confident verdict on it is a claim the
/// measurement does not support.
///
/// The rules are structural and deliberately conservative - letters against characters,
/// punctuation, a short list of mail-header keys - because the cost of being wrong is
/// asymmetric. Dropping a real sentence loses one mark in a document that has others;
/// keeping a phone number invents a judgement about a phone number.
fn is_prose(segment: &str) -> bool {
    let t = segment.trim();
    if t.is_empty() {
        return false;
    }

    // A rule drawn across the page, which is what separates a forwarded message from
    // the message that forwarded it.
    if t.chars().take_while(|c| "-=_*~".contains(*c)).count() >= 3 {
        return false;
    }

    // The keys of a quoted header, in the languages this ships in. A short, dull list
    // beats a clever rule here: these are the exact strings mail clients emit, and a
    // line that opens with one is never a sentence somebody wrote.
    const HEADER_KEYS: &[&str] = &[
        "from:",
        "to:",
        "cc:",
        "bcc:",
        "subject:",
        "date:",
        "sent:",
        "reply-to:",
        "forwarded message",
        "von:",
        "an:",
        "betreff:",
        "gesendet:",
        "kopie:",
        "de:",
        "para:",
        "asunto:",
        "fecha:",
        "enviado:",
        "da:",
        "a:",
        "oggetto:",
        "data:",
        "inviato:",
        "objet:",
        "envoyé:",
        "aan:",
        "onderwerp:",
        "verzonden:",
        "kimden:",
        "kime:",
        "konu:",
        "tarih:",
        "od:",
        "do:",
        "temat:",
        "wysłano:",
    ];
    let lower = t.to_lowercase();
    if HEADER_KEYS.iter().any(|k| lower.starts_with(k)) {
        return false;
    }
    // A header block that the sentence splitter ran together, and the attribution line
    // a reply puts above a quote. Two keys anywhere, or an address in angle brackets,
    // is a header wherever it sits in the segment.
    if HEADER_KEYS.iter().filter(|k| lower.contains(**k)).count() >= 2 {
        return false;
    }
    if t.contains('<') && t.contains('@') && t.contains('>') {
        return false;
    }

    // Mostly not letters: phone and fax numbers, postcodes, reference numbers, dates.
    // The ratio is over characters that carry meaning, so spaces do not dilute it.
    let dense: Vec<char> = t.chars().filter(|c| !c.is_whitespace()).collect();
    let letters = dense.iter().filter(|c| c.is_alphabetic()).count();
    if dense.is_empty() || (letters as f32) / (dense.len() as f32) < 0.55 {
        return false;
    }

    let words: Vec<&str> = t.split_whitespace().collect();

    // An address or a link, standing on its own. A sentence that happens to mention one
    // keeps its other words, so what is tested is what is left when the address is
    // taken out: a contact line is nothing else.
    let has_contact =
        t.contains('@') || lower.contains("http://") || lower.contains("https://") || lower.contains("www.");
    if has_contact {
        let rest = words
            .iter()
            .filter(|w| {
                let w = w.to_lowercase();
                !(w.contains('@') || w.contains("http") || w.contains("www.") || w.ends_with(':'))
            })
            .count();
        if rest < 8 {
            return false;
        }
    }

    // `Telefon: +49 ...`, `HRB - Nr.: 762873`: a label, a colon, and then something that
    // is not writing. The tail is judged on its own, which is what makes this safe for a
    // sentence that merely contains a colon.
    if let Some((label, tail)) = t.split_once(':')
        && label.split_whitespace().count() <= 3
        && tail.chars().any(|c| c.is_ascii_digit())
    {
        let tail_dense: Vec<char> = tail.chars().filter(|c| !c.is_whitespace()).collect();
        let tail_letters = tail_dense.iter().filter(|c| c.is_alphabetic()).count();
        if !tail_dense.is_empty() && (tail_letters as f32) / (tail_dense.len() as f32) < 0.7 {
            return false;
        }
    }

    // A label and what it labels: a registry line, a board, an office. The giveaway is
    // the colon in something that never ends as a sentence does. A sentence may carry a
    // colon - it just also carries a full stop, which is what keeps this safe.
    let ends_properly =
        t.ends_with('.') || t.ends_with('!') || t.ends_with('?') || t.ends_with('"') || t.ends_with('\u{201d}');
    if t.contains(':') && !ends_properly {
        return false;
    }

    // A short run with no sentence-ending punctuation and a comma in it: a salutation, a
    // sign-off, a company and its city, a name with its title. Prose this short that
    // ends properly is kept, which is the common case the floor below already allows.
    if !ends_properly && words.len() <= 8 && t.contains(',') {
        return false;
    }

    true
}

fn round(x: f32) -> f32 {
    (x * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests;
