//! Deterministic, explainable prose signals for botest.
//!
//! Every signal is a rule over the text with a byte-offset span and a short
//! reason a writer can act on. Word lists, patterns and thresholds live in
//! `rules/<lang>/*.toml`. No model is involved.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

mod lang;
pub mod normalize;
pub mod rules;
pub mod segment;
mod signals;
mod words;

pub use lang::Lang;
pub use normalize::{Normalized, normalize};
pub use rules::{LangRules, RulesError};
pub use segment::{Document, Format, Sentence, Unit, UnitKind};

/// One place in the text where a signal fired.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hit {
    /// Byte offset into the original text, inclusive.
    pub start: usize,
    /// Byte offset into the original text, exclusive.
    pub end: usize,
    /// `text[start..end]`, repeated so a caller can check its own slicing.
    pub text: String,
    /// Signal id: a family name, optionally followed by `:` and a detail (`excess_vocab:delve`).
    pub signal: String,
    /// One short sentence a writer can act on.
    pub reason: String,
    /// Weight of this hit in fusion, taken from the rules for its family.
    pub weight: f32,
}

impl Hit {
    /// The family part of the signal id.
    pub fn family(&self) -> &str {
        self.signal.split(':').next().unwrap_or(&self.signal)
    }
}

/// Everything the feature layer knows about one document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureReport {
    pub lang: Lang,
    /// False when no rules exist for `lang` and only structural signals ran.
    pub rules_known: bool,
    pub rules_digest: String,
    pub word_count: usize,
    pub units: Vec<Unit>,
    pub sentences: Vec<Sentence>,
    pub hits: Vec<Hit>,
}

/// Signal families this version can emit, in a stable order.
pub const FAMILIES: &[&str] = &[
    "excess_vocab",
    "triplet",
    "contrastive_frame",
    "emdash_density",
    "sentence_length_uniformity",
    "hedging_density",
    "rhetorical_question_header",
    "paragraph_length_uniformity",
    "sycophantic_opener",
    "chatbot_closer",
    "filler_adverb",
    "bullet_uniformity",
];

pub struct Analyzer {
    rules: BTreeMap<String, LangRules>,
}

impl Analyzer {
    /// Rules compiled into the library.
    pub fn new() -> Result<Analyzer, RulesError> {
        Ok(Analyzer { rules: rules::embedded()? })
    }

    /// Compiled-in rules, with every language found in `dir` replacing or adding to them.
    pub fn with_rules_dir(dir: &Path) -> Result<Analyzer, RulesError> {
        let mut a = Analyzer::new()?;
        a.rules.extend(rules::from_dir(dir)?);
        Ok(a)
    }

    pub fn languages(&self) -> Vec<Lang> {
        self.rules.keys().map(|k| Lang::new(k)).collect()
    }

    pub fn has_rules(&self, lang: &Lang) -> bool {
        self.rules.contains_key(lang.as_str())
    }

    /// Rules for `lang`, or structural-only rules derived from English when none exist.
    pub fn rules(&self, lang: &Lang) -> std::borrow::Cow<'_, LangRules> {
        match self.rules.get(lang.as_str()) {
            Some(r) => std::borrow::Cow::Borrowed(r),
            None => {
                let base = self.rules.get("en").or_else(|| self.rules.values().next()).expect("at least one rule set");
                std::borrow::Cow::Owned(LangRules::structural_only(base, lang))
            }
        }
    }

    /// Guess the language from stop-word counts. None when the evidence is thin.
    pub fn guess_lang(&self, text: &str) -> Option<Lang> {
        use unicode_segmentation::UnicodeSegmentation;
        let toks: Vec<String> = text.unicode_words().take(1000).map(rules::normalize_word).collect();
        let mut scores: Vec<(usize, &str)> = self
            .rules
            .iter()
            .map(|(k, r)| (toks.iter().filter(|t| r.meta.stopwords.iter().any(|s| s == *t)).count(), k.as_str()))
            .collect();
        scores.sort_by_key(|s| std::cmp::Reverse(s.0));
        match scores.as_slice() {
            [(best, lang), rest @ ..] if *best >= 3 && rest.first().is_none_or(|(second, _)| best >= &(second * 2)) => {
                Some(Lang::new(lang))
            }
            _ => None,
        }
    }

    pub fn analyze(&self, text: &str, lang: &Lang, format: Format) -> FeatureReport {
        let rules = self.rules(lang);
        let doc = segment::segment(text, format, &rules.segmentation);
        let mut hits = signals::run(text, &doc, &rules);
        hits.sort_by(|a, b| (a.start, a.end, &a.signal).cmp(&(b.start, b.end, &b.signal)));
        hits.dedup_by(|a, b| a.start == b.start && a.end == b.end && a.signal == b.signal);
        FeatureReport {
            lang: lang.clone(),
            rules_known: self.has_rules(lang),
            rules_digest: rules.digest.clone(),
            word_count: doc.word_count(),
            units: doc.units,
            sentences: doc.sentences,
            hits,
        }
    }
}
