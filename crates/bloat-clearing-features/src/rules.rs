//! Rule sets: word lists, patterns and thresholds loaded from `rules/<lang>/*.toml`.
//!
//! All TOML files of one language are merged key by key into a single table and
//! then deserialised into [`LangRules`]. The same files are compiled into the
//! binary, so a rules directory on disk is only needed to override or extend them.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use regex::Regex;
use serde::Deserialize;

use crate::Lang;

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/embedded_rules.rs"));
}

#[derive(Debug, thiserror::Error)]
pub enum RulesError {
    #[error("rules for {lang}: {file}: {source}")]
    Toml { lang: String, file: String, source: Box<toml::de::Error> },
    #[error("rules for {lang}: {source}")]
    Schema { lang: String, source: Box<toml::de::Error> },
    #[error("rules for {lang}: key `{key}` defined in more than one file")]
    DuplicateKey { lang: String, key: String },
    #[error("rules for {lang}: bad pattern in [{section}]: {source}")]
    Pattern { lang: String, section: String, source: Box<regex::Error> },
    #[error("reading rules directory {path}: {source}")]
    Io { path: String, source: std::io::Error },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRules {
    meta: Meta,
    segmentation: Segmentation,
    weights: BTreeMap<String, f32>,
    excess_vocab: RawVocab,
    hedging: RawWordSet,
    filler_adverb: RawWords,
    triplet: TripletRules,
    contrastive_frame: RawPatterns,
    rhetorical_question_header: QuestionRules,
    sentence_length_uniformity: SentenceUniformity,
    paragraph_length_uniformity: ParagraphUniformity,
    bullet_uniformity: BulletUniformity,
    emdash_density: EmdashRules,
    sycophantic_opener: RawPatterns,
    chatbot_closer: RawPatterns,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Meta {
    pub lang: String,
    pub name: String,
    #[serde(default)]
    pub stopwords: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Segmentation {
    pub abbreviations: Vec<String>,
    #[serde(default)]
    pub ordinal_followers: Vec<String>,
    #[serde(default)]
    pub proper_noun_guard: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawVocab {
    strong_weight: f32,
    weak_weight: f32,
    sentence_threshold: f32,
    strong: Vec<String>,
    weak: Vec<String>,
    #[serde(default)]
    phrases: Vec<String>,
    #[serde(default)]
    weak_phrases: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWordSet {
    per_100_words: f32,
    min_hits: usize,
    words: Vec<String>,
    #[serde(default)]
    phrases: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWords {
    words: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPatterns {
    patterns: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TripletRules {
    pub conjunctions: Vec<String>,
    pub max_item_words: usize,
    pub fragment_max_words: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuestionRules {
    pub max_words: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SentenceUniformity {
    pub min_sentences: usize,
    pub max_cv: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParagraphUniformity {
    pub min_paragraphs: usize,
    pub min_words: usize,
    pub max_cv: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BulletUniformity {
    pub min_items: usize,
    pub max_cv: f32,
    pub min_words: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmdashRules {
    pub per_100_words: f32,
}

/// One vocabulary entry after loading: the lemma used in the signal id and its weight.
#[derive(Debug, Clone)]
pub struct VocabEntry {
    pub lemma: String,
    pub weight: f32,
}

/// A multi-word phrase as a sequence of lowercase word tokens.
#[derive(Debug, Clone)]
pub struct Phrase {
    pub tokens: Vec<String>,
    pub lemma: String,
    pub weight: f32,
}

#[derive(Debug, Clone)]
pub struct Vocab {
    pub sentence_threshold: f32,
    pub words: HashMap<String, VocabEntry>,
    pub phrases: Vec<Phrase>,
}

#[derive(Debug, Clone)]
pub struct Hedging {
    pub per_100_words: f32,
    pub min_hits: usize,
    pub words: HashMap<String, ()>,
    pub phrases: Vec<Phrase>,
}

/// The full rule set for one language, ready to use.
#[derive(Debug, Clone)]
pub struct LangRules {
    pub meta: Meta,
    pub segmentation: Segmentation,
    pub weights: BTreeMap<String, f32>,
    pub vocab: Vocab,
    pub hedging: Hedging,
    pub filler_adverbs: HashMap<String, ()>,
    pub triplet: TripletRules,
    pub contrastive_frames: Vec<Regex>,
    pub question: QuestionRules,
    pub sentence_uniformity: SentenceUniformity,
    pub paragraph_uniformity: ParagraphUniformity,
    pub bullet_uniformity: BulletUniformity,
    pub emdash: EmdashRules,
    pub openers: Vec<Regex>,
    pub closers: Vec<Regex>,
    /// Fingerprint of the source files, reported so a caller can tell rule versions apart.
    pub digest: String,
}

impl LangRules {
    pub fn weight(&self, family: &str) -> f32 {
        self.weights.get(family).copied().unwrap_or(0.0)
    }

    pub fn lang(&self) -> Lang {
        Lang::new(&self.meta.lang)
    }

    /// Structural signals only: no word lists, no language-specific patterns.
    /// Used for languages without a rules directory.
    pub fn structural_only(base: &LangRules, lang: &Lang) -> LangRules {
        let mut r = base.clone();
        r.meta = Meta { lang: lang.as_str().to_string(), name: lang.as_str().to_string(), stopwords: vec![] };
        r.segmentation.abbreviations.clear();
        r.segmentation.ordinal_followers.clear();
        r.segmentation.proper_noun_guard = false;
        r.vocab.words.clear();
        r.vocab.phrases.clear();
        r.hedging.words.clear();
        r.hedging.phrases.clear();
        r.filler_adverbs.clear();
        r.triplet.conjunctions.clear();
        r.contrastive_frames.clear();
        r.openers.clear();
        r.closers.clear();
        r.digest = format!("structural-from-{}", base.digest);
        r
    }
}

/// Lowercase and fold the typographic apostrophe so word lists match either form.
pub fn normalize_word(w: &str) -> String {
    w.to_lowercase().replace('\u{2019}', "'")
}

fn phrase(text: &str, weight: f32) -> Phrase {
    let tokens: Vec<String> = text.split_whitespace().map(normalize_word).collect();
    Phrase { lemma: tokens.join("_"), tokens, weight }
}

/// Compile patterns. A plain `'` in a pattern also matches the typographic apostrophe.
fn compile(lang: &str, section: &str, pats: &[String]) -> Result<Vec<Regex>, RulesError> {
    pats.iter()
        .map(|p| {
            Regex::new(&p.replace('\'', "['\u{2019}]")).map_err(|source| RulesError::Pattern {
                lang: lang.into(),
                section: section.into(),
                source: Box::new(source),
            })
        })
        .collect()
}

fn fnv1a(parts: &[(&str, &str)]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for (name, body) in parts {
        for b in name.bytes().chain([0u8]).chain(body.bytes()) {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

/// Parse one language from `(file name, contents)` pairs.
pub fn parse_lang(lang: &str, files: &[(&str, &str)]) -> Result<LangRules, RulesError> {
    let mut merged = toml::Table::new();
    for (name, body) in files {
        let table: toml::Table = toml::from_str(body).map_err(|source| RulesError::Toml {
            lang: lang.into(),
            file: (*name).into(),
            source: Box::new(source),
        })?;
        for (k, v) in table {
            if merged.contains_key(&k) {
                return Err(RulesError::DuplicateKey { lang: lang.into(), key: k });
            }
            merged.insert(k, v);
        }
    }
    let raw: RawRules = toml::Value::Table(merged)
        .try_into()
        .map_err(|source| RulesError::Schema { lang: lang.into(), source: Box::new(source) })?;

    let mut words = HashMap::new();
    for (list, weight) in [
        (&raw.excess_vocab.strong, raw.excess_vocab.strong_weight),
        (&raw.excess_vocab.weak, raw.excess_vocab.weak_weight),
    ] {
        for entry in list {
            let forms: Vec<String> = entry.split_whitespace().map(normalize_word).collect();
            let Some(lemma) = forms.first().cloned() else { continue };
            for f in forms {
                words.insert(f, VocabEntry { lemma: lemma.clone(), weight });
            }
        }
    }
    let mut phrases: Vec<Phrase> =
        raw.excess_vocab.phrases.iter().map(|p| phrase(p, raw.excess_vocab.strong_weight)).collect();
    phrases.extend(raw.excess_vocab.weak_phrases.iter().map(|p| phrase(p, raw.excess_vocab.weak_weight)));
    // Longest phrase first, so "unlock the full potential" wins over "unlock the potential".
    phrases.sort_by_key(|p| std::cmp::Reverse(p.tokens.len()));

    let mut hedge_phrases: Vec<Phrase> = raw.hedging.phrases.iter().map(|p| phrase(p, 1.0)).collect();
    hedge_phrases.sort_by_key(|p| std::cmp::Reverse(p.tokens.len()));

    Ok(LangRules {
        vocab: Vocab { sentence_threshold: raw.excess_vocab.sentence_threshold, words, phrases },
        hedging: Hedging {
            per_100_words: raw.hedging.per_100_words,
            min_hits: raw.hedging.min_hits,
            words: raw.hedging.words.iter().map(|w| (normalize_word(w), ())).collect(),
            phrases: hedge_phrases,
        },
        filler_adverbs: raw.filler_adverb.words.iter().map(|w| (normalize_word(w), ())).collect(),
        contrastive_frames: compile(lang, "contrastive_frame", &raw.contrastive_frame.patterns)?,
        openers: compile(lang, "sycophantic_opener", &raw.sycophantic_opener.patterns)?,
        closers: compile(lang, "chatbot_closer", &raw.chatbot_closer.patterns)?,
        meta: raw.meta,
        segmentation: Segmentation {
            abbreviations: raw.segmentation.abbreviations.iter().map(|a| normalize_word(a)).collect(),
            ordinal_followers: raw.segmentation.ordinal_followers.iter().map(|a| normalize_word(a)).collect(),
            proper_noun_guard: raw.segmentation.proper_noun_guard,
        },
        weights: raw.weights,
        triplet: TripletRules {
            conjunctions: raw.triplet.conjunctions.iter().map(|c| normalize_word(c)).collect(),
            ..raw.triplet
        },
        question: raw.rhetorical_question_header,
        sentence_uniformity: raw.sentence_length_uniformity,
        paragraph_uniformity: raw.paragraph_length_uniformity,
        bullet_uniformity: raw.bullet_uniformity,
        emdash: raw.emdash_density,
        digest: fnv1a(files),
    })
}

/// Rules compiled into the library.
pub fn embedded() -> Result<BTreeMap<String, LangRules>, RulesError> {
    let mut by_lang: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
    for (lang, file, body) in embedded::EMBEDDED {
        by_lang.entry(lang).or_default().push((file, body));
    }
    by_lang.into_iter().map(|(lang, files)| Ok((lang.to_string(), parse_lang(lang, &files)?))).collect()
}

/// Rules from a directory laid out as `<dir>/<lang>/*.toml`.
pub fn from_dir(dir: &Path) -> Result<BTreeMap<String, LangRules>, RulesError> {
    let io = |source| RulesError::Io { path: dir.display().to_string(), source };
    let mut out = BTreeMap::new();
    let mut langs: Vec<_> = std::fs::read_dir(dir).map_err(io)?.flatten().filter(|e| e.path().is_dir()).collect();
    langs.sort_by_key(|e| e.file_name());
    for l in langs {
        let lang = l.file_name().to_string_lossy().into_owned();
        let mut files = Vec::new();
        let mut paths: Vec<_> = std::fs::read_dir(l.path())
            .map_err(io)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "toml"))
            .collect();
        paths.sort();
        for p in paths {
            let body = std::fs::read_to_string(&p).map_err(io)?;
            files.push((p.file_name().unwrap().to_string_lossy().into_owned(), body));
        }
        let refs: Vec<(&str, &str)> = files.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        out.insert(lang.clone(), parse_lang(&lang, &refs)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_rules_load() {
        let rules = embedded().unwrap();
        assert!(rules.contains_key("en"));
        assert!(rules.contains_key("de"));
        let en = &rules["en"];
        assert_eq!(en.vocab.words["delving"].lemma, "delve");
        assert!(en.vocab.phrases.iter().any(|p| p.lemma == "delve_into"));
        for (lang, r) in &rules {
            assert_eq!(&r.meta.lang, lang, "meta.lang must match directory name");
        }
    }

    #[test]
    fn both_languages_weigh_the_same_families() {
        let rules = embedded().unwrap();
        let en: Vec<_> = rules["en"].weights.keys().collect();
        let de: Vec<_> = rules["de"].weights.keys().collect();
        assert_eq!(en, de);
    }
}
