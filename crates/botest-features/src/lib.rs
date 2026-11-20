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

    /// Guess the language of a text. `None` when the evidence is thin, which the caller
    /// turns into a refusal rather than a guess.
    ///
    /// This used to count stop words from the rule files, which meant a language could
    /// only be recognised if somebody had written a full rule set for it. Only English
    /// and German have one, so Spanish text came back as unidentified even once Spanish
    /// passed its gates and shipped - the detector refused to judge a language it had
    /// been trained on and calibrated for. Detection is a separate question from having
    /// word lists, so it is now a separate implementation.
    pub fn guess_lang(&self, text: &str) -> Option<Lang> {
        let info = whatlang::detect(text)?;
        // An unreliable verdict is no verdict. Scoring a text as the wrong language is
        // worse than declining it: the score would look ordinary and mean nothing.
        if !info.is_reliable() {
            return None;
        }
        Some(Lang::new(iso_639_1(info.lang())))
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

/// The two-letter code for a detected language.
///
/// whatlang reports ISO 639-3 (`spa`, `deu`); calibrations, model manifests and the
/// `--lang` flag all speak ISO 639-1 (`es`, `de`). Only the mapping is here, so an
/// unmapped language keeps its three-letter code and is refused by name rather than
/// silently treated as some other language.
fn iso_639_1(l: whatlang::Lang) -> &'static str {
    use whatlang::Lang as W;
    match l {
        W::Ara => "ar",
        W::Ces => "cs",
        W::Cmn => "zh",
        W::Dan => "da",
        W::Deu => "de",
        W::Ell => "el",
        W::Eng => "en",
        W::Fin => "fi",
        W::Fra => "fr",
        W::Heb => "he",
        W::Hin => "hi",
        W::Hun => "hu",
        W::Ind => "id",
        W::Ita => "it",
        W::Jpn => "ja",
        W::Kor => "ko",
        W::Nld => "nl",
        W::Nob => "nb",
        W::Pol => "pl",
        W::Por => "pt",
        W::Ron => "ro",
        W::Rus => "ru",
        W::Spa => "es",
        W::Swe => "sv",
        W::Tur => "tr",
        W::Ukr => "uk",
        W::Vie => "vi",
        other => other.code(),
    }
}

#[cfg(test)]
mod guess_tests {
    use super::*;

    /// Detection has to reach every language the model is calibrated for, or "supported"
    /// means nothing: a reader pasting Spanish was told their language could not be
    /// identified while Spanish was passing its gates.
    #[test]
    fn it_recognises_the_languages_this_model_covers() {
        let a = Analyzer::new().unwrap();
        let cases = [
            (
                "en",
                "I left the house at six in the morning and walked along the canal to the station, where the train was already late and the platform was full of people waiting.",
            ),
            (
                "de",
                "Ich habe das Haus um sechs Uhr morgens verlassen und bin den Kanal entlang zum Bahnhof gegangen, wo der Zug schon Verspätung hatte und der Bahnsteig voller Menschen war.",
            ),
            (
                "es",
                "Salí de casa a las seis de la mañana y caminé por el canal hasta la estación, donde el tren ya llegaba tarde y el andén estaba lleno de gente esperando.",
            ),
            (
                "fr",
                "Je suis sorti de la maison à six heures du matin et j'ai marché le long du canal jusqu'à la gare, où le train était déjà en retard et le quai était plein de monde.",
            ),
            (
                "pt",
                "Saí de casa às seis da manhã e caminhei ao longo do canal até à estação, onde o trem já estava atrasado e a plataforma estava cheia de gente à espera.",
            ),
            (
                "ru",
                "Я вышел из дома в шесть часов утра и пошёл вдоль канала к вокзалу, где поезд уже опаздывал, а платформа была полна людей, которые ждали.",
            ),
            (
                "ja",
                "私は朝六時に家を出て、運河沿いを歩いて駅まで向かいました。電車はすでに遅れていて、ホームは待っている人でいっぱいでした。",
            ),
        ];
        for (want, text) in cases {
            assert_eq!(a.guess_lang(text).map(|l| l.as_str().to_string()), Some(want.to_string()), "{text}");
        }
    }

    /// The refusal this project needs: no evidence means no language, not English.
    #[test]
    fn it_declines_rather_than_defaulting() {
        let a = Analyzer::new().unwrap();
        for text in ["", "   ", "123 456 789", "!!! ??? ..."] {
            assert_eq!(a.guess_lang(text), None, "{text:?} should not be identified");
        }
    }
}
