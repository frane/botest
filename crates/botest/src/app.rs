//! The window application's own logic: load the model, say whether it is there, score a
//! text. No window, no framework.
//!
//! This lived in `desktop/src-tauri/src/lib.rs`, where a 137-line file made a whole
//! second crate and a second dependency tree exist. Nothing in it was ever about Tauri:
//! it loads the engine once, reports whether the weights are on disk, fetches them into
//! the same cache the CLI uses, and returns the same report the CLI prints and the
//! server serves. A native front end calls these four functions; so could any other.
//!
//! Keeping it here also keeps its tests, which are the only place the application's
//! behaviour - as opposed to the core's - is checked.

use std::sync::{Mutex, OnceLock};

use crate::EngineArgs;
use botest_core::features::Format;
use botest_core::{Engine, Options};
use serde::Serialize;

/// Built once and kept: loading the weights per keystroke would be absurd.
static ENGINE: OnceLock<Mutex<Option<Engine>>> = OnceLock::new();

fn cell() -> &'static Mutex<Option<Engine>> {
    ENGINE.get_or_init(|| Mutex::new(None))
}

fn args() -> EngineArgs {
    // The command line honours these two variables and the window silently did not, so
    // the application could only ever load whichever model the cache calls `default`.
    // That makes testing a model before promoting it impossible through the window,
    // which is the one place the page's behaviour can actually be seen.
    EngineArgs {
        lang: None,
        format: Some(Format::Plain),
        model_dir: std::env::var_os("BOTEST_MODEL_DIR").map(Into::into),
        no_model: false,
        rules_dir: None,
        calibration: std::env::var_os("BOTEST_CALIBRATION").map(Into::into),
    }
}

#[derive(Serialize, Debug, Clone, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ModelState {
    /// Installed and loaded.
    Ready,
    /// Nothing on disk yet: the page offers to fetch it, once.
    Missing,
    /// On disk but unusable, which is worth saying out loud rather than failing later.
    Error { message: String },
}

pub fn model_state() -> ModelState {
    let dir = crate::model::resolve_dir(None);
    if !dir.join("model.toml").exists() && !dir.join("manifest.toml").exists() {
        return ModelState::Missing;
    }
    match load() {
        Ok(()) => ModelState::Ready,
        Err(message) => ModelState::Error { message },
    }
}

pub fn load() -> Result<(), String> {
    let mut guard = cell().lock().map_err(|_| "the engine lock was poisoned".to_string())?;
    if guard.is_some() {
        return Ok(());
    }
    *guard = Some(crate::build_engine(&args()).map_err(|f| f.err.to_string())?);
    Ok(())
}

/// Download the model once, into the same cache directory the CLI uses, so a machine
/// that has already run `botest model fetch` does nothing here.
pub fn fetch_model() -> Result<(), String> {
    let dir = crate::model::resolve_dir(None);
    crate::model::fetch(&dir, true).map_err(|e| e.to_string())?;
    load()
}

/// The same report the CLI prints and the server returns, from the same core.
///
/// `lang` is what the page sends when the reader overrides a wrong guess; without it
/// the language is guessed, and a guess with no evidence is refused rather than
/// assumed to be English.
pub fn score(text: &str, lang: Option<&str>) -> Result<serde_json::Value, String> {
    load()?;
    let guard = cell().lock().map_err(|_| "the engine lock was poisoned".to_string())?;
    let engine = guard.as_ref().ok_or("no engine")?;
    let opts = Options { lang: lang.map(botest_core::features::Lang::new), format: Format::Markdown };
    let report = engine.score(text, &opts).map_err(|e| e.to_string())?;
    serde_json::to_value(report).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn have_model() -> bool {
        model_state() == ModelState::Ready
    }

    #[test]
    fn scores_through_the_same_core_as_the_cli() {
        if !have_model() {
            eprintln!("no model installed, skipping");
            return;
        }
        let generated = "Great question! In today's fast-paced world, effective communication plays a crucial \
             role in fostering collaboration, innovation, and growth across every level of an organisation. \
             By leveraging these insights, teams can unlock their full potential and drive meaningful \
             outcomes. I hope this helps!";
        let r = score(generated, None).unwrap();
        assert_eq!(r["doc"]["assessable"], true);
        assert!(r["doc"]["score"].as_f64().unwrap() > 0.5, "{}", r["doc"]);
        assert!(!r["spans"].as_array().unwrap().is_empty());
    }

    #[test]
    fn a_text_it_cannot_judge_is_refused_here_too() {
        if !have_model() {
            eprintln!("no model installed, skipping");
            return;
        }
        let r = score("Posted. For v1: done.", None).unwrap();
        assert_eq!(r["doc"]["assessable"], false);
        assert!(r["doc"]["level"].is_null());
        assert!(r["doc"]["reason"].as_str().unwrap().starts_with("Too short to judge"));
    }

    /// German is a shipped language now, and this test used to assert the opposite: it
    /// was written when the model was English-only and the window had to refuse
    /// everything else. A test that encodes a limit outlives the limit, and this one
    /// kept passing until the day the limit was gone, which is the day it started
    /// lying. What matters is that the window reads the installed calibration rather
    /// than a list compiled into it, so both halves are checked here: a calibrated
    /// language is scored, and an uncalibrated one is refused by name.
    #[test]
    fn a_calibrated_language_is_scored_in_the_application() {
        if !have_model() {
            eprintln!("no model installed, skipping");
            return;
        }
        let de = "Im digitalen Zeitalter ist es von entscheidender Bedeutung, die vielfältigen Facetten \
             der Nachhaltigkeit zu beleuchten. Dieser Bericht taucht tief in das reiche Geflecht der \
             Lieferketten ein und beleuchtet die zentralen Erkenntnisse jener Entwicklung.";
        let r = score(de, None).unwrap();
        assert_eq!(r["lang"], "de");
        assert_eq!(r["doc"]["assessable"], true);
        assert_eq!(r["calibration"]["calibrated"], true);
        assert!(r["doc"]["score"].as_f64().unwrap() > 0.5, "{}", r["doc"]);
    }

    /// A file written on Windows has `\r\n` where a file written anywhere else has `\n`,
    /// and the same text must come back with the same verdict and the same marks in both.
    ///
    /// The second assertion is the one worth having. Every span carries byte offsets and
    /// its own copy of the text, and a reader - the window, an editor plugin, anything -
    /// highlights the file by those offsets. If a future change strips carriage returns
    /// before scoring, the offsets start counting in a string the file does not contain,
    /// and every mark lands one byte to the left per line above it: a bug that looks
    /// like the detector pointing at the wrong sentence, not like a line-ending bug.
    #[test]
    fn a_windows_file_scores_the_same_and_its_marks_still_land_on_the_right_bytes() {
        if !have_model() {
            eprintln!("no model installed, skipping");
            return;
        }
        let lf = "Die Digitalisierung spielt eine entscheidende Rolle in der modernen Arbeitswelt.\n             Unternehmen, die auf innovative Technologien setzen, optimieren ihre Prozesse              erheblich und steigern die Zufriedenheit der Mitarbeiter.\n             Darüber hinaus ermöglicht die Nutzung datenbasierter Entscheidungsfindung eine              deutlich präzisere Planung der verfügbaren Ressourcen.\n";
        let crlf = lf.replace('\n', "\r\n");

        let a = score(lf, Some("de")).unwrap();
        let b = score(&crlf, Some("de")).unwrap();

        assert_eq!(a["doc"]["level"], b["doc"]["level"], "the line endings changed the verdict");
        assert_eq!(a["doc"]["words"], b["doc"]["words"]);
        let (sa, sb) = (a["spans"].as_array().unwrap(), b["spans"].as_array().unwrap());
        assert!(!sb.is_empty());
        assert_eq!(sa.len(), sb.len(), "the line endings changed which sentences are marked");

        for span in sb {
            let (start, end) = (span["start"].as_u64().unwrap() as usize, span["end"].as_u64().unwrap() as usize);
            assert_eq!(
                &crlf[start..end],
                span["text"].as_str().unwrap(),
                "span {start}..{end} does not slice the text it claims"
            );
            for hit in span["hits"].as_array().into_iter().flatten() {
                let (hs, he) = (hit["start"].as_u64().unwrap() as usize, hit["end"].as_u64().unwrap() as usize);
                // Hit offsets count bytes into the whole input, exactly as the span's do
                // and as the README promises, not into the sentence. That is the other
                // place an off-by-a-carriage-return would hide, and writing this test
                // against the wrong assumption is how the promise got checked at all.
                assert_eq!(&crlf[hs..he], hit["text"].as_str().unwrap(), "hit {hs}..{he}");
                assert!(hs >= start && he <= end, "hit {hs}..{he} is outside its span {start}..{end}");
            }
        }
    }

    #[test]
    fn an_uncalibrated_language_is_refused_and_says_which_ones_are_not() {
        if !have_model() {
            eprintln!("no model installed, skipping");
            return;
        }
        // Japanese was measured and withheld: the model scores it, the calibration does
        // not carry thresholds for it, and the window must say so rather than show a
        // number it cannot stand behind.
        let ja = "気候変動は現代社会における最も重要な課題の一つであり、持続可能な発展を実現するためには、\
             各国政府と民間部門の緊密な協力が不可欠である。本報告書では、供給網の複雑な構造を詳細に分析し、\
             その主要な知見を明らかにする。さらに、技術革新が果たす役割についても検討を加える。";
        let r = score(ja, None).unwrap();
        assert_eq!(r["doc"]["assessable"], false);
        assert_eq!(r["calibration"]["calibrated"], false);
        assert!(r["doc"]["score"].is_null());
        let reason = r["doc"]["reason"].as_str().unwrap();
        assert!(reason.contains("does not assess Japanese"), "{reason}");
        // The refusal lists what *is* supported, read from the installed calibration.
        assert!(reason.contains("German"), "{reason}");
    }
}
