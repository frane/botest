// The application's own logic, separated from `main` so it can be tested without a
// window. Driving the real window with synthetic keystrokes is not a test: the keys go
// wherever the window manager sends them.

use std::sync::{Mutex, OnceLock};

use botest::EngineArgs;
use botest_core::features::Format;
use botest_core::{Engine, Options};
use serde::Serialize;

/// Built once and kept: loading the weights per keystroke would be absurd.
static ENGINE: OnceLock<Mutex<Option<Engine>>> = OnceLock::new();

fn cell() -> &'static Mutex<Option<Engine>> {
    ENGINE.get_or_init(|| Mutex::new(None))
}

fn args() -> EngineArgs {
    EngineArgs {
        lang: None,
        format: Some(Format::Plain),
        model_dir: None,
        no_model: false,
        rules_dir: None,
        calibration: None,
    }
}

#[derive(Serialize, Debug, PartialEq)]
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
    let dir = botest::model::resolve_dir(None);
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
    *guard = Some(botest::build_engine(&args()).map_err(|f| f.err.to_string())?);
    Ok(())
}

/// Download the model once, into the same cache directory the CLI uses, so a machine
/// that has already run `botest model fetch` does nothing here.
pub fn fetch_model() -> Result<(), String> {
    let dir = botest::model::resolve_dir(None);
    botest::model::fetch(&dir, true).map_err(|e| e.to_string())?;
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

    #[test]
    fn german_gets_no_verdict_in_the_application_either() {
        if !have_model() {
            eprintln!("no model installed, skipping");
            return;
        }
        let de = "Im digitalen Zeitalter ist es von entscheidender Bedeutung, die vielfältigen Facetten \
             der Nachhaltigkeit zu beleuchten. Dieser Bericht taucht tief in das reiche Geflecht der \
             Lieferketten ein und beleuchtet die zentralen Erkenntnisse jener Entwicklung.";
        let r = score(de, None).unwrap();
        assert_eq!(r["doc"]["assessable"], false);
        assert_eq!(r["calibration"]["calibrated"], false);
        assert_eq!(r["doc"]["reason"], "Only English is supported in this version. No assessment.");
    }
}
