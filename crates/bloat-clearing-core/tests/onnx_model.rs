//! Runs only when the placeholder model is on disk (see `bloat-clearing model fetch`).
#![cfg(feature = "onnx")]

use std::path::PathBuf;

use bloat_clearing_core::onnx::OnnxScorer;
use bloat_clearing_core::{Scorer, features::Lang};

fn model_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("BLOAT_CLEARING_MODEL_DIR").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/bloat-clearing/models/placeholder-roberta-int8"))
    })?;
    dir.join("model.toml").exists().then_some(dir)
}

#[test]
fn placeholder_scores_tokens_with_byte_offsets() {
    let Some(dir) = model_dir() else {
        eprintln!("placeholder model not found, skipping");
        return;
    };
    let s = OnnxScorer::load(&dir).unwrap();
    let text = "Grüße aus Köln — the café’s naïve owner said hello. It is a testament to the rich tapestry of modern life.\n\nA second paragraph here.";
    let ts = s.score(text, &Lang::new("en")).unwrap();
    assert!(!ts.tokens.is_empty());
    for t in &ts.tokens {
        assert!(text.is_char_boundary(t.start) && text.is_char_boundary(t.end), "{t:?}");
        assert!(t.logit.is_finite());
    }
    let words: String = ts.tokens.iter().map(|t| &text[t.start..t.end]).collect::<Vec<_>>().join("|");
    assert!(words.contains("Grüße") || words.contains("Gr"), "{words}");
    let l = s.logits(&["The cat sat on the mat.", "It is a testament to the rich tapestry of modern life."]).unwrap();
    eprintln!("logits {l:?}, max_len {}", s.max_len());
}
