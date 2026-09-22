use super::*;
use crate::scorer::ConstantScorer;

fn engine(logit: Option<f32>) -> Engine {
    let scorer: Option<Box<dyn Scorer>> = logit.map(|l| Box::new(ConstantScorer::new(l)) as Box<dyn Scorer>);
    Engine::new(Analyzer::new().unwrap(), scorer, Calibration::placeholder())
}

fn en() -> Options {
    Options { lang: Some(Lang::new("en")), format: Format::Markdown }
}

const LONG_CLEAN: &str = "I left the house at six. The bus was late again, so I walked the last mile along the canal, where a heron stood on the lock gate and ignored me. Work was slow. Around noon the power failed and we sat in the dark eating sandwiches until somebody found the breaker.";

#[test]
fn clean_text_without_model_is_clean() {
    let r = engine(None).score(LONG_CLEAN, &en()).unwrap();
    assert_eq!(r.doc.level, Level::Clean);
    assert!(r.spans.is_empty());
    assert!(r.doc.low_confidence);
    assert_eq!(r.model.name, "none");
}

#[test]
fn model_score_raises_every_sentence() {
    let r = engine(Some(10.0)).score(LONG_CLEAN, &en()).unwrap();
    // sigmoid(10) is about 1, times model_weight 0.5.
    assert!((r.doc.score - 0.5).abs() < 0.01, "{}", r.doc.score);
    assert_eq!(r.doc.level, Level::Moderate);
    assert!(!r.doc.low_confidence);
    assert!(r.spans.iter().all(|s| s.model.is_some()));
}

#[test]
fn short_text_skips_model() {
    let r = engine(Some(10.0)).score("Short text here.", &en()).unwrap();
    assert!(r.doc.low_confidence);
    assert_eq!(r.doc.score, 0.0);
    assert!(r.notes.iter().any(|n| n.contains("model skipped")));
}

#[test]
fn spans_carry_signals_and_offsets() {
    let text = "Great question! This report delves into the rich tapestry of data.";
    let r = engine(None).score(text, &en()).unwrap();
    assert!(!r.spans.is_empty());
    for s in &r.spans {
        assert_eq!(&text[s.start..s.end], s.text);
        for h in &s.hits {
            assert_eq!(&text[h.start..h.end], h.text);
        }
    }
    assert!(r.summary.top_signals.contains(&"excess_vocab".to_string()));
    assert_eq!(r.spans[r.summary.worst_spans[0]].text, "Great question!");
    assert_eq!(r.summary.worst_spans.len(), 2);
}

#[test]
fn worst_decile_bonus_lifts_doc_above_mean() {
    let mut text = String::from(LONG_CLEAN);
    text.push_str(" This report delves into the rich tapestry of data.");
    let r = engine(None).score(&text, &en()).unwrap();
    let sentences = 5.0;
    let worst = r.spans.iter().map(|s| s.score).fold(0.0, f32::max);
    // The mean alone would be well below the worst sentence; the bonus moves part of the way.
    assert!(r.doc.score > 0.0 && r.doc.score < worst);
    assert!(r.doc.score > worst / sentences / 3.0);
}

#[test]
fn gate_threshold() {
    let e = engine(Some(10.0));
    assert!(!e.gate(LONG_CLEAN, 0.4, &en()).unwrap().pass);
    assert!(e.gate(LONG_CLEAN, 0.6, &en()).unwrap().pass);
    assert!(matches!(e.gate(LONG_CLEAN, 1.5, &en()), Err(Error::Input(_))));
}

#[test]
fn rerank_prefers_less_generic() {
    let e = engine(None);
    let c = |t: &str| Candidate { id: None, text: t.into(), quality: None };
    let out = e
        .rerank(
            &[c("Great question! It delves into the realm of synergy."), c(LONG_CLEAN), c("We delve into it.")],
            0.0,
            None,
            &en(),
        )
        .unwrap();
    assert_eq!(out.winner, 1);
    assert_eq!(out.ranking.len(), 3);
    assert_eq!(out.ranking.last().unwrap().index, 0);
}

#[test]
fn rerank_quality_bar_and_weight() {
    let e = engine(None);
    let c = |t: &str, q: f32| Candidate { id: Some(format!("q{q}")), text: t.into(), quality: Some(q) };
    let cands = [c(LONG_CLEAN, 0.1), c("We delve into it.", 0.9)];
    assert_eq!(e.rerank(&cands, 0.0, Some(0.5), &en()).unwrap().winner, 1);
    assert_eq!(e.rerank(&cands, 0.0, None, &en()).unwrap().winner, 0);
    assert!(e.rerank(&[Candidate { id: None, text: "x".into(), quality: None }], 0.5, None, &en()).is_err());
}

#[test]
fn diff_reports_both() {
    let d = engine(None).diff(LONG_CLEAN, "We delve into it.", &en()).unwrap();
    assert!(d.edit.word_levenshtein_ratio > 0.5);
    assert!(d.score_delta > 0.0);
}

#[test]
fn unsupported_language_skips_model() {
    let e =
        Engine::new(Analyzer::new().unwrap(), Some(Box::new(ConstantScorer::new(10.0))), Calibration::placeholder());
    let r = e.score(LONG_CLEAN, &Options { lang: Some(Lang::new("fr")), format: Format::Plain }).unwrap();
    assert!(r.notes.iter().any(|n| n.contains("does not cover fr")));
}

#[test]
fn json_field_order_matches_spec() {
    let r = engine(None).score(LONG_CLEAN, &en()).unwrap();
    let j = serde_json::to_string(&r).unwrap();
    let pos = |k: &str| j.find(&format!("\"{k}\":")).unwrap();
    assert!(
        pos("model") < pos("lang")
            && pos("lang") < pos("doc")
            && pos("doc") < pos("spans")
            && pos("spans") < pos("summary")
    );
}

#[test]
fn oversized_input_is_refused() {
    let big = "a ".repeat(MAX_INPUT_BYTES);
    assert!(matches!(engine(None).score(&big, &en()), Err(Error::Input(_))));
}
