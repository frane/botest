use super::*;
use crate::scorer::ConstantScorer;

/// The placeholder calibration is fitted for no language, and an uncalibrated language
/// gets no verdict at all. These tests are about fusion and output, so they mark English
/// calibrated by hand. `uncalibrated_engine` keeps the shipped behaviour for the tests
/// that check the refusal.
fn calibration() -> Calibration {
    let mut c = Calibration::placeholder();
    let mut en = c.languages.get("en").cloned().unwrap_or_else(|| c.default.clone());
    en.calibrated = true;
    c.languages.insert("en".to_string(), en);
    c
}

fn engine(logit: Option<f32>) -> Engine {
    let scorer: Option<Box<dyn Scorer>> = logit.map(|l| Box::new(ConstantScorer::new(l)) as Box<dyn Scorer>);
    Engine::new(Analyzer::new().unwrap(), scorer, calibration())
}

fn en() -> Options {
    Options { lang: Some(Lang::new("en")), format: Format::Markdown }
}

const LONG_CLEAN: &str = "I left the house at six. The bus was late again, so I walked the last mile along the canal, where a heron stood on the lock gate and ignored me. Work was slow. Around noon the power failed and we sat in the dark eating sandwiches until somebody found the breaker.";

#[test]
fn clean_text_without_model_is_clean() {
    let r = engine(None).score(LONG_CLEAN, &en()).unwrap();
    assert_eq!(r.doc.level, Some(Level::Clean));
    assert!(r.spans.is_empty());
    assert!(r.doc.low_confidence);
    assert_eq!(r.model.name, "none");
}

#[test]
fn model_score_raises_every_sentence() {
    let r = engine(Some(10.0)).score(LONG_CLEAN, &en()).unwrap();
    // sigmoid(10) is about 1, times model_weight 0.5.
    let score = r.doc.score.unwrap();
    assert!((score - 0.5).abs() < 0.01, "{score}");
    assert_eq!(r.doc.level, Some(Level::Moderate));
    assert!(!r.doc.low_confidence);
    assert!(r.spans.iter().all(|s| s.model.is_some()));
}

#[test]
fn short_text_gets_no_verdict() {
    let r = engine(Some(10.0)).score("Short text here.", &en()).unwrap();
    assert!(!r.doc.assessable);
    assert_eq!(r.doc.level, None);
    assert_eq!(r.doc.score, None);
    assert!(r.spans.is_empty());
    assert!(r.doc.reason.as_deref().unwrap().starts_with("Too short to judge"), "{:?}", r.doc.reason);
}

#[test]
fn uncalibrated_language_gets_no_verdict() {
    // German, unmistakably generated, on a model that would happily call it heavy.
    let de = "Im digitalen Zeitalter ist es von entscheidender Bedeutung, die vielfältigen Facetten der \
              Nachhaltigkeit zu beleuchten. Dieser Bericht taucht tief in das reiche Geflecht der \
              Lieferketten ein und beleuchtet die zentralen Erkenntnisse. Es ist wichtig zu beachten, \
              dass eine ganzheitliche Betrachtung unerlässlich bleibt.";
    let e = Engine::new(Analyzer::new().unwrap(), Some(Box::new(ConstantScorer::new(10.0))), calibration());
    let r = e.score(de, &Options { lang: Some(Lang::new("de")), format: Format::Plain }).unwrap();
    assert!(!r.doc.assessable);
    assert_eq!(r.doc.level, None);
    assert_eq!(r.doc.score, None);
    assert_eq!(r.doc.confidence, None);
    assert!(r.spans.is_empty());
    assert!(!r.calibration.calibrated);
    assert_eq!(r.doc.reason.as_deref(), Some("This version does not assess German. Supported: English."));
    assert!(r.notes.iter().any(|n| n.contains("does not assess German")));
    let j: serde_json::Value = serde_json::to_value(&r).unwrap();
    assert_eq!(j["doc"]["level"], serde_json::Value::Null);
    assert_eq!(j["doc"]["score"], serde_json::Value::Null);
    assert_eq!(j["calibration"]["calibrated"], serde_json::Value::Bool(false));
}

#[test]
fn a_language_can_set_its_own_length_floors() {
    // Word counting follows UAX #29, so a Han character is a word: thirty of them are
    // a sentence, not a document. A language may raise both floors in its calibration.
    let mut c = calibration();
    let mut zh = c.default.clone();
    zh.calibrated = true;
    zh.min_words_for_model = Some(90);
    zh.min_sentence_words = Some(15);
    c.languages.insert("zh".to_string(), zh);
    let e = Engine::new(Analyzer::new().unwrap(), Some(Box::new(ConstantScorer::new(10.0))), c);
    let o = Options { lang: Some(Lang::new("zh")), format: Format::Plain };

    let short = "这是一段中文文本。我们正在测试分词和句子切分的方式。这个句子足够长了。";
    let r = e.score(short, &o).unwrap();
    assert!(!r.doc.assessable, "{:?}", r.doc);
    assert!(r.doc.reason.as_deref().unwrap().contains("90 words"), "{:?}", r.doc.reason);

    let long = short.repeat(4);
    let r = e.score(&long, &o).unwrap();
    assert!(r.doc.assessable, "{:?}", r.doc);
}

#[test]
fn scoring_folds_fragments_into_their_neighbour() {
    let a = Analyzer::new().unwrap();
    let f = a.analyze("For v1: we ship English only. Posted.", &Lang::new("en"), Format::Plain);
    // The rule layer keeps all three sentences; the scorer works on one.
    assert_eq!(f.sentences.len(), 2);
    let s = scoring_sentences_with(&f, MIN_SENTENCE_WORDS);
    assert_eq!(s.len(), 1);
    assert_eq!(s[0].words, f.sentences.iter().map(|x| x.words).sum::<usize>());

    // A fragment in its own paragraph is not folded across the paragraph break.
    let f = a.analyze(
        "Posted.\n\nThe bus was late again, so I walked the last mile home.",
        &Lang::new("en"),
        Format::Plain,
    );
    let s = scoring_sentences_with(&f, MIN_SENTENCE_WORDS);
    assert_eq!(s.len(), 2);
    assert_eq!(s[0].words, 1);
}

#[test]
fn a_fragment_is_never_marked_on_its_own() {
    let text = format!("Posted.\n\nFor v1:\n\n{LONG_CLEAN}");
    let r = engine(Some(10.0)).score(&text, &en()).unwrap();
    for s in &r.spans {
        let words = s.text.split_whitespace().count();
        assert!(words >= 5, "fragment scored on its own: {:?}", s.text);
    }
    // And a text made only of fragments is not judged at all.
    let only = "Posted.\n\nFor v1:\n\nDone.\n\nNext.\n\nShipped.\n\nMerged.\n\nClosed.\n\nFixed.";
    let r = engine(Some(10.0)).score(only, &en()).unwrap();
    assert!(!r.doc.assessable, "{:?}", r.doc);
}

#[test]
fn spans_carry_signals_and_offsets() {
    let text = &format!("Great question! This report delves into the rich tapestry of data. {LONG_CLEAN}");
    let r = engine(None).score(text, &en()).unwrap();
    assert!(!r.spans.is_empty());
    for s in &r.spans {
        assert_eq!(&text[s.start..s.end], s.text);
        for h in &s.hits {
            assert_eq!(&text[h.start..h.end], h.text);
        }
    }
    assert!(r.summary.top_signals.contains(&"excess_vocab".to_string()));
    // "Great question!" is a fragment, so it is judged with the sentence it opens.
    let worst = &r.spans[r.summary.worst_spans[0]];
    assert!(worst.text.starts_with("Great question!") && worst.text.contains("delves"), "{:?}", worst.text);
}

#[test]
fn worst_decile_bonus_lifts_doc_above_mean() {
    let mut text = String::from(LONG_CLEAN);
    text.push_str(" This report delves into the rich tapestry of data.");
    let r = engine(None).score(&text, &en()).unwrap();
    let sentences = 5.0;
    let worst = r.spans.iter().map(|s| s.score).fold(0.0, f32::max);
    let score = r.doc.score.unwrap();
    // The mean alone would be well below the worst sentence; the bonus moves part of the way.
    assert!(score > 0.0 && score < worst);
    assert!(score > worst / sentences / 3.0);
}

#[test]
fn gate_threshold() {
    let e = engine(Some(10.0));
    assert!(!e.gate(LONG_CLEAN, 0.4, &en()).unwrap().pass);
    assert!(e.gate(LONG_CLEAN, 0.6, &en()).unwrap().pass);
    assert!(matches!(e.gate(LONG_CLEAN, 1.5, &en()), Err(Error::Input(_))));
}

#[test]
fn diff_reports_both() {
    let polished = "In today's fast-paced world, it is important to note that the commute delves into the \
                   rich tapestry of urban life. The bus was late again, so I walked the last mile along \
                   the canal, where a heron stood on the lock gate and ignored me entirely.";
    let d = engine(None).diff(LONG_CLEAN, polished, &en()).unwrap();
    assert!(d.edit.word_levenshtein_ratio > 0.5);
    assert!(d.score_delta.unwrap() > 0.0);
}

#[test]
fn unsupported_language_is_refused_before_the_model_runs() {
    // French has neither rules nor a calibration here: the refusal comes first, and the
    // model never gets a chance to call the text clean.
    let e = Engine::new(Analyzer::new().unwrap(), Some(Box::new(ConstantScorer::new(10.0))), calibration());
    let r = e.score(LONG_CLEAN, &Options { lang: Some(Lang::new("fr")), format: Format::Plain }).unwrap();
    assert!(!r.doc.assessable);
    assert_eq!(r.doc.level, None);
    assert_eq!(r.doc.reason.as_deref(), Some("This version does not assess French. Supported: English."));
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

#[test]
fn surface_attacks_are_normalised_and_offsets_still_point_into_the_input() {
    let e = engine(None);
    // Cyrillic "с" and "а", a zero-width space inside a word, and a non-breaking space.
    let attacked =
        &format!("Great question! \u{0441}omp\u{0430}re the\u{200b} rich tapestry of\u{00a0}data. {LONG_CLEAN}");
    let r = e.score(attacked, &en()).unwrap();
    assert!(r.notes.iter().any(|n| n.contains("normalised the input")));
    assert!(!r.spans.is_empty());
    for s in &r.spans {
        assert_eq!(&attacked[s.start..s.end], s.text, "span text must slice out of the original input");
        for h in &s.hits {
            assert_eq!(&attacked[h.start..h.end], h.text);
        }
    }
    // The attacked text must still be recognised: the same signals fire as on clean text.
    let clean = e.score(&format!("Great question! Compare the rich tapestry of data. {LONG_CLEAN}"), &en()).unwrap();
    let fams = |x: &Report| {
        let mut v: Vec<String> = x.spans.iter().flat_map(|s| s.signals.clone()).collect();
        v.sort();
        v.dedup();
        v
    };
    assert_eq!(fams(&r), fams(&clean));
}

/// The one line a reader gets when their language is not assessed. Three supported
/// languages is about to be the ordinary case, and "English and German and Spanish" is
/// not a sentence anybody wrote on purpose.
#[test]
fn the_refusal_names_the_language_and_lists_the_supported_ones() {
    let mut c = Calibration::placeholder();
    for code in ["en", "de", "es"] {
        let mut l = c.languages.get(code).cloned().unwrap_or_else(|| c.default.clone());
        l.calibrated = true;
        c.languages.insert(code.to_string(), l);
    }
    let e = Engine::new(Analyzer::new().unwrap(), Some(Box::new(ConstantScorer::new(10.0))), c);

    let r = e.score(LONG_CLEAN, &Options { lang: Some(Lang::new("ja")), format: Format::Plain }).unwrap();
    assert_eq!(
        r.doc.reason.as_deref(),
        Some("This version does not assess Japanese. Supported: English, German and Spanish.")
    );

    // A language with no English name in the table is named by its code rather than by
    // a guess at what it is called.
    let r = e.score(LONG_CLEAN, &Options { lang: Some(Lang::new("gsw")), format: Format::Plain }).unwrap();
    assert_eq!(
        r.doc.reason.as_deref(),
        Some("This version does not assess this language (gsw). Supported: English, German and Spanish.")
    );
}

/// With one language calibrated the list is one name and takes no comma, and with two it
/// takes "and" without one either.
#[test]
fn the_supported_list_reads_as_a_sentence_at_every_length() {
    for (codes, expected) in [
        (vec!["en"], "Supported: English."),
        (vec!["en", "de"], "Supported: English and German."),
        (vec!["en", "de", "fr", "es"], "Supported: English, French, German and Spanish."),
    ] {
        let mut c = Calibration::placeholder();
        for code in &codes {
            let mut l = c.languages.get(*code).cloned().unwrap_or_else(|| c.default.clone());
            l.calibrated = true;
            c.languages.insert(code.to_string(), l);
        }
        let e = Engine::new(Analyzer::new().unwrap(), Some(Box::new(ConstantScorer::new(10.0))), c);
        let r = e.score(LONG_CLEAN, &Options { lang: Some(Lang::new("ja")), format: Format::Plain }).unwrap();
        let reason = r.doc.reason.unwrap();
        assert!(reason.ends_with(expected), "{codes:?} gave {reason:?}");
    }
}

/// The window marked a fax number as strongly machine-written, and it was right to by
/// its own rules: the segment was long enough to score, so it was scored. These are the
/// lines from the email that found it.
#[test]
fn the_furniture_around_a_message_is_not_prose() {
    for line in [
        "---------- Forwarded message ---------",
        "From: <barbaros.renda@mercedes-benz.com>",
        "Von: Julia Bandov <julia@offbyte.com>",
        "Date: Thu 12. Nov 2026 at 12:18",
        "Betreff: AW: Fahrzeugreservierung smart #5",
        "Telefon: +49 (0)30 3901 7438",
        "Fax: +49 (0)30 3901 7193",
        "Mobil: +49 176 30922580",
        "E-Mail: barbaros.renda@mercedes-benz.com",
        "10587 Berlin",
        "Mercedes-Benz AG, Stuttgart, Germany",
        "Guten Abend liebe Frau Bandov,",
    ] {
        assert!(!super::is_prose(line), "should not be judged: {line}");
    }
}

/// And the other half, which matters more: the sentences around that furniture are the
/// thing the product is for, and a filter that eats them is worse than no filter.
#[test]
fn what_somebody_actually_wrote_still_is() {
    for line in [
        "wir haben die Kennzeichen leider erst heute Morgen erhalten.",
        "Die finale Aufbereitung Ihres Fahrzeugs erfolgt morgen im Laufe des Tages.",
        "Als frühesten Übergabetermin kann ich Ihnen somit Montag anbieten.",
        "Gerne zwischen 12 und 16 Uhr ?",
        "Wäre es möglich, die Übergabe noch diese Woche zu organisieren?",
        // A sentence may carry an address or a link without being a contact line.
        "Schreiben Sie mir bitte an barbaros.renda@mercedes-benz.com, sobald der Termin feststeht.",
        // A colon in a sentence is not a label, and the tail decides it.
        "Es gilt eine einfache Regel: wir halten die internen Abläufe ein.",
        "In Irland sind die Büros von Mediengruppen durchsucht worden.",
    ] {
        assert!(super::is_prose(line), "should still be judged: {line}");
    }
}

#[test]
fn passage_predictions_do_not_promote_a_document_or_inherit_its_grade() {
    struct ByLength(ConstantScorer, bool);
    impl Scorer for ByLength {
        fn info(&self) -> &ModelInfo {
            self.0.info()
        }
        fn score(&self, text: &str, lang: &Lang) -> anyhow::Result<TokenScores> {
            let full = text.contains("\n\n");
            let logit = match (full, self.1) {
                (true, false) => -10.,
                (false, true) => 0.,
                _ => 10.,
            };
            ConstantScorer::new(logit).score(text, lang)
        }
    }
    let text = format!("{LONG_CLEAN}\n\n{LONG_CLEAN}");
    let cuts = calibration::Cuts { polished: 1.0, ai: 2.0 };
    for red in [false, true] {
        let mut cal = calibration();
        cal.languages.get_mut("en").unwrap().grade = Some(calibration::GradeCuts { text: cuts, passage: cuts });
        let engine = Engine::new(Analyzer::new().unwrap(), Some(Box::new(ByLength(ConstantScorer::new(0.), red))), cal);
        let report = engine.score(&text, &en()).unwrap();
        assert_eq!(report.doc.grade, Some(if red { Grade::Ai } else { Grade::Human }));
        assert_eq!(report.passages.len(), 2);
        let expected = if red { Grade::Polished } else { Grade::Ai };
        assert!(report.passages.iter().all(|p| p.grade == Some(expected)));
        assert_eq!(report.doc.ai_share, Some(if red { 0.0 } else { 1.0 }));
        let doc = serde_json::to_value(report.doc).unwrap();
        for key in ["accuracy_at_this_length", "ai_likelihood", "confidence"] {
            assert!(doc.get(key).is_none());
        }
    }
}
