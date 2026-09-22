//! Every offset the feature layer reports lands on a char boundary and slices
//! back to the text it reports.

use bloat_clearing_features::{Analyzer, Format, Lang};
use proptest::prelude::*;

fn check(a: &Analyzer, text: &str, lang: &str, format: Format) {
    let r = a.analyze(text, &Lang::new(lang), format);
    for u in &r.units {
        assert!(u.start <= u.end && u.end <= text.len());
        assert!(text.is_char_boundary(u.start) && text.is_char_boundary(u.end));
    }
    for s in &r.sentences {
        assert!(s.start < s.end && s.end <= text.len());
        assert!(text.is_char_boundary(s.start) && text.is_char_boundary(s.end));
        let u = &r.units[s.unit];
        assert!(u.start <= s.start && s.end <= u.end);
    }
    for h in &r.hits {
        assert!(h.start <= h.end && h.end <= text.len(), "{h:?}");
        assert!(text.is_char_boundary(h.start) && text.is_char_boundary(h.end), "{h:?}");
        assert_eq!(&text[h.start..h.end], h.text);
    }
}

fn prose() -> impl Strategy<Value = String> {
    let piece = prop_oneof![
        Just("delve into ".to_string()),
        Just("It\u{2019}s not about X, it\u{2019}s about Y. ".to_string()),
        Just("fast, simple, and reliable ".to_string()),
        Just("z. B. ".to_string()),
        Just("Dr. ".to_string()),
        Just("\u{2014} ".to_string()),
        Just(" -- ".to_string()),
        Just("Great question! ".to_string()),
        Just("Why? ".to_string()),
        Just("\n\n".to_string()),
        Just("\n- **Label:** item\n".to_string()),
        Just("# Heading?\n".to_string()),
        Just("`code` ".to_string()),
        Just("```\nfence\n```\n".to_string()),
        Just("[link](http://x.y) ".to_string()),
        Just("Grüße, Straße, 🙂 ".to_string()),
        Just("日本語の文。".to_string()),
        "[a-zA-Z .,!?]{0,30}",
        any::<String>(),
    ];
    prop::collection::vec(piece, 0..25).prop_map(|v| v.concat())
}

static ANALYZER: std::sync::LazyLock<Analyzer> = std::sync::LazyLock::new(|| Analyzer::new().unwrap());

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]
    #[test]
    fn offsets_slice_back(text in prose()) {
        let a = &*ANALYZER;
        for lang in ["en", "de", "xx"] {
            check(a, &text, lang, Format::Markdown);
            check(a, &text, lang, Format::Plain);
        }
    }
}
