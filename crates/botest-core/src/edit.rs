//! Edit ratios between a draft and its revised version.

use std::collections::HashSet;

use unicode_segmentation::UnicodeSegmentation;

use crate::report::EditOut;

/// Character Levenshtein is quadratic in time; above this many characters per side
/// only the word-level ratio is reported.
pub const CHAR_LIMIT: usize = 20_000;

pub fn edit_ratios(a: &str, b: &str) -> EditOut {
    let wa: Vec<&str> = a.unicode_words().collect();
    let wb: Vec<&str> = b.unicode_words().collect();
    let (ca, cb) = (a.chars().count(), b.chars().count());

    let char_ratio = (ca <= CHAR_LIMIT && cb <= CHAR_LIMIT).then(|| ratio(strsim::levenshtein(a, b), ca.max(cb)));
    let word_ratio = ratio(strsim::generic_levenshtein(&wa, &wb), wa.len().max(wb.len()));

    let sa: HashSet<String> = wa.iter().map(|w| w.to_lowercase()).collect();
    let sb: HashSet<String> = wb.iter().map(|w| w.to_lowercase()).collect();
    let union = sa.union(&sb).count();
    let jaccard = if union == 0 { 0.0 } else { 1.0 - sa.intersection(&sb).count() as f32 / union as f32 };

    EditOut {
        chars_a: ca,
        chars_b: cb,
        words_a: wa.len(),
        words_b: wb.len(),
        char_levenshtein_ratio: char_ratio.map(round),
        word_levenshtein_ratio: round(word_ratio),
        jaccard_distance: round(jaccard),
    }
}

fn ratio(dist: usize, len: usize) -> f32 {
    if len == 0 { 0.0 } else { dist as f32 / len as f32 }
}

fn round(x: f32) -> f32 {
    (x * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_texts() {
        let e = edit_ratios("same words here", "same words here");
        assert_eq!(e.char_levenshtein_ratio, Some(0.0));
        assert_eq!(e.word_levenshtein_ratio, 0.0);
        assert_eq!(e.jaccard_distance, 0.0);
    }

    #[test]
    fn one_word_changed() {
        let e = edit_ratios("the cat sat down", "the dog sat down");
        assert_eq!(e.word_levenshtein_ratio, 0.25);
        assert_eq!(e.jaccard_distance, 0.4);
        assert_eq!(e.char_levenshtein_ratio, Some(0.188));
    }

    #[test]
    fn empty() {
        let e = edit_ratios("", "");
        assert_eq!(e.word_levenshtein_ratio, 0.0);
        assert_eq!(e.jaccard_distance, 0.0);
    }
}
