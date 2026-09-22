//! Word tokens with byte offsets, restricted to prose text.

use unicode_segmentation::UnicodeSegmentation;

use crate::rules::{Phrase, normalize_word};
use crate::segment::Document;

#[derive(Debug, Clone)]
pub struct Token {
    pub start: usize,
    pub end: usize,
    pub norm: String,
    pub sentence: usize,
    pub first_in_sentence: bool,
    pub capitalized: bool,
}

/// Every word token of every sentence that lies inside the prose mask.
pub fn tokens(text: &str, doc: &Document) -> Vec<Token> {
    let mut out = Vec::new();
    for (si, s) in doc.sentences.iter().enumerate() {
        let mut first = true;
        for (off, w) in text[s.start..s.end].unicode_word_indices() {
            let r = s.start + off..s.start + off + w.len();
            if !doc.in_mask(&r) {
                continue;
            }
            out.push(Token {
                start: r.start,
                end: r.end,
                norm: normalize_word(w),
                sentence: si,
                first_in_sentence: first,
                capitalized: w.chars().next().is_some_and(char::is_uppercase),
            });
            first = false;
        }
    }
    out
}

/// A phrase occurrence: token index range and the phrase that matched.
pub struct PhraseMatch<'p> {
    pub first: usize,
    pub last: usize,
    pub phrase: &'p Phrase,
}

/// Non-overlapping phrase matches within single sentences. Phrases are tried
/// longest first, so the longest phrase at a position wins.
pub fn find_phrases<'p>(toks: &[Token], phrases: &'p [Phrase]) -> Vec<PhraseMatch<'p>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let found = phrases.iter().find(|p| {
            let n = p.tokens.len();
            n > 0
                && i + n <= toks.len()
                && toks[i + n - 1].sentence == toks[i].sentence
                && toks[i..i + n].iter().zip(&p.tokens).all(|(t, w)| t.norm == *w)
        });
        match found {
            Some(p) => {
                let n = p.tokens.len();
                out.push(PhraseMatch { first: i, last: i + n - 1, phrase: p });
                i += n;
            }
            None => i += 1,
        }
    }
    out
}
