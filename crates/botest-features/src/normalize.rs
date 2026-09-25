//! Inference-time normalisation, with a map back to the original offsets.
//!
//! Surface attacks are cheap: paste a Cyrillic "а" for a Latin "a", drop a
//! zero-width space inside a word, double the spaces. Each one breaks tokenisation
//! and costs a detector accuracy without changing what a reader sees. Normalising
//! them away at inference costs nothing and needs no training.
//!
//! Every span the tool reports has to point into the text the caller sent, so this
//! records, for each byte of the normalised text, the byte offset it came from in
//! the original. Nothing downstream needs to know normalisation happened.

use std::borrow::Cow;

use unicode_normalization::UnicodeNormalization;

/// Invisible formatting characters that carry no reading and are used to split words.
const INVISIBLE: &[char] = &[
    '\u{200b}', '\u{200c}', '\u{200d}', '\u{200e}', '\u{200f}', '\u{2060}', '\u{2061}', '\u{2062}', '\u{2063}',
    '\u{2064}', '\u{feff}', '\u{00ad}', '\u{034f}',
];

/// Confusables mapped to the Latin letter they imitate. Cyrillic and Greek lookalikes
/// plus the fullwidth Latin block.
fn latin_base(c: char) -> Option<char> {
    Some(match c {
        'а' => 'a',
        'е' => 'e',
        'о' => 'o',
        'с' => 'c',
        'р' => 'p',
        'х' => 'x',
        'у' => 'y',
        'і' => 'i',
        'ј' => 'j',
        'ѕ' => 's',
        'ԁ' => 'd',
        'һ' => 'h',
        'ӏ' => 'l',
        'ν' => 'v',
        'ο' => 'o',
        'ρ' => 'p',
        'А' => 'A',
        'В' => 'B',
        'С' => 'C',
        'Е' => 'E',
        'Н' => 'H',
        'К' => 'K',
        'М' => 'M',
        'О' => 'O',
        'Р' => 'P',
        'Т' => 'T',
        'Х' => 'X',
        'І' => 'I',
        'Ј' => 'J',
        'Ѕ' => 'S',
        'Α' => 'A',
        'Β' => 'B',
        'Ε' => 'E',
        'Η' => 'H',
        'Ι' => 'I',
        'Κ' => 'K',
        'Μ' => 'M',
        'Ν' => 'N',
        'Ο' => 'O',
        'Ρ' => 'P',
        'Τ' => 'T',
        'Χ' => 'X',
        c if ('\u{ff21}'..='\u{ff3a}').contains(&c) => ((c as u32 - 0xff21) as u8 + b'A') as char,
        c if ('\u{ff41}'..='\u{ff5a}').contains(&c) => ((c as u32 - 0xff41) as u8 + b'a') as char,
        _ => return None,
    })
}

fn is_odd_space(c: char) -> bool {
    matches!(c, '\u{00a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}' | '\t')
}

/// Normalised text plus, for each byte of it, the byte offset it came from in the input.
#[derive(Debug, Clone)]
pub struct Normalized {
    pub text: String,
    /// One entry per byte of `text`, and one final entry equal to the input length.
    map: Vec<usize>,
    pub changed: bool,
}

impl Normalized {
    /// Map a byte offset in the normalised text back to the original text.
    pub fn to_original(&self, offset: usize) -> usize {
        match self.map.get(offset) {
            Some(&o) => o,
            None => *self.map.last().unwrap_or(&0),
        }
    }

    /// Map a normalised range back to an original range.
    pub fn range_to_original(&self, r: std::ops::Range<usize>) -> std::ops::Range<usize> {
        self.to_original(r.start)..self.to_original(r.end)
    }

    /// When nothing changed the normalised text is the input, so callers can skip the map.
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

/// Apply NFKC, drop invisible formatting, fold confusables to Latin, and collapse runs
/// of spaces, keeping a byte map back to the input.
pub fn normalize(input: &str) -> Normalized {
    let mut text = String::with_capacity(input.len());
    let mut map: Vec<usize> = Vec::with_capacity(input.len() + 1);
    let mut changed = false;
    let mut last_was_space = false;

    for (byte, ch) in input.char_indices() {
        if INVISIBLE.contains(&ch) {
            changed = true;
            continue;
        }
        let ch = match latin_base(ch) {
            Some(l) => {
                changed = true;
                l
            }
            None => ch,
        };
        let ch = if is_odd_space(ch) {
            changed = true;
            ' '
        } else {
            ch
        };
        // Collapse runs of spaces, but never touch newlines: paragraphs matter downstream.
        if ch == ' ' {
            if last_was_space {
                changed = true;
                continue;
            }
            last_was_space = true;
        } else {
            last_was_space = ch == '\n' || ch == '\r';
        }
        // NFKC per character keeps the byte map simple; it is idempotent and handles
        // the compatibility forms that attacks use (fullwidth, ligatures, fractions).
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        let nfkc: Cow<'_, str> = if s.is_ascii() { Cow::Borrowed(s) } else { Cow::Owned(s.nfkc().collect()) };
        if nfkc.as_ref() != s {
            changed = true;
        }
        for _ in 0..nfkc.len() {
            map.push(byte);
        }
        text.push_str(nfkc.as_ref());
    }
    map.push(input.len());
    Normalized { text, map, changed }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(input: &str, needle: &str) {
        let n = normalize(input);
        let at = n.text.find(needle).unwrap_or_else(|| panic!("{needle:?} not in {:?}", n.text));
        let orig = n.range_to_original(at..at + needle.len());
        assert!(input.is_char_boundary(orig.start) && input.is_char_boundary(orig.end), "{orig:?} in {input:?}");
        assert!(orig.start <= orig.end && orig.end <= input.len());
    }

    #[test]
    fn plain_text_is_untouched() {
        let n = normalize("The kettle boiled over. Nobody moved.");
        assert_eq!(n.text, "The kettle boiled over. Nobody moved.");
        assert!(!n.changed);
        assert_eq!(n.to_original(11), 11);
    }

    #[test]
    fn zero_width_inside_a_word_is_removed() {
        let n = normalize("under\u{200b}stand the pro\u{feff}blem");
        assert_eq!(n.text, "understand the problem");
        assert!(n.changed);
        round_trip("under\u{200b}stand the pro\u{feff}blem", "problem");
    }

    #[test]
    fn cyrillic_confusables_fold_to_latin() {
        let n = normalize("\u{0441}omp\u{0430}re the \u{0435}vidence");
        assert_eq!(n.text, "compare the evidence");
        round_trip("\u{0441}omp\u{0430}re the \u{0435}vidence", "compare");
    }

    #[test]
    fn odd_spaces_and_runs_collapse() {
        let n = normalize("one\u{00a0}two  three\tfour");
        assert_eq!(n.text, "one two three four");
        assert!(n.changed);
    }

    #[test]
    fn newlines_survive_so_paragraphs_do() {
        let n = normalize("First line.\n\nSecond paragraph.  Still second.");
        assert_eq!(n.text, "First line.\n\nSecond paragraph. Still second.");
    }

    #[test]
    fn fullwidth_and_compatibility_forms_normalise() {
        let n = normalize("\u{ff34}he ﬁle");
        assert_eq!(n.text, "The file");
        round_trip("\u{ff34}he ﬁle", "file");
    }

    #[test]
    fn offsets_land_on_char_boundaries_for_mixed_attacks() {
        let s = "Gr\u{00fc}\u{00dfe}, \u{0441}af\u{00e9}\u{200b}s \u{2014} caf\u{00e9}\u{00a0}au lait";
        let n = normalize(s);
        for i in 0..=n.text.len() {
            if n.text.is_char_boundary(i) {
                let o = n.to_original(i);
                assert!(s.is_char_boundary(o), "offset {o} from {i} is not a boundary in {s:?}");
            }
        }
    }

    #[test]
    fn map_covers_every_byte_and_ends_at_input_length() {
        let s = "a\u{200b}b\u{00a0}c";
        let n = normalize(s);
        assert_eq!(n.to_original(n.text.len()), s.len());
    }
}
