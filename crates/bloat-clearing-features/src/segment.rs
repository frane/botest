//! Paragraph and sentence segmentation with byte offsets into the original text.
//!
//! Markdown is parsed so that code blocks, tables, HTML and front matter are left
//! out, and so that words inside inline code or link targets never reach a signal.
//! Sentences come from Unicode sentence boundaries (UAX #29), then a merge pass
//! repairs breaks after abbreviations and ordinals listed in the rules.

use std::ops::Range;

use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd};
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

use crate::rules::{Segmentation, normalize_word};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    #[default]
    Markdown,
    Plain,
}

impl std::str::FromStr for Format {
    type Err = String;
    fn from_str(s: &str) -> Result<Format, String> {
        match s.to_ascii_lowercase().as_str() {
            "markdown" | "md" => Ok(Format::Markdown),
            "plain" | "text" | "txt" => Ok(Format::Plain),
            other => Err(format!("unknown format `{other}`, expected markdown or plain")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitKind {
    Paragraph,
    Heading,
    ListItem,
}

/// A block of prose: a paragraph, a heading or a list item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Unit {
    pub start: usize,
    pub end: usize,
    pub kind: UnitKind,
    /// Lists are numbered in document order. Paragraphs inside a list item carry both ids.
    pub list: Option<u32>,
    pub item: Option<u32>,
    /// Indices into [`Document::sentences`].
    pub sentences: Range<usize>,
    pub words: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sentence {
    pub start: usize,
    pub end: usize,
    pub unit: usize,
    pub words: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Document {
    pub units: Vec<Unit>,
    pub sentences: Vec<Sentence>,
    /// Sorted, merged byte ranges that hold prose text. Inline code, link targets
    /// and markup fall outside.
    pub text_mask: Vec<Range<usize>>,
}

impl Document {
    pub fn in_mask(&self, r: &Range<usize>) -> bool {
        let i = self.text_mask.partition_point(|m| m.start <= r.start);
        i > 0 && self.text_mask[i - 1].end >= r.end
    }

    pub fn word_count(&self) -> usize {
        self.units.iter().map(|u| u.words).sum()
    }
}

pub fn segment(text: &str, format: Format, seg: &Segmentation) -> Document {
    let (raw_units, mask) = match format {
        Format::Markdown => markdown_units(text),
        Format::Plain => plain_units(text),
    };
    let mut doc = Document { text_mask: merge_ranges(mask), ..Default::default() };
    for (kind, r, list, item) in raw_units {
        let first = doc.sentences.len();
        let unit_index = doc.units.len();
        for s in sentences(text, r.clone(), seg) {
            let words = text[s.clone()].unicode_words().count();
            doc.sentences.push(Sentence { start: s.start, end: s.end, unit: unit_index, words });
        }
        let words = doc.sentences[first..].iter().map(|s| s.words).sum();
        if doc.sentences.len() == first {
            continue;
        }
        doc.units.push(Unit {
            start: r.start,
            end: r.end,
            kind,
            list,
            item,
            sentences: first..doc.sentences.len(),
            words,
        });
    }
    doc
}

type RawUnit = (UnitKind, Range<usize>, Option<u32>, Option<u32>);

fn plain_units(text: &str) -> (Vec<RawUnit>, Vec<Range<usize>>) {
    let mut units = Vec::new();
    let mut start = 0;
    let bytes = text.as_bytes();
    let mut i = 0;
    // A paragraph ends at a line that holds only whitespace.
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'\n' {
                push_trimmed(text, start..i, &mut units);
                start = j + 1;
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    push_trimmed(text, start..text.len(), &mut units);
    (units, std::iter::once(0..text.len()).collect())
}

fn push_trimmed(text: &str, r: Range<usize>, out: &mut Vec<RawUnit>) {
    if let Some(t) = trim_range(text, r) {
        out.push((UnitKind::Paragraph, t, None, None));
    }
}

fn trim_range(text: &str, r: Range<usize>) -> Option<Range<usize>> {
    let s = &text[r.clone()];
    let lead = s.len() - s.trim_start().len();
    let trail = s.len() - s.trim_end().len();
    if lead + trail >= s.len() { None } else { Some(r.start + lead..r.end - trail) }
}

enum Frame {
    Unit { kind: UnitKind, lo: usize, hi: usize, has_para: bool, list: Option<u32>, item: Option<u32> },
    List(u32),
    Skip,
    Inline,
    Other,
}

fn markdown_units(text: &str) -> (Vec<RawUnit>, Vec<Range<usize>>) {
    let opts = Options::ENABLE_TABLES
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_YAML_STYLE_METADATA_BLOCKS
        | Options::ENABLE_PLUSES_DELIMITED_METADATA_BLOCKS
        | Options::ENABLE_FOOTNOTES
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_MATH;
    let mut stack: Vec<Frame> = Vec::new();
    let mut units = Vec::new();
    let mut mask = Vec::new();
    let mut next_list = 0u32;
    let mut next_item = 0u32;

    let enclosing_list = |stack: &[Frame]| {
        stack.iter().rev().find_map(|f| match f {
            Frame::List(id) => Some(*id),
            _ => None,
        })
    };
    let enclosing_item = |stack: &[Frame]| {
        stack.iter().rev().find_map(|f| match f {
            Frame::Unit { kind: UnitKind::ListItem, item, .. } => *item,
            _ => None,
        })
    };

    for (ev, range) in Parser::new_ext(text, opts).into_offset_iter() {
        let skipping = stack.iter().any(|f| matches!(f, Frame::Skip));
        match ev {
            Event::Start(tag) => {
                let frame = match tag {
                    _ if skipping => Frame::Skip,
                    Tag::Paragraph => {
                        let (list, item) = (enclosing_list(&stack), enclosing_item(&stack));
                        if item.is_some() {
                            for f in stack.iter_mut().rev() {
                                if let Frame::Unit { kind: UnitKind::ListItem, has_para, .. } = f {
                                    *has_para = true;
                                    break;
                                }
                            }
                        }
                        Frame::Unit { kind: UnitKind::Paragraph, lo: usize::MAX, hi: 0, has_para: false, list, item }
                    }
                    Tag::Heading { .. } => Frame::Unit {
                        kind: UnitKind::Heading,
                        lo: usize::MAX,
                        hi: 0,
                        has_para: false,
                        list: None,
                        item: None,
                    },
                    Tag::Item => {
                        next_item += 1;
                        Frame::Unit {
                            kind: UnitKind::ListItem,
                            lo: usize::MAX,
                            hi: 0,
                            has_para: false,
                            list: enclosing_list(&stack),
                            item: Some(next_item),
                        }
                    }
                    Tag::List(_) => {
                        next_list += 1;
                        Frame::List(next_list)
                    }
                    Tag::CodeBlock(_) | Tag::Table(_) | Tag::HtmlBlock | Tag::MetadataBlock(_) => Frame::Skip,
                    Tag::Emphasis
                    | Tag::Strong
                    | Tag::Strikethrough
                    | Tag::Link { .. }
                    | Tag::Image { .. }
                    | Tag::Superscript
                    | Tag::Subscript => {
                        widen(&mut stack, &range);
                        Frame::Inline
                    }
                    _ => Frame::Other,
                };
                stack.push(frame);
            }
            Event::End(tag) => {
                let frame = stack.pop();
                if let Some(Frame::Unit { kind, lo, hi, has_para, list, item }) = frame {
                    let is_item = matches!(tag, TagEnd::Item);
                    if lo < hi
                        && !(is_item && has_para)
                        && let Some(r) = trim_range(text, lo..hi)
                    {
                        units.push((kind, r, list, item));
                    }
                }
            }
            _ if skipping => {}
            Event::Text(_) => {
                if widen(&mut stack, &range) {
                    mask.push(range);
                }
            }
            Event::Code(_)
            | Event::InlineHtml(_)
            | Event::InlineMath(_)
            | Event::FootnoteReference(_)
            | Event::TaskListMarker(_) => {
                widen(&mut stack, &range);
            }
            Event::SoftBreak | Event::HardBreak => {
                widen(&mut stack, &range);
            }
            _ => {}
        }
    }
    units.sort_by_key(|u| u.1.start);
    (units, mask)
}

/// Grow the nearest enclosing unit so it covers `r`. Returns false outside any unit.
fn widen(stack: &mut [Frame], r: &Range<usize>) -> bool {
    for f in stack.iter_mut().rev() {
        match f {
            Frame::Unit { lo, hi, .. } => {
                *lo = (*lo).min(r.start);
                *hi = (*hi).max(r.end);
                return true;
            }
            Frame::Inline => continue,
            _ => return false,
        }
    }
    false
}

fn merge_ranges(mut v: Vec<Range<usize>>) -> Vec<Range<usize>> {
    v.sort_by_key(|r| r.start);
    let mut out: Vec<Range<usize>> = Vec::with_capacity(v.len());
    for r in v {
        match out.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

/// Sentences inside `r`, as trimmed byte ranges of `text`.
pub fn sentences(text: &str, r: Range<usize>, seg: &Segmentation) -> Vec<Range<usize>> {
    // Line breaks inside a paragraph are soft wraps, not sentence ends. Replacing
    // them with spaces keeps every byte offset unchanged because both are one byte.
    let flat: String = text[r.clone()].chars().map(|c| if matches!(c, '\n' | '\r' | '\t') { ' ' } else { c }).collect();
    let mut out: Vec<Range<usize>> = Vec::new();
    for (off, piece) in flat.split_sentence_bound_indices() {
        let Some(t) = trim_range(&flat, off..off + piece.len()) else { continue };
        let abs = r.start + t.start..r.start + t.end;
        match out.last_mut() {
            Some(last) if continues(&text[last.clone()], &flat[t.clone()], seg) => last.end = abs.end,
            _ => out.push(abs),
        }
    }
    out
}

fn last_word(s: &str) -> &str {
    let w = s.rsplit(char::is_whitespace).next().unwrap_or("");
    w.trim_start_matches(|c: char| !c.is_alphanumeric())
}

/// Whether `next` continues `prev` instead of starting a new sentence.
fn continues(prev: &str, next: &str, seg: &Segmentation) -> bool {
    let first = next.split(|c: char| !c.is_alphanumeric()).find(|w| !w.is_empty()).unwrap_or("");
    if first.chars().next().is_some_and(|c| c.is_lowercase()) {
        return true;
    }
    let w = last_word(prev);
    let Some(stem) = w.strip_suffix('.') else { return false };
    let lw = normalize_word(w);
    if seg.abbreviations.contains(&lw) {
        return true;
    }
    // An initial such as "J." in "J. R. Tolkien".
    let mut cs = stem.chars();
    if matches!((cs.next(), cs.next()), (Some(c), None) if c.is_uppercase()) {
        return true;
    }
    // An ordinal such as "3." followed by a listed word ("3. Oktober").
    !stem.is_empty()
        && stem.chars().all(|c| c.is_ascii_digit())
        && seg.ordinal_followers.iter().any(|f| *f == normalize_word(first))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules;

    fn seg(lang: &str) -> Segmentation {
        rules::embedded().unwrap()[lang].segmentation.clone()
    }

    fn sents(text: &str, lang: &str) -> Vec<String> {
        sentences(text, 0..text.len(), &seg(lang)).into_iter().map(|r| text[r].to_string()).collect()
    }

    #[test]
    fn german_abbreviations_do_not_split() {
        let s = sents("Das gilt z. B. für Äpfel. Dr. Müller kam am 3. Oktober zurück. Er blieb bzw. wartete.", "de");
        assert_eq!(
            s,
            vec!["Das gilt z. B. für Äpfel.", "Dr. Müller kam am 3. Oktober zurück.", "Er blieb bzw. wartete."]
        );
    }

    #[test]
    fn german_year_at_sentence_end_still_splits() {
        let s = sents("Das war 2019. Dann kam der Umzug.", "de");
        assert_eq!(s, vec!["Das war 2019.", "Dann kam der Umzug."]);
    }

    #[test]
    fn german_century() {
        let s = sents("Im 19. Jahrhundert wuchs die Stadt. Heute schrumpft sie.", "de");
        assert_eq!(s.len(), 2);
    }

    #[test]
    fn english_abbreviations_and_initials() {
        let s = sents("Mr. Smith met J. R. Tolkien, e.g. at lunch. They talked.", "en");
        assert_eq!(s, vec!["Mr. Smith met J. R. Tolkien, e.g. at lunch.", "They talked."]);
    }

    #[test]
    fn soft_wraps_are_not_breaks() {
        let s = sents("This sentence wraps\nacross two lines. Next one.", "en");
        assert_eq!(s.len(), 2);
    }

    #[test]
    fn markdown_blocks() {
        let text = "# Title here\n\nFirst para with `code delve` and a [link](http://delve.example).\n\n```\nfenced delve\n```\n\n- item one\n- item two\n\n| a | b |\n|---|---|\n| c | d |\n";
        let doc = segment(text, Format::Markdown, &seg("en"));
        let kinds: Vec<_> = doc.units.iter().map(|u| (u.kind, &text[u.start..u.end])).collect();
        assert_eq!(
            kinds,
            vec![
                (UnitKind::Heading, "Title here"),
                (UnitKind::Paragraph, "First para with `code delve` and a [link](http://delve.example)."),
                (UnitKind::ListItem, "item one"),
                (UnitKind::ListItem, "item two"),
            ]
        );
        let code = text.find("code delve").unwrap() + 5;
        assert!(!doc.in_mask(&(code..code + 5)));
        let first = text.find("First").unwrap();
        assert!(doc.in_mask(&(first..first + 5)));
        assert!(!text[doc.text_mask.last().unwrap().clone()].contains("fenced"));
    }

    #[test]
    fn loose_list_items_become_paragraphs_with_ids() {
        let text = "- one thing\n\n  second para\n\n- two thing\n";
        let doc = segment(text, Format::Markdown, &seg("en"));
        assert_eq!(doc.units.len(), 3);
        assert!(doc.units.iter().all(|u| u.kind == UnitKind::Paragraph && u.list == Some(1)));
        assert_eq!(doc.units[0].item, doc.units[1].item);
        assert_ne!(doc.units[0].item, doc.units[2].item);
    }

    #[test]
    fn plain_paragraphs() {
        let text = "  One. Two.\n\n\n Three.\n  \nFour";
        let doc = segment(text, Format::Plain, &seg("en"));
        let got: Vec<_> = doc.units.iter().map(|u| &text[u.start..u.end]).collect();
        assert_eq!(got, vec!["One. Two.", "Three.", "Four"]);
        assert_eq!(doc.sentences.len(), 4);
    }
}
