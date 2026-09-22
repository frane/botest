//! The signals. Each function reads the segmented document and pushes hits.

use std::collections::BTreeMap;
use std::ops::Range;

use unicode_segmentation::UnicodeSegmentation;

use crate::Hit;
use crate::rules::{LangRules, normalize_word};
use crate::segment::{Document, Unit, UnitKind};
use crate::words::{self, Token};

struct Cx<'a> {
    text: &'a str,
    doc: &'a Document,
    rules: &'a LangRules,
    toks: Vec<Token>,
    hits: Vec<Hit>,
}

impl Cx<'_> {
    fn hit(&mut self, r: Range<usize>, signal: impl Into<String>, reason: impl Into<String>) {
        let signal = signal.into();
        let family = signal.split(':').next().unwrap_or(&signal);
        let weight = self.rules.weight(family);
        self.hits.push(Hit {
            start: r.start,
            end: r.end,
            text: self.text[r].to_string(),
            signal,
            reason: reason.into(),
            weight,
        });
    }

    /// Token index range for the sentences of one unit.
    fn unit_tokens(&self, u: &Unit) -> Range<usize> {
        let lo = self.toks.partition_point(|t| t.sentence < u.sentences.start);
        let hi = self.toks.partition_point(|t| t.sentence < u.sentences.end);
        lo..hi
    }

    fn slice(&self, r: &Range<usize>) -> &str {
        &self.text[r.clone()]
    }
}

pub fn run(text: &str, doc: &Document, rules: &LangRules) -> Vec<Hit> {
    let mut cx = Cx { text, doc, rules, toks: words::tokens(text, doc), hits: Vec::new() };
    excess_vocab(&mut cx);
    filler_adverb(&mut cx);
    hedging_density(&mut cx);
    triplet(&mut cx);
    contrastive_frame(&mut cx);
    emdash_density(&mut cx);
    sentence_length_uniformity(&mut cx);
    paragraph_length_uniformity(&mut cx);
    rhetorical_question_header(&mut cx);
    sycophantic_opener(&mut cx);
    chatbot_closer(&mut cx);
    bullet_uniformity(&mut cx);
    cx.hits
}

fn prose_units(doc: &Document) -> impl Iterator<Item = &Unit> {
    doc.units.iter().filter(|u| u.kind != UnitKind::Heading)
}

fn cv(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if mean == 0.0 {
        return 0.0;
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    var.sqrt() / mean
}

fn excess_vocab(cx: &mut Cx) {
    let vocab = &cx.rules.vocab;
    let mut covered = vec![false; cx.toks.len()];
    let mut per_sentence: BTreeMap<usize, Vec<(Range<usize>, String, f32)>> = BTreeMap::new();
    for m in words::find_phrases(&cx.toks, &vocab.phrases) {
        covered[m.first..=m.last].iter_mut().for_each(|c| *c = true);
        let r = cx.toks[m.first].start..cx.toks[m.last].end;
        per_sentence.entry(cx.toks[m.first].sentence).or_default().push((r, m.phrase.lemma.clone(), m.phrase.weight));
    }
    for (i, t) in cx.toks.iter().enumerate() {
        if covered[i] {
            continue;
        }
        if let Some(e) = vocab.words.get(&t.norm) {
            per_sentence.entry(t.sentence).or_default().push((t.start..t.end, e.lemma.clone(), e.weight));
        }
    }
    for (_, found) in per_sentence {
        let total: f32 = found.iter().map(|f| f.2).sum();
        if total < vocab.sentence_threshold {
            continue;
        }
        let n = found.len();
        for (r, lemma, w) in found {
            let shown = cx.slice(&r).to_string();
            let reason = if w >= vocab.sentence_threshold {
                format!("\"{shown}\" shows up in model output far more often than in human writing")
            } else {
                format!("\"{shown}\" is one of {n} stock words in this sentence")
            };
            cx.hit(r, format!("excess_vocab:{lemma}"), reason);
        }
    }
}

fn filler_adverb(cx: &mut Cx) {
    let found: Vec<_> = cx
        .toks
        .iter()
        .filter(|t| cx.rules.filler_adverbs.contains_key(&t.norm))
        .map(|t| (t.start..t.end, t.norm.clone()))
        .collect();
    for (r, w) in found {
        cx.hit(r, "filler_adverb", format!("\"{w}\" adds emphasis, not information"));
    }
}

fn hedging_density(cx: &mut Cx) {
    let h = &cx.rules.hedging;
    if h.words.is_empty() && h.phrases.is_empty() {
        return;
    }
    let mut out = Vec::new();
    for u in prose_units(cx.doc) {
        let tr = cx.unit_tokens(u);
        let toks = &cx.toks[tr];
        let mut covered = vec![false; toks.len()];
        let mut found = Vec::new();
        for m in words::find_phrases(toks, &h.phrases) {
            covered[m.first..=m.last].iter_mut().for_each(|c| *c = true);
            found.push(toks[m.first].start..toks[m.last].end);
        }
        for (i, t) in toks.iter().enumerate() {
            let proper = cx.rules.segmentation.proper_noun_guard && t.capitalized && !t.first_in_sentence;
            if !covered[i] && !proper && h.words.contains_key(&t.norm) {
                found.push(t.start..t.end);
            }
        }
        let density = found.len() as f32 * 100.0 / u.words.max(1) as f32;
        if found.len() >= h.min_hits && density >= h.per_100_words {
            let reason = format!("{} hedges in a {}-word paragraph", found.len(), u.words);
            out.extend(found.into_iter().map(|r| (r, reason.clone())));
        }
    }
    for (r, reason) in out {
        cx.hit(r, "hedging_density", reason);
    }
}

/// Word ranges (absolute) inside `r`.
fn word_ranges(text: &str, r: &Range<usize>) -> Vec<Range<usize>> {
    text[r.clone()].unicode_word_indices().map(|(o, w)| r.start + o..r.start + o + w.len()).collect()
}

fn triplet(cx: &mut Cx) {
    let conj = &cx.rules.triplet.conjunctions;
    let max = cx.rules.triplet.max_item_words;
    let is_conj = |text: &str, r: &Range<usize>| conj.iter().any(|c| *c == normalize_word(&text[r.clone()]));
    let mut found = Vec::new();

    if !conj.is_empty() {
        for s in &cx.doc.sentences {
            let mut chunks = Vec::new();
            let mut lo = s.start;
            for (i, c) in cx.text[s.start..s.end].char_indices() {
                if c == ',' || c == '\u{ff0c}' {
                    chunks.push(lo..s.start + i);
                    lo = s.start + i + c.len_utf8();
                }
            }
            chunks.push(lo..s.end);
            // Words inside inline code or link targets are not prose items.
            let words: Vec<Vec<Range<usize>>> = chunks
                .iter()
                .map(|c| word_ranges(cx.text, c).into_iter().filter(|w| cx.doc.in_mask(w)).collect())
                .collect();
            let mut k = 1;
            while k < chunks.len() {
                let (a, b) = (&words[k - 1], &words[k]);
                // Four or more short items is an ordinary list, not a triplet.
                let longer_list = k >= 2 && a.len() <= max && words[k - 2].len() <= max && !words[k - 2].is_empty();
                let mut span = None;
                if !a.is_empty() && !b.is_empty() && !longer_list && !is_conj(cx.text, &b[0]) {
                    // "A, B, and C": the third chunk is exactly a conjunction and a short item.
                    if b.len() <= max
                        && let Some(c) = words.get(k + 1)
                        && c.len() >= 2
                        && c.len() - 1 <= max
                        && is_conj(cx.text, &c[0])
                        && b.len().abs_diff(c.len() - 1) <= 1
                    {
                        span = Some((b.len(), c[c.len() - 1].end));
                    }
                    // "A, B and C": the second chunk is exactly two short items and a conjunction.
                    if span.is_none()
                        && let Some(j) = b.iter().position(|w| is_conj(cx.text, w))
                        && (1..=max).contains(&j)
                        && (1..=max).contains(&(b.len() - j - 1))
                        && j.abs_diff(b.len() - j - 1) <= 1
                        && words.get(k + 1).is_none_or(|c| c.is_empty() || !is_conj(cx.text, &c[0]))
                    {
                        span = Some((j, b[b.len() - 1].end));
                    }
                }
                match span {
                    Some((b_len, end)) => {
                        let take = a.len().min(b_len);
                        found.push(a[a.len() - take].start..end);
                        k += 2;
                    }
                    None => k += 1,
                }
            }
        }
    }

    // "Fast. Simple. Reliable."
    let fmax = cx.rules.triplet.fragment_max_words;
    for u in prose_units(cx.doc) {
        let ss = &cx.doc.sentences[u.sentences.clone()];
        let short = |s: &crate::segment::Sentence| {
            s.words >= 1 && s.words <= fmax && cx.text[s.start..s.end].ends_with(['.', '!'])
        };
        // A run of three or more short fragments is one hit.
        let mut i = 0;
        while i < ss.len() {
            let mut j = i;
            while j < ss.len() && short(&ss[j]) {
                j += 1;
            }
            if j - i >= 3 {
                found.push(ss[i].start..ss[j - 1].end);
            }
            i = j.max(i + 1);
        }
    }

    for r in found {
        cx.hit(r, "triplet", "three parallel items in a row, a rhythm that reads as formula");
    }
}

fn contrastive_frame(cx: &mut Cx) {
    let mut found: Vec<Range<usize>> = Vec::new();
    for u in prose_units(cx.doc) {
        let slice = &cx.text[u.start..u.end];
        for re in &cx.rules.contrastive_frames {
            for m in re.find_iter(slice) {
                let r = u.start + m.start()..u.start + m.end();
                if !found.iter().any(|f| f.start < r.end && r.start < f.end) {
                    found.push(r);
                }
            }
        }
    }
    for r in found {
        cx.hit(r, "contrastive_frame", "sets up a claim only to replace it with another");
    }
}

fn emdash_density(cx: &mut Cx) {
    let mut found = Vec::new();
    for m in &cx.doc.text_mask {
        let s = &cx.text[m.clone()];
        let b = s.as_bytes();
        for (i, c) in s.char_indices() {
            let spaced = |len: usize| i > 0 && b[i - 1] == b' ' && b.get(i + len) == Some(&b' ');
            let len = match c {
                '\u{2014}' => 3,
                '\u{2013}' if spaced(3) => 3,
                '-' if s[i..].starts_with("--") && !s[i..].starts_with("---") && spaced(2) => 2,
                _ => continue,
            };
            let r = m.start + i..m.start + i + len;
            if cx.doc.units.iter().any(|u| u.start <= r.start && r.end <= u.end) {
                found.push(r);
            }
        }
    }
    let words = cx.doc.word_count().max(1);
    let density = found.len() as f32 * 100.0 / words as f32;
    if found.is_empty() || density < cx.rules.emdash.per_100_words {
        return;
    }
    let reason = format!("{} dashes in {} words", found.len(), words);
    for r in found {
        cx.hit(r, "emdash_density", reason.clone());
    }
}

fn sentence_length_uniformity(cx: &mut Cx) {
    let rule = cx.rules.sentence_uniformity.clone();
    let mut found = Vec::new();
    for u in cx.doc.units.iter().filter(|u| u.kind == UnitKind::Paragraph) {
        let lens: Vec<f64> = cx.doc.sentences[u.sentences.clone()].iter().map(|s| s.words as f64).collect();
        if lens.len() >= rule.min_sentences {
            let v = cv(&lens);
            if v < rule.max_cv as f64 {
                found.push((
                    u.start..u.end,
                    format!("{} sentences of nearly the same length (spread {:.2})", lens.len(), v),
                ));
            }
        }
    }
    for (r, reason) in found {
        cx.hit(r, "sentence_length_uniformity", reason);
    }
}

fn paragraph_length_uniformity(cx: &mut Cx) {
    let rule = cx.rules.paragraph_uniformity.clone();
    let paras: Vec<&Unit> = cx
        .doc
        .units
        .iter()
        .filter(|u| u.kind == UnitKind::Paragraph && u.list.is_none() && u.words >= rule.min_words)
        .collect();
    if paras.len() < rule.min_paragraphs {
        return;
    }
    let lens: Vec<f64> = paras.iter().map(|u| u.words as f64).collect();
    let v = cv(&lens);
    if v < rule.max_cv as f64 {
        let r = paras[0].start..paras[paras.len() - 1].end;
        cx.hit(
            r,
            "paragraph_length_uniformity",
            format!("{} paragraphs of nearly the same length (spread {:.2})", paras.len(), v),
        );
    }
}

fn rhetorical_question_header(cx: &mut Cx) {
    let max = cx.rules.question.max_words;
    let mut found = Vec::new();
    for u in &cx.doc.units {
        let body = cx.text[u.start..u.end].trim_end_matches(|c: char| !c.is_alphanumeric() && c != '?');
        if u.kind == UnitKind::Heading {
            if body.ends_with('?') {
                found.push((u.start..u.end, "a heading phrased as a question the text then answers"));
            }
            continue;
        }
        if u.sentences.len() < 2 {
            continue;
        }
        let s = &cx.doc.sentences[u.sentences.start];
        let st = &cx.text[s.start..s.end];
        let quoted = st.contains(['"', '\u{201c}', '\u{201d}', '\u{201e}', '\u{00ab}', '\u{00bb}']);
        if st.ends_with('?') && s.words <= max && !quoted {
            found.push((s.start..s.end, "asks a short question only to answer it"));
        }
    }
    for (r, reason) in found {
        cx.hit(r, "rhetorical_question_header", reason);
    }
}

fn sycophantic_opener(cx: &mut Cx) {
    let mut found = Vec::new();
    for u in prose_units(cx.doc) {
        let slice = &cx.text[u.start..u.end];
        let lead = slice.len() - slice.trim_start_matches(|c: char| !c.is_alphanumeric()).len();
        let body = &slice[lead..];
        for re in &cx.rules.openers {
            if let Some(m) = re.find(body) {
                found.push(u.start + lead + m.start()..u.start + lead + m.end());
                break;
            }
        }
    }
    for r in found {
        cx.hit(r, "sycophantic_opener", "opens by praising or agreeing before saying anything");
    }
}

fn chatbot_closer(cx: &mut Cx) {
    let mut found: Vec<Range<usize>> = Vec::new();
    for u in prose_units(cx.doc) {
        let slice = &cx.text[u.start..u.end];
        for re in &cx.rules.closers {
            for m in re.find_iter(slice) {
                let r = u.start + m.start()..u.start + m.end();
                if !found.iter().any(|f| f.start < r.end && r.start < f.end) {
                    found.push(r);
                }
            }
        }
    }
    for r in found {
        cx.hit(r, "chatbot_closer", "a sign-off to the reader in place of content");
    }
}

fn bullet_uniformity(cx: &mut Cx) {
    let rule = cx.rules.bullet_uniformity.clone();
    // First unit of every item, grouped by list.
    let mut lists: BTreeMap<u32, Vec<&Unit>> = BTreeMap::new();
    let mut seen_items = std::collections::HashSet::new();
    for u in &cx.doc.units {
        if let (Some(l), Some(item)) = (u.list, u.item)
            && seen_items.insert(item)
        {
            lists.entry(l).or_default().push(u);
        }
    }
    let mut found = Vec::new();
    for items in lists.values() {
        if items.len() < rule.min_items {
            continue;
        }
        let r = items[0].start..items[items.len() - 1].end;
        let labelled = items.iter().all(|u| {
            let s = &cx.text[u.start..u.end];
            let first_line = s.lines().next().unwrap_or("");
            (s.starts_with("**") || s.starts_with("__")) && first_line.contains(':')
        });
        if labelled {
            found.push((r, format!("all {} items open with a bold label and a colon", items.len())));
            continue;
        }
        let lens: Vec<f64> = items.iter().map(|u| u.words as f64).collect();
        if items.iter().all(|u| u.words >= rule.min_words) && cv(&lens) < rule.max_cv as f64 {
            found.push((r, format!("{} items of nearly the same length", items.len())));
        }
    }
    for (r, reason) in found {
        cx.hit(r, "bullet_uniformity", reason);
    }
}
