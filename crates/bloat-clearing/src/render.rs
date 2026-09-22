//! Human-readable output for `report`, `gate`, `rerank` and `diff`.

use std::fmt::Write;

use bloat_clearing_core::{DiffOut, GateOut, Level, Report, RerankOut};

use crate::copy;

pub const FOOTER: &str = "Writing feedback, not evidence.";

pub struct Style {
    pub color: bool,
}

impl Style {
    fn paint(&self, level: Level, s: &str) -> String {
        if !self.color {
            return s.to_string();
        }
        let code = match level {
            Level::Clean => return s.to_string(),
            Level::Light => "2;4",
            Level::Moderate => "33",
            Level::Heavy => "1;31",
        };
        format!("\x1b[{code}m{s}\x1b[0m")
    }

    fn dim(&self, s: &str) -> String {
        if self.color { format!("\x1b[2m{s}\x1b[0m") } else { s.to_string() }
    }
}

fn one_line(s: &str, max: usize) -> String {
    let flat: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        return flat;
    }
    let cut: String = flat.chars().take(max.saturating_sub(3)).collect();
    format!("{}...", cut.trim_end())
}

pub fn report(text: &str, r: &Report, style: &Style, show_text: bool) -> String {
    let mut out = String::new();
    let strong = r.spans.iter().filter(|s| s.level >= Level::Moderate).count();
    let light = r.spans.iter().filter(|s| s.level == Level::Light).count();
    let _ = writeln!(out, "{}", copy::header(strong, light));
    let _ = writeln!(
        out,
        "{}",
        style.dim(&format!(
            "level {}, score {:.2}, confidence {:.2}{}, {} words, lang {}",
            r.doc.level,
            r.doc.score,
            r.doc.confidence,
            if r.doc.low_confidence { " (low)" } else { "" },
            r.doc.words,
            r.lang
        ))
    );
    for n in &r.notes {
        let _ = writeln!(out, "{}", style.dim(&format!("note: {n}")));
    }

    if !r.summary.worst_spans.is_empty() {
        let _ = writeln!(out);
        for &i in &r.summary.worst_spans {
            let s = &r.spans[i];
            let _ = writeln!(out, "{} {}", style.paint(s.level, &format!("[{}]", s.level)), one_line(&s.text, 100));
            for h in &s.hits {
                let _ = writeln!(out, "    {}: {}", h.signal, h.reason);
            }
            if let Some(m) = s.model {
                let _ = writeln!(out, "    {}", style.dim(&format!("model {m:.2}")));
            }
        }
    }

    if show_text && !r.spans.is_empty() {
        let _ = writeln!(out);
        let mut pos = 0;
        for s in &r.spans {
            if s.start < pos {
                continue;
            }
            out.push_str(&text[pos..s.start]);
            out.push_str(&style.paint(s.level, &text[s.start..s.end]));
            pos = s.end;
        }
        out.push_str(&text[pos..]);
        if !out.ends_with('\n') {
            out.push('\n');
        }
    }

    if !r.summary.top_signals.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "top signals: {}", r.summary.top_signals.join(", "));
    }
    let _ = writeln!(out, "{}", style.dim(FOOTER));
    out
}

pub fn gate(g: &GateOut, style: &Style) -> String {
    let verdict = if g.pass { "pass" } else { "fail" };
    let mut out = format!("gate {verdict}: score {:.2} against max {:.2} (level {})\n", g.score, g.max, g.level);
    if !g.pass {
        for &i in &g.report.summary.worst_spans {
            let s = &g.report.spans[i];
            let _ = writeln!(out, "{} {}", style.paint(s.level, &format!("[{}]", s.level)), one_line(&s.text, 100));
            let _ = writeln!(out, "    {}", s.signals.join(", "));
        }
    }
    out
}

pub fn rerank(r: &RerankOut, labels: &[String], style: &Style) -> String {
    let mut out = String::new();
    for (rank, c) in r.ranking.iter().enumerate() {
        let label = labels.get(c.index).cloned().or_else(|| c.id.clone()).unwrap_or_else(|| format!("#{}", c.index));
        let q = c.quality.map(|q| format!(", quality {q:.2}")).unwrap_or_default();
        let bar = if c.clears_bar { "" } else { ", below quality bar" };
        let _ = writeln!(
            out,
            "{}. {} {} score {:.2}{q}, combined {:.2}{bar}{}",
            rank + 1,
            label,
            style.paint(c.level, &format!("[{}]", c.level)),
            c.score,
            c.combined,
            if c.top_signals.is_empty() { String::new() } else { format!(" ({})", c.top_signals.join(", ")) }
        );
    }
    out
}

pub fn diff(d: &DiffOut, style: &Style) -> String {
    let e = &d.edit;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "edit: word levenshtein {:.3}, jaccard distance {:.3}{}",
        e.word_levenshtein_ratio,
        e.jaccard_distance,
        e.char_levenshtein_ratio.map(|c| format!(", char levenshtein {c:.3}")).unwrap_or_default()
    );
    let _ = writeln!(
        out,
        "a: {} score {:.2}, {} words",
        style.paint(d.a.doc.level, &format!("[{}]", d.a.doc.level)),
        d.a.doc.score,
        e.words_a
    );
    let _ = writeln!(
        out,
        "b: {} score {:.2}, {} words",
        style.paint(d.b.doc.level, &format!("[{}]", d.b.doc.level)),
        d.b.doc.score,
        e.words_b
    );
    let _ = writeln!(out, "score change b minus a: {:+.2}", d.score_delta);
    out
}
