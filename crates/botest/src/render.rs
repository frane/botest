//! Human-readable output for `report`, `gate`, `rerank` and `diff`.

use std::fmt::Write;

use botest_core::{DiffOut, GateOut, Level, Report};

use crate::copy;

pub const FOOTER: &str = "A measurement of the text, not evidence about a person.";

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

fn level_or_none(l: Option<Level>) -> String {
    l.map(|l| l.to_string()).unwrap_or_else(|| "none".to_string())
}

fn num_or_dash(v: Option<f32>) -> String {
    v.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".to_string())
}

pub fn report(text: &str, r: &Report, style: &Style, show_text: bool) -> String {
    let mut out = String::new();
    if !r.doc.assessable {
        let reason = r.doc.reason.as_deref().unwrap_or("No assessment.");
        let _ = writeln!(out, "{reason}");
        let _ = writeln!(out, "{}", style.dim(&format!("{} words, lang {}", r.doc.words, r.lang)));
        let _ = writeln!(out, "{}", style.dim(FOOTER));
        return out;
    }
    let strong = r.spans.iter().filter(|s| s.level >= Level::Moderate).count();
    let light = r.spans.iter().filter(|s| s.level == Level::Light).count();
    let _ = writeln!(out, "{}", copy::header(strong, light));
    let finding = match r.doc.grade {
        Some(botest_core::Grade::Ai) => "Reads as AI-written",
        Some(botest_core::Grade::Polished) => "Reads as AI-polished",
        Some(botest_core::Grade::Human) => "Reads as human-written",
        None if r.doc.words < botest_core::UNDECIDED_HUMAN_WORDS => "Too short to judge",
        None => "No writing grade available",
    };
    let _ = writeln!(out, "{finding}");
    let _ = writeln!(
        out,
        "{}",
        style.dim(&format!(
            "gate level {}, score {}{}, {} words, lang {}",
            level_or_none(r.doc.level),
            num_or_dash(r.doc.score),
            if r.doc.low_confidence { " (limited context)" } else { "" },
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
    let mut out =
        format!("gate {verdict}: score {:.2} against max {:.2} (level {})\n", g.score, g.max, level_or_none(g.level));
    if !g.pass {
        for &i in &g.report.summary.worst_spans {
            let s = &g.report.spans[i];
            let _ = writeln!(out, "{} {}", style.paint(s.level, &format!("[{}]", s.level)), one_line(&s.text, 100));
            let _ = writeln!(out, "    {}", s.signals.join(", "));
        }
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
        "a: {} score {}, {} words",
        style.paint(d.a.doc.level.unwrap_or(Level::Clean), &format!("[{}]", level_or_none(d.a.doc.level))),
        num_or_dash(d.a.doc.score),
        e.words_a
    );
    let _ = writeln!(
        out,
        "b: {} score {}, {} words",
        style.paint(d.b.doc.level.unwrap_or(Level::Clean), &format!("[{}]", level_or_none(d.b.doc.level))),
        num_or_dash(d.b.doc.score),
        e.words_b
    );
    match d.score_delta {
        Some(v) => {
            let _ = writeln!(out, "score change b minus a: {v:+.2}");
        }
        None => {
            let _ = writeln!(out, "score change b minus a: not comparable");
        }
    }
    out
}
