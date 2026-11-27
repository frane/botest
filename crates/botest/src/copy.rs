//! Every sentence a person or agent reads from this binary. A test runs each one
//! through the feature layer and expects zero hits: the tool's own copy has to
//! pass its own check.

pub const ABOUT: &str = "A local detector for generated text. Reports a level for the document and marks the sentences that read as generated, each with byte offsets and the named patterns behind it. It reports what it measured, with the limits of that measurement attached.";

pub const TOOL_SCORE: &str = "Score a text for generated writing. Returns the sentences that read as generated. Each span carries byte offsets into the input and a level from clean to heavy, plus the named patterns behind it. Levels describe the measurement, never a person, and the report states what ran and what did not.";

pub const TOOL_GATE: &str = "Check whether a text contains generated writing, against a ceiling. Returns pass or fail along with the document score and the span report. Made for data hygiene and CI: it keeps generated text out of a corpus or a repository.";

pub const MCP_INSTRUCTIONS: &str = "botest measures whether text reads as generated. It marks the sentences that do, names the pattern in each, and gives byte offsets. Levels and spans describe the text, and every report carries the limits of what was measured.";

pub const NO_MODEL: &str = "No model found. Run `botest model fetch` to download the model, or pass --no-model to use the rule layer alone, which measures much less.";

pub const HEADER_PREFIX: &str = "The honest thing is:";
pub const HEADER_CLEAN: &str = "nothing here reads as generated.";
pub const HEADER_LIGHT: &str = "only light marks, none of them heavy.";

/// Every fixed string above, for the self-check test.
pub const STATIC: &[&str] = &[ABOUT, TOOL_SCORE, TOOL_GATE, MCP_INSTRUCTIONS, NO_MODEL, HEADER_CLEAN, HEADER_LIGHT];

/// "The honest thing is: four of these sentences carry nothing."
pub fn header(heavy_or_moderate: usize, light: usize) -> String {
    match (heavy_or_moderate, light) {
        (0, 0) => format!("{HEADER_PREFIX} {HEADER_CLEAN}"),
        (0, _) => format!("{HEADER_PREFIX} {HEADER_LIGHT}"),
        (1, _) => format!("{HEADER_PREFIX} one of these sentences reads as generated."),
        (n, _) => format!("{HEADER_PREFIX} {} of these sentences read as generated.", number(n)),
    }
}

fn number(n: usize) -> String {
    const WORDS: [&str; 13] =
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"];
    WORDS.get(n).map(|w| w.to_string()).unwrap_or_else(|| n.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use botest_core::features::{Analyzer, Format, Lang};

    /// Visible text of the demo page: the body without tags, scripts and styles, one entry per element.
    fn demo_text() -> Vec<String> {
        let html = include_str!("../assets/demo.html");
        // The page was rebuilt around an app shell, so this used to look for a <main>
        // element that no longer exists and panicked instead of checking anything. Take
        // the body up to the script: the whole body would feed JavaScript source to a
        // detector that is meant to be reading the page's prose.
        let start = html.find("<body>").unwrap();
        let end = html[start..].find("<script>").map(|i| start + i).unwrap_or_else(|| html.find("</body>").unwrap());
        let body = &html[start..end];
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut in_tag = false;
        for c in body.chars() {
            match c {
                '<' => {
                    in_tag = true;
                    if !cur.trim().is_empty() {
                        out.push(cur.trim().to_string());
                    }
                    cur.clear();
                }
                '>' => in_tag = false,
                _ if !in_tag => cur.push(c),
                _ => {}
            }
        }
        out
    }

    #[test]
    fn copy_passes_its_own_check() {
        let a = Analyzer::new().unwrap();
        let mut all: Vec<String> = STATIC.iter().map(|s| s.to_string()).collect();
        for n in 0..15 {
            all.push(header(n, 0));
            all.push(header(0, n));
        }
        all.push(crate::render::FOOTER.to_string());
        all.extend(demo_text());
        for s in all {
            let hits = a.analyze(&s, &Lang::new("en"), Format::Plain).hits;
            assert!(hits.is_empty(), "copy fails its own check: {s:?}\n{hits:#?}");
        }
    }
}
