//! Every sentence a person or agent reads from this binary. A test runs each one
//! through the feature layer and expects zero hits: the tool's own copy has to
//! pass its own check.

pub const ABOUT: &str = "Writing feedback. Finds the sentences that read generic or formulaic and names the pattern in each. Every span comes back with byte offsets so the writer can fix it in place. It gives no verdict on who wrote the text.";

pub const TOOL_SCORE: &str = "Score a text for generic or formulaic prose. Returns the sentences that read that way. Each span carries byte offsets into the input and a level from clean to heavy, plus the named patterns behind it. Rewrite only the flagged spans and score again. This is feedback on the writing. It says nothing about who or what wrote the text.";

pub const TOOL_GATE: &str = "Check a text against a ceiling. Returns pass or fail along with the document score and the span report. Use it before handing text to a person: when it fails, rewrite the worst spans from the report and check again.";

pub const TOOL_RERANK: &str = "Rank several drafts of the same text from least to most generic. Pass a quality score per draft and a weight to keep the winner from being merely the blandest. Returns the order with a score and the top patterns for each draft.";

pub const MCP_INSTRUCTIONS: &str = "bloat-clearing gives feedback on prose. It marks sentences that read generic and names the pattern in each, with byte offsets. Rewrite the marked spans and keep the rest. Scores are levels for the writing and carry no claim about authorship.";

pub const NO_MODEL: &str = "No model found. Run `bloat-clearing model fetch` to download the placeholder model, or pass --no-model to use the rule layer alone.";

pub const HEADER_PREFIX: &str = "The honest thing is:";
pub const HEADER_CLEAN: &str = "nothing here reads as filler.";
pub const HEADER_LIGHT: &str = "only light spots, none of them heavy.";

/// Every fixed string above, for the self-check test.
pub const STATIC: &[&str] =
    &[ABOUT, TOOL_SCORE, TOOL_GATE, TOOL_RERANK, MCP_INSTRUCTIONS, NO_MODEL, HEADER_CLEAN, HEADER_LIGHT];

/// "The honest thing is: four of these sentences carry nothing."
pub fn header(heavy_or_moderate: usize, light: usize) -> String {
    match (heavy_or_moderate, light) {
        (0, 0) => format!("{HEADER_PREFIX} {HEADER_CLEAN}"),
        (0, _) => format!("{HEADER_PREFIX} {HEADER_LIGHT}"),
        (1, _) => format!("{HEADER_PREFIX} one of these sentences carries nothing."),
        (n, _) => format!("{HEADER_PREFIX} {} of these sentences carry nothing.", number(n)),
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
    use bloat_clearing_core::features::{Analyzer, Format, Lang};

    /// Visible text of the demo page: the body without tags, scripts and styles, one entry per element.
    fn demo_text() -> Vec<String> {
        let html = include_str!("../assets/demo.html");
        let body = &html[html.find("<main>").unwrap()..html.find("</main>").unwrap()];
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
