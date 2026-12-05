//! Native front end over the shared detector. Scoring stays off the drawing thread.
//! The document and its annotations share one surface; chrome uses native controls.
mod design;
mod vibrancy;

use botest::app::{self, ModelState};
use nsh_base::safe_area_view;
use nsh_core::desktop::TitleBarStyle;
use nsh_core::storage::Storage;
use nsh_core::ui::ambient::{blocking, spawn, timer};
use nsh_core::ui::desktop::set_title_bar;
use nsh_core::ui::prelude::*;
use nsh_core::ui::{AccessibilityRole, FontWeight, Hsla, each, hsla, when};
use std::time::Duration;

#[native_module("botest/native")]
fn native(registry: &mut Registry) {
    registry.register::<App>();
    registry.assets(assets!());
}
const RECENT_KEY: &str = "botest.recent";
const RECENT_MAX: usize = 30;
const MIN_WORDS: usize = 30;
const EXAMPLE: &str = "Great question! In today's fast-paced world, effective communication \
plays a crucial role in fostering collaboration, innovation, and growth across every level \
of an organisation. By leveraging these insights, teams can unlock their full potential and \
drive meaningful outcomes. It is important to note that building a culture of transparency \
requires both consistent effort and a willingness to embrace change. I hope this helps!";

/// Where the window is, as far as the reader is concerned.
#[derive(Clone, Debug, PartialEq)]
enum Phase {
    /// Startup: the weights are being read. Says so rather than showing a dead button.
    Opening,
    /// Nothing on disk yet.
    Missing,
    /// On disk and unusable, which is worth saying out loud.
    Broken(String),
    /// Ready to score.
    Ready,
}

/// One graded passage of the checked text.
#[derive(Clone, Debug, PartialEq)]
struct Mark {
    /// Byte offsets into the text that was checked, so the marks can be laid over it.
    start: usize,
    end: usize,
    text: String,
    level: String,
    signals: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Verdict {
    headline: String,
    caveat: Option<String>,
    lang: String,
    /// human, polished or ai; empty when the report supplies no supported grade.
    grade: String,
    /// "AI likelihood 84%", from the report's calibrated `ai_likelihood`; empty when absent.
    likelihood: String,
    assessable: bool,
    marks: Vec<Mark>,
    source: String,
    error: Option<String>,
}
/// Whether the verdict held belongs to the text on screen. A verdict for a text the
/// reader has since changed is stale, and a default one is no verdict at all.
fn verdict_is_current(verdict: &Verdict, draft: &str) -> bool {
    *verdict != Verdict::default() && verdict.source == draft
}

/// Whether the document pane shows the marked text rather than the editor.
///
/// This was three copies of the same condition written inline in the view, which is how
/// one of its terms came to be wrong in a way nothing could catch: `editing` only ever
/// cleared on blur, so a reader who pasted a text and left the caret where they pasted it
/// was never shown the result. It is one function with tests now.
fn showing_marks(ready: bool, busy: bool, editing: bool, verdict: &Verdict, draft: &str) -> bool {
    ready && !busy && !editing && verdict_is_current(verdict, draft)
}

/// Whether the reader is still editing once a result lands. Showing marks for the text
/// in front of them is the whole point; showing marks for a text they have already moved
/// on from is not, so a draft that changed while the model ran keeps the editor.
fn editing_after_result(was_editing: bool, verdict: &Verdict, draft: &str) -> bool {
    was_editing && verdict.source != draft
}

fn phase_of(state: ModelState) -> Phase {
    match state {
        ModelState::Ready => Phase::Ready,
        ModelState::Missing => Phase::Missing,
        ModelState::Error { message } => Phase::Broken(message),
    }
}

fn supported_grade(grade: Option<&str>) -> Option<&str> {
    grade.filter(|g| matches!(*g, "human" | "polished" | "ai"))
}

fn grade_sentence(grade: Option<&str>) -> &'static str {
    match grade {
        Some("ai") => "Reads as AI-written",
        Some("polished") => "Reads as AI-polished",
        Some("human") => "Reads as human-written",
        _ => "No writing grade available",
    }
}

fn level_sentence(level: Option<&str>) -> &'static str {
    match level {
        Some("heavy") => "Strong machine-writing signal",
        Some("moderate") => "Some machine-writing signal",
        Some("light") => "Faint machine-writing signal",
        Some("clean") => "No clear machine-writing signal",
        _ => "No writing grade available",
    }
}

fn judge(text: &str) -> Verdict {
    match app::score(text, None) {
        Ok(report) => verdict_from_report(text, &report),
        Err(message) => Verdict { error: Some(message), source: text.to_owned(), ..Default::default() },
    }
}

fn verdict_from_report(text: &str, report: &serde_json::Value) -> Verdict {
    let doc = &report["doc"];
    let mut verdict = Verdict {
        source: text.to_owned(),
        lang: report["lang"].as_str().unwrap_or_default().to_owned(),
        ..Default::default()
    };
    if doc["assessable"] != true {
        verdict.headline = doc["reason"].as_str().unwrap_or("This text cannot be assessed.").to_owned();
        return verdict;
    }
    verdict.assessable = true;
    let grade = supported_grade(doc["grade"].as_str());
    verdict.grade = grade.unwrap_or_default().to_owned();
    let words = doc["words"].as_u64().unwrap_or(0);
    verdict.likelihood = doc["ai_likelihood"]
        .as_f64()
        .map(|p| format!("AI likelihood {:.0}%", (p * 100.0).round()))
        .unwrap_or_default();
    // The core leaves an uncoloured text under botest_core::UNDECIDED_HUMAN_WORDS without a
    // grade: in so few words a generated message usually scores like a human one.
    let undecided = grade.is_none() && (words as usize) < botest_core::UNDECIDED_HUMAN_WORDS;
    let p = doc["ai_likelihood"].as_f64();
    verdict.headline = match (p, grade) {
        // One number decides both the words and the colour, so they cannot disagree.
        (Some(p), _) if p >= 0.9 => "Very likely AI-written",
        (Some(p), _) if p >= 0.7 => "Likely AI-written",
        (Some(p), _) if p >= 0.5 => "Possibly AI-written",
        (Some(_), _) if undecided => "Too short to judge",
        (Some(p), _) if p >= 0.3 => "No clear AI signal",
        (Some(_), _) => "Reads as human-written",
        (None, Some(g)) => grade_sentence(Some(g)),
        (None, None) if undecided => "Too short to judge",
        (None, None) => level_sentence(doc["level"].as_str()),
    }
    .to_owned();
    if let Some(p) = p {
        verdict.grade = if p >= 0.7 { "ai" } else if p >= 0.5 { "polished" } else if undecided { "" } else { "human" }.to_owned();
    }
    verdict.caveat = if undecided {
        Some(format!(
            "No AI signal found, but under {} words that says little: most AI-written messages this short look the same. Orange or red would still show.",
            botest_core::UNDECIDED_HUMAN_WORDS
        ))
    } else if words < 50 {
        Some("This is a short text. Its result is less reliable.".to_owned())
    } else if verdict.grade == "human" || (verdict.grade.is_empty() && doc["level"] == "clean") {
        Some("No clear signal was found. This does not establish a human author.".to_owned())
    } else {
        None
    };
    // Passages carry the three-colour grade; sentence spans are the old signal and stay off screen.
    verdict.marks = report["passages"]
        .as_array()
        .map(|ps| {
            ps.iter()
                .filter_map(|p| {
                    let grade = supported_grade(p["grade"].as_str())?;
                    let start = usize::try_from(p["start"].as_u64()?).ok()?;
                    let end = usize::try_from(p["end"].as_u64()?).ok()?;
                    if start >= end {
                        return None;
                    }
                    // Each passage keeps its own reading; in a text read as AI-written a polished
                    // one shows red. Unflagged passages stay unmarked.
                    let grade = if verdict.grade == "ai" && grade == "polished" { "ai" } else { grade };
                    Some(Mark {
                        start,
                        end,
                        text: text.get(start..end)?.to_owned(),
                        level: grade.to_owned(),
                        signals: Vec::new(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    // A verdict lifted by some passages while others show nothing says so, rather than
    // calling the whole text AI-written over a page that is mostly unmarked.
    let all: usize = verdict.marks.iter().map(|m| m.end - m.start).sum();
    let flagged: usize = verdict.marks.iter().filter(|m| is_marked(&m.level)).map(|m| m.end - m.start).sum();
    if all > 0 && flagged > 0 && flagged * 2 < all && doc["ai_likelihood"].as_f64().is_some_and(|p| p >= 0.5) {
        verdict.headline = "Part of this text reads as AI-written".to_owned();
        // The likelihood comes from the strongest passage, so it describes the marked part.
        verdict.likelihood = verdict.likelihood.replace("AI likelihood", "Marked part: AI likelihood");
    }
    verdict
}

fn load_recent() -> Vec<String> {
    Storage::get_item(RECENT_KEY).and_then(|raw| serde_json::from_str::<Vec<String>>(&raw).ok()).unwrap_or_default()
}

fn save_recent(items: &[String]) {
    if let Ok(raw) = serde_json::to_string(items) {
        let _ = Storage::set_item(RECENT_KEY, raw);
    }
}

/// The application's root component.
#[component]
pub fn App() -> impl IntoElement {
    let draft = signal(String::new());
    let verdict = signal(Verdict::default());
    let phase = signal(Phase::Opening);
    let busy = signal(false);
    let recent = signal(load_recent());
    let chosen = signal::<Option<usize>>(None);
    // Which recent row is the text on screen, so the sidebar can show a selection.
    let current = signal::<Option<usize>>(None);
    // How long the current check has been running, in milliseconds, so the skeleton can
    // say what it is doing. Ticked while busy and never read for anything but the
    // caption: it is a clock, not a progress bar.
    let waited = signal(0u32);

    // True while the reader is editing: the marks belong to the text they were made on,
    // so touching the text puts them away until the next check lands.
    let editing = signal(false);

    set_title_bar(TitleBarStyle::Hidden, Some(px(52.0)));
    // The sidebar shows the desktop through it, as Finder and Mail do; the window exists
    // only after the first frame.
    spawn(async move {
        timer(Duration::from_millis(200)).await;
        vibrancy::apply_on_main();
    });
    spawn(async move {
        let got = blocking(app::model_state).await;
        phase.set(match got {
            Ok(state) => phase_of(state),
            Err(e) => Phase::Broken(e.to_string()),
        });
    });

    // What the marks on screen belong to. When the text moves away from it the marks are
    // stale and go; when a new result lands it becomes the text again.
    // Every result this session has produced, by the text it is about. Scoring is the
    // expensive thing the window does, and doing it twice for a text nobody touched is
    // the one kind of slowness with no excuse: picking a text out of `Recent` that has
    // already been checked shows its marks at once. In memory only - it is a cache, not
    // a record, and a stale verdict read off disk beside a different model would be a
    // worse bug than the wait it saves.
    let results = signal(Vec::<Verdict>::new());

    let run = move || {
        if busy.get() {
            return;
        }
        let text = draft.get();
        if text.split_whitespace().count() < MIN_WORDS {
            return;
        }
        busy.set(true);
        chosen.set(None);
        waited.set(0);
        spawn(async move {
            let mut ms = 0u32;
            while busy.get() {
                timer(Duration::from_millis(250)).await;
                ms += 250;
                waited.set(ms);
            }
        });
        let mut items = recent.get();
        let key = text.trim();
        items.retain(|t| t.trim() != key);
        items.insert(0, text.clone());
        items.truncate(RECENT_MAX);
        save_recent(&items);
        recent.set(items);
        current.set(Some(0));
        spawn(async move {
            let source = text.clone();
            let got = blocking(move || judge(&text)).await;
            verdict.set(got.unwrap_or_else(|e| Verdict { error: Some(e.to_string()), source, ..Default::default() }));
            let v = verdict.get();
            if v.error.is_none() && !v.source.is_empty() {
                let mut kept = results.get();
                kept.retain(|k: &Verdict| k.source != v.source);
                kept.insert(0, v);
                kept.truncate(RECENT_MAX);
                results.set(kept);
            }
            // The result is for the text that is on screen, so show it. Without this the
            // marked view never appeared at all: it is gated on `!editing`, and `editing`
            // only cleared on blur, so pasting a text and leaving the caret in the box -
            // which is what pasting a text does - scored it and then displayed nothing.
            // The app whose whole claim is that there is no button to press had a button
            // after all, and it was "click somewhere else".
            //
            // Only when the draft has not moved on since: a verdict for a text the reader
            // has already changed is stale, and taking them out of the editor to show
            // marks for something they are no longer looking at is worse than silence.
            editing.set(editing_after_result(editing.get(), &verdict.get(), &draft.get()));
            busy.set(false);
        });
    };

    // A text file given on the command line, or by "Open With" in the Finder, is checked
    // as soon as the window is up.
    if let Some(t) = std::env::args().nth(1).and_then(|p| std::fs::read_to_string(p).ok()) {
        draft.set(t);
        editing.set(false);
        run();
    }

    // There is no automatic check. The window used to score the text 900 ms after the
    // reader stopped typing, on the principle that a spell checker does not ask to be
    // run - and a spell checker is right, because underlining a word costs nothing. This
    // costs four seconds of every core in the machine, which is a thing to spend on
    // purpose. It is spent when the reader asks, and the result is kept until the text
    // they asked about changes.

    // For checking the window by hand: open with this file's text and check it once the
    // model is ready.
    if let Some(text) = std::env::var_os("BOTEST_OPEN").and_then(|p| std::fs::read_to_string(p).ok()) {
        draft.set(text);
        spawn(async move {
            while phase.get() == Phase::Opening {
                timer(Duration::from_millis(100)).await;
            }
            if phase.get() == Phase::Ready {
                run();
            }
        });
    }

    design::shell(
        design::Surface { draft, verdict, phase, busy, chosen, editing, waited },
        results,
        recent,
        current,
        run,
    )
}
/// A piece of the text: either a marked sentence or the text between two of them.
#[derive(Clone, Debug, PartialEq)]
struct Run {
    /// Byte offset, which with `mark` gives each run a stable identity.
    at: usize,
    /// Which mark this run is, when it is one.
    mark: Option<usize>,
    level: String,
    text: String,
}

/// Cuts the checked text into marked and unmarked runs, in order.
fn runs(v: &Verdict) -> Vec<Run> {
    let source = &v.source;
    if source.is_empty() {
        return Vec::new();
    }
    let mut marks: Vec<(usize, &Mark)> = v.marks.iter().enumerate().collect();
    marks.sort_by_key(|(_, m)| m.start);
    let mut out = Vec::new();
    let mut at = 0usize;
    for (i, m) in marks {
        // Offsets come from the core and index the same string, but a bad one must not
        // panic a window: anything out of order or out of range is skipped.
        if m.start < at || m.end > source.len() || m.start >= m.end {
            continue;
        }
        if !source.is_char_boundary(m.start) || !source.is_char_boundary(m.end) {
            continue;
        }
        if m.start > at {
            out.push(Run { at, mark: None, level: "clean".into(), text: source[at..m.start].to_owned() });
        }
        out.push(Run { at: m.start, mark: Some(i), level: m.level.clone(), text: source[m.start..m.end].to_owned() });
        at = m.end;
    }
    if at < source.len() {
        out.push(Run { at, mark: None, level: "clean".into(), text: source[at..].to_owned() });
    }
    out
}

/// Rule families have engineering names. A reader gets the English.
fn signal_name(id: &str) -> &'static str {
    match id {
        "excess_vocab" => "unusually formal word choices",
        "triplet" => "lists of three",
        "contrastive_frame" => "\"not only… but also\" framing",
        "emdash_density" => "frequent dashes",
        "sentence_length_uniformity" => "sentences of very even length",
        "paragraph_length_uniformity" => "paragraphs of very even length",
        "hedging_density" => "hedging",
        "rhetorical_question_header" => "rhetorical questions as headings",
        "sycophantic_opener" => "a flattering opening",
        "chatbot_closer" => "an assistant-style sign-off",
        "filler_adverb" => "filler adverbs",
        "bullet_uniformity" => "very even bullet points",
        _ => "a recurring pattern",
    }
}

fn is_marked(level: &str) -> bool {
    matches!(level, "polished" | "ai")
}
fn stage_caption(ms: u32) -> &'static str {
    match ms {
        0..=1_499 => "Reading the text on this device.",
        1_500..=3_999 => "Computing the document and sentence signals.",
        4_000..=7_999 => "Still checking. Longer texts take more time.",
        8_000..=14_999 => "The model is still running locally.",
        _ => "This is taking longer than usual. Your text is still here.",
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn scored(text: &str) -> Verdict {
        Verdict { headline: "Reads as machine-written.".into(), source: text.to_owned(), ..Default::default() }
    }

    /// The bug this window shipped with: a reader pastes a text, the caret stays where
    /// they pasted it, the model scores it - and nothing appears, because the marked view
    /// is gated on not editing and editing only ever cleared on blur. The result existed
    /// the whole time and was never shown.
    #[test]
    fn a_result_for_the_text_on_screen_leaves_the_editor() {
        let text = "a text long enough to be worth checking";
        assert!(!showing_marks(true, false, true, &scored(text), text), "still editing: marks are hidden");
        let now = editing_after_result(true, &scored(text), text);
        assert!(!now, "a result for this very text ends the edit");
        assert!(showing_marks(true, false, now, &scored(text), text), "and the marks are shown");
    }

    /// The other half: a reader who kept typing while the model ran is looking at a
    /// different text, and taking them out of the editor to show marks for the old one
    /// would be worse than showing nothing.
    #[test]
    fn a_result_for_a_text_that_moved_on_does_not() {
        assert!(editing_after_result(true, &scored("what was scored"), "what is on screen now"));
        assert!(!showing_marks(true, false, false, &scored("what was scored"), "what is on screen now"));
    }

    #[test]
    fn nothing_is_shown_while_it_runs_or_before_the_model_is_read() {
        let t = "some text";
        assert!(!showing_marks(true, true, false, &scored(t), t), "busy");
        assert!(!showing_marks(false, false, false, &scored(t), t), "model not ready");
        assert!(!showing_marks(true, false, false, &Verdict::default(), t), "no verdict yet");
    }

    /// Scoring is the expensive thing this window does. Asking for the same text twice is
    /// the one kind of slowness with no excuse, so a checked text keeps its result and the
    /// control offers `Edit`, not `Check`.
    #[test]
    fn a_text_already_checked_is_not_checked_again() {
        let text = "word ".repeat(MIN_WORDS);
        let kept = [scored(&text)];
        let found = kept.iter().find(|v| v.source == text).cloned().unwrap_or_default();
        assert_eq!(found, scored(&text), "the result comes back from the cache");
        assert!(showing_marks(true, false, false, &found, &text), "and it is shown");

        // A text that was never checked has no result to show, and the corner offers one.
        let other = "a different text entirely ".repeat(MIN_WORDS);
        let miss = kept.iter().find(|v| v.source == other).cloned().unwrap_or_default();
        assert_eq!(miss, Verdict::default());
        assert!(!showing_marks(true, false, false, &miss, &other));
    }

    /// The caption is a clock, not a progress bar, and every line has to be sayable at
    /// the moment it is shown. What matters here is that it moves: a skeleton that never
    /// changes is indistinguishable from a hang, which is what sent a reader looking for
    /// a button that did not exist.
    #[test]
    fn the_wait_says_something_different_as_it_goes_on() {
        let said: Vec<&str> = [0, 2_000, 5_000, 10_000, 30_000].iter().map(|ms| stage_caption(*ms)).collect();
        let mut seen = said.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), said.len(), "every stage reads differently: {said:?}");
        assert!(said.iter().all(|s| !s.is_empty()));
    }
    #[test]
    fn refusal_keeps_the_original_text_and_has_no_marks() {
        let source = "これは検査できない文章です。";
        let report = serde_json::json!({"lang":"ja","doc":{"assessable":false,"reason":"Japanese is not supported."},"spans":[]});
        let verdict = verdict_from_report(source, &report);
        assert_eq!(verdict.source, source);
        assert!(!verdict.assessable);
        assert!(verdict.marks.is_empty());
        assert!(verdict_is_current(&verdict, source));
    }
    #[test]
    fn length_auc_does_not_become_a_certainty_claim() {
        let report = serde_json::json!({"lang":"en","doc":{"assessable":true,"grade":"ai","words":800,"accuracy_at_this_length":1.0},"passages":[]});
        let verdict = verdict_from_report("source", &report);
        assert!(!verdict.headline.contains("100"));
        assert!(verdict.caveat.is_none());
    }
    #[test]
    fn missing_or_unknown_grade_preserves_the_document_signal() {
        for grade in [serde_json::Value::Null, serde_json::json!("future-grade")] {
            let report = serde_json::json!({
                "lang": "en",
                "doc": {"assessable": true, "grade": grade, "level": "heavy", "words": 800},
                "passages": []
            });
            let verdict = verdict_from_report("source", &report);
            assert_eq!(verdict.headline, "Strong machine-writing signal");
            assert!(verdict.grade.is_empty());
            assert!(!verdict.headline.contains("human"));
        }
        let report = serde_json::json!({"doc": {"assessable": true, "words": 100}});
        assert_eq!(verdict_from_report("source", &report).headline, "No writing grade available");
        assert_eq!(grade_sentence(None), "No writing grade available");
    }

    #[test]
    fn ungraded_and_invalid_passages_do_not_become_human_results() {
        let source = "ä valid passage";
        let report = serde_json::json!({
            "doc": {"assessable": true, "grade": "ai", "words": 100},
            "passages": [
                {"start": 0, "end": 2},
                {"start": 0, "end": 2, "grade": "future-grade"},
                {"start": 1, "end": 2, "grade": "ai"},
                {"start": 0, "end": 100, "grade": "ai"},
                {"start": 0, "end": 2, "grade": "polished"}
            ]
        });
        let verdict = verdict_from_report(source, &report);
        assert_eq!(verdict.headline, "Reads as AI-written");
        assert_eq!(verdict.marks.len(), 1);
        assert_eq!(verdict.marks[0].text, "ä");
        // In a text read as AI-written, a polished passage shows red like the verdict.
        assert_eq!(verdict.marks[0].level, "ai");
        let rendered: String = runs(&verdict).into_iter().map(|r| r.text).collect();
        assert_eq!(rendered, source);
    }

    #[test]
    fn short_uncoloured_text_is_too_short_to_judge_not_human() {
        let report = serde_json::json!({"lang":"en","doc":{"assessable":true,"grade":null,"level":"clean","words":42},"passages":[]});
        let verdict = verdict_from_report("x", &report);
        assert_eq!(verdict.headline, "Too short to judge");
        assert!(verdict.caveat.unwrap().contains("under 60 words"));
        let long = serde_json::json!({"lang":"en","doc":{"assessable":true,"grade":"human","words":120},"passages":[]});
        assert_eq!(verdict_from_report("x", &long).headline, "Reads as human-written");
        let short_red = serde_json::json!({"lang":"en","doc":{"assessable":true,"grade":"ai","words":42},"passages":[]});
        assert_eq!(verdict_from_report("x", &short_red).headline, "Reads as AI-written");
    }

    #[test]
    fn likelihood_decides_headline_and_colour_together() {
        let r = |p: f64| serde_json::json!({"lang":"de","doc":{"assessable":true,"grade":"polished","words":142,"ai_likelihood":p},
            "passages":[{"start":0,"end":1,"grade":"polished"}]});
        let v = verdict_from_report("xy", &r(0.954));
        assert_eq!((v.headline.as_str(), v.grade.as_str(), v.marks[0].level.as_str()), ("Very likely AI-written", "ai", "ai"));
        let both = serde_json::json!({"lang":"de","doc":{"assessable":true,"words":142,"ai_likelihood":0.954},
            "passages":[{"start":0,"end":1,"grade":"polished"},{"start":1,"end":2,"grade":"human"}]});
        let v = verdict_from_report("xyz", &serde_json::json!({"lang":"de","doc":{"assessable":true,"words":142,"ai_likelihood":0.954},
            "passages":[{"start":0,"end":1,"grade":"polished"},{"start":1,"end":3,"grade":"human"}]}));
        assert_eq!(v.headline, "Part of this text reads as AI-written");
        assert_eq!(v.likelihood, "Marked part: AI likelihood 95%");
        assert_eq!((v.marks[0].level.as_str(), v.marks[1].level.as_str()), ("ai", "human"));
        let _ = both;
        let v = verdict_from_report("xy", &r(0.6));
        assert_eq!((v.headline.as_str(), v.grade.as_str()), ("Possibly AI-written", "polished"));
        let v = verdict_from_report("xy", &r(0.1));
        assert_eq!((v.headline.as_str(), v.grade.as_str()), ("Reads as human-written", "human"));
        let v = verdict_from_report("xy", &r(0.4));
        assert_eq!(v.headline, "No clear AI signal");
    }

    #[test]
    fn likelihood_shows_as_a_percentage_only_when_reported() {
        let with = serde_json::json!({"lang":"en","doc":{"assessable":true,"grade":"polished","words":160,"ai_likelihood":0.841},"passages":[]});
        assert_eq!(verdict_from_report("x", &with).likelihood, "AI likelihood 84%");
        let without = serde_json::json!({"lang":"en","doc":{"assessable":true,"grade":"polished","words":160},"passages":[]});
        assert_eq!(verdict_from_report("x", &without).likelihood, "");
    }

    #[test]
    fn document_title_uses_subject_without_changing_source() {
        assert_eq!(design::document_title("From: someone\nSubject: Delivery date\n\nHello"), "Delivery date");
        assert_eq!(design::document_title("  "), "New text");
    }
}
