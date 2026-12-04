//! Native reading workspace. Model state and results remain in the parent module.
use super::*;
use nsh_core::ui::ambient::{dark, on_key, window};
use nsh_core::ui::desktop::title_bar;

#[derive(Clone, Copy)]
pub(super) struct Surface {
    pub draft: Signal<String>,
    pub verdict: Signal<Verdict>,
    pub phase: Signal<Phase>,
    pub busy: Signal<bool>,
    pub chosen: Signal<Option<usize>>,
    pub editing: Signal<bool>,
    pub waited: Signal<u32>,
}

fn gray(light: f32, night: f32) -> Hsla {
    hsla(0.0, 0.0, if dark() { night } else { light }, 1.0)
}
/// The content pane: the white (or the dark grey) of a Mac document window.
fn paper() -> Hsla {
    gray(1.0, 0.118)
}
/// Side panels sit on the window material, so they paint nothing of their own.
fn panel() -> Hsla {
    hsla(0.0, 0.0, 0.0, 0.0)
}
fn ink() -> Hsla {
    gray(0.11, 0.92)
}
fn secondary() -> Hsla {
    gray(0.50, 0.62)
}
fn line() -> Hsla {
    if dark() { hsla(0.0, 0.0, 1.0, 0.10) } else { hsla(0.0, 0.0, 0.0, 0.09) }
}
/// A control's resting fill, as AppKit's push buttons and selected sidebar rows use.
fn fill() -> Hsla {
    if dark() { hsla(0.0, 0.0, 1.0, 0.10) } else { hsla(0.0, 0.0, 0.0, 0.06) }
}
/// The system accent (blue).
fn accent() -> Hsla {
    hsla(211.0 / 360.0, 1.0, if dark() { 0.52 } else { 0.50 }, 1.0)
}
/// The system's own red and orange, the colours a Mac reader already knows.
fn grade_color(grade: &str) -> Hsla {
    match grade {
        "ai" => hsla(3.0 / 360.0, 1.0, if dark() { 0.61 } else { 0.59 }, 1.0),
        "polished" => hsla(35.0 / 360.0, 1.0, if dark() { 0.52 } else { 0.50 }, 1.0),
        _ => secondary(),
    }
}
/// A highlighter pass over the text, from nothing (human) through amber to red.
fn wash(grade: &str, marked: bool, selected: bool) -> Hsla {
    if !marked {
        return hsla(0.0, 0.0, 0.0, 0.0);
    }
    let (hue, light) = if grade == "ai" { (3.0, 0.60) } else { (42.0, 0.52) };
    let alpha = match (selected, dark()) {
        (true, _) => 0.34,
        (false, true) => 0.22,
        (false, false) => 0.17,
    };
    hsla(hue / 360.0, 1.0, light, alpha)
}

fn current(s: Surface) -> bool {
    showing_marks(s.phase.get() == Phase::Ready, s.busy.get(), s.editing.get(), &s.verdict.get(), &s.draft.get())
}
fn aside_visible(s: Surface, open: Signal<bool>) -> bool {
    current(s) && open.get() && window().width.0 >= 1120.0
}

pub(super) fn shell(
    s: Surface,
    results: Signal<Vec<Verdict>>,
    recent: Signal<Vec<String>>,
    selected: Signal<Option<usize>>,
    run: impl Fn() + Copy + 'static,
) -> impl IntoElement {
    let history = signal(window().width.0 >= 1000.0);
    let overview = signal(true);
    let marks = signal(true);
    let limits = signal(false);
    let new_text = move || {
        if s.busy.get() {
            return;
        }
        s.draft.set(String::new());
        s.verdict.set(Verdict::default());
        s.editing.set(true);
        s.chosen.set(None);
        selected.set(None);
    };
    on_key("mod+n", move |_| new_text());
    on_key("mod+b", move |_| history.set(!history.get()));
    on_key("mod+enter", move |_| {
        if !s.busy.get() && s.phase.get() == Phase::Ready {
            run();
        }
    });
    on_key("escape", move |_| {
        s.chosen.set(None);
        limits.set(false);
    });

    view().flex_1().text_color(ink).child(
        safe_area_view()
            .flex_1()
            .flex_row()
            .child(when(move || history.get(), move || history_rail(s, results, recent, selected, new_text)))
            .child(
                view()
                    .flex_1()
                    .min_w(px(0.0))
                    .h_full()
                    .flex_col()
                    .bg(paper)
                    .child(toolbar(s, history, new_text))
                    .child(
                        view()
                            .flex_1()
                            .min_h(px(0.0))
                            .flex_row()
                            .child(workspace(s, overview, marks, limits, run))
                            .child(when(move || aside_visible(s, overview), move || overview_panel(s, limits))),
                    ),
            ),
    )
}

/// The unified title bar: the text's name on the left, its few actions on the right.
fn toolbar(s: Surface, history: Signal<bool>, new_text: impl Fn() + Copy + 'static) -> impl IntoElement {
    view()
        .h(px(52.0))
        .flex_none()
        .flex_row()
        .items_center()
        .gap_2()
        .pl(move || px(if history.get() { 20.0 } else { title_bar().left.0 + 12.0 }))
        .pr(px(14.0))
        .border_b_1()
        .border_b_color(line)
        .window_drag(true)
        .child(when(move || !history.get(), move || action(|| "Sidebar".to_owned(), move || history.set(true), false)))
        .child(
            view()
                .flex_1()
                .min_w(px(0.0))
                .child(
                    text(move || document_title(&s.draft.get()))
                        .text_size(px(13.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .number_of_lines(1),
                )
                .child(
                    text(move || {
                        let n = s.draft.get().split_whitespace().count();
                        let lang = s.verdict.get().lang;
                        if current(s) && !lang.is_empty() {
                            format!("{}  ·  {n} words", lang.to_uppercase())
                        } else if n > 0 {
                            format!("{n} words")
                        } else {
                            String::new()
                        }
                    })
                    .text_size(px(11.0))
                    .text_color(secondary),
                ),
        )
        .child(when(move || current(s), move || action(|| "Edit".to_owned(), move || s.editing.set(true), false)))
        .child(action(|| "New".to_owned(), new_text, false))
}

/// A Mac push button: system font at 13 points, a quiet fill, the accent when it is the default.
fn action(label: impl Fn() -> String + Copy + 'static, press: impl Fn() + 'static, filled: bool) -> impl IntoElement {
    view()
        .h(px(28.0))
        .px(px(12.0))
        .rounded(px(6.0))
        .items_center()
        .justify_center()
        .role(|| AccessibilityRole::Button)
        .label(label)
        .bg(move || if filled { accent() } else { fill() })
        .text_color(move || if filled { hsla(0.0, 0.0, 1.0, 1.0) } else { ink() })
        .hover(|s| s.opacity(0.85))
        .active(|s| s.opacity(0.7))
        .on_press(press)
        .child(text(label).text_size(px(13.0)))
}

fn history_rail(
    s: Surface,
    results: Signal<Vec<Verdict>>,
    recent: Signal<Vec<String>>,
    selected: Signal<Option<usize>>,
    new_text: impl Fn() + Copy + 'static,
) -> impl IntoElement {
    let row = |label: &'static str| text(label).text_size(px(13.0));
    view()
        .w(px(240.0))
        .flex_none()
        .h_full()
        .bg(panel)
        .border_r_1()
        .border_r_color(line)
        // The traffic lights live here, as in Mail and Notes.
        .child(view().h(px(52.0)).flex_none().window_drag(true))
        .child(
            view()
                .mx_2()
                .px_3()
                .h(px(30.0))
                .justify_center()
                .rounded(px(6.0))
                .role(|| AccessibilityRole::Button)
                .label("New text")
                .hover(|st| st.bg(fill()))
                .on_press(new_text)
                .child(row("New text")),
        )
        .child(
            view()
                .px_5()
                .pt_4()
                .pb_1()
                .child(text("Recent").text_size(px(11.0)).font_weight(FontWeight::SEMIBOLD).text_color(secondary)),
        )
        .child(when(
            move || recent.get().is_empty(),
            move || {
                view().px_5().pt_1().child(text("Checked texts appear here.").text_size(px(12.0)).text_color(secondary))
            },
        ))
        .child(scroll().flex_1().child(view().px_2().child(each(
            move || recent.get().into_iter().enumerate().collect::<Vec<_>>(),
            // Keyed by the text, not its position: a new text at the top shifts every row.
            |(_, source): &(usize, String)| source.clone(),
            move |row, _| {
                let (_, source) = row.get();
                let (here, there) = (source.clone(), source.clone());
                let index = move |t: &str| recent.get().iter().position(|x| x == t);
                let title = document_title(&source);
                let grade = results.get().into_iter().find(|v| v.source == source).map(|v| v.grade).unwrap_or_default();
                view()
                    .px_3()
                    .py(px(6.0))
                    .rounded(px(6.0))
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .role(|| AccessibilityRole::Button)
                    .label(title.clone())
                    .bg(
                        move || {
                            if selected.get().is_some() && selected.get() == index(&here) { fill() } else { panel() }
                        },
                    )
                    .on_press(move || {
                        if s.busy.get() {
                            return;
                        }
                        s.draft.set(source.clone());
                        s.verdict.set(results.get().into_iter().find(|v| v.source == source).unwrap_or_default());
                        s.editing.set(false);
                        s.chosen.set(None);
                        selected.set(index(&there));
                    })
                    .child(text(title).flex_1().text_size(px(13.0)).number_of_lines(1))
                    .child(view().w(px(7.0)).h(px(7.0)).rounded_full().flex_none().bg(move || {
                        if grade == "ai" || grade == "polished" {
                            grade_color(&grade)
                        } else {
                            hsla(0.0, 0.0, 0.0, 0.0)
                        }
                    }))
            },
        ))))
}

fn workspace(
    s: Surface,
    overview: Signal<bool>,
    marks: Signal<bool>,
    limits: Signal<bool>,
    run: impl Fn() + Copy + 'static,
) -> impl IntoElement {
    view()
        .flex_1()
        .min_w(px(0.0))
        .h_full()
        .bg(paper)
        .child(when(
            move || {
                current(s) && s.verdict.get().assessable && !s.verdict.get().marks.iter().all(|m| !is_marked(&m.level))
            },
            move || {
                view()
                    .flex_row()
                    .justify_end()
                    .gap_2()
                    .px_6()
                    .pt_3()
                    .child(action(
                        move || if marks.get() { "Hide colours".to_owned() } else { "Show colours".to_owned() },
                        move || marks.set(!marks.get()),
                        false,
                    ))
                    .child(action(
                        move || if overview.get() { "Hide details".to_owned() } else { "Show details".to_owned() },
                        move || overview.set(!overview.get()),
                        false,
                    ))
            },
        ))
        .child(when(
            move || s.phase.get() == Phase::Opening,
            || message("Opening the model", "Reading the local model. Your text stays on this device."),
        ))
        .child(when(move || s.phase.get() == Phase::Missing, move || model_setup(s.phase)))
        .child(when(
            move || matches!(s.phase.get(), Phase::Broken(_)),
            move || {
                let message = match s.phase.get() {
                    Phase::Broken(m) => m,
                    _ => String::new(),
                };
                view()
                    .flex_1()
                    .p_8()
                    .gap_4()
                    .child(text("The model could not open.").text_size(px(24.0)).font_weight(FontWeight::SEMIBOLD))
                    .child(text(message).text_size(px(13.0)).line_height(px(21.0)).text_color(secondary))
            },
        ))
        .child(when(
            move || s.busy.get(),
            move || {
                view()
                    .flex_1()
                    .p_8()
                    .gap_4()
                    .child(
                        text("Checking the text")
                            .text_size(px(25.0))
                            .letter_spacing(px(-0.5))
                            .font_weight(FontWeight::MEDIUM),
                    )
                    .child(
                        text(move || stage_caption(s.waited.get()).to_owned())
                            .text_size(px(13.0))
                            .line_height(px(21.0))
                            .text_color(secondary),
                    )
            },
        ))
        .child(when(move || current(s), move || result_document(s, overview, marks, limits)))
        .child(when(move || s.phase.get() == Phase::Ready && !s.busy.get() && !current(s), move || composer(s, run)))
}

fn composer(s: Surface, run: impl Fn() + Copy + 'static) -> impl IntoElement {
    view().flex_1().min_h(px(0.0)).px_8().py_6().items_center().justify_center().bg(paper).child(
        view()
            .w_full()
            .max_w(px(740.0))
            .gap_5()
            .child(when(
                move || s.draft.get().is_empty(),
                || {
                    view()
                        .items_center()
                        .gap_3()
                        .pb_2()
                        .child(text("Check a text").text_size(px(26.0)).font_weight(FontWeight::BOLD))
                        .child(
                            text("Paste it below. The check runs on this device; your text stays here.")
                                .text_size(px(13.0))
                                .line_height(px(21.0))
                                .text_color(secondary),
                        )
                },
            ))
            .child(
                view()
                    .w_full()
                    .h(move || px((window().height.0 - 385.0).clamp(200.0, 420.0)))
                    .rounded(px(10.0))
                    .border_1()
                    .border_color(line)
                    .bg(paper)
                    .overflow_hidden()
                    .child(
                        input()
                            .flex_1()
                            .multiline(true)
                            .p_6()
                            .text_size(px(15.0))
                            .line_height(px(26.0))
                            .text_color(ink)
                            .bg(paper)
                            .placeholder("Paste your text here…")
                            .value(move || s.draft.get())
                            .on_change(move |value: &str| {
                                s.editing.set(true);
                                s.draft.set(value.to_owned());
                            }),
                    )
                    .child(
                        view()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap_4()
                            .px_5()
                            .py_4()
                            .border_t_1()
                            .border_t_color(line)
                            .child(
                                text(move || {
                                    let n = s.draft.get().split_whitespace().count();
                                    if n == 0 {
                                        "At least 30 words".to_owned()
                                    } else if n < MIN_WORDS {
                                        format!("{n} words · {} more needed", MIN_WORDS - n)
                                    } else {
                                        format!("{n} words")
                                    }
                                })
                                .text_size(px(11.0))
                                .text_color(secondary),
                            )
                            .child(
                                view()
                                    .h(px(28.0))
                                    .px(px(14.0))
                                    .rounded(px(6.0))
                                    .items_center()
                                    .justify_center()
                                    .role(|| AccessibilityRole::Button)
                                    .label("Check text")
                                    .bg(move || {
                                        if s.draft.get().split_whitespace().count() >= MIN_WORDS {
                                            accent()
                                        } else {
                                            fill()
                                        }
                                    })
                                    .on_press(move || {
                                        if s.draft.get().split_whitespace().count() >= MIN_WORDS {
                                            run();
                                        }
                                    })
                                    .child(
                                        text("Check").text_size(px(13.0)).font_weight(FontWeight::MEDIUM).text_color(
                                            move || {
                                                if s.draft.get().split_whitespace().count() >= MIN_WORDS {
                                                    hsla(0.0, 0.0, 1.0, 1.0)
                                                } else {
                                                    secondary()
                                                }
                                            },
                                        ),
                                    ),
                            ),
                    ),
            )
            .child(
                view()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(action(
                        || "Try a sample text".to_owned(),
                        move || {
                            s.draft.set(EXAMPLE.to_owned());
                            s.editing.set(true);
                        },
                        false,
                    ))
                    .child(text("⌘↩ to check").text_size(px(11.0)).text_color(secondary)),
            ),
    )
}

fn result_document(s: Surface, overview: Signal<bool>, marks: Signal<bool>, limits: Signal<bool>) -> impl IntoElement {
    scroll().flex_1().child(
        view().w_full().items_center().p_6().child(
            view()
                .w_full()
                .max_w(px(760.0))
                .gap_5()
                .child(when(move || !aside_visible(s, overview), move || assessment(s, limits)))
                .child(when(
                    move || !s.verdict.get().assessable,
                    move || {
                        view()
                            .py_4()
                            .gap_3()
                            .child(text("No assessment was made.").text_size(px(13.0)).text_color(secondary))
                            .child(
                                text(move || s.verdict.get().source)
                                    .text_size(px(15.0))
                                    .line_height(px(26.0))
                                    .selectable(true),
                            )
                    },
                ))
                .child(when(
                    move || s.verdict.get().assessable,
                    move || {
                        text("").text_size(px(15.0)).line_height(px(27.0)).selectable(true).child(each(
                            move || runs(&s.verdict.get()),
                            |r: &Run| (r.at, r.mark),
                            move |row, _| {
                                let r = row.get();
                                let mark = r.mark.filter(|_| is_marked(&r.level));
                                let grade = r.level.clone();
                                text(r.text)
                                    .bg(move || {
                                        if marks.get() {
                                            wash(&grade, mark.is_some(), mark.is_some() && s.chosen.get() == mark)
                                        } else {
                                            hsla(0.0, 0.0, 0.0, 0.0)
                                        }
                                    })
                                    .on_press(move || s.chosen.set(if s.chosen.get() == mark { None } else { mark }))
                            },
                        ))
                    },
                ))
                .child(when(
                    move || s.chosen.get().is_some() && !aside_visible(s, overview),
                    move || selected_passage(s),
                ))
                .child(when(
                    move || s.verdict.get().assessable && !s.verdict.get().marks.is_empty(),
                    || {
                        text("Red: passage reads as AI-written. Orange: AI-polished. Unmarked text may be unassessed or have no detected signal. Passage colours are less reliable than the whole-text result.")
                            .text_size(px(11.0))
                            .line_height(px(18.0))
                            .text_color(secondary)
                    },
                ))
        ),
    )
}

fn overview_panel(s: Surface, limits: Signal<bool>) -> impl IntoElement {
    scroll().w(px(290.0)).flex_none().h_full().bg(paper).border_l_1().border_l_color(line).child(
        view()
            .p_5()
            .gap_5()
            .child(assessment(s, limits))
            .child(when(
                move || s.verdict.get().assessable,
                move || {
                    view()
                        .gap_3()
                        .child(text("Where the signal is").text_size(px(11.0)).font_weight(FontWeight::SEMIBOLD).text_color(secondary))
                        .child(
                            view()
                                .flex_row()
                                .items_baseline()
                                .gap_2()
                                .child(
                                    text(move || {
                                        s.verdict.get().marks.iter().filter(|m| is_marked(&m.level)).count().to_string()
                                    })
                                    .text_size(px(30.0))
                                    .font_weight(FontWeight::MEDIUM),
                                )
                                .child(text(move || format!("of {} passages marked", s.verdict.get().marks.len())).text_size(px(12.0)).text_color(secondary)),
                        )
                        .child(
                            text("Marked passages are where the AI signal is strongest. The verdict above is for the whole text.")
                                .text_size(px(12.0))
                                .line_height(px(20.0))
                                .text_color(secondary),
                        )
                        .child(when(
                            move || s.verdict.get().marks.iter().any(|m| is_marked(&m.level)),
                            move || {
                                action(
                                    || "Go to the first".to_owned(),
                                    move || {
                                        let first = s.verdict.get().marks.iter().position(|m| is_marked(&m.level));
                                        s.chosen.set(first);
                                    },
                                    false,
                                )
                            },
                        ))
                },
            ))
            .child(when(move || s.chosen.get().is_some(), move || selected_passage(s)))
            .child(when(
                move || s.chosen.get().is_none(),
                || {
                    view().pt_4().border_t_1().border_t_color(line).child(
                        text("Click a coloured passage to see it here.")
                            .text_size(px(12.0))
                            .line_height(px(20.0))
                            .text_color(secondary),
                    )
                },
            )),
    )
}

fn assessment(s: Surface, limits: Signal<bool>) -> impl IntoElement {
    view().gap_3()
        .child(view().flex_row().items_center().gap_2()
            .child(view().w(px(10.0)).h(px(10.0)).rounded_full().bg(move || if s.verdict.get().assessable { grade_color(&s.verdict.get().grade) } else { secondary() }))
            .child(text("Whole text").text_size(px(11.0)).font_weight(FontWeight::SEMIBOLD).text_color(secondary)))
        .child(text(move || { let v=s.verdict.get();v.error.unwrap_or(v.headline) }).text_size(px(22.0)).letter_spacing(px(-0.5)).line_height(px(28.0)).font_weight(FontWeight::SEMIBOLD))
        .child(when(move || { let v=s.verdict.get(); v.assessable && !v.likelihood.is_empty() }, move || text(move || s.verdict.get().likelihood).text_size(px(15.0)).font_weight(FontWeight::SEMIBOLD)))
        .child(text(move || { let v=s.verdict.get(); if !v.assessable { "Your text was not assessed.".to_owned() } else { v.caveat.unwrap_or_else(|| "This is a measurement of the writing, not proof of its author.".to_owned()) } }).text_size(px(12.0)).line_height(px(20.0)).text_color(secondary))
        .child(action(move || if limits.get() { "Hide limitations".to_owned() } else { "How to read this result".to_owned() },move || limits.set(!limits.get()),false))
        .child(when(move || limits.get(), || {
            view().pt_3().border_t_1().border_t_color(line).gap_3()
                .child(text("AI likelihood: of the texts with this score and length in our tests, half human and half AI-written, the share that were AI-written. It is not proof of who wrote this one.").text_size(px(11.0)).line_height(px(18.0)).text_color(secondary))
                .child(text("No signal does not establish a human author. Short text and light editing by a model are harder to assess.").text_size(px(11.0)).line_height(px(18.0)).text_color(secondary))
                .child(text("Current evaluation does not reliably separate human and generated sentences within mixed-authorship text. Marks are tentative; the document result is a different measurement.").text_size(px(11.0)).line_height(px(18.0)).text_color(secondary))
        }))
}

fn selected_passage(s: Surface) -> impl IntoElement {
    let selected = move || s.chosen.get().and_then(|i| s.verdict.get().marks.get(i).cloned());
    view()
        .p_4()
        .rounded(px(7.0))
        .border_1()
        .border_color(line)
        .bg(paper)
        .gap_3()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(text("Selected passage").text_size(px(11.0)).font_weight(FontWeight::SEMIBOLD))
                .child(action(|| "Close".to_owned(), move || s.chosen.set(None), false)),
        )
        .child(text(move || match selected().map(|m| m.level) { Some(g) if g == "ai" => "Passage reads as AI-written".to_owned(), Some(_) => "Passage reads as AI-polished".to_owned(), None => String::new() }).text_size(px(15.0)).font_weight(FontWeight::MEDIUM))
        .child(
            text(move || {
                selected()
                    .map(|m| {
                        let observations: std::collections::BTreeSet<&str> = m
                            .signals
                            .iter()
                            .map(|id| signal_name(id.split(':').next().unwrap_or(id)))
                            .filter(|name| *name != "a recurring pattern")
                            .collect();
                        if observations.is_empty() {
                            "This passage was scored on its own. Passage colours are less reliable than the whole-text result.".to_owned()
                        } else {
                            format!(
                                "Also observed: {}. These patterns do not explain the model score.",
                                observations.into_iter().collect::<Vec<_>>().join(", ")
                            )
                        }
                    })
                    .unwrap_or_default()
            })
            .text_size(px(12.0))
            .line_height(px(20.0))
            .text_color(secondary),
        )
        .child(
            view()
                .flex_row()
                .justify_between()
                .child(action(|| "← Previous".to_owned(), move || step_passage(s, -1), false))
                .child(action(|| "Next →".to_owned(), move || step_passage(s, 1), false)),
        )
}

fn step_passage(s: Surface, direction: isize) {
    let indices: Vec<usize> =
        s.verdict.get().marks.iter().enumerate().filter(|(_, m)| is_marked(&m.level)).map(|(i, _)| i).collect();
    if indices.is_empty() {
        s.chosen.set(None);
        return;
    }
    let current = s.chosen.get().and_then(|i| indices.iter().position(|j| *j == i)).unwrap_or(0);
    let next = (current as isize + direction).rem_euclid(indices.len() as isize) as usize;
    s.chosen.set(Some(indices[next]));
}

fn message(title: &'static str, body: &'static str) -> impl IntoElement {
    view()
        .flex_1()
        .p_8()
        .gap_4()
        .child(text(title).text_size(px(25.0)).letter_spacing(px(-0.6)).font_weight(FontWeight::MEDIUM))
        .child(text(body).text_size(px(13.0)).line_height(px(21.0)).text_color(secondary))
}
fn model_setup(phase: Signal<Phase>) -> impl IntoElement {
    view()
        .flex_1()
        .p_8()
        .gap_4()
        .child(
            text("Set up the local model.")
                .text_size(px(26.0))
                .letter_spacing(px(-0.6))
                .font_weight(FontWeight::MEDIUM),
        )
        .child(
            text("Download it once. Text checks then run on this device.")
                .text_size(px(13.0))
                .line_height(px(21.0))
                .text_color(secondary),
        )
        .child(view().flex_row().child(action(
            || "Download model".to_owned(),
            move || {
                phase.set(Phase::Opening);
                spawn(async move {
                    let got = blocking(|| app::fetch_model().map(|()| app::model_state())).await;
                    phase.set(match got {
                        Ok(Ok(state)) => phase_of(state),
                        Ok(Err(message)) => Phase::Broken(message),
                        Err(error) => Phase::Broken(error.to_string()),
                    });
                });
            },
            true,
        )))
}

pub(super) fn document_title(source: &str) -> String {
    if source.trim().is_empty() {
        return "New text".to_owned();
    }
    let title = source
        .lines()
        .find_map(|line| line.trim().strip_prefix("Subject:").or_else(|| line.trim().strip_prefix("Betreff:")))
        .unwrap_or_else(|| source.lines().find(|line| !line.trim().is_empty()).unwrap_or("Text check"));
    let title = title.trim();
    let mut result: String = title.chars().take(42).collect();
    if title.chars().count() > 42 {
        result.push('…');
    }
    result
}
