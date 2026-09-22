use bloat_clearing_features::{Analyzer, Format, Hit, Lang};

fn hits(text: &str, lang: &str) -> Vec<Hit> {
    Analyzer::new().unwrap().analyze(text, &Lang::new(lang), Format::Markdown).hits
}

fn families(text: &str, lang: &str) -> Vec<String> {
    let mut f: Vec<String> = hits(text, lang).iter().map(|h| h.family().to_string()).collect();
    f.dedup();
    f
}

fn fires(text: &str, lang: &str, family: &str) -> Vec<Hit> {
    let h: Vec<Hit> = hits(text, lang).into_iter().filter(|h| h.family() == family).collect();
    assert!(!h.is_empty(), "expected {family} on {text:?}, got {:?}", families(text, lang));
    h
}

fn silent(text: &str, lang: &str, family: &str) {
    let h: Vec<Hit> = hits(text, lang).into_iter().filter(|h| h.family() == family).collect();
    assert!(h.is_empty(), "expected no {family} on {text:?}, got {h:?}");
}

#[test]
fn excess_vocab_strong_word_and_phrase() {
    let h = fires("This study delves into the topic. We delve into it again.", "en", "excess_vocab");
    assert_eq!(h[0].signal, "excess_vocab:delve");
    assert_eq!(h[0].text, "delves");
    assert_eq!(h[1].signal, "excess_vocab:delve_into");
    assert_eq!(h[1].text, "delve into");
}

#[test]
fn excess_vocab_weak_words_need_company() {
    silent("The bridge is crucial for the town.", "en", "excess_vocab");
    let h = fires("This crucial and comprehensive plan helps.", "en", "excess_vocab");
    assert_eq!(h.len(), 2);
}

#[test]
fn excess_vocab_german() {
    fires("Das Ergebnis unterstreicht die vielschichtige Lage.", "de", "excess_vocab");
    fires("Kommunikation spielt eine entscheidende Rolle im Team.", "de", "excess_vocab");
}

#[test]
fn excess_vocab_curly_apostrophe() {
    let h = fires("It\u{2019}s worth noting that the queue drains.", "en", "excess_vocab");
    assert_eq!(h[0].signal, "excess_vocab:it's_worth_noting");
}

#[test]
fn code_is_not_prose() {
    silent("Run `delve --into realm` and read [the docs](https://delve.example/tapestry).", "en", "excess_vocab");
    silent("```\nWe delve into the realm.\n```\n", "en", "excess_vocab");
}

#[test]
fn triplet_oxford_and_plain() {
    let h = fires("The tool is fast, simple, and reliable.", "en", "triplet");
    assert_eq!(h[0].text, "fast, simple, and reliable");
    let h = fires("Das Werkzeug ist schnell, einfach und zuverlässig.", "de", "triplet");
    assert_eq!(h[0].text, "schnell, einfach und zuverlässig");
}

#[test]
fn triplet_ignores_inline_code() {
    silent("It exposes `score`, `gate` and `rerank` over stdio.", "en", "triplet");
}

#[test]
fn triplet_skips_longer_lists() {
    silent("We bought apples, pears, plums, and figs.", "en", "triplet");
}

#[test]
fn triplet_fragments() {
    let h = fires("It works. Fast. Simple. Reliable.", "en", "triplet");
    assert_eq!(h.last().unwrap().text, "It works. Fast. Simple. Reliable.");
}

#[test]
fn contrastive_frames() {
    fires("It's not about speed, it's about trust.", "en", "contrastive_frame");
    fires("This isn't a tool. It's a philosophy.", "en", "contrastive_frame");
    fires("The change is not just faster but also safer.", "en", "contrastive_frame");
    fires("Es geht nicht um Tempo, sondern um Vertrauen.", "de", "contrastive_frame");
    fires("Das ist nicht nur schneller, sondern auch sicherer.", "de", "contrastive_frame");
    silent("The build did not finish before noon.", "en", "contrastive_frame");
}

#[test]
fn emdash_density() {
    let h = fires("The result \u{2014} and this matters \u{2014} was clear.", "en", "emdash_density");
    assert_eq!(h.len(), 2);
    silent("Pages 10\u{2013}20 cover the method in detail.", "en", "emdash_density");
}

#[test]
fn hedging_needs_density() {
    silent("The bridge may close in winter.", "en", "hedging_density");
    fires("This may perhaps help, and it could arguably work, though it might possibly fail.", "en", "hedging_density");
}

#[test]
fn may_the_month_is_not_a_hedge() {
    silent("We met in May. We met again in May and then in May once more, perhaps.", "en", "hedging_density");
}

#[test]
fn filler_adverbs() {
    let h = fires("This is truly a really good start.", "en", "filler_adverb");
    assert_eq!(h.len(), 2);
}

#[test]
fn question_headers() {
    fires("## Why does this matter?\n\nBecause builds are slow.\n", "en", "rhetorical_question_header");
    fires("The result? Faster builds for everyone.", "en", "rhetorical_question_header");
    silent("\"Where are you going?\" she asked. He did not answer.", "en", "rhetorical_question_header");
}

#[test]
fn sycophantic_openers_and_closers() {
    fires("Great question! The answer is four.", "en", "sycophantic_opener");
    fires("**Absolutely!** Here is the plan.", "en", "sycophantic_opener");
    fires("Gute Frage! Die Antwort ist vier.", "de", "sycophantic_opener");
    fires("The answer is four. I hope this helps!", "en", "chatbot_closer");
    fires("Die Antwort ist vier. Ich hoffe, das hilft!", "de", "chatbot_closer");
    silent("The sure thing is the tide.", "en", "sycophantic_opener");
}

#[test]
fn sentence_uniformity() {
    let flat = "The cat sat on the warm mat. The dog lay by the old door. The bird sang in the tall tree. The fish swam in the clear pond.";
    fires(flat, "en", "sentence_length_uniformity");
    let varied = "Rain. The storm came in off the sea late on Tuesday and stayed until the harbour flooded twice. We waited. Nobody slept much that week.";
    silent(varied, "en", "sentence_length_uniformity");
}

#[test]
fn paragraph_uniformity() {
    let p = "Word one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen.";
    let text = [p, p, p, p].join("\n\n");
    fires(&text, "en", "paragraph_length_uniformity");
}

#[test]
fn bullet_uniformity_labels() {
    let text = "- **Speed:** it is quick.\n- **Safety:** it is safe.\n- **Scale:** it grows well.\n";
    fires(text, "en", "bullet_uniformity");
    silent("- apples\n- a pear that fell off the cart on the way home\n- figs\n", "en", "bullet_uniformity");
}

#[test]
fn unknown_language_runs_structure_only() {
    let a = Analyzer::new().unwrap();
    let r =
        a.analyze("Questo \u{2014} davvero \u{2014} funziona. Great question delve.", &Lang::new("it"), Format::Plain);
    assert!(!r.rules_known);
    assert!(r.hits.iter().all(|h| h.family() != "excess_vocab"));
    assert!(r.hits.iter().any(|h| h.family() == "emdash_density"));
}

#[test]
fn language_guess() {
    let a = Analyzer::new().unwrap();
    assert_eq!(a.guess_lang("Das ist nicht der Weg, den wir mit dem Team gehen wollen.").unwrap().as_str(), "de");
    assert_eq!(a.guess_lang("This is not the way that we want to go with the team.").unwrap().as_str(), "en");
    assert!(a.guess_lang("12 34 56").is_none());
}

#[test]
fn plain_human_prose_is_quiet() {
    let text = "I left the house at six. The bus was late again, so I walked the last mile along the canal, where a heron stood on the lock gate and ignored me.\n\nWork was slow. Around noon the power failed and we sat in the dark eating sandwiches until somebody found the breaker.";
    let h = hits(text, "en");
    assert!(h.is_empty(), "{h:?}");
}
