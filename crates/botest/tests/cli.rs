//! End-to-end checks of the binary. They run with --no-model so they need no download.

use assert_cmd::Command;
use serde_json::Value;

const SLOP: &str = "Great question! In today's fast-paced world, effective communication plays a crucial role in fostering collaboration, innovation, and growth. It's not about talking more, it's about listening better. I hope this helps!";
const PLAIN: &str = "I left the house at six. The bus was late again, so I walked the last mile along the canal, where a heron stood on the lock gate and ignored me.";

/// A hand-set calibration that marks English calibrated, so these tests exercise
/// scoring rather than the no-calibration refusal. `refusals` covers that path.
const CAL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/calibration-test.json");

fn cli() -> Command {
    let mut c = Command::cargo_bin("botest").unwrap();
    c.env_remove("BOTEST_MODEL_DIR").env("NO_COLOR", "1").env("BOTEST_CALIBRATION", CAL);
    c
}

/// The binary with the built-in calibration, which is fitted for no language.
fn uncalibrated_cli() -> Command {
    let mut c = Command::cargo_bin("botest").unwrap();
    c.env_remove("BOTEST_MODEL_DIR").env_remove("BOTEST_CALIBRATION").env("NO_COLOR", "1");
    c
}

fn json(out: &[u8]) -> Value {
    serde_json::from_slice(out).unwrap()
}

#[test]
fn score_stdin_matches_contract() {
    let out = cli()
        .args(["score", "--lang", "en", "--no-model"])
        .write_stdin(SLOP)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let v = json(&out);
    for k in ["model", "lang", "doc", "spans", "summary"] {
        assert!(v.get(k).is_some(), "missing {k}");
    }
    assert_eq!(v["model"]["name"], "none");
    assert_eq!(v["lang"], "en");
    let spans = v["spans"].as_array().unwrap();
    assert!(!spans.is_empty());
    let bytes = SLOP.as_bytes();
    for s in spans {
        let (a, b) = (s["start"].as_u64().unwrap() as usize, s["end"].as_u64().unwrap() as usize);
        assert_eq!(std::str::from_utf8(&bytes[a..b]).unwrap(), s["text"].as_str().unwrap());
        assert!(["clean", "light", "moderate", "heavy"].contains(&s["level"].as_str().unwrap()));
    }
    let text = String::from_utf8(out).unwrap();
    assert!(!text.contains("\"AI\"") && !text.contains("probability"));
}

const GERMAN_SLOP: &str = "Im digitalen Zeitalter ist es von entscheidender Bedeutung, die vielfältigen Facetten der Nachhaltigkeit zu beleuchten. Dieser Bericht taucht tief in das reiche Geflecht der Lieferketten ein und beleuchtet die zentralen Erkenntnisse jener Entwicklung.";

#[test]
fn a_language_without_a_calibration_gets_no_level() {
    // Human output: one line, no level, no highlights.
    let out = cli()
        .args(["report", "--brief", "--lang", "de", "--no-model"])
        .write_stdin(GERMAN_SLOP)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let s = String::from_utf8(out).unwrap();
    assert!(s.starts_with("Only English is supported in this version. No assessment."), "{s}");
    assert!(!s.to_lowercase().contains("clean"), "{s}");

    // JSON: level null, calibrated false, one reason.
    let v = json(
        &cli()
            .args(["score", "--lang", "de", "--no-model"])
            .write_stdin(GERMAN_SLOP)
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    );
    assert!(v["doc"]["level"].is_null());
    assert!(v["doc"]["score"].is_null());
    assert_eq!(v["doc"]["assessable"], false);
    assert_eq!(v["calibration"]["calibrated"], false);
    assert_eq!(v["doc"]["reason"], "Only English is supported in this version. No assessment.");
    assert!(v["spans"].as_array().unwrap().is_empty());

    // The same holds for English when no calibration is loaded at all.
    let v = json(
        &uncalibrated_cli()
            .args(["score", "--lang", "en", "--no-model"])
            .write_stdin(SLOP)
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    );
    assert!(v["doc"]["level"].is_null());
    assert_eq!(v["doc"]["assessable"], false);
}

#[test]
fn a_text_too_short_to_judge_gets_no_level() {
    let v = json(
        &cli()
            .args(["score", "--lang", "en", "--no-model"])
            .write_stdin("Posted. For v1: done.")
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    );
    assert!(v["doc"]["level"].is_null());
    assert_eq!(v["doc"]["assessable"], false);
    assert!(v["doc"]["reason"].as_str().unwrap().starts_with("Too short to judge"));
    assert!(v["spans"].as_array().unwrap().is_empty());
}

#[test]
fn gate_exit_codes() {
    cli().args(["gate", "--lang", "en", "--no-model", "--max", "0.1"]).write_stdin(SLOP).assert().code(1);
    cli().args(["gate", "--lang", "en", "--no-model", "--max", "0.4"]).write_stdin(PLAIN).assert().code(0);
    cli().args(["gate", "--no-model", "--max", "3"]).write_stdin(PLAIN).assert().code(2);
}

#[test]
fn bad_input_and_missing_model() {
    cli().args(["score", "--no-model", "/definitely/not/here.md"]).assert().code(2);
    cli().args(["score", "--model-dir", "/definitely/not/here"]).write_stdin(PLAIN).assert().code(3);
    cli()
        .args(["score", "--no-model", "--calibration", "/definitely/not/here.json"])
        .write_stdin(PLAIN)
        .assert()
        .code(2);
}

#[test]
fn report_alias_and_header() {
    let out = cli()
        .args(["candidly", "--lang", "en", "--no-model", "--brief"])
        .write_stdin(SLOP)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let s = String::from_utf8(out).unwrap();
    assert!(s.starts_with("The honest thing is:"), "{s}");
    assert!(s.contains("sycophantic_opener"));
    assert!(s.trim_end().ends_with("A measurement of the text, not evidence about a person."));
}

#[test]
fn diff_two_files() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a.md"), dir.path().join("b.md"));
    std::fs::write(&a, PLAIN).unwrap();
    std::fs::write(&b, format!("{PLAIN} It is a testament to the rich tapestry of commuting.")).unwrap();
    let v = json(
        &cli()
            .args(["diff", "--json", "--no-model", "--lang", "en", a.to_str().unwrap(), b.to_str().unwrap()])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    );
    assert!(v["edit"]["word_levenshtein_ratio"].as_f64().unwrap() > 0.0);
    assert!(v["score_delta"].as_f64().unwrap() > 0.0);
}

#[test]
fn mcp_over_stdio() {
    let input = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0"}}}"#,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        &format!(
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"gate","arguments":{{"text":"{SLOP}","max":0.1,"lang":"en"}}}}}}"#
        ),
        "not json",
    ]
    .join("\n");
    let out = cli().args(["mcp", "--no-model"]).write_stdin(input).assert().success().get_output().stdout.clone();
    let lines: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[1]["result"]["tools"].as_array().unwrap().len(), 2);
    assert_eq!(lines[2]["result"]["structuredContent"]["pass"], false);
    assert_eq!(lines[3]["error"]["code"], -32700);
}

#[test]
fn signals_lists_families() {
    let v = json(&cli().args(["signals", "--json"]).assert().success().get_output().stdout.clone());
    assert_eq!(v["families"].as_array().unwrap().len(), 12);
}
