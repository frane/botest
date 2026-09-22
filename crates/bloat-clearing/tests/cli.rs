//! End-to-end checks of the binary. They run with --no-model so they need no download.

use std::io::Write;

use assert_cmd::Command;
use serde_json::Value;

const SLOP: &str = "Great question! In today's fast-paced world, effective communication plays a crucial role in fostering collaboration, innovation, and growth. It's not about talking more, it's about listening better. I hope this helps!";
const PLAIN: &str = "I left the house at six. The bus was late again, so I walked the last mile along the canal, where a heron stood on the lock gate and ignored me.";

fn cli() -> Command {
    let mut c = Command::cargo_bin("bloat-clearing").unwrap();
    c.env_remove("BLOAT_CLEARING_MODEL_DIR").env("NO_COLOR", "1");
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
    assert!(s.trim_end().ends_with("Writing feedback, not evidence."));
}

#[test]
fn rerank_five_candidates_from_files() {
    let dir = tempfile::tempdir().unwrap();
    let texts = [
        SLOP,
        PLAIN,
        "We delve into the rich tapestry of options. Truly, it is a testament to synergy.",
        "The meeting ran long. Nobody had read the draft, so we read it aloud and fixed the second page together.",
        "Certainly! Here is a comprehensive, robust, and seamless overview of the landscape.",
    ];
    let mut paths = Vec::new();
    for (i, t) in texts.iter().enumerate() {
        let p = dir.path().join(format!("c{i}.md"));
        std::fs::File::create(&p).unwrap().write_all(t.as_bytes()).unwrap();
        paths.push(p.display().to_string());
    }
    let mut args = vec!["rerank".to_string(), "--json".into(), "--no-model".into(), "--lang".into(), "en".into()];
    args.extend(paths.clone());
    let v = json(&cli().args(&args).assert().success().get_output().stdout.clone());
    let order: Vec<u64> = v["ranking"].as_array().unwrap().iter().map(|r| r["index"].as_u64().unwrap()).collect();
    assert_eq!(order.len(), 5);
    assert!(v["winner"] == 1 || v["winner"] == 3, "{order:?}");
    assert!(order[3..].contains(&0) || order[3..].contains(&4), "{order:?}");
}

#[test]
fn rerank_json_stdin_with_quality() {
    let input = serde_json::json!({ "candidates": [
        { "id": "a", "text": PLAIN, "quality": 0.2 },
        { "id": "b", "text": "We delve into it.", "quality": 0.9 }
    ]});
    let v = json(
        &cli()
            .args(["rerank", "--json", "--no-model", "--lang", "en", "--min-quality", "0.5"])
            .write_stdin(input.to_string())
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    );
    assert_eq!(v["ranking"][0]["id"], "b");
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
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"gate","arguments":{"text":"Great question! We delve into it.","max":0.1,"lang":"en"}}}"#,
        "not json",
    ]
    .join("\n");
    let out = cli().args(["mcp", "--no-model"]).write_stdin(input).assert().success().get_output().stdout.clone();
    let lines: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[1]["result"]["tools"].as_array().unwrap().len(), 3);
    assert_eq!(lines[2]["result"]["structuredContent"]["pass"], false);
    assert_eq!(lines[3]["error"]["code"], -32700);
}

#[test]
fn signals_lists_families() {
    let v = json(&cli().args(["signals", "--json"]).assert().success().get_output().stdout.clone());
    assert_eq!(v["families"].as_array().unwrap().len(), 12);
}
