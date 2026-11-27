//! The HTTP server on an ephemeral port, driven with a plain HTTP client.

use std::net::SocketAddr;

use botest::serve;
use botest_core::features::Analyzer;
use botest_core::{Calibration, Engine};
use serde_json::{Value, json};

/// Hand-set calibration with English marked calibrated, so these tests reach the
/// scoring path; see crates/botest/tests/fixtures/calibration-test.json.
fn test_calibration() -> Calibration {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/calibration-test.json");
    Calibration::from_json(&std::fs::read_to_string(path).unwrap()).unwrap()
}

const SLOP: &str = "Great question! In today's fast-paced world, effective communication plays a crucial role in fostering collaboration, innovation, and growth. It's not about talking more, it's about listening better. I hope this helps!";

fn start(rate: u32) -> String {
    let engine = Engine::new(Analyzer::new().unwrap(), None, test_calibration());
    let app = serve::router(engine, rate, false);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        rt.block_on(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
        })
    });
    format!("http://{addr}")
}

fn post(base: &str, path: &str, body: Value) -> (u16, Value) {
    let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(false).build().into();
    let mut r = agent.post(format!("{base}{path}")).send_json(&body).unwrap();
    let status = r.status().as_u16();
    (status, r.body_mut().read_json().unwrap())
}

#[test]
fn endpoints() {
    let base = start(0);
    let (s, v) = post(&base, "/score", json!({ "text": SLOP, "lang": "en" }));
    assert_eq!(s, 200);
    assert!(v["doc"]["level"].as_str().is_some());
    assert!(!v["spans"].as_array().unwrap().is_empty());

    // A language with no calibration gets no level, no score and no highlights.
    let de = "Im digitalen Zeitalter ist es von entscheidender Bedeutung, die vielfältigen Facetten der \
             Nachhaltigkeit zu beleuchten. Dieser Bericht taucht tief in das reiche Geflecht der Lieferketten \
             ein und beleuchtet die zentralen Erkenntnisse jener Entwicklung.";
    let (s, v) = post(&base, "/score", json!({ "text": de, "lang": "de" }));
    assert_eq!(s, 200);
    assert!(v["doc"]["level"].is_null());
    assert!(v["doc"]["score"].is_null());
    assert_eq!(v["doc"]["assessable"], false);
    assert_eq!(v["calibration"]["calibrated"], false);
    assert_eq!(v["doc"]["reason"], "This version does not assess German. Supported: English.");
    assert!(v["spans"].as_array().unwrap().is_empty());

    let (s, v) = post(&base, "/gate", json!({ "text": SLOP, "max": 0.1, "lang": "en" }));
    assert_eq!(s, 200);
    assert_eq!(v["pass"], false);

    // A text that cannot be judged is an error for the gate, not a pass.
    let (s, _) = post(&base, "/gate", json!({ "text": "The cat sat.", "max": 0.1, "lang": "en" }));
    assert_eq!(s, 400);

    let long_b = format!("{SLOP} It is a testament to the rich tapestry of workplace conversation.");
    let (s, v) = post(&base, "/diff", json!({ "a": SLOP, "b": long_b, "lang": "en" }));
    assert_eq!(s, 200);
    assert!(v["edit"]["word_levenshtein_ratio"].as_f64().unwrap() > 0.0);

    let (s, _) = post(&base, "/gate", json!({ "text": "x", "max": 5 }));
    assert_eq!(s, 400);
    let (s, _) = post(&base, "/score", json!({ "nope": 1 }));
    assert_eq!(s, 422);

    let mut h = ureq::get(format!("{base}/health")).call().unwrap();
    let v: Value = h.body_mut().read_json().unwrap();
    assert_eq!(v["stores_text"], false);
    assert_eq!(v["model"]["name"], "none");
    let page = ureq::get(format!("{base}/")).call().unwrap().body_mut().read_to_string().unwrap();
    assert!(page.contains("A measurement of the text"));
}

#[test]
fn rate_limit() {
    let base = start(3);
    let codes: Vec<u16> = (0..5).map(|_| post(&base, "/score", json!({ "text": "hello there" })).0).collect();
    assert_eq!(&codes[..3], &[200, 200, 200]);
    assert_eq!(codes[4], 429);
}

/// The public deployment's text cap. `botest serve --public` sets the body limit to
/// 64 KB, and the release workflow asserts a 413 against the container; the number is
/// worth a test here too, because the cap is what keeps one client from taking the
/// machine, and a silently raised limit would look like nothing at all.
#[test]
fn a_body_over_the_cap_is_refused_rather_than_scored() {
    let engine = Engine::new(Analyzer::new().unwrap(), None, test_calibration());
    let cap = 64 * 1024;
    let app = serve::router_with_limit(engine, 0, false, cap);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        rt.block_on(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
        })
    });
    let base = format!("http://{addr}");

    // Comfortably under the cap: scored.
    assert_eq!(post(&base, "/score", json!({ "text": SLOP })).0, 200);

    // Over it: refused. The body never reaches the engine, so this is a transport
    // answer rather than a verdict about the text.
    let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(false).build().into();
    let big = json!({ "text": "a ".repeat(cap) }).to_string();
    let r = agent.post(format!("{base}/score")).header("content-type", "application/json").send(&big[..]).unwrap();
    assert_eq!(r.status().as_u16(), 413, "a {} byte body must be refused", big.len());
}
