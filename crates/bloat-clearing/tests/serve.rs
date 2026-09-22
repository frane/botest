//! The HTTP server on an ephemeral port, driven with a plain HTTP client.

use std::net::SocketAddr;

use bloat_clearing::serve;
use bloat_clearing_core::features::Analyzer;
use bloat_clearing_core::{Calibration, Engine};
use serde_json::{Value, json};

fn start(rate: u32) -> String {
    let engine = Engine::new(Analyzer::new().unwrap(), None, Calibration::placeholder());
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
    let (s, v) =
        post(&base, "/score", json!({ "text": "Great question! We delve into the realm of synergy.", "lang": "en" }));
    assert_eq!(s, 200);
    assert!(v["doc"]["level"].as_str().is_some());
    assert!(!v["spans"].as_array().unwrap().is_empty());

    let (s, v) = post(&base, "/gate", json!({ "text": "Great question! We delve into it.", "max": 0.1, "lang": "en" }));
    assert_eq!(s, 200);
    assert_eq!(v["pass"], false);

    let (s, v) = post(
        &base,
        "/rerank",
        json!({ "candidates": [{ "text": "We delve into it." }, { "text": "The kettle boiled." }], "lang": "en" }),
    );
    assert_eq!(s, 200);
    assert_eq!(v["winner"], 1);

    let (s, v) = post(&base, "/diff", json!({ "a": "The cat sat.", "b": "The cat sat down.", "lang": "en" }));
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
    assert!(page.contains("Writing feedback, not evidence."));
}

#[test]
fn rate_limit() {
    let base = start(3);
    let codes: Vec<u16> = (0..5).map(|_| post(&base, "/score", json!({ "text": "hello there" })).0).collect();
    assert_eq!(&codes[..3], &[200, 200, 200]);
    assert_eq!(codes[4], 429);
}
