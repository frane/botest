//! HTTP server. Same JSON as the CLI. Request bodies are scored and dropped:
//! nothing is written to disk, logged or kept in memory after the response.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::rejection::JsonRejection;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use botest_core::features::{Format, Lang};
use botest_core::{Engine, Error, MAX_INPUT_BYTES, Options};
use serde::Deserialize;
use serde_json::json;

const DEMO: &str = include_str!("../assets/demo.html");

struct AppState {
    engine: Engine,
    limiter: Option<Limiter>,
    trust_forwarded_for: bool,
}

/// Token bucket per client IP.
struct Limiter {
    per_minute: u32,
    buckets: Mutex<HashMap<IpAddr, (f64, Instant)>>,
}

impl Limiter {
    fn allow(&self, ip: IpAddr) -> bool {
        let now = Instant::now();
        let cap = self.per_minute as f64;
        let mut b = self.buckets.lock().unwrap_or_else(|p| p.into_inner());
        if b.len() > 10_000 {
            b.retain(|_, (_, t)| now.duration_since(*t) < Duration::from_secs(120));
        }
        let (tokens, last) = b.entry(ip).or_insert((cap, now));
        *tokens = (*tokens + now.duration_since(*last).as_secs_f64() * cap / 60.0).min(cap);
        *last = now;
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

#[derive(Deserialize)]
struct Common {
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    format: Option<Format>,
}

impl Common {
    fn options(&self) -> Options {
        Options { lang: self.lang.as_deref().map(Lang::new), format: self.format.unwrap_or_default() }
    }
}

#[derive(Deserialize)]
struct ScoreReq {
    text: String,
    #[serde(flatten)]
    c: Common,
}

#[derive(Deserialize)]
struct GateReq {
    text: String,
    #[serde(default = "default_max")]
    max: f32,
    #[serde(flatten)]
    c: Common,
}

fn default_max() -> f32 {
    0.4
}

#[derive(Deserialize)]
struct DiffReq {
    a: String,
    b: String,
    #[serde(flatten)]
    c: Common,
}

fn err(status: StatusCode, msg: impl ToString) -> Response {
    (status, Json(json!({ "error": msg.to_string() }))).into_response()
}

fn core_err(e: Error) -> Response {
    match e {
        Error::Input(m) => err(StatusCode::BAD_REQUEST, m),
        Error::Model(m) => err(StatusCode::INTERNAL_SERVER_ERROR, format!("model: {m}")),
    }
}

/// Run blocking model work off the async runtime.
async fn blocking<T: serde::Serialize + Send + 'static>(
    st: Arc<AppState>,
    f: impl FnOnce(&Engine) -> Result<T, Error> + Send + 'static,
) -> Response {
    match tokio::task::spawn_blocking(move || f(&st.engine)).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => core_err(e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// Malformed bodies get the same JSON error shape as everything else.
fn body<T>(r: Result<Json<T>, JsonRejection>) -> Result<T, Box<Response>> {
    r.map(|Json(v)| v).map_err(|e| Box::new(err(e.status(), e.body_text())))
}

async fn score(State(st): State<Arc<AppState>>, r: Result<Json<ScoreReq>, JsonRejection>) -> Response {
    let r = match body(r) {
        Ok(r) => r,
        Err(e) => return *e,
    };
    blocking(st, move |e| e.score(&r.text, &r.c.options())).await
}

async fn gate(State(st): State<Arc<AppState>>, r: Result<Json<GateReq>, JsonRejection>) -> Response {
    let r = match body(r) {
        Ok(r) => r,
        Err(e) => return *e,
    };
    blocking(st, move |e| e.gate(&r.text, r.max, &r.c.options())).await
}

async fn diff(State(st): State<Arc<AppState>>, r: Result<Json<DiffReq>, JsonRejection>) -> Response {
    let r = match body(r) {
        Ok(r) => r,
        Err(e) => return *e,
    };
    blocking(st, move |e| e.diff(&r.a, &r.b, &r.c.options())).await
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    let e = &st.engine;
    let rules: serde_json::Map<String, serde_json::Value> =
        e.analyzer().languages().iter().map(|l| (l.to_string(), json!(e.analyzer().rules(l).digest))).collect();
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "model": e.model_out(),
        "model_languages": e.model_info().map(|i| i.languages.clone()).unwrap_or_default(),
        "calibration": { "version": e.calibration().version, "languages": e.calibration().languages.iter().map(|(k, v)| (k.clone(), v.calibrated)).collect::<HashMap<_, _>>() },
        "rules": rules,
        "stores_text": false,
    }))
    .into_response()
}

async fn demo() -> Html<&'static str> {
    Html(DEMO)
}

fn client_ip(headers: &HeaderMap, peer: SocketAddr, trust: bool) -> IpAddr {
    if trust
        && let Some(ip) = headers
            .get("x-forwarded-for")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(',').next())
            .and_then(|v| v.trim().parse().ok())
    {
        return ip;
    }
    peer.ip()
}

async fn rate_limit(
    State(st): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(l) = &st.limiter
        && req.method() == axum::http::Method::POST
        && !l.allow(client_ip(req.headers(), peer, st.trust_forwarded_for))
    {
        let mut r = err(StatusCode::TOO_MANY_REQUESTS, "rate limit reached, try again in a minute");
        r.headers_mut().insert(header::RETRY_AFTER, "60".parse().unwrap());
        return r;
    }
    next.run(req).await
}

pub fn router(engine: Engine, rate_per_minute: u32, trust_forwarded_for: bool) -> Router {
    router_with_limit(engine, rate_per_minute, trust_forwarded_for, MAX_INPUT_BYTES * 2 + 4096)
}

/// `max_body` is what a single request may carry. A public deployment wants a smaller
/// number than a local one: the cost of a request is a model forward pass, so the body
/// size is the only thing standing between one client and the machine.
pub fn router_with_limit(engine: Engine, rate_per_minute: u32, trust_forwarded_for: bool, max_body: usize) -> Router {
    let st = Arc::new(AppState {
        engine,
        limiter: (rate_per_minute > 0)
            .then(|| Limiter { per_minute: rate_per_minute, buckets: Mutex::new(HashMap::new()) }),
        trust_forwarded_for,
    });
    Router::new()
        .route("/", get(demo))
        .route("/health", get(health))
        .route("/score", post(score))
        .route("/gate", post(gate))
        .route("/diff", post(diff))
        .layer(middleware::from_fn_with_state(st.clone(), rate_limit))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(st)
}

pub fn run(
    engine: Engine,
    bind: &str,
    rate_per_minute: u32,
    trust_forwarded_for: bool,
    max_body: usize,
) -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(bind).await?;
        let addr = listener.local_addr()?;
        eprintln!(
            "botest serving on http://{addr}, {} per minute per client, {} KB per request",
            if rate_per_minute == 0 { "no limit".into() } else { rate_per_minute.to_string() },
            max_body / 1024
        );
        if !addr.ip().is_loopback() {
            eprintln!("this port is reachable from outside this machine; texts are scored and dropped, never stored");
        }
        let app = router_with_limit(engine, rate_per_minute, trust_forwarded_for, max_body);
        axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok(())
    })
}
