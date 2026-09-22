//! MCP server over stdio: newline-delimited JSON-RPC 2.0 with three tools.

use std::io::{BufRead, Write};

use bloat_clearing_core::features::{Format, Lang};
use bloat_clearing_core::{Candidate, Engine, Error, Options};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::copy;

const PROTOCOL_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

fn common_props() -> Value {
    json!({
        "lang": { "type": "string", "description": "Language tag such as en or de. Guessed when left out." },
        "format": { "type": "string", "enum": ["markdown", "plain"], "description": "How to read the text. Default markdown." }
    })
}

fn with_common(mut props: Value) -> Value {
    if let (Some(p), Some(c)) = (props.as_object_mut(), common_props().as_object()) {
        p.extend(c.clone());
    }
    props
}

pub fn tools() -> Value {
    json!([
        {
            "name": "score",
            "title": "Score prose",
            "description": copy::TOOL_SCORE,
            "inputSchema": {
                "type": "object",
                "properties": with_common(json!({ "text": { "type": "string", "description": "The text to check." } })),
                "required": ["text"]
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "gate",
            "title": "Gate prose",
            "description": copy::TOOL_GATE,
            "inputSchema": {
                "type": "object",
                "properties": with_common(json!({
                    "text": { "type": "string", "description": "The text to check." },
                    "max": { "type": "number", "minimum": 0, "maximum": 1, "default": 0.4, "description": "Highest document score that still passes." }
                })),
                "required": ["text"]
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "rerank",
            "title": "Rank drafts",
            "description": copy::TOOL_RERANK,
            "inputSchema": {
                "type": "object",
                "properties": with_common(json!({
                    "candidates": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 32,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "text": { "type": "string" },
                                "quality": { "type": "number", "minimum": 0, "maximum": 1, "description": "Your own quality score for this draft." }
                            },
                            "required": ["text"]
                        }
                    },
                    "quality_weight": { "type": "number", "minimum": 0, "maximum": 1, "default": 0, "description": "Weight of the quality scores in the ranking." },
                    "min_quality": { "type": "number", "minimum": 0, "maximum": 1, "description": "Drafts below this quality rank last." }
                })),
                "required": ["candidates"]
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true, "openWorldHint": false }
        }
    ])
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
struct ScoreArgs {
    text: String,
    #[serde(flatten)]
    c: Common,
}

#[derive(Deserialize)]
struct GateArgs {
    text: String,
    #[serde(default)]
    max: Option<f32>,
    #[serde(flatten)]
    c: Common,
}

#[derive(Deserialize)]
struct RerankArgs {
    candidates: Vec<Candidate>,
    #[serde(default)]
    quality_weight: f32,
    #[serde(default)]
    min_quality: Option<f32>,
    #[serde(flatten)]
    c: Common,
}

/// The result of a tool call: structured JSON plus the same JSON as text.
fn tool_result(v: Result<Value, String>) -> Value {
    match v {
        Ok(v) => json!({
            "content": [{ "type": "text", "text": serde_json::to_string(&v).unwrap_or_default() }],
            "structuredContent": v,
            "isError": false
        }),
        Err(m) => json!({ "content": [{ "type": "text", "text": m }], "isError": true }),
    }
}

fn call_tool(engine: &Engine, name: &str, args: Value) -> Value {
    fn parse<T: for<'de> Deserialize<'de>>(args: Value) -> Result<T, String> {
        serde_json::from_value(args).map_err(|e| format!("bad arguments: {e}"))
    }
    fn core(e: Error) -> String {
        e.to_string()
    }
    let out = match name {
        "score" => parse::<ScoreArgs>(args)
            .and_then(|a| engine.score(&a.text, &a.c.options()).map_err(core))
            .map(|r| serde_json::to_value(r).unwrap_or_default()),
        "gate" => parse::<GateArgs>(args)
            .and_then(|a| engine.gate(&a.text, a.max.unwrap_or(0.4), &a.c.options()).map_err(core))
            .map(|r| serde_json::to_value(r).unwrap_or_default()),
        "rerank" => parse::<RerankArgs>(args)
            .and_then(|a| {
                if a.candidates.len() > 32 {
                    return Err("at most 32 candidates per call".into());
                }
                engine.rerank(&a.candidates, a.quality_weight, a.min_quality, &a.c.options()).map_err(core)
            })
            .map(|r| serde_json::to_value(r).unwrap_or_default()),
        other => Err(format!("unknown tool `{other}`")),
    };
    tool_result(out)
}

/// Handle one JSON-RPC message. None for notifications.
pub fn handle(engine: &Engine, msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or(Value::Null);
    let id = id?;
    let result = match method {
        "initialize" => {
            let asked = params.get("protocolVersion").and_then(Value::as_str).unwrap_or("");
            let version = if PROTOCOL_VERSIONS.contains(&asked) { asked } else { PROTOCOL_VERSIONS[0] };
            Ok(json!({
                "protocolVersion": version,
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": { "name": "bloat-clearing", "title": "bloat-clearing", "version": env!("CARGO_PKG_VERSION") },
                "instructions": copy::MCP_INSTRUCTIONS
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tools() })),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            Ok(call_tool(engine, name, args))
        }
        _ => Err(json!({ "code": -32601, "message": format!("method not found: {method}") })),
    };
    Some(match result {
        Ok(r) => json!({ "jsonrpc": "2.0", "id": id, "result": r }),
        Err(e) => json!({ "jsonrpc": "2.0", "id": id, "error": e }),
    })
}

pub fn run(engine: Engine) -> anyhow::Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(Value::Array(batch)) => {
                let replies: Vec<Value> = batch.iter().filter_map(|m| handle(&engine, m)).collect();
                (!replies.is_empty()).then_some(Value::Array(replies))
            }
            Ok(msg) => handle(&engine, &msg),
            Err(e) => Some(
                json!({ "jsonrpc": "2.0", "id": null, "error": { "code": -32700, "message": format!("parse error: {e}") } }),
            ),
        };
        if let Some(r) = reply {
            serde_json::to_writer(&mut stdout, &r)?;
            stdout.write_all(b"\n")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloat_clearing_core::Calibration;
    use bloat_clearing_core::features::Analyzer;

    fn engine() -> Engine {
        Engine::new(Analyzer::new().unwrap(), None, Calibration::placeholder())
    }

    #[test]
    fn handshake_and_call() {
        let e = engine();
        let init = handle(&e, &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}})).unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
        assert!(handle(&e, &json!({"jsonrpc":"2.0","method":"notifications/initialized"})).is_none());
        let list = handle(&e, &json!({"jsonrpc":"2.0","id":2,"method":"tools/list"})).unwrap();
        let names: Vec<&str> =
            list["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["score", "gate", "rerank"]);
        let call = handle(&e, &json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"score","arguments":{"text":"We delve into the realm of synergy.","lang":"en"}}})).unwrap();
        let sc = &call["result"]["structuredContent"];
        assert_eq!(call["result"]["isError"], false);
        assert!(sc["spans"].as_array().unwrap().len() == 1);
        assert_eq!(sc["model"]["name"], "none");
    }

    #[test]
    fn errors() {
        let e = engine();
        let r = handle(&e, &json!({"jsonrpc":"2.0","id":1,"method":"nope"})).unwrap();
        assert_eq!(r["error"]["code"], -32601);
        let r =
            handle(&e, &json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"score","arguments":{}}}))
                .unwrap();
        assert_eq!(r["result"]["isError"], true);
    }
}
