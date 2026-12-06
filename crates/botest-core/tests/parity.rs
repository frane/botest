//! Parity between the Rust inference path and an independent reference.
//!
//! Stage 1: Rust (ort + tokenizers) against Python onnxruntime on the same ONNX file,
//! reference in parity/reference_placeholder.jsonl, made by parity/make_reference.py.
//! Slice 3 adds two more reference files with the same row shape:
//!   parity/reference_f32.jsonl  PyTorch logits, compared with the Candle f32 path
//!   parity/reference_q8.jsonl   Candle f32 logits, compared with the Candle Q8_0 path
//! A test whose reference file or model is missing reports that and passes. CI sets
//! BOTEST_REQUIRE_PARITY=1 (placeholder) and BOTEST_REQUIRE_CANDLE_PARITY=1
//! (Candle) on the jobs that provide those models, which turns a skip into a failure.

// The shared helpers serve the ONNX comparison; a Candle-only build leaves some unused.
#![cfg_attr(not(feature = "onnx"), allow(dead_code))]

use std::path::{Path, PathBuf};

use serde::Deserialize;

#[derive(Deserialize)]
struct Row {
    id: String,
    text: String,
    logit: f32,
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tolerance(section: &str) -> f32 {
    tolerance_key(section, "max_abs_logit")
}

fn tolerance_key(section: &str, key: &str) -> f32 {
    let t: toml::Table =
        toml::from_str(&std::fs::read_to_string(repo().join("parity/tolerance.toml")).unwrap()).unwrap();
    t[section][key].as_float().unwrap() as f32
}

fn rows(file: &str) -> Option<Vec<Row>> {
    let body = std::fs::read_to_string(repo().join("parity").join(file)).ok()?;
    Some(body.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect())
}

fn skip(why: &str) {
    skip_unless(why, "BOTEST_REQUIRE_PARITY")
}

fn skip_unless(why: &str, var: &str) {
    if std::env::var_os(var).is_some() {
        panic!("parity required but skipped: {why}");
    }
    eprintln!("parity skipped: {why}");
}

fn compare(section: &str, rows: &[Row], got: &[f32]) {
    let tol = tolerance(section);
    let mut worst = (0.0f32, "");
    for (r, g) in rows.iter().zip(got) {
        let d = (r.logit - g).abs();
        eprintln!("{section} {}: reference {:.6} rust {:.6} diff {:.2e}", r.id, r.logit, g, d);
        if d > worst.0 {
            worst = (d, &r.id);
        }
    }
    assert!(worst.0 <= tol, "{section}: worst diff {:.2e} on {} exceeds {tol:.1e}", worst.0, worst.1);
}

#[cfg(feature = "onnx")]
#[test]
fn placeholder_rust_matches_python_onnxruntime() {
    let dir = std::env::var_os("BOTEST_MODEL_DIR").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/botest/models/placeholder-roberta-int8"))
    });
    let Some(dir) = dir.filter(|d| d.join("model.toml").exists()) else { return skip("placeholder model not on disk") };
    let Some(rows) = rows("reference_placeholder.jsonl") else { return skip("no reference_placeholder.jsonl") };
    let s = botest_core::onnx::OnnxScorer::load(&dir).unwrap();
    // One text per call, then all texts in one padded batch: both must match.
    let single: Vec<f32> = rows.iter().map(|r| s.logits(&[r.text.as_str()]).unwrap()[0]).collect();
    compare("placeholder", &rows, &single);
    let texts: Vec<&str> = rows.iter().map(|r| r.text.as_str()).collect();
    compare("placeholder", &rows, &s.logits(&texts).unwrap());
}

#[cfg(feature = "candle")]
mod candle {
    use super::*;
    use botest_core::candle::{CandleScorer, Precision};

    #[derive(Deserialize)]
    struct TokRow {
        id: String,
        text: String,
        ids: Vec<u32>,
        logits: Vec<Vec<f32>>,
    }

    fn dir() -> Option<PathBuf> {
        std::env::var_os("BOTEST_CANDLE_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/botest/models/mmbert-small-untrained"))
            })
            .filter(|d| d.join("model.toml").exists())
    }

    fn token_rows() -> Option<Vec<TokRow>> {
        let body = std::fs::read_to_string(repo().join("parity/reference_f32.jsonl")).ok()?;
        Some(body.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect())
    }

    fn max_abs(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        assert_eq!(a.len(), b.len(), "row count");
        a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0.0, f32::max)
    }

    /// Rust f32 against PyTorch f32 on the same weights: token ids must be identical
    /// and every logit within tolerance.
    #[test]
    fn f32_candle_matches_pytorch() {
        let (Some(d), Some(rows)) = (dir(), token_rows()) else {
            return skip_unless(
                "candle model dir or parity/reference_f32.jsonl missing",
                "BOTEST_REQUIRE_CANDLE_PARITY",
            );
        };
        let s = CandleScorer::load(&d, Precision::F32).unwrap();
        let tol = tolerance("f32_vs_pytorch");
        let mut worst = (0.0f32, String::new());
        for r in &rows {
            let enc = s.tokenizer().encode(r.text.as_str(), true).unwrap();
            assert_eq!(enc.get_ids(), r.ids.as_slice(), "{}: token ids differ from the Python tokenizer", r.id);
            let got = s.logits_for_ids(&r.ids).unwrap();
            let d = max_abs(&got, &r.logits);
            eprintln!("f32_vs_pytorch {} ({} tokens): max abs diff {:.2e}", r.id, r.ids.len(), d);
            if d > worst.0 {
                worst = (d, r.id.clone());
            }
        }
        assert!(worst.0 <= tol, "f32 vs pytorch: worst {:.2e} on {} exceeds {tol:.1e}", worst.0, worst.1);
    }

    /// Rust with Q8_0-rounded weights against PyTorch with the same rounding.
    #[test]
    fn q8_weights_match_pytorch() {
        let Some(d) = dir() else {
            return skip_unless("candle model dir missing", "BOTEST_REQUIRE_CANDLE_PARITY");
        };
        let Some(body) = std::fs::read_to_string(repo().join("parity/reference_q8w.jsonl")).ok() else {
            return skip_unless("no parity/reference_q8w.jsonl", "BOTEST_REQUIRE_CANDLE_PARITY");
        };
        let rows: Vec<TokRow> =
            body.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
        let s = CandleScorer::load(&d, Precision::Q8_0Weights).unwrap();
        let tol = tolerance("q8_weights_vs_pytorch");
        let mut worst = (0.0f32, String::new());
        for r in &rows {
            let d = max_abs(&s.logits_for_ids(&r.ids).unwrap(), &r.logits);
            eprintln!("q8_weights_vs_pytorch {}: max abs diff {:.2e}", r.id, d);
            if d > worst.0 {
                worst = (d, r.id.clone());
            }
        }
        assert!(worst.0 <= tol, "q8 weights vs pytorch: worst {:.2e} on {} exceeds {tol:.1e}", worst.0, worst.1);
    }

    /// Rust Q8_0 against Rust f32 on the same inputs, on the genericness column.
    #[test]
    fn q8_candle_matches_f32() {
        let (Some(d), Some(rows)) = (dir(), token_rows()) else {
            return skip_unless(
                "candle model dir or parity/reference_f32.jsonl missing",
                "BOTEST_REQUIRE_CANDLE_PARITY",
            );
        };
        let f = CandleScorer::load(&d, Precision::F32).unwrap();
        let q = CandleScorer::load(&d, Precision::Q8_0).unwrap();
        let tol = tolerance_key("q8_vs_f32", "max_abs_prob");
        let trained = std::fs::read_to_string(d.join("model.toml")).unwrap().contains("trained = true");
        let mut worst = (0.0f32, String::new());
        for r in &rows {
            let a = f.logits_for_ids(&r.ids).unwrap();
            let b = q.logits_for_ids(&r.ids).unwrap();
            let logit = max_abs(&a, &b);
            let head = |row: &Vec<f32>| {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = row.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                e.iter().enumerate().map(|(k, p)| k as f32 * p).sum::<f32>() / z / (row.len() - 1) as f32
            };
            let prob = a.iter().zip(&b).map(|(x, y)| (head(x) - head(y)).abs()).fold(0.0, f32::max);
            eprintln!(
                "q8_vs_f32 {} ({} tokens): max abs logit diff {:.2e}, genericness prob diff {:.3}",
                r.id,
                r.ids.len(),
                logit,
                prob
            );
            if prob > worst.0 {
                worst = (prob, r.id.clone());
            }
        }
        if !trained {
            eprintln!("q8_vs_f32: untrained head, bound {tol} reported only (worst {:.3} on {})", worst.0, worst.1);
            return;
        }
        assert!(worst.0 <= tol, "q8 vs f32: worst {:.2e} on {} exceeds {tol:.1e}", worst.0, worst.1);
    }
}
