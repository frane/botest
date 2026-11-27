//! The download path, exercised against a loopback server.
//!
//! `botest model fetch` is the one command a stranger runs before anything else works,
//! and it is the one command that cannot be tested by running it: the real endpoint is a
//! hosting site, and until the weights are published there is nothing there. So these
//! tests stand a server on 127.0.0.1 serving the same URL layout the real one does
//! (`/{repo}/resolve/{revision}/{path}`), hand that address to `fetch_with`, and check
//! the three things that matter: a cold cache ends up complete, a wrong byte is refused
//! rather than installed, and a second run downloads nothing.
//!
//! The endpoint is an argument rather than the `BOTEST_HF_ENDPOINT` environment variable
//! these tests first used, because an environment variable is process-global and cargo
//! runs tests in threads: all three raced to set it, and the one that expected a 404
//! reached another test's server, found the files it wanted, and passed its download
//! while proving nothing.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest, Sha256};

const REV: &str = "0123456789abcdef0123456789abcdef01234567";

fn sha256(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

struct Served {
    addr: SocketAddr,
    hits: Arc<AtomicUsize>,
}

/// A server that answers the file layout the real endpoint uses, from an in-memory map.
/// It counts requests, which is how "the second run downloads nothing" is checked.
fn serve(files: Vec<(String, Vec<u8>)>) -> Served {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut line = String::new();
            if BufReader::new(&stream).read_line(&mut line).is_err() {
                continue;
            }
            let path = line.split_whitespace().nth(1).unwrap_or("/").to_string();
            counter.fetch_add(1, Ordering::SeqCst);
            match files.iter().find(|(p, _)| path == format!("/{REPO}/resolve/{REV}/{p}")) {
                Some((_, body)) => {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/octet-stream\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(body);
                }
                None => {
                    let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                }
            }
            let _ = stream.flush();
        }
    });
    Served { addr, hits }
}

const REPO: &str = "example/weights";

/// The manifest the binary ships is deliberately unpublished, so these tests write their
/// own with the same shape: the same keys the scorer reads, and a `[[files]]` entry per
/// payload file.
fn manifest_for(files: &[(String, Vec<u8>)], addr: SocketAddr) -> (String, SocketAddr) {
    let mut body = format!(
        "name = \"botest-test\"\nrepo = \"{REPO}\"\nrevision = \"{REV}\"\n\
         format = \"candle-modernbert-token\"\nquant = \"fp16\"\n\
         languages = [\"de\", \"en\"]\nweights = \"model.safetensors\"\ntrained = true\n"
    );
    for (p, bytes) in files {
        body.push_str(&format!("\n[[files]]\npath = \"{p}\"\nsha256 = \"{}\"\n", sha256(bytes)));
    }
    (body, addr)
}

fn payload() -> Vec<(String, Vec<u8>)> {
    vec![
        ("config.json".into(), br#"{"hidden_size":384}"#.to_vec()),
        ("head.json".into(), br#"{"outputs":4}"#.to_vec()),
        // Big enough to cross the read buffer more than once would be slow here; the
        // streaming loop is the same code for 19 bytes and for 281 MB.
        ("model.safetensors".into(), vec![7u8; 3 << 20]),
        ("nested/tokenizer.json".into(), br#"{"model":{}}"#.to_vec()),
    ]
}

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("botest-fetch-{}-{}-{name}", std::process::id(), line!()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn endpoint(addr: SocketAddr) -> String {
    format!("http://{addr}")
}

fn read(dir: &Path, p: &str) -> Vec<u8> {
    let mut v = Vec::new();
    std::fs::File::open(dir.join(p)).unwrap().read_to_end(&mut v).unwrap();
    v
}

#[test]
fn a_cold_cache_ends_up_complete_and_verified() {
    let files = payload();
    let srv = serve(files.clone());
    let (body, _) = manifest_for(&files, srv.addr);
    let m = botest::model::parse(&body).unwrap();
    let dir = temp("cold");

    botest::model::fetch_with(&dir, &m, &body, &endpoint(srv.addr), true).expect("cold fetch");

    // Every pinned file is there, byte for byte, including one in a subdirectory: the
    // real manifest has `onnx/...`-shaped paths and a fetch that cannot create a parent
    // directory fails on the last file after downloading everything else.
    for (p, bytes) in &files {
        assert_eq!(&read(&dir, p), bytes, "{p}");
    }
    assert!(botest::model::verify(&dir, &m).is_empty());
    // The manifest is written into the directory, because it is what the scorer loads.
    assert_eq!(std::fs::read_to_string(dir.join("model.toml")).unwrap(), body);
    assert!(!dir.join("model.safetensors.part").exists(), "a .part file was left behind");

    // A second run hashes what is there and asks for nothing.
    let before = srv.hits.load(Ordering::SeqCst);
    botest::model::fetch_with(&dir, &m, &body, &endpoint(srv.addr), true).unwrap();
    assert_eq!(srv.hits.load(Ordering::SeqCst), before, "the second run re-downloaded");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_file_that_does_not_match_its_hash_is_refused_and_not_installed() {
    let mut files = payload();
    let srv = serve(files.clone());
    // The manifest pins a different byte string from the one the server will send. This
    // is the shape of a tampered or truncated download, and the only defence a user has
    // against a mirror that serves something else.
    files[0].1 = b"{}".to_vec();
    let (body, _) = manifest_for(&files, srv.addr);
    let m = botest::model::parse(&body).unwrap();
    let dir = temp("bad");

    let e = botest::model::fetch_with(&dir, &m, &body, &endpoint(srv.addr), true).expect_err("a wrong hash must fail");
    let msg = e.to_string();
    assert!(msg.contains("sha256"), "{msg}");
    assert!(msg.contains("config.json"), "{msg}");
    // Nothing partial is left where the scorer would find it.
    assert!(!dir.join("config.json").exists());
    assert!(!dir.join("config.part").exists());
    assert!(!dir.join("model.toml").exists(), "an incomplete fetch must not look complete");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_missing_file_fails_loudly_rather_than_writing_an_empty_one() {
    let files = payload();
    // Serve nothing: every request 404s.
    let srv = serve(vec![]);
    let (body, _) = manifest_for(&files, srv.addr);
    let m = botest::model::parse(&body).unwrap();
    let dir = temp("missing");

    let e = botest::model::fetch_with(&dir, &m, &body, &endpoint(srv.addr), true).expect_err("404 must fail");
    let msg = e.to_string();
    // A 404 here means the manifest pins a revision the repository does not have, which
    // is a stale build rather than a network problem, and the message has to say so.
    assert!(msg.contains("404"), "{msg}");
    assert!(msg.contains(REPO) && msg.contains(REV), "{msg}");
    assert!(!dir.join("model.toml").exists());

    let _ = std::fs::remove_dir_all(&dir);
}
