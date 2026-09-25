//! Locating and fetching the model files.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};

pub const PLACEHOLDER_MANIFEST: &str = include_str!("../models/placeholder.toml");

#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub name: String,
    pub repo: String,
    pub revision: String,
    pub files: Vec<File>,
}

#[derive(Debug, Deserialize)]
pub struct File {
    pub path: String,
    pub sha256: String,
}

pub fn placeholder() -> Manifest {
    toml::from_str(PLACEHOLDER_MANIFEST).expect("embedded manifest parses")
}

fn cache_root() -> PathBuf {
    if let Some(d) = std::env::var_os("XDG_CACHE_HOME").filter(|d| !d.is_empty()) {
        return PathBuf::from(d).join("botest");
    }
    if let Some(d) = std::env::var_os("LOCALAPPDATA").filter(|d| !d.is_empty()) {
        return PathBuf::from(d).join("botest");
    }
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("botest")
}

/// Where the model lives: an explicit path, else `models/default` in the cache when it
/// exists, else the placeholder's own directory. A trained model is installed by
/// pointing `models/default` at it, so the commands stay short.
pub fn resolve_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    let models = cache_root().join("models");
    let default = models.join("default");
    if default.join("model.toml").exists() {
        return default;
    }
    models.join(placeholder().name)
}

fn sha256_file(path: &Path) -> anyhow::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Check every pinned file against its hash. Returns the paths that are missing or differ.
pub fn verify(dir: &Path, m: &Manifest) -> Vec<String> {
    m.files
        .iter()
        .filter(|f| sha256_file(&dir.join(&f.path)).map(|h| h != f.sha256).unwrap_or(true))
        .map(|f| f.path.clone())
        .collect()
}

/// Download every file that is missing or differs from its pinned hash, then write `model.toml`.
pub fn fetch(dir: &Path, quiet: bool) -> anyhow::Result<()> {
    let m = placeholder();
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let base = std::env::var("BOTEST_HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    for f in &m.files {
        let dest = dir.join(&f.path);
        if sha256_file(&dest).map(|h| h == f.sha256).unwrap_or(false) {
            if !quiet {
                eprintln!("ok      {}", f.path);
            }
            continue;
        }
        let url = format!("{base}/{}/resolve/{}/{}", m.repo, m.revision, f.path);
        if !quiet {
            eprintln!("fetch   {}", f.path);
        }
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = dest.with_extension("part");
        let mut resp = ureq::get(&url).call().with_context(|| format!("GET {url}"))?;
        let mut reader = resp.body_mut().with_config().limit(u64::MAX).reader();
        let mut out = std::fs::File::create(&tmp)?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            out.write_all(&buf[..n])?;
        }
        out.flush()?;
        let got = hex(&h.finalize());
        if got != f.sha256 {
            let _ = std::fs::remove_file(&tmp);
            bail!("{}: sha256 {got} does not match pinned {}", f.path, f.sha256);
        }
        std::fs::rename(&tmp, &dest)?;
    }
    std::fs::write(dir.join("model.toml"), PLACEHOLDER_MANIFEST)?;
    if !quiet {
        eprintln!("model ready in {}", dir.display());
    }
    Ok(())
}
