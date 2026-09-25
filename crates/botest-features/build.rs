//! Embeds every rules/<lang>/*.toml file so the library works without a rules directory on disk.

use std::{env, fs, path::Path};

fn main() {
    let rules = Path::new("rules");
    println!("cargo:rerun-if-changed=rules");
    let mut entries = Vec::new();
    let mut langs: Vec<_> = fs::read_dir(rules).expect("rules dir").flatten().filter(|e| e.path().is_dir()).collect();
    langs.sort_by_key(|e| e.file_name());
    for lang in langs {
        let lang_name = lang.file_name().to_string_lossy().into_owned();
        let mut files: Vec<_> = fs::read_dir(lang.path())
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "toml"))
            .collect();
        files.sort_by_key(|e| e.file_name());
        for f in files {
            println!("cargo:rerun-if-changed={}", f.path().display());
            let abs = fs::canonicalize(f.path()).unwrap();
            entries.push(format!(
                "({:?}, {:?}, include_str!({:?})),",
                lang_name,
                f.file_name().to_string_lossy(),
                abs.display().to_string()
            ));
        }
    }
    let out = Path::new(&env::var("OUT_DIR").unwrap()).join("embedded_rules.rs");
    fs::write(out, format!("pub static EMBEDDED: &[(&str, &str, &str)] = &[\n{}\n];\n", entries.join("\n"))).unwrap();
}
