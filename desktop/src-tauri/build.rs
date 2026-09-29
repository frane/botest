use std::path::Path;

fn main() {
    // One page, three deliveries: the desktop window shows the same file the CLI
    // serves. Copying it at build time rather than keeping a second copy means the two
    // cannot drift apart.
    let page = Path::new("../../crates/botest/assets/demo.html");
    let dist = Path::new("../dist/index.html");
    println!("cargo:rerun-if-changed=../../crates/botest/assets/demo.html");
    std::fs::create_dir_all(dist.parent().unwrap()).expect("dist directory");
    std::fs::copy(page, dist).expect("copy the page into dist");
    tauri_build::build()
}
