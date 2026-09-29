// The desktop application: the same core, the same page, no server.
//
// The CLI serves the page over HTTP and scores in the same process. Here the page is
// loaded from the bundle and scoring is a Tauri command, so nothing listens on a port
// and nothing leaves the machine. After the model is installed it needs no network.
//
// Everything with logic in it lives in lib.rs, which is testable without a window.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use botest_desktop::{ModelState, fetch_model as do_fetch, load, model_state as state, score as do_score};

#[tauri::command]
fn model_state() -> ModelState {
    state()
}

#[tauri::command(async)]
fn fetch_model() -> Result<(), String> {
    do_fetch()
}

#[tauri::command(async)]
fn score(text: String, lang: Option<String>) -> Result<serde_json::Value, String> {
    do_score(&text, lang.as_deref())
}

fn main() {
    // Warm the engine in the background so the first check is not the slow one.
    std::thread::spawn(|| {
        let _ = load();
    });
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![score, model_state, fetch_model])
        .run(tauri::generate_context!())
        .expect("run the application");
}
