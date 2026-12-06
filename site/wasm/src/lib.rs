//! botest in the browser: the same engine as the app and the CLI, compiled to
//! WebAssembly. The page fetches the model files once (from the pinned Hugging Face
//! revision, cached by the browser) and hands them over as bytes; the text never leaves
//! the tab.

use botest_core::candle::{CandleScorer, ModelFiles, Precision};
use botest_core::features::Analyzer;
use botest_core::{Calibration, Engine, Options};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Detector {
    engine: Engine,
}

#[wasm_bindgen]
impl Detector {
    /// Build the detector from the model directory's files.
    #[wasm_bindgen(constructor)]
    pub fn new(
        model_toml: String,
        config: String,
        head: String,
        calibration: String,
        tokenizer: Vec<u8>,
        weights: Vec<u8>,
    ) -> Result<Detector, JsError> {
        console_error_panic_hook::set_once();
        let files = ModelFiles { model_toml, config, head, tokenizer };
        let scorer =
            CandleScorer::from_bytes(&files, weights, Precision::F32).map_err(|e| JsError::new(&format!("{e:#}")))?;
        let calibration = Calibration::from_json(&calibration).map_err(|e| JsError::new(&format!("{e:#}")))?;
        let analyzer = Analyzer::new().map_err(|e| JsError::new(&format!("{e:#}")))?;
        Ok(Detector { engine: Engine::new(analyzer, Some(Box::new(scorer)), calibration) })
    }

    /// Score a text; the report as JSON, the same shape `botest score` prints.
    pub fn score(&self, text: &str) -> Result<String, JsError> {
        let report = self.engine.score(text, &Options::default()).map_err(|e| JsError::new(&e.to_string()))?;
        serde_json::to_string(&report).map_err(|e| JsError::new(&e.to_string()))
    }
}
