# /// script
# requires-python = ">=3.10"
# dependencies = ["onnxruntime>=1.20", "tokenizers>=0.20", "numpy"]
# ///
"""Reference logits for the parity test.

Stage 1 (placeholder): runs the same ONNX file through onnxruntime in Python, so the
Rust path (ort + tokenizers) can be checked against an independent runtime.
Slice 3 swaps this for PyTorch logits of the trained mmBERT model and a second
file for the Q8_0 path.

Usage: uv run parity/make_reference.py <model_dir> > parity/reference.jsonl
"""

import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

POSITIVE = {"ai", "machine", "generated", "fake", "llm", "label_1"}


def main() -> None:
    model_dir = Path(sys.argv[1])
    texts_path = Path(__file__).with_name("reference_texts.jsonl")
    manifest = tomllib.loads((model_dir / "model.toml").read_text())
    onnx_rel = manifest["onnx"]
    level = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[manifest.get("optimization", "basic")]
    config = json.loads((model_dir / "config.json").read_text())
    positive = next(int(i) for i, name in config["id2label"].items() if name.lower() in POSITIVE)

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(512)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = level
    sess = ort.InferenceSession(str(model_dir / onnx_rel), opts, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]

    for line in texts_path.read_text().splitlines():
        row = json.loads(line)
        enc = tok.encode(row["text"])
        ids = np.array([enc.ids], dtype=np.int64)
        feeds = {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "token_type_ids": np.zeros_like(ids),
        }
        logits = sess.run(None, {n: feeds[n] for n in names})[0][0].astype(np.float64)
        others = np.delete(logits, positive)
        m = logits.max()
        log_odds = (logits[positive] - m) - np.log(np.exp(others - m).sum())
        print(json.dumps({"id": row["id"], "text": row["text"], "logit": float(log_odds)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
