# /// script
# requires-python = ">=3.11"
# dependencies = ["onnxruntime>=1.20", "tokenizers>=0.20", "numpy"]
# ///
"""Measures how far the int8 placeholder's logits drift from the fp32 export of the
same model, per ONNX Runtime optimisation level. Downloads the fp32 file (about
500 MB) on first run into the model directory.

Usage: uv run parity/quant_drift.py <model_dir>
"""

import json
import sys
import tomllib
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

LEVELS = {
    "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def session(path: Path, level) -> ort.InferenceSession:
    o = ort.SessionOptions()
    o.graph_optimization_level = level
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def main() -> None:
    d = Path(sys.argv[1])
    m = tomllib.loads((d / "model.toml").read_text())
    fp32 = d / "onnx" / "model_fp32.onnx"
    if not fp32.exists():
        url = f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/onnx/model.onnx"
        urllib.request.urlretrieve(url, fp32)
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    tok.enable_truncation(512)
    texts = [json.loads(l)["text"] for l in Path(__file__).with_name("reference_texts.jsonl").read_text().splitlines()]
    ref = session(fp32, LEVELS["all"])
    int8 = {k: session(d / m["onnx"], v) for k, v in LEVELS.items()}
    errs = {k: [] for k in int8}
    for t in texts:
        ids = np.array([tok.encode(t).ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        r = ref.run(None, feed)[0][0]
        for k, s in int8.items():
            o = s.run(None, feed)[0][0]
            errs[k].append(abs((o[1] - o[0]) - (r[1] - r[0])))
    print(f"mean abs log-odds error, int8 vs fp32, {len(texts)} texts, onnxruntime {ort.__version__}")
    for k, v in errs.items():
        print(f"  {k:9s} {np.mean(v):.3f}")


if __name__ == "__main__":
    main()
