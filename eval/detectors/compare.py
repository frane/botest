# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "transformers>=4.48", "numpy>=1.26", "onnxruntime>=1.20", "tokenizers>=0.20", "sentencepiece>=0.2"]
# ///
"""Open detectors on our frozen held-out set and our splice fixtures.

The question: is our sentence-level localisation actually better than a document
classifier run once per sentence, which is how the per-sentence tools built on these
weights work? Same data, same metrics as eval/HELDOUT.md.

Detectors, named by method and Hugging Face path (no product names):
  deberta-v3-large detector   desklib/ai-text-detector-v1.01, MIT
  roberta-base int8 ONNX      onnx-community/tmr-ai-text-detector-ONNX, MIT (our old placeholder)
  binoculars                  zero-shot perplexity ratio, Qwen2.5-1.5B pair

    uv run eval/detectors/compare.py --detector deberta --out scores_deberta.jsonl
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
HELDOUT = REPO / "training/runs/v1/heldout/test.jsonl"
SPLICE = REPO / "fixtures/splice/en.jsonl"
SENT = re.compile(r"(?<=[.!?])\s+")


class MeanPoolDetector(nn.Module):
    """The published architecture: encoder, mean pooling over the mask, linear head."""

    def __init__(self, path: str):
        super().__init__()
        cfg = AutoConfig.from_pretrained(path)
        self.model = AutoModel.from_config(cfg)
        self.classifier = nn.Linear(cfg.hidden_size, 1)
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download

        sd = load_file(hf_hub_download(path, "model.safetensors"))
        self.load_state_dict({k: v for k, v in sd.items()}, strict=False)

    @torch.no_grad()
    def forward(self, ids, mask):
        h = self.model(ids, attention_mask=mask)[0]
        m = mask.unsqueeze(-1).expand(h.size()).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return self.classifier(pooled).squeeze(-1)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def deberta_scorer(path: str, max_len: int):
    dev = device()
    tok = AutoTokenizer.from_pretrained(path)
    m = MeanPoolDetector(path).to(dev).eval()

    def score(texts: list[str]) -> list[float]:
        out = []
        for t in texts:
            enc = tok(t, return_tensors="pt", truncation=True, max_length=max_len)
            out.append(float(m(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))[0]))
        return out

    return score


def onnx_scorer(model_dir: Path, max_len: int):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.enable_truncation(max_len)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = ort.InferenceSession(str(model_dir / "onnx/model_int8.onnx"), opts, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]

    def score(texts: list[str]) -> list[float]:
        out = []
        for t in texts:
            ids = np.array([tok.encode(t).ids], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
            logits = sess.run(None, {n: feed[n] for n in names})[0][0]
            out.append(float(logits[1] - logits[0]))
        return out

    return score


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    a = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i = 0.0, 0
    while i < len(a):
        j = i
        while j < len(a) and a[j][0] == a[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank += sum(1 for k in range(i, j) if a[k][1]) * avg
        i = j
    return (rank - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=["deberta", "onnx"], required=True)
    ap.add_argument("--deberta-path", default="desklib/ai-text-detector-v1.01")
    ap.add_argument("--onnx-dir", default=str(Path.home() / ".cache/botest/models/placeholder-roberta-int8"))
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="documents per label, 0 for all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    score = deberta_scorer(args.deberta_path, args.max_len) if args.detector == "deberta" else onnx_scorer(Path(args.onnx_dir), args.max_len)

    rows = [json.loads(l) for l in HELDOUT.read_text().splitlines() if l.strip()]
    if args.limit:
        keep: dict[tuple, int] = {}
        sel = []
        for r in rows:
            k = (r["label"], r["domain"])
            if keep.get(k, 0) < args.limit:
                keep[k] = keep.get(k, 0) + 1
                sel.append(r)
        rows = sel
    print(f"scoring {len(rows)} held-out documents", flush=True)
    doc_scores = score([r["text"] for r in rows])

    splice = [json.loads(l) for l in SPLICE.read_text().splitlines() if l.strip()]
    print(f"scoring {len(splice)} spliced documents, sentence by sentence", flush=True)
    splice_out = []
    for r in splice:
        sents, pos = [], 0
        for piece in SENT.split(r["text"]):
            a = r["text"].find(piece, pos)
            b = a + len(piece)
            pos = b
            sents.append((a, b, piece))
        vals = score([p for _, _, p in sents])
        splice_out.append({"id": r["id"], "direction": r["direction"],
                           "sentences": [{"start": a, "end": b, "score": v} for (a, b, _), v in zip(sents, vals)],
                           "ai_spans": r["ai_spans"], "inserted_spans": r["inserted_spans"]})

    Path(args.out).write_text(json.dumps({
        "detector": args.detector,
        "path": args.deberta_path if args.detector == "deberta" else args.onnx_dir,
        "documents": [{"id": r["id"], "label": r["label"], "domain": r["domain"], "score": s} for r, s in zip(rows, doc_scores)],
        "splice": splice_out,
    }, indent=1))
    gen = [s for r, s in zip(rows, doc_scores) if r["label"] == "ai"]
    hum = [s for r, s in zip(rows, doc_scores) if r["label"] == "human"]
    print(f"document AUROC on held-out: {auroc(gen, hum):.3f} ({len(gen)} generated, {len(hum)} human)")


if __name__ == "__main__":
    main()
