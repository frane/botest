"""Export an mmBERT token-classification model into the directory layout the Rust
Candle scorer loads:

    config.json        Hugging Face config (all dimensions are read from here)
    tokenizer.json     Hugging Face fast tokenizer
    model.safetensors  f32 weights of ModernBertForTokenClassification
    head.json          meaning of each output column
    model.toml         manifest: name, base revision, quant, languages

The head has four outputs per token: logits over the levels clean, light,
moderate and heavy. The genericness score is the expected level divided by 3
under the softmax of those logits.

    uv run python -m botest_training.export --base jhu-clsp/mmBERT-small --out DIR [--from-checkpoint CKPT]

Without --from-checkpoint the head is freshly initialised with a fixed seed. That
untrained model exists for parity tests only.
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file
from transformers import AutoModelForTokenClassification, AutoTokenizer

HEAD = {
    "outputs": 4,
    "levels": ["clean", "light", "moderate", "heavy"],
    "score": "expected_level",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="jhu-clsp/mmBERT-small")
    ap.add_argument("--revision", default=None, help="base model revision; default is the current main")
    ap.add_argument("--from-checkpoint", default=None, help="a trained checkpoint directory; default is an untrained head")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--languages", default="en,de")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trained", action="store_true", help="mark the manifest as trained (enables the Q8_0 tolerance gate)")
    args = ap.parse_args()

    revision = args.revision or HfApi().model_info(args.base).sha
    torch.manual_seed(args.seed)
    src = args.from_checkpoint or args.base
    model = AutoModelForTokenClassification.from_pretrained(
        src,
        revision=None if args.from_checkpoint else revision,
        num_labels=HEAD["outputs"],
        torch_dtype=torch.float32,
    )
    tok = AutoTokenizer.from_pretrained(args.base, revision=revision)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(state, out / "model.safetensors")
    model.config.to_json_file(out / "config.json")
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    (out / "head.json").write_text(json.dumps(HEAD, indent=2) + "\n")
    name = args.name or (Path(args.base).name + ("-trained" if args.from_checkpoint else "-untrained-head"))
    langs = ", ".join(f'"{l}"' for l in args.languages.split(","))
    (out / "model.toml").write_text(
        f'name = "{name}"\nrepo = "{args.base}"\nrevision = "{revision}"\nformat = "candle-modernbert-token"\n'
        f'quant = "q8_0"\nlanguages = [{langs}]\nweights = "model.safetensors"\n'
        f"trained = {'true' if args.trained or args.from_checkpoint else 'false'}\n"
        # Which layers may be quantised is measured per model, never assumed, with
        # parity test q8_candle_matches_f32 (bound 0.05 on the genericness probability):
        #   smoke head, Q8_0 everywhere            0.236
        #   round 5, head.dense + mlp.Wo in f32    0.032  pass
        #   round 6, the same list                 0.093  FAIL
        #   round 6, the whole feed-forward f32    0.045  pass, and 33% less CPU
        # Round 6 is more sensitive to rounding than round 5, and no single layer
        # carries it, so the feed-forward stays f32 as a block rather than by picking
        # the layers that happen to help on the parity texts.
        'f32_layers = ["head.dense", "mlp.Wo", "mlp.Wi"]\n'
    )
    print(f"exported {name} ({args.base} @ {revision[:12]}) to {out}")


if __name__ == "__main__":
    main()
