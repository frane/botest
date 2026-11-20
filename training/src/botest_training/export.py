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
import sys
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
    # No default. A manifest that claims fewer languages than the calibration fitted makes
    # the scorer skip the model for every other language and score them on the rule layer
    # alone, which is how round 8 read as a total failure (AUROC 0.536) until the manifest
    # was looked at. When this is not given it is derived from the calibration, so the two
    # cannot disagree.
    ap.add_argument("--languages", default="")
    # Where to read the fitted calibration when --languages is not given. It used to be
    # hardcoded to `out/calibration.json`, a file the caller was expected to have put
    # there already - and in the job runner the copy happened AFTER export, so the
    # derive-from-calibration path could never succeed. Round 12 trained for 7.6 hours,
    # fitted its calibration, then died here, and the weights went with the job's disk
    # because the upload is the step after this one. An explicit path, so the dependency
    # is visible in the command line instead of being an ordering accident.
    ap.add_argument("--calibration", default=None,
                    help="calibration JSON to take the language list from; default <out>/calibration.json")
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
    chosen = [l.strip() for l in args.languages.split(",") if l.strip()]
    if not chosen:
        cal_path = Path(args.calibration) if args.calibration else out / "calibration.json"
        if not cal_path.exists():
            raise SystemExit(f"no calibration at {cal_path}: pass --calibration or --languages")
        cal = json.loads(cal_path.read_text())
        chosen = sorted(k for k, v in cal.get("languages", {}).items() if v.get("calibrated"))
        if not chosen:
            raise SystemExit("no calibrated language in the calibration: refusing to write a manifest")
        print(f"languages taken from the calibration: {', '.join(chosen)}", file=sys.stderr)
    langs = ", ".join(f'"{l}"' for l in chosen)
    # `quant` is not a label, it is the instruction: both the shipped CLI and the
    # evaluator read this field to decide which kernels to load. Writing "q8_0" here
    # unconditionally claimed a precision no round had earned - the Q8_0 tolerance gate
    # is measured per model by parity/choose_f32_layers.sh and has never passed on a
    # trained round, so the weights that actually ship are f32. A fresh export says f32
    # and carries an empty exception list; the gate script is what may raise it, after
    # it has run and printed a number.
    #
    # What that script decides, from parity test q8_candle_matches_f32 (bound 0.05 on
    # the genericness probability):
    #   smoke head, Q8_0 everywhere            0.236
    #   round 5, head.dense + mlp.Wo in f32    0.032  pass
    #   round 6, the same list                 0.093  FAIL
    #   round 6, the whole feed-forward f32    0.045  pass, and 33% less CPU
    # Round 6 is more sensitive to rounding than round 5, and no single layer carries
    # it, so where Q8_0 is used at all the feed-forward stays f32 as a block rather
    # than by picking the layers that happen to help on the parity texts.
    (out / "model.toml").write_text(
        f'name = "{name}"\nrepo = "{args.base}"\nrevision = "{revision}"\nformat = "candle-modernbert-token"\n'
        f'quant = "f32"\nlanguages = [{langs}]\nweights = "model.safetensors"\n'
        f"trained = {'true' if args.trained or args.from_checkpoint else 'false'}\n"
        "# Measured per model by parity/choose_f32_layers.sh; empty until it has run.\n"
        "f32_layers = []\n"
    )
    print(f"exported {name} ({args.base} @ {revision[:12]}) to {out}")


if __name__ == "__main__":
    main()
