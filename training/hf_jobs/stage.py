# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "torch>=2.5",
#   "transformers>=4.48",
#   "safetensors>=0.4",
#   "tokenizers>=0.20",
#   "numpy>=1.26",
#   "datasets>=3.0",
#   "scikit-learn>=1.5",
#   "tqdm>=4.66",
#   "pyyaml>=6",
#   "huggingface_hub>=0.30",
#   "openai>=1.50",
# ]
# ///
"""Run one pipeline stage on Hugging Face Jobs.

The work repo (a private HF dataset repo) holds `code/` (training/src and configs)
and the data a stage needs. The job downloads it, runs the stage, and uploads the
stage's outputs back under the same paths.

    hf jobs uv run training/hf_jobs/stage.py --flavor a100-large --secrets HF_TOKEN --timeout 4h \
        -- --repo fbandov/bloat-clearing-work --stage train --round r0 --data runs/v1/data_round0

Stages:
    train   train, calibrate and export one round; uploads runs/v1/<round>/{ckpt,model,calibration.json}
    mine    score human corpora with a round's checkpoint; uploads runs/v1/mine/round<N>*.jsonl
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def sh(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--stage", choices=["train", "mine"], required=True)
    ap.add_argument("--round", required=True, help="r0, r1, r2")
    ap.add_argument("--data", default=None, help="data dir inside the repo, for train")
    ap.add_argument("--base", default="jhu-clsp/mmBERT-small")
    ap.add_argument("--train-args", default="--epochs 2 --batch 32 --max-len 512")
    ap.add_argument("--mine-sources", default="wiki_en,federal_register,eurlex_en,eurlex_de,wiki_de")
    ap.add_argument("--mine-limit", type=int, default=20000)
    args = ap.parse_args()

    work = Path("/tmp/work")
    patterns = ["code/**"]
    if args.data:
        patterns.append(f"{args.data}/**")
    if args.stage == "mine":
        prev = f"runs/v1/{args.round}"
        patterns += [f"{prev}/ckpt/**", f"{prev}/calibration.json"]
    snapshot_download(args.repo, repo_type="dataset", local_dir=work, allow_patterns=patterns)
    os.chdir(work / "code")
    sys.path.insert(0, str(work / "code" / "src"))
    env = {**os.environ, "PYTHONPATH": str(work / "code" / "src")}
    py = [sys.executable, "-m"]
    api = HfApi()
    run = work / "code" / "runs" / "v1"

    if args.stage == "train":
        data = str(work / args.data)
        out = run / args.round
        subprocess.run([*py, "bloat_clearing_training.train", "--data", data, "--out", str(out / "ckpt"), "--base", args.base,
                        *args.train_args.split()], check=True, env=env)
        subprocess.run([*py, "bloat_clearing_training.calibrate", "--ckpt", str(out / "ckpt"), "--data", data,
                        "--out", str(out / "calibration.json"), "--version", f"v1-{args.round}"], check=True, env=env)
        subprocess.run([*py, "bloat_clearing_training.export", "--base", args.base, "--from-checkpoint", str(out / "ckpt"),
                        "--out", str(out / "model"), "--name", f"mmbert-bloat-v1-{args.round}"], check=True, env=env)
        (out / "model" / "calibration.json").write_bytes((out / "calibration.json").read_bytes())
        api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=str(out), path_in_repo=f"runs/v1/{args.round}")
    else:
        n = int(args.round[1:]) + 1
        prev = work / "runs" / "v1" / args.round
        (run / "mine").mkdir(parents=True, exist_ok=True)
        for src in args.mine_sources.split(","):
            subprocess.run([*py, "bloat_clearing_training.mine", "--ckpt", str(prev / "ckpt"), "--calibration",
                            str(prev / "calibration.json"), "--source", src, "--limit", str(args.mine_limit), "--seed", str(n),
                            "--out", str(run / "mine" / f"round{n}_{src}.jsonl")], check=True, env=env)
        api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=str(run / "mine"), path_in_repo="runs/v1/mine")
    print("STAGE DONE", flush=True)


if __name__ == "__main__":
    main()
