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
    # What the exported manifest claims the model covers. A language missing from this
    # list is skipped at inference and scored by the rule layer alone, which looks
    # exactly like a model that learned nothing: round 8 reported chance-level AUROC in
    # five languages for a whole evening because of this default.
    #
    # Empty by default, which makes export.py derive the list from the calibration it
    # just fitted, so the two cannot disagree. The old default of "en,de" wrote a
    # two-language manifest for every thirteen-language round from 8 to 11 and was
    # hand-patched each time. Deleting the stale duplicate of the training package in
    # round 11 fixed the other copy of this bug and left this one, which is why the
    # round 11 manifest still came out wrong after that cleanup.
    ap.add_argument("--languages", default="")
    ap.add_argument("--ship-langs", default="de,en,es,fr,it,nl,pl,pt,tr",
                    help="languages to fit and therefore to ship; everything else is refused by the CLI")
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
        subprocess.run([*py, "botest_training.train", "--data", data, "--out", str(out / "ckpt"), "--base", args.base,
                        *args.train_args.split()], check=True, env=env)
        # The ship list, and it is load-bearing twice over. calibrate.py marks every
        # language it fits as calibrated, and the CLI refuses exactly the languages that
        # are NOT calibrated - so fitting all thirteen made the product score Japanese,
        # Chinese, Russian and Indonesian while LIMITATIONS.md said it refused them.
        # Those four are measured below the bar (ja 0.909, zh 0.864, ru 0.792 against
        # 0.93) and are not shipped. A language joins this list by passing the gate.
        subprocess.run([*py, "botest_training.calibrate", "--ckpt", str(out / "ckpt"), "--data", data,
                        "--langs", args.ship_langs,
                        "--out", str(out / "calibration.json"), "--version", f"v1-{args.round}"], check=True, env=env)
        api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=str(out),
                          path_in_repo=f"runs/v1/{args.round}")
        print("CKPT UPLOADED", flush=True)
        export = [*py, "botest_training.export", "--base", args.base, "--from-checkpoint", str(out / "ckpt"),
                  "--out", str(out / "model"), "--name", f"mmbert-botest-v1-{args.round}",
                  "--calibration", str(out / "calibration.json")]
        # Only when asked for. Passing an empty string would override the exporter's
        # derive-from-calibration path with nothing and bring the whole bug back.
        if args.languages:
            export += ["--languages", args.languages]
        subprocess.run(export, check=True, env=env)
        (out / "model" / "calibration.json").write_bytes((out / "calibration.json").read_bytes())
        # Upload the checkpoint and calibration before anything else can fail. Round 12
        # lost 7.6 hours of GPU because every upload sat behind an export that raised:
        # the weights were on disk, fitted and finished, and the disk went away with the
        # job. The training result is uploaded as soon as it exists, not as a reward for
        # the rest of the pipeline working.
        api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=str(out), path_in_repo=f"runs/v1/{args.round}")
    else:
        n = int(args.round[1:]) + 1
        prev = work / "runs" / "v1" / args.round
        (run / "mine").mkdir(parents=True, exist_ok=True)
        for src in args.mine_sources.split(","):
            subprocess.run([*py, "botest_training.mine", "--ckpt", str(prev / "ckpt"), "--calibration",
                            str(prev / "calibration.json"), "--source", src, "--limit", str(args.mine_limit), "--seed", str(n),
                            "--out", str(run / "mine" / f"round{n}_{src}.jsonl")], check=True, env=env)
        api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=str(run / "mine"), path_in_repo="runs/v1/mine")
    print("STAGE DONE", flush=True)


if __name__ == "__main__":
    main()
