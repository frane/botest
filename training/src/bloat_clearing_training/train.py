"""Token-level training of the mmBERT level head.

Two losses:

    rlcd     the default. Adapted from Laya's RLCD loop (NandhaKishorM/laya,
             Apache-2.0): sample G Gaussian perturbations of the level logits,
             score each perturbed distribution with a strictly proper scoring rule
             (log score + spherical score - ranked probability score), and push the
             logits toward the better samples with an advantage-weighted policy
             gradient. A soft cross-entropy term keeps it anchored. Laya scores one
             decision per question; here every token is one "score" question over
             the four levels.
    ordinal  the fallback the spec names: soft cross-entropy plus ranked probability
             score directly, no sampling. Temperature scaling happens afterwards in
             calibrate.py for both.

    uv run python -m bloat_clearing_training.train --data runs/smoke/data --out runs/smoke/ckpt \
        --base jhu-clsp/mmBERT-small --max-steps 300
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .labels import LEVELS, token_targets


def device_auto() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TokenSet(Dataset):
    def __init__(self, path: Path, tok, max_len: int, balance: bool, seed: int, smooth: float = 0.1):
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if balance:
            # Equal weight per (lang, label) cell by oversampling the smaller cells.
            cells: dict[tuple, list] = {}
            for r in rows:
                cells.setdefault((r["lang"], r["label"]), []).append(r)
            top = max(len(v) for v in cells.values())
            rng = random.Random(seed)
            rows = [r for v in cells.values() for r in (v * (top // len(v)) + rng.sample(v, top % len(v)))]
            rng.shuffle(rows)
        self.rows, self.tok, self.max_len, self.smooth = rows, tok, max_len, smooth

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        enc = self.tok(r["text"], truncation=True, max_length=self.max_len, return_offsets_mapping=True)
        targets, mask = token_targets(r, enc["offset_mapping"], smooth=self.smooth)
        return {"input_ids": enc["input_ids"], "targets": targets, "mask": mask}


def collate(batch: list[dict], pad: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    tgt = torch.zeros((len(batch), n, LEVELS))
    msk = torch.zeros((len(batch), n), dtype=torch.bool)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        att[i, :k] = 1
        tgt[i, :k] = torch.tensor(b["targets"])
        msk[i, :k] = torch.tensor(b["mask"])
    return {"input_ids": ids, "attention_mask": att, "targets": tgt, "mask": msk}


def proper_reward(q: torch.Tensor, target: torch.Tensor, w_sph: float, w_rps: float, log_floor: float = -9.21) -> torch.Tensor:
    """Log score + spherical score - ranked probability score, per distribution (Laya's proper_reward)."""
    logq = torch.log(q.clamp_min(1e-12)).clamp_min(log_floor)
    log_score = (target * logq).sum(-1)
    sph = (target * q).sum(-1) / q.norm(dim=-1).clamp_min(1e-9)
    rps = ((torch.cumsum(q, -1) - torch.cumsum(target, -1)) ** 2).sum(-1) / (q.shape[-1] - 1)
    return log_score + w_sph * sph - w_rps * rps


def rps_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    q = torch.softmax(logits, -1)
    return ((torch.cumsum(q, -1) - torch.cumsum(target, -1)) ** 2).sum(-1) / (q.shape[-1] - 1)


def loss_fn(logits, target, mask, kind: str, group: int, sigma: float, w_sph: float, w_rps: float):
    m = mask.float()
    denom = m.sum().clamp_min(1.0)
    ce = -(target * torch.log_softmax(logits, -1)).sum(-1)
    if kind == "ordinal":
        loss = ((ce + rps_loss(logits, target)) * m).sum() / denom
        return loss, {"ce": (ce * m).sum().item() / denom.item()}
    eps = torch.randn((group,) + logits.shape, device=logits.device) * sigma
    eps = eps - eps.mean(-1, keepdim=True)
    z = logits.detach().unsqueeze(0) + eps
    q = torch.softmax(z, -1)
    with torch.no_grad():
        r = proper_reward(q, target.unsqueeze(0), w_sph, w_rps)
        adv = r - r.mean(0, keepdim=True)
        adv = adv / (adv[:, mask].std() + 1e-6)
    logp = -((z - logits.unsqueeze(0)) ** 2).sum(-1) / (2 * sigma**2)
    loss_rl = -((adv * logp) * m.unsqueeze(0)).sum() / (denom * group)
    loss_ce = (ce * m).sum() / denom
    return loss_rl + loss_ce, {"ce": loss_ce.item(), "reward": (r.mean(0) * m).sum().item() / denom.item()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="jhu-clsp/mmBERT-small")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--loss", choices=["rlcd", "ordinal"], default="rlcd")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimiser steps (0: epochs decide)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--group", type=int, default=8, help="RLCD samples per token")
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--w-sph", type=float, default=0.75)
    ap.add_argument("--w-rps", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label-smoothing", type=float, default=0.1,
                    help="mass moved to neighbouring levels in the token targets; T2 asks for it in round 5")
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    dev = device_auto()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.base, revision=args.revision)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base, revision=args.revision, num_labels=LEVELS, dtype=torch.float32
    ).to(dev)
    data = TokenSet(Path(args.data) / "train.jsonl", tok, args.max_len, not args.no_balance, args.seed, args.label_smoothing)
    dl = DataLoader(data, batch_size=args.batch, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id), num_workers=0)
    steps_per_epoch = math.ceil(len(dl) / args.accum)
    total = args.max_steps or int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, max(1, total // 20), total)
    amp = dev.type == "cuda"
    log = open(out / "train_log.jsonl", "w")
    (out / "train_args.json").write_text(json.dumps(vars(args) | {"device": str(dev), "rows": len(data)}, indent=2))

    step, micro, t0 = 0, 0, time.time()
    model.train()
    while step < total:
        for batch in dl:
            b = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            loss, info = loss_fn(logits.float(), b["targets"], b["mask"], args.loss, args.group, args.sigma, args.w_sph, args.w_rps)
            (loss / args.accum).backward()
            micro += 1
            if micro % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == total:
                rec = {"step": step, "loss": round(loss.item(), 4), **{k: round(v, 4) for k, v in info.items()},
                       "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
            if step >= total:
                break
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved {out} after {step} steps", flush=True)


if __name__ == "__main__":
    main()
