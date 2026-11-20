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

Round 6 adds two things to the same loop:

    attacks  `--attack-prob` perturbs that share of training documents with the surface
             attacks from attacks.py (typos, whitespace, synonym swap, homoglyphs,
             invisible characters), human and generated alike. The text is cut on its
             own label spans and each piece attacked separately, so a spliced span still
             covers the same words afterwards.
    aux      `--aux` adds three document-level heads on the pooled encoder output:
             generator family, domain and which attacks were applied. They are there to
             make the encoder keep information the level head can use rather than to be
             shipped; the domain head is saved so that `assess` can name the text type
             later. Their losses are combined with the level loss by learned uncertainty
             weights (Kendall & Gal): total = sum exp(-s_i) L_i + s_i, with s_i learned.

    uv run python -m botest_training.train --data runs/smoke/data --out runs/smoke/ckpt \
        --base jhu-clsp/mmBERT-small --max-steps 300
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from . import attacks
from .labels import LEVELS, target_spans, token_targets


def device_auto() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def generator_family(model: str) -> str:
    """Coarse family from a generator id: the vendor and the model line, no size or date.

    `openai/gpt-oss-120b` and `openai/gpt-oss-20b` are one family; a human row is `none`.
    """
    if not model:
        return "none"
    name = model.split("/")[-1].lower()
    parts = re.split(r"[-_.]", name)
    keep = [p for p in parts if not re.fullmatch(r"\d+[bmk]?|v?\d+(\.\d+)*|instruct|chat|it|preview|latest|\d{4}|\d{6,8}", p)]
    return "-".join(keep[:2]) or name


class Vocab:
    """Stable string-to-index maps for the auxiliary heads, saved with the checkpoint."""

    def __init__(self, rows: list[dict]):
        self.family = sorted({generator_family(r.get("model", "")) for r in rows})
        self.domain = sorted({r.get("domain") or "unknown" for r in rows})
        self.attack = sorted(attacks.ATTACKS)

    def as_dict(self) -> dict:
        return {"family": self.family, "domain": self.domain, "attack": self.attack}


class TokenSet(Dataset):
    def __init__(
        self,
        path: Path,
        tok,
        max_len: int,
        balance: bool,
        seed: int,
        smooth: float = 0.1,
        attack_prob: float = 0.0,
        vocab: Vocab | None = None,
    ):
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
        self.attack_prob, self.seed = attack_prob, seed
        self.vocab = vocab or Vocab(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        text, spans = r["text"], None
        applied: list[str] = []
        if self.attack_prob > 0:
            # Seeded per row and per epoch-independent index: reproducible, and the same
            # row keeps the same perturbation across a run so the label stays honest.
            rng = random.Random(f"{self.seed}:{i}:{r['id']}")
            applied = attacks.sample_attacks(rng, p=self.attack_prob)
            if applied:
                own = target_spans(r)[0]
                text, moved = attacks.attack_spans(text, own or [], rng, applied)
                spans = moved if own is not None else None
        enc = self.tok(text, truncation=True, max_length=self.max_len, return_offsets_mapping=True)
        targets, mask = token_targets(r, enc["offset_mapping"], smooth=self.smooth, spans=spans)
        v = self.vocab
        return {
            "input_ids": enc["input_ids"],
            "targets": targets,
            "mask": mask,
            "family": v.family.index(generator_family(r.get("model", ""))),
            "domain": v.domain.index(r.get("domain") or "unknown"),
            "attack": [1.0 if a in applied else 0.0 for a in v.attack],
        }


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
    out = {"input_ids": ids, "attention_mask": att, "targets": tgt, "mask": msk}
    if "family" in batch[0]:
        out["family"] = torch.tensor([b["family"] for b in batch], dtype=torch.long)
        out["domain"] = torch.tensor([b["domain"] for b in batch], dtype=torch.long)
        out["attack"] = torch.tensor([b["attack"] for b in batch], dtype=torch.float)
    return out


class AuxHeads(torch.nn.Module):
    """Document-level heads on the pooled encoder output, with learned loss weights.

    generator family and domain are single-label, attack type is multi-label (an example
    can carry two attacks, or none). `log_var` holds one learned s_i per task, including
    the level head, so the tasks do not need hand-tuned weights: the total loss is
    sum over tasks of exp(-s_i) * L_i + s_i (Kendall & Gal, 2018).
    """

    TASKS = ("level", "family", "domain", "attack")

    def __init__(self, hidden: int, vocab: Vocab, dropout: float = 0.1):
        super().__init__()
        self.drop = torch.nn.Dropout(dropout)
        self.family = torch.nn.Linear(hidden, len(vocab.family))
        self.domain = torch.nn.Linear(hidden, len(vocab.domain))
        self.attack = torch.nn.Linear(hidden, len(vocab.attack))
        self.log_var = torch.nn.Parameter(torch.zeros(len(self.TASKS)))

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> dict:
        m = mask.unsqueeze(-1).float()
        pooled = self.drop((hidden * m).sum(1) / m.sum(1).clamp_min(1.0))
        return {"family": self.family(pooled), "domain": self.domain(pooled), "attack": self.attack(pooled)}

    def combine(self, losses: dict) -> tuple[torch.Tensor, dict]:
        total = 0.0
        info = {}
        for i, name in enumerate(self.TASKS):
            if name not in losses:
                continue
            s = self.log_var[i]
            total = total + torch.exp(-s) * losses[name] + s
            info[f"L_{name}"] = round(float(losses[name].detach()), 4)
            info[f"s_{name}"] = round(float(s.detach()), 3)
        return total, info


def pairwise_rank_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    """Margin loss on document means: a document whose target level is higher must score
    higher than one whose target level is lower, within the batch. Optional in round 6."""
    q = torch.softmax(logits, -1)
    k = torch.arange(LEVELS, device=logits.device, dtype=q.dtype) / (LEVELS - 1)
    m = mask.float()
    pred = ((q * k).sum(-1) * m).sum(1) / m.sum(1).clamp_min(1.0)
    want = ((targets * k).sum(-1) * m).sum(1) / m.sum(1).clamp_min(1.0)
    d_pred = pred.unsqueeze(0) - pred.unsqueeze(1)
    d_want = want.unsqueeze(0) - want.unsqueeze(1)
    pairs = (d_want > 0.15).float()
    if pairs.sum() == 0:
        return logits.sum() * 0.0
    return (torch.clamp(margin - d_pred, min=0.0) * pairs).sum() / pairs.sum()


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
    ap.add_argument("--attack-prob", type=float, default=0.0,
                    help="share of training documents perturbed with the surface attacks (round 6: 0.35)")
    ap.add_argument("--aux", action="store_true",
                    help="train the generator-family, domain and attack-type heads with learned loss weights")
    ap.add_argument("--pairwise", type=float, default=0.0,
                    help="weight of the optional within-batch document ranking loss (0: off)")
    ap.add_argument("--log-every", type=int, default=20)
    # A wall-clock stop that still saves. The checkpoint is written only after the loop,
    # so a job killed by its timeout loses every step; this ends the loop early instead,
    # leaving the rest of the job's time for calibration and export.
    ap.add_argument("--max-hours", type=float, default=0.0, help="stop training after this many hours and save (0: off)")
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
    data = TokenSet(
        Path(args.data) / "train.jsonl",
        tok,
        args.max_len,
        not args.no_balance,
        args.seed,
        args.label_smoothing,
        attack_prob=args.attack_prob,
    )
    dl = DataLoader(data, batch_size=args.batch, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id), num_workers=0)
    steps_per_epoch = math.ceil(len(dl) / args.accum)
    total = args.max_steps or int(steps_per_epoch * args.epochs)
    aux = None
    params = list(model.parameters())
    if args.aux:
        aux = AuxHeads(model.config.hidden_size, data.vocab).to(dev)
        params += list(aux.parameters())
        (out / "aux_vocab.json").write_text(json.dumps(data.vocab.as_dict(), indent=2))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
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
                res = model(
                    input_ids=b["input_ids"],
                    attention_mask=b["attention_mask"],
                    output_hidden_states=aux is not None,
                )
                logits = res.logits
            loss, info = loss_fn(logits.float(), b["targets"], b["mask"], args.loss, args.group, args.sigma, args.w_sph, args.w_rps)
            if args.pairwise > 0:
                rank = pairwise_rank_loss(logits.float(), b["targets"], b["mask"])
                loss = loss + args.pairwise * rank
                info["rank"] = round(float(rank.detach()), 4)
            if aux is not None:
                heads = aux(res.hidden_states[-1].float(), b["attention_mask"])
                losses = {
                    "level": loss,
                    "family": torch.nn.functional.cross_entropy(heads["family"], b["family"]),
                    "domain": torch.nn.functional.cross_entropy(heads["domain"], b["domain"]),
                }
                if args.attack_prob > 0:
                    losses["attack"] = torch.nn.functional.binary_cross_entropy_with_logits(
                        heads["attack"], b["attack"]
                    )
                loss, aux_info = aux.combine(losses)
                info |= aux_info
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
            if args.max_hours and time.time() - t0 > args.max_hours * 3600:
                print(f"time budget of {args.max_hours}h reached at step {step} of {total}; saving", flush=True)
                total = step
            if step >= total:
                break
    model.save_pretrained(out)
    tok.save_pretrained(out)
    if aux is not None:
        # Kept beside the checkpoint, not exported: the shipped model is the level head
        # alone until `assess` can use the domain head.
        torch.save({"state": aux.state_dict(), "vocab": data.vocab.as_dict()}, out / "aux_heads.pt")
    print(f"saved {out} after {step} steps", flush=True)


if __name__ == "__main__":
    main()
