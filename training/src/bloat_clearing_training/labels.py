"""Token targets: a distribution over the four levels (clean, light, moderate, heavy)
for every model token.

    human     every token clean
    ai        every token heavy, smoothed toward moderate
    mixed     human text with generated sentences spliced in: the tokens inside
              `ai_spans` are heavy, the rest clean
    polished  tokens inside words the revision kept are clean; tokens inside words it
              inserted or replaced get a level from the document's word edit ratio

The edit alignment is a word-level diff between the human original and the
revision (difflib, the same idea as `bloat-clearing diff`).
"""

from __future__ import annotations

import difflib
import re

LEVELS = 4
WORD = re.compile(r"\w+", re.UNICODE)


def onehot(k: int, smooth: float = 0.0) -> list[float]:
    """One level, with `smooth` of the mass moved to its neighbours."""
    v = [0.0] * LEVELS
    v[k] = 1.0 - smooth
    nb = [j for j in (k - 1, k + 1) if 0 <= j < LEVELS]
    for j in nb:
        v[j] += smooth / len(nb)
    return v


def level_for_edit_ratio(r: float) -> int:
    """Buckets mirror the levels: small touch-ups are light, rewrites heavy."""
    if r < 0.05:
        return 0
    if r < 0.2:
        return 1
    if r < 0.45:
        return 2
    return 3


def word_edit_ratio(a: str, b: str) -> float:
    wa, wb = WORD.findall(a), WORD.findall(b)
    sm = difflib.SequenceMatcher(a=wa, b=wb, autojunk=False)
    same = sum(bl.size for bl in sm.get_matching_blocks())
    return 1.0 - same / max(len(wa), len(wb), 1)


def changed_char_spans(human: str, revised: str) -> list[tuple[int, int]]:
    """Character spans in `revised` covering words not kept from `human`."""
    wa = WORD.findall(human)
    mb = list(WORD.finditer(revised))
    sm = difflib.SequenceMatcher(a=wa, b=[m.group() for m in mb], autojunk=False)
    kept = [False] * len(mb)
    for bl in sm.get_matching_blocks():
        for j in range(bl.b, bl.b + bl.size):
            kept[j] = True
    return [(m.start(), m.end()) for m, k in zip(mb, kept) if not k]


def token_targets(record: dict, offsets: list[tuple[int, int]], smooth: float = 0.1) -> tuple[list[list[float]], list[bool]]:
    """Targets and a mask (False for special tokens) for one tokenised record.

    `offsets` are character offsets from a fast tokenizer, (0, 0) for specials.
    """
    mask = [b > a for a, b in offsets]
    label = record["label"]
    if label == "human":
        t = onehot(0, smooth / 2)
        return [t for _ in offsets], mask
    if label == "ai":
        t = onehot(3, smooth)
        return [t for _ in offsets], mask
    if label == "mixed":
        spans = [tuple(s) for s in record["ai_spans"]]
        out = []
        for a, b in offsets:
            inside = any(x < b and a < y for x, y in spans)
            out.append(onehot(3 if inside else 0, smooth / 2))
        return out, mask
    if label == "polished":
        ratio = record.get("edit_ratio")
        if ratio is None:
            ratio = word_edit_ratio(record["human_text"], record["text"])
        k = level_for_edit_ratio(ratio)
        spans = changed_char_spans(record["human_text"], record["text"])
        out = []
        si = 0
        for a, b in offsets:
            while si < len(spans) and spans[si][1] <= a:
                si += 1
            inside = si < len(spans) and spans[si][0] < b and a < spans[si][1]
            out.append(onehot(k if inside else 0, smooth / 2))
        return out, mask
    raise ValueError(f"unknown label {label!r}")
