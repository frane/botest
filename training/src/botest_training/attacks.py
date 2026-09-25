"""Surface attacks, used for two things: the frozen attacked evaluation set and
training-time augmentation.

The attack types are the ones the multi-task detector paper reports as the cheap
ways to break a detector: character typos, whitespace perturbation, synonym swap,
homoglyph substitution and invisible format characters. The binary normalises the
last two away at inference; they stay here in small amounts so the model does not
depend on normalisation alone.

Attacks apply to human text as well as generated text. Perturbing only generated
text would teach the model that perturbation means generated.
"""

from __future__ import annotations

import random
import re

WORD = re.compile(r"\w{4,}", re.UNICODE)

# Latin letters and the confusables most used to break tokenisation.
HOMOGLYPHS = {
    "a": "а", "c": "с", "e": "е", "i": "і", "j": "ј", "o": "о",
    "p": "р", "s": "ѕ", "x": "х", "y": "у", "A": "А", "B": "В",
    "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М", "O": "О",
    "P": "Р", "T": "Т", "X": "Х",
}
INVISIBLE = ["​", "‌", "‍", "﻿", "⁠"]
SYNONYMS = {
    "important": "significant", "significant": "important", "use": "employ", "employ": "use",
    "show": "demonstrate", "demonstrate": "show", "help": "assist", "assist": "help",
    "big": "large", "large": "big", "small": "minor", "many": "numerous", "numerous": "many",
    "start": "begin", "begin": "start", "end": "finish", "finish": "end", "make": "create",
    "create": "make", "get": "obtain", "obtain": "get", "need": "require", "require": "need",
    "also": "additionally", "but": "however", "so": "therefore", "very": "highly",
}


def typos(text: str, rng: random.Random, rate: float = 0.02) -> str:
    chars = list(text)
    n = max(1, int(len(chars) * rate))
    for _ in range(n):
        i = rng.randrange(max(1, len(chars) - 1))
        kind = rng.random()
        if kind < 0.4 and i + 1 < len(chars):
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        elif kind < 0.7:
            chars[i] = ""
        else:
            chars.insert(i, chars[i])
    return "".join(chars)


def whitespace(text: str, rng: random.Random, rate: float = 0.05) -> str:
    out = []
    for ch in text:
        out.append(ch)
        if ch == " " and rng.random() < rate:
            out.append(rng.choice([" ", " ", " ", "\t"]))
    return "".join(out)


def synonym_swap(text: str, rng: random.Random, rate: float = 0.15) -> str:
    def repl(m: re.Match) -> str:
        w = m.group()
        alt = SYNONYMS.get(w.lower())
        if alt is None or rng.random() > rate:
            return w
        return alt.capitalize() if w[0].isupper() else alt

    return WORD.sub(repl, text)


def homoglyphs(text: str, rng: random.Random, rate: float = 0.03) -> str:
    return "".join(HOMOGLYPHS.get(ch, ch) if ch in HOMOGLYPHS and rng.random() < rate else ch for ch in text)


def invisible(text: str, rng: random.Random, rate: float = 0.02) -> str:
    out = []
    for ch in text:
        out.append(ch)
        if rng.random() < rate:
            out.append(rng.choice(INVISIBLE))
    return "".join(out)


ATTACKS = {
    "typos": typos,
    "whitespace": whitespace,
    "synonym": synonym_swap,
    "homoglyph": homoglyphs,
    "invisible": invisible,
}


def apply(text: str, rng: random.Random, names: list[str]) -> tuple[str, list[str]]:
    """Apply the named attacks in order. Returns the text and the names applied."""
    for n in names:
        text = ATTACKS[n](text, rng)
    return text, names


def sample_attacks(rng: random.Random, p: float = 0.5, max_n: int = 2) -> list[str]:
    """One or two attacks on about `p` of examples, none on the rest."""
    if rng.random() > p:
        return []
    k = 1 if rng.random() < 0.7 else min(2, max_n)
    return rng.sample(list(ATTACKS), k)
