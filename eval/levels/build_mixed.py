#!/usr/bin/env python3
"""Write fixtures/levels_mixed/<lang>.jsonl: held-out texts with a generated passage inside.

The test of the passage colours: a human text from the held-out split with one or two runs
of 2-8 sentences from a generated text written to the same prompt (same group) inserted at
sentence boundaries, a third of the time as their own paragraph; and the reverse, human
runs inside a generated text. `ai_spans` holds the generated parts as UTF-8 byte offsets,
the same unit the report uses. Seed 21; up to 120 documents per direction and language.
Rows are labelled `human` so botest-eval scores and dumps them; ids are
    mixed|<direction>|<half>|<group>|<n>
"""
import collections, hashlib, json, os, random, re
ROOT = os.path.join(os.path.dirname(__file__), "../..")
SENT = re.compile(r"(?<=[.!?])\s+")


def sents(t):
    return [s for s in SENT.split(t.strip()) if s.strip()]


for L in "en,de,es,fr,it,nl,pl,pt,tr".split(","):
    src = os.path.join(ROOT, "training/runs/v1/heldout/test.jsonl" if L == "en" else f"training/runs/v1/lang/{L}/heldout/test.jsonl")
    rng = random.Random(21)
    human, ai = {}, collections.defaultdict(list)
    for line in open(src):
        r = json.loads(line)
        if r.get("lang", L) != L:
            continue
        if r["label"] == "human":
            human.setdefault(r["group"], r)
        elif r["label"] == "ai":
            ai[r["group"]].append(r)
    groups = sorted(g for g in ai if g in human)
    rng.shuffle(groups)
    out, made = [], collections.Counter()
    for g in groups:
        for direction in ("ai_in_human", "human_in_ai"):
            if made[direction] >= 120:
                continue
            h, a = sents(human[g]["text"]), sents(rng.choice(ai[g])["text"])
            host, donor = (h, a) if direction == "ai_in_human" else (a, h)
            if len(host) < 6 or len(donor) < 3:
                continue
            k = 2 if len(host) >= 10 and rng.random() < 0.3 else 1
            ps = []
            for _ in range(k):
                n = rng.randint(2, min(8, len(donor)))
                o = rng.randrange(0, len(donor) - n + 1)
                ps.append(donor[o:o + n])
            cuts = sorted(rng.sample(range(1, len(host)), k))
            parts, prev = [], 0
            for c, p in zip(cuts, ps):
                parts += [(s, False) for s in host[prev:c]] + [(" ".join(p), True)]
                prev = c
            parts += [(s, False) for s in host[prev:]]
            text, ins = b"", []
            for i, (s, isin) in enumerate(parts):
                if i:
                    text += b"\n\n" if (isin or parts[i - 1][1]) and rng.random() < 1 / 3 else b" "
                e = s.encode()
                if isin:
                    ins.append([len(text), len(text) + len(e)])
                text += e
            if direction == "human_in_ai":
                inv, pos = [], 0
                for s, e in ins:
                    if s > pos:
                        inv.append([pos, s])
                    pos = e
                if pos < len(text):
                    inv.append([pos, len(text)])
                ins = inv
            half = int(hashlib.sha1(g.encode()).hexdigest(), 16) % 2
            out.append(dict(id=f"mixed|{direction}|{half}|{g}|0", lang=L, label="human",
                            domain=human[g].get("domain") or "unknown", text=text.decode(), ai_spans=ins))
            made[direction] += 1
    open(os.path.join(ROOT, f"fixtures/levels_mixed/{L}.jsonl"), "w").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
    print(L, dict(made))
