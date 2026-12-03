"""Round 18 inputs: the human email rows added to training, and the generation inputs
that mirror them (eval/PREREGISTERED_R18.md).

From the train split only (human_email_train.jsonl). Per language: English 3,000, six
languages 1,500, Polish and Turkish all. Each language's rows are split in half for
`mirror` and `polish`, and in each half the first FRONTIER/2 go to the subscription CLIs,
the rest to the open models.

    .venv/bin/python -I build_email_r18.py runs/email/human_email_train.jsonl runs/v1/gen/r18
"""
import collections, json, os, random, sys

COUNTS = {"en": 3000, "de": 1500, "es": 1500, "fr": 1500, "it": 1500, "nl": 1500, "pt": 1500,
          "pl": 10**9, "tr": 10**9}
FRONTIER = 200   # per language, half mirror and half polish

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
by = collections.defaultdict(list)
for l in open(src):
    r = json.loads(l)
    by[r["lang"]].append(r)
rng = random.Random(18)
human, files, summary = [], collections.defaultdict(list), {}
for lang, n in COUNTS.items():
    rows = by[lang]
    rng.shuffle(rows)
    rows = rows[:n]
    for i, r in enumerate(rows):
        h = {"id": r["id"], "group": r["group"], "lang": lang, "label": "human",
             "domain": "email", "source": "email/" + r["source"], "text": r["text"]}
        human.append(h)
        mode = "mirror" if i % 2 == 0 else "polish"
        backend = "cli" if i < FRONTIER else "hf"
        files[(lang, mode, backend)].append(h)
    summary[lang] = len(rows)
with open(os.path.join(out, "human_email.jsonl"), "w") as f:
    for h in human:
        f.write(json.dumps(h) + "\n")
for (lang, mode, backend), rs in files.items():
    with open(os.path.join(out, f"in_{lang}_{mode}_{backend}.jsonl"), "w") as f:
        for h in rs:
            f.write(json.dumps(h) + "\n")
print(summary, sum(summary.values()))
print({f"{k[0]}_{k[1]}_{k[2]}": len(v) for k, v in sorted(files.items())})
