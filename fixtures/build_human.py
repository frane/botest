# /// script
# requires-python = ">=3.11"
# ///
"""Builds fixtures/human/*.jsonl from public-domain sources written before 2022.

Sources (all public domain):
  - Project Gutenberg books by authors dead more than 70 years or published before 1929.
  - Federal Register rule abstracts, 2016 (works of the US federal government).
  - Grundgesetz articles (amtliche Werke, § 5 UrhG).

Selection is deterministic: paragraphs of 60 to 180 words with little dialogue,
taken at an even stride through each book. Rerunning the script rebuilds the
same files as long as the upstream texts do not change.

Usage: uv run fixtures/build_human.py
"""

import io
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

OUT = Path(__file__).with_name("human")
UA = {"User-Agent": "bloat-clearing fixtures builder"}

BOOKS = [
    # (gutenberg id, lang, domain, author, title, count)
    (849, "en", "essay", "Jerome K. Jerome", "The Idle Thoughts of an Idle Fellow (1886)", 8),
    (8092, "en", "essay", "G. K. Chesterton", "Tremendous Trifles (1909)", 8),
    (205, "en", "essay", "Henry David Thoreau", "Walden (1854)", 8),
    (64317, "en", "fiction", "F. Scott Fitzgerald", "The Great Gatsby (1925)", 6),
    (22381, "en", "expository", "E. M. Berens", "Myths and Legends of Ancient Greece and Rome (1880)", 6),
    (22367, "de", "fiction", "Franz Kafka", "Die Verwandlung (1915)", 8),
    (5323, "de", "fiction", "Theodor Fontane", "Effi Briest (1896)", 8),
    (34811, "de", "fiction", "Thomas Mann", "Buddenbrooks (1901)", 8),
]


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def words(s: str) -> int:
    return len(re.findall(r"\w+", s))


def gutenberg_paragraphs(book_id: int) -> list[str]:
    raw = get(f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt").decode("utf-8-sig")
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", raw)
    body = raw[start.end() if start else 0 : end.start() if end else len(raw)]
    paras = []
    for block in re.split(r"\r?\n\s*\r?\n", body):
        text = " ".join(line.strip() for line in block.splitlines()).strip()
        text = re.sub(r"_(.+?)_", r"\1", text)
        text = re.sub(r"\s+", " ", text)
        quotes = sum(text.count(q) for q in ['"', "“", "”", "„", "»", "«"])
        if 60 <= words(text) <= 180 and quotes <= 2 and not text.isupper() and "[Illustration" not in text:
            paras.append(text)
    return paras


def stride(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step + step / 2)] for i in range(n)]


def federal_register(n: int) -> list[dict]:
    url = (
        "https://www.federalregister.gov/api/v1/documents.json?per_page=100&order=oldest"
        "&conditions%5Bpublication_date%5D%5Bgte%5D=2016-03-01"
        "&conditions%5Bpublication_date%5D%5Blte%5D=2016-03-31"
        "&conditions%5Btype%5D%5B%5D=RULE"
        "&fields%5B%5D=abstract&fields%5B%5D=document_number&fields%5B%5D=publication_date"
    )
    rows = json.loads(get(url))["results"]
    good = [r for r in rows if r.get("abstract") and 60 <= words(r["abstract"]) <= 180]
    out = []
    for r in stride(good, n):
        out.append(
            {
                "text": re.sub(r"\s+", " ", r["abstract"]).strip(),
                "source": f"Federal Register {r['document_number']} ({r['publication_date']})",
            }
        )
    return out


def grundgesetz(n: int) -> list[dict]:
    z = zipfile.ZipFile(io.BytesIO(get("https://www.gesetze-im-internet.de/gg/xml.zip")))
    root = ET.fromstring(z.read(next(f for f in z.namelist() if f.endswith(".xml"))))
    out = []
    for norm in root.iter("norm"):
        enbez = norm.findtext("metadaten/enbez") or ""
        m = re.fullmatch(r"Art (\d+)", enbez.strip())
        if not m or int(m.group(1)) > 40:
            continue
        content = norm.find("textdaten/text/Content")
        if content is None:
            continue
        text = re.sub(r"\s+", " ", " ".join(content.itertext())).strip()
        if 40 <= words(text) <= 180:
            out.append({"text": text, "source": f"Grundgesetz {enbez.strip()}"})
    return stride(out, n)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = {"en": [], "de": []}
    for book_id, lang, domain, author, title, count in BOOKS:
        for i, text in enumerate(stride(gutenberg_paragraphs(book_id), count)):
            rows[lang].append(
                {
                    "id": f"h-{lang}-pg{book_id}-{i:02d}",
                    "lang": lang,
                    "label": "human",
                    "domain": domain,
                    "source": f"{author}, {title}, Project Gutenberg #{book_id}",
                    "license": "public domain",
                    "text": text,
                }
            )
    for i, r in enumerate(federal_register(14)):
        rows["en"].append(
            {"id": f"h-en-fr-{i:02d}", "lang": "en", "label": "human", "domain": "legal", "license": "public domain (US federal government work)", **r}
        )
    for i, r in enumerate(grundgesetz(10)):
        rows["de"].append(
            {"id": f"h-de-gg-{i:02d}", "lang": "de", "label": "human", "domain": "legal", "license": "public domain (amtliches Werk, § 5 UrhG)", **r}
        )
    for lang, items in rows.items():
        with open(OUT / f"{lang}.jsonl", "w") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(lang, len(items))


if __name__ == "__main__":
    main()
