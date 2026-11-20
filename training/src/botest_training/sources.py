"""Data sources, normalised to one record shape.

Every loader yields dicts with:

    id        stable id, unique across sources
    group     leakage group: records sharing a group always land in the same split
    lang      "en" or "de"
    label     "human", "ai" or "polished"
    domain    coarse domain ("legal", "expository", "essay", "news", "qa", ...)
    source    dataset name and subset
    model     generator for "ai" and "polished" rows, "" for human
    text      the text scored
    human_text  for "polished" rows: the human original the text was revised from

Loaders stream and stop at `limit`, so a smoke run never downloads a full corpus.
Each source also declares how it was dated, because the human side is meant to
predate 2022 and not every public set guarantees that.
"""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

REPO = Path(__file__).resolve().parents[3]
UA = {"User-Agent": "botest training"}


@dataclass(frozen=True)
class Source:
    name: str
    licence: str
    human_dating: str
    load: Callable[[int, int], Iterator[dict]]


def _sid(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:16]


def _get(url: str) -> bytes:
    import urllib.request

    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


def _clean(t: str) -> str:
    return " ".join(t.split())


def _ok(t: str, lo: int = 40, hi: int = 1200) -> bool:
    n = len(t.split())
    return lo <= n <= hi


def _parquet(dataset: str, config: str, split: str, seed: int, buffer: int = 10_000):
    """Stream a dataset from the Hub's parquet conversion branch. Several of the named
    sets still ship loading scripts, which current `datasets` refuses to run."""
    import urllib.request

    from datasets import load_dataset

    # Large sets are converted only in part, under "partial-<split>".
    tree = f"https://huggingface.co/api/datasets/{dataset}/tree/refs%2Fconvert%2Fparquet/{config}"
    dirs = [e["path"].split("/")[-1] for e in json.loads(urllib.request.urlopen(tree, timeout=60).read())]
    sub = split if split in dirs else f"partial-{split}"
    ds = load_dataset(
        dataset,
        revision="refs/convert/parquet",
        data_files={"train": f"{config}/{sub}/*.parquet"},
        split="train",
        streaming=True,
    )
    return ds.shuffle(seed=seed, buffer_size=buffer)


# --- public detection sets -------------------------------------------------------


def raid(limit: int, seed: int, attacks: tuple[str, ...] = ("none",)) -> Iterator[dict]:
    """RAID (liamdugan/raid, MIT): 11 generators, 8 domains, adversarial variants."""
    ds = _parquet("liamdugan/raid", "raid", "train", seed, 20_000)
    n = 0
    for r in ds:
        if r["attack"] not in attacks:
            continue
        text = _clean(r["generation"] or "")
        if not _ok(text):
            continue
        human = r["model"] == "human"
        yield {
            "id": "raid-" + r["id"],
            "group": "raid-" + (r["source_id"] or r["id"]),
            "lang": "en",
            "label": "human" if human else "ai",
            "domain": r["domain"],
            "source": f"raid/{r['domain']}" + ("" if r["attack"] == "none" else f"/{r['attack']}"),
            "model": "" if human else r["model"],
            "text": text,
        }
        n += 1
        if n >= limit:
            return


def mage(limit: int, seed: int) -> Iterator[dict]:
    """MAGE (yaful/MAGE, Apache-2.0). label 1 is human, 0 is machine."""
    ds = _parquet("yaful/MAGE", "default", "train", seed, 20_000)
    n = 0
    for r in ds:
        text = _clean(r["text"])
        if not _ok(text):
            continue
        human = str(r["label"]) == "1"
        src = r["src"]
        yield {
            "id": "mage-" + _sid(src, text[:200]),
            "group": "mage-" + _sid(src, text[:200]),
            "lang": "en",
            "label": "human" if human else "ai",
            "domain": src.split("_")[0],
            "source": f"mage/{src}",
            "model": "" if human else src.split("_", 1)[-1],
            "text": text,
        }
        n += 1
        if n >= limit:
            return


def hc3(limit: int, seed: int) -> Iterator[dict]:
    """HC3 (Hello-SimpleAI/HC3, CC-BY-SA-4.0): human and ChatGPT answers to the same question."""
    ds = _parquet("Hello-SimpleAI/HC3", "all", "train", seed)
    n = 0
    for r in ds:
        group = "hc3-" + _sid(r["source"], r["question"])
        for label, answers in (("human", r["human_answers"]), ("ai", r["chatgpt_answers"])):
            for i, a in enumerate(answers[:1]):
                text = _clean(a)
                if not _ok(text, 30):
                    continue
                yield {
                    "id": f"{group}-{label}-{i}",
                    "group": group,
                    "lang": "en",
                    "label": label,
                    "domain": "qa",
                    "source": f"hc3/{r['source']}",
                    "model": "" if label == "human" else "chatgpt-2022-12",
                    "text": text,
                }
                n += 1
        if n >= limit:
            return


# --- formulaic human text: first-class hard negatives ---------------------------------


def eurlex(limit: int, seed: int, lang: str) -> Iterator[dict]:
    """EU legislation (MultiEURLEX, CC-BY-SA-4.0, acts up to 2019), via its parquet
    mirror Muennighoff/multi_eurlex. Legal hard negatives, en and de."""
    ds = _parquet("Muennighoff/multi_eurlex", lang, "train", seed, 5_000)
    n = 0
    for r in ds:
        paras = [p for p in (_clean(x) for x in r["text"].split("\n")) if _ok(p, 40, 300)]
        for i, p in enumerate(paras[:3]):
            yield {
                "id": f"eurlex-{lang}-{r['celex_id']}-{i}",
                "group": f"eurlex-{r['celex_id']}",
                "lang": lang,
                "label": "human",
                "domain": "legal",
                "source": "multi_eurlex",
                "model": "",
                "text": p,
            }
            n += 1
        if n >= limit:
            return


def federal_register(limit: int, seed: int) -> Iterator[dict]:
    """Federal Register rule abstracts 2010-2021 (US government works, public domain). Legal hard negatives."""
    import urllib.request

    rng = random.Random(seed)
    months = [(y, m) for y in range(2010, 2022) for m in range(1, 13)]
    rng.shuffle(months)
    n = 0
    for y, m in months:
        url = (
            "https://www.federalregister.gov/api/v1/documents.json?per_page=100&order=oldest"
            f"&conditions%5Bpublication_date%5D%5Bgte%5D={y}-{m:02d}-01"
            f"&conditions%5Bpublication_date%5D%5Blte%5D={y}-{m:02d}-28"
            "&conditions%5Btype%5D%5B%5D=RULE&conditions%5Btype%5D%5B%5D=PRORULE&conditions%5Btype%5D%5B%5D=NOTICE"
            "&fields%5B%5D=abstract&fields%5B%5D=document_number"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "botest training"})
        rows = json.loads(urllib.request.urlopen(req, timeout=60).read())["results"]
        for r in rows:
            text = _clean(r.get("abstract") or "")
            if not _ok(text, 40, 400):
                continue
            yield {
                "id": "fr-" + r["document_number"],
                "group": "fr-" + r["document_number"],
                "lang": "en",
                "label": "human",
                "domain": "legal",
                "source": "federal_register",
                "model": "",
                "text": text,
            }
            n += 1
            if n >= limit:
                return


def wikipedia_2021(limit: int, seed: int, lang: str) -> Iterator[dict]:
    """Expository hard negatives. English: MAGE's human SQuAD passages (Wikipedia,
    2016) and SciGen abstracts; for German, lead paragraphs of the 2023-11-01 snapshot,
    which mostly predate 2022 but are not guaranteed to."""
    from datasets import load_dataset

    if lang == "en":
        n = 0
        for r in mage(limit * 20, seed):
            if r["label"] == "human" and r["source"] in ("mage/squad_human", "mage/sci_gen_human"):
                r = {**r, "domain": "expository"}
                yield r
                n += 1
                if n >= limit:
                    return
        return
    ds = load_dataset("wikimedia/wikipedia", "20231101.de", split="train", streaming=True).shuffle(seed=seed, buffer_size=5_000)
    n = 0
    for r in ds:
        paras = [p for p in (_clean(x) for x in r["text"].split("\n")) if _ok(p, 40, 250)]
        if not paras:
            continue
        yield {
            "id": f"wiki-de-{r['id']}",
            "group": f"wiki-de-{r['id']}",
            "lang": "de",
            "label": "human",
            "domain": "expository",
            "source": "wikipedia/20231101.de lead",
            "model": "",
            "text": paras[0],
        }
        n += 1
        if n >= limit:
            return


# The 2021 Wikipedia dumps on archive.org: the snapshot date is in the item id and in
# the file name, which is what makes them usable as pre-2022 human text at all. The
# file is streamed and decompressed on the fly and the connection closes as soon as
# `limit` paragraphs are in hand, so a 3.7 GB dump costs a few megabytes of traffic and
# nothing on disk.
WIKI_SNAPSHOT = "20211220"
# Other 2021 snapshots of the same wiki, used when the first one is unavailable.
# archive.org answers 500 now and then and the date matters, not which 2021 date.
WIKI_FALLBACK_SNAPSHOTS = ("20211201", "20211101", "20211020", "20210901")
WIKI_URL = "https://archive.org/download/{lang}wiki-{snap}/{lang}wiki-{snap}-pages-articles.xml.bz2"
# Languages written without spaces between words, where a paragraph is measured in
# characters instead.
NO_SPACES = ("zh", "ja", "ko", "th")

_WIKI_TEXT = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S)
_WIKI_TITLE = re.compile(r"<title>(.*?)</title>", re.S)
_WIKI_REDIRECT = re.compile(r"<redirect\b")
_QUOTES = re.compile(r"'{2,5}")


def _strip_wikitext(s: str) -> str:
    """Wikitext to plain prose. Crude on purpose: anything it cannot clean is dropped
    by the paragraph filter rather than half-cleaned into the training set."""
    s = html.unescape(html.unescape(s))  # dumps escape twice: &amp;amp; for a literal &
    s = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<[^>]+>", "", s)
    for _ in range(6):  # templates nest
        t = re.sub(r"\{\{[^{}]*\}\}", "", s)
        if t == s:
            break
        s = t
    s = re.sub(r"\{\|.*?\|\}", "", s, flags=re.S)  # tables
    s = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", s)
    s = re.sub(r"\[\[[^\]]*\]\]", "", s)
    s = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", s)
    s = re.sub(r"https?://\S+", "", s)
    return _QUOTES.sub("", s)


def _wiki_paragraph_ok(p: str, lang: str) -> bool:
    if p.startswith(("*", "#", "|", "!", "=", ";", ":")):
        return False
    return 120 <= len(p) <= 1200 if lang in NO_SPACES else _ok(p, 40, 250)


def _wiki_stream(lang: str, snapshot: str):
    """Open the dump, falling back to another 2021 snapshot when one is unavailable."""
    import urllib.error
    import urllib.request

    last = None
    for snap in (snapshot, *(s for s in WIKI_FALLBACK_SNAPSHOTS if s != snapshot)):
        req = urllib.request.Request(WIKI_URL.format(lang=lang, snap=snap), headers=UA)
        try:
            return urllib.request.urlopen(req, timeout=120), snap
        except urllib.error.HTTPError as e:
            last = e
    raise RuntimeError(f"no 2021 dump reachable for {lang}: {last}")


def wikipedia_dump(limit: int, seed: int, lang: str, snapshot: str = WIKI_SNAPSHOT) -> Iterator[dict]:
    """Lead paragraphs of articles from a dated Wikipedia dump. Encyclopaedic register."""
    import bz2
    import urllib.request

    stream, snapshot = _wiki_stream(lang, snapshot)
    dec = bz2.BZ2Decompressor()
    buf, n = "", 0
    with stream as r:
        while n < limit:
            chunk = r.read(1 << 20)
            if not chunk:
                return
            buf += dec.decompress(chunk).decode("utf-8", "replace")
            while n < limit:
                i = buf.find("</page>")
                if i < 0:
                    break
                page, buf = buf[: i + 7], buf[i + 7 :]
                if _WIKI_REDIRECT.search(page):
                    continue
                body, title = _WIKI_TEXT.search(page), _WIKI_TITLE.search(page)
                if not body or not title or ":" in title.group(1):
                    continue  # a namespace page, not an article
                paras = [" ".join(x.split()) for x in _strip_wikitext(body.group(1)).split("\n")]
                paras = [p for p in paras if _wiki_paragraph_ok(p, lang)]
                if not paras:
                    continue
                t = title.group(1)
                yield {
                    "id": f"wiki-{lang}-{snapshot}-{_sid(t)}",
                    "group": f"wiki-{lang}-{_sid(t)}",
                    "lang": lang,
                    "label": "human",
                    "domain": "expository",
                    "source": f"wikipedia/{lang}wiki-{snapshot} lead",
                    "model": "",
                    "text": paras[0],
                }
                n += 1


# mC4 is the only corpus with a real per-row timestamp in every target language, which
# is what lets it serve as dated human text. It is also raw web crawl: most of what it
# holds is search-engine bait. It enters only through the filter below, and it is
# labelled `web`, never `forum`, because it is not forum writing and must not be
# reported as if it were. For the twelve languages with no dated forum dump it is the
# only informal register available at all; see training/LANGUAGES.md.
# mC4's language labels are noisy: the Dutch shard serves English pages. A row that is
# not in the language it claims poisons that language's training set, so every row is
# checked twice - by script, and by the commonest function words of the language. The
# lists are small on purpose; they only have to separate the languages we collect.
STOPWORDS = {
    "en": ("the", "and", "of", "to", "in", "that", "is", "for", "with", "was"),
    "de": ("der", "die", "und", "den", "von", "mit", "das", "ist", "für", "nicht"),
    "es": ("de", "que", "la", "el", "en", "los", "por", "con", "para", "una"),
    "pt": ("de", "que", "não", "para", "com", "uma", "dos", "como", "mais", "por"),
    "fr": ("de", "les", "des", "est", "une", "pour", "dans", "que", "qui", "pas"),
    "it": ("di", "che", "il", "la", "per", "con", "non", "una", "sono", "del"),
    "nl": ("de", "het", "een", "van", "en", "is", "op", "dat", "niet", "met"),
    "pl": ("nie", "się", "jest", "jak", "przez", "dla", "tego", "która", "oraz", "który"),
    "tr": ("bir", "ve", "için", "ile", "bu", "olarak", "daha", "olan", "çok", "gibi"),
    "id": ("yang", "dan", "untuk", "dengan", "dari", "pada", "tidak", "ini", "akan", "adalah"),
    "ru": ("и", "в", "не", "на", "что", "с", "по", "как", "для", "это"),
    "ar": ("في", "من", "على", "أن", "التي", "هذا", "مع", "عن", "إلى", "كان"),
}
# Scripts that settle the question on their own.
SCRIPT_RANGES = {
    "ru": ((0x0400, 0x04FF),),
    "ar": ((0x0600, 0x06FF),),
    "zh": ((0x4E00, 0x9FFF),),
    "ja": ((0x3040, 0x30FF), (0x4E00, 0x9FFF)),
    "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF)),
    "hi": ((0x0900, 0x097F),),
}


def _script_share(text: str, ranges) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    hit = sum(1 for c in letters if any(lo <= ord(c) <= hi for lo, hi in ranges))
    return hit / len(letters)


def looks_like(lang: str, text: str) -> bool:
    """Whether `text` is plausibly written in `lang`. Cheap, and wrong on short text,
    so it is only applied to the paragraph-length rows the loaders keep."""
    sample = text[:2000]
    if lang in SCRIPT_RANGES and _script_share(sample, SCRIPT_RANGES[lang]) < 0.3:
        return False
    if lang == "ja" and _script_share(sample, ((0x3040, 0x30FF),)) < 0.05:
        return False  # kana separate Japanese from Chinese
    if lang == "zh" and _script_share(sample, ((0x3040, 0x30FF),)) > 0.05:
        return False
    words = [w.strip(".,;:!?\"'()[]").lower() for w in sample.split()]
    if not words or lang not in STOPWORDS:
        return True
    own = sum(1 for w in words if w in STOPWORDS[lang]) / len(words)
    rivals = max(
        (sum(1 for w in words if w in sw) / len(words) for other, sw in STOPWORDS.items() if other != lang),
        default=0.0,
    )
    return own >= 0.02 and own >= rivals


MC4_CUTOFF = "2022-01-01"
_MC4_SPAM = re.compile(
    r"cookie|privacy policy|all rights reserved|©|terms of service|sign up|log in|subscribe|"
    r"add to cart|free shipping|casino|viagra|click here",
    re.I,
)


def _mc4_paragraphs(text: str, lang: str) -> list[str]:
    """Only the lines that are paragraphs. A crawled page is mostly navigation, and
    keeping the whole page would train the model on menus."""
    out = []
    for line in (l.strip() for l in text.splitlines()):
        if not line:
            continue
        long_enough = len(line) >= 80 if lang in NO_SPACES else len(line.split()) >= 15
        if long_enough:
            out.append(" ".join(line.split()))
    return out


def _mc4_ok(text: str, lang: str) -> bool:
    """Prose, not a shop front. Crude and deliberately strict: the cost of dropping a
    good page is nothing, the cost of training on boilerplate is a worse detector."""
    if _MC4_SPAM.search(text[:2000]):
        return False
    lines = _mc4_paragraphs(text, lang)
    if len(lines) < 2:
        return False
    body = " ".join(lines)
    if lang in NO_SPACES:
        if not 200 <= len(body) <= 1200:
            return False
        stops = body.count("。") + body.count("！") + body.count("？")
    else:
        if not _ok(body, 60, 400):
            return False
        stops = body.count(". ") + body.count("! ") + body.count("? ")
    if stops < 3:  # a list of keywords has no sentences
        return False
    words = body.split()
    if words and len(set(words)) / len(words) < 0.4:  # keyword stuffing
        return False
    return sum(c.isdigit() for c in body) / max(len(body), 1) < 0.12


def mc4(limit: int, seed: int, lang: str) -> Iterator[dict]:
    """Dated web prose: `timestamp` is per row, and every row seen so far is 2017-2020."""
    from datasets import load_dataset

    ds = load_dataset("allenai/c4", lang, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2_000)
    n = 0
    for r in ds:
        ts = str(r.get("timestamp", ""))
        if not ts or ts >= MC4_CUTOFF:
            continue
        if not _mc4_ok(r["text"], lang) or not looks_like(lang, r["text"]):
            continue
        body = " ".join(_mc4_paragraphs(r["text"], lang))
        yield {
            "id": f"mc4-{lang}-{_sid(r.get('url', ''), ts)}",
            "group": f"mc4-{lang}-{_sid(r.get('url', ''))}",
            "lang": lang,
            "label": "human",
            "domain": "web",
            "source": f"mc4/{lang} {ts[:7]}",
            "model": "",
            "text": body,
        }
        n += 1
        if n >= limit:
            return


# News with a per-row date, in five of the target languages. The files live off the
# hub, at the address the MLSUM authors published; the repository's loading script is
# not used. Licence: the corpus is distributed for research, the articles stay under
# the publishers' copyright, so these rows train the model and are never redistributed.
MLSUM_URL = "https://gitlab.lip6.fr/scialom/mlsum_data/-/raw/master/MLSUM/{code}_{split}.jsonl?inline=false"
MLSUM_CODE = {"de": "de", "es": "es", "fr": "fr", "ru": "ru", "tr": "tu"}


def _mlsum_year(date: str) -> int | None:
    """MLSUM dates are dd/mm/yyyy, sometimes with a time after them."""
    part = date.split()[0] if date else ""
    bits = part.split("/")
    return int(bits[2]) if len(bits) == 3 and bits[2].isdigit() else None


def mlsum(limit: int, seed: int, lang: str) -> Iterator[dict]:
    """News prose, dated per row. Every row in this corpus predates 2022 by
    construction, and the year is checked anyway."""
    import urllib.request

    code = MLSUM_CODE[lang]
    n = 0
    for split in ("val", "test", "train"):
        url = MLSUM_URL.format(code=code, split=split)
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r:
            for line in r:
                if n >= limit:
                    return
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                year = _mlsum_year(str(d.get("date", "")))
                if year is None or year >= 2022:
                    continue
                text = _clean(d.get("text", ""))
                if not _ok(text, 60, 600) or not looks_like(lang, text):
                    continue
                yield {
                    "id": f"mlsum-{lang}-{_sid(d.get('url', ''), text[:80])}",
                    "group": f"mlsum-{lang}-{_sid(d.get('url', ''))}",
                    "lang": lang,
                    "label": "human",
                    "domain": "news",
                    "source": f"mlsum/{lang} {year}",
                    "model": "",
                    "text": text,
                }
                n += 1


# Public-domain literature in six languages, as passages rather than whole books.
# Fiction was the weakest domain in the round 0 evaluation and the existing Gutenberg
# loader covers only English and German by hand-picked id.
GUTENBERG_MULTI_LANGS = ("es", "pt", "fr", "de", "it", "nl")


def _passages(text: str, lang: str, words: int = 90) -> list[str]:
    """Cut a running text into passages of about `words` words on sentence ends.

    The books in this corpus are hard-wrapped with no blank lines, so there are no
    paragraphs to find: the text is one stream and has to be cut deliberately.
    """
    body = _clean(text)
    parts = re.split(r"(?<=[.!?\u3002\uff01\uff1f])\s+", body)
    out, buf, n = [], [], 0
    for sentence in parts:
        buf.append(sentence)
        n += len(sentence) if lang in NO_SPACES else len(sentence.split())
        if n >= (words * 4 if lang in NO_SPACES else words):
            out.append(" ".join(buf))
            buf, n = [], 0
    return out


def gutenberg_multi(limit: int, seed: int, lang: str) -> Iterator[dict]:
    """Passages from Project Gutenberg books in `lang`. The prose predates 1930; the
    per-row `issued` date is the digitisation date and is kept in the source string."""
    from datasets import load_dataset

    ds = load_dataset("sedthh/gutenberg_multilang", split="train", streaming=True)
    rng = random.Random(seed)
    n = 0
    for row in ds:
        meta = row.get("METADATA")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except ValueError:
                continue
        if not isinstance(meta, dict) or meta.get("language") != lang:
            continue
        body = row.get("TEXT") or ""
        # The first pages are a licence header and a table of contents.
        passages = [p for p in _passages(body[3000:], lang) if _ok(p, 60, 400) and looks_like(lang, p)]
        if not passages:
            continue
        book = str(meta.get("text_id", ""))
        for p in rng.sample(passages, min(3, len(passages))):
            yield {
                "id": f"gutenberg-{lang}-{book}-{_sid(p[:80])}",
                "group": f"gutenberg-{lang}-{book}",
                "lang": lang,
                "label": "human",
                "domain": "literary",
                "source": f"gutenberg_multilang/{lang} {str(meta.get('issued', ''))[:10]}",
                "model": "",
                "text": p,
            }
            n += 1
            if n >= limit:
                return


# EU legal acts, one file per language, with the year inside the CELEX id: sector
# digit, then four digits of year. Legal prose is formulaic, so it is a narrow slice
# of a language rather than general human writing, and the per-language table reports
# it as its own domain.
EURLEX_MULTI_LANGS = ("es", "pt", "fr", "de", "it", "nl", "pl")
EURLEX_MULTI_FILE = "text_data/{LANG}/3_clean.parquet"  # sector 3: secondary legislation
_CELEX_YEAR = re.compile(r"^\d(\d{4})")


def eurlex_multi(limit: int, seed: int, lang: str) -> Iterator[dict]:
    """Paragraphs of EU acts in `lang`, dated by the year in the CELEX id."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "ddrg/super_eurlex", EURLEX_MULTI_FILE.format(LANG=lang.upper()), repo_type="dataset"
    )
    rng = random.Random(seed)
    n = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        for row in batch.to_pylist():
            celex = str(row.get("celex_id", ""))
            m = _CELEX_YEAR.match(celex)
            if not m or int(m.group(1)) >= 2022:
                continue
            paras = [_clean(p) for p in (row.get("text_cleaned") or "").split("\n\n")]
            paras = [p for p in paras if _ok(p, 60, 400) and looks_like(lang, p)]
            if not paras:
                continue
            for p in rng.sample(paras, min(2, len(paras))):
                yield {
                    "id": f"eurlex-{lang}-{celex}-{_sid(p[:80])}",
                    "group": f"eurlex-{lang}-{celex}",
                    "lang": lang,
                    "label": "human",
                    "domain": "legal",
                    "source": f"super_eurlex/{lang} {m.group(1)}",
                    "model": "",
                    "text": p,
                }
                n += 1
                if n >= limit:
                    return


def id_newspapers(limit: int, seed: int) -> Iterator[dict]:
    """Indonesian news with a per-row date, 2016 to 2018. The cleanest dated source
    Indonesian has outside Wikipedia."""
    from datasets import load_dataset

    ds = load_dataset("community-datasets/id_newspapers_2018", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2_000)
    n = 0
    for r in ds:
        date = str(r.get("date", ""))
        if not date or date[:4] >= "2022":
            continue
        text = _clean(r.get("content") or r.get("text") or "")
        if not _ok(text, 60, 600) or not looks_like("id", text):
            continue
        yield {
            "id": f"idnews-{_sid(str(r.get('url', '')), text[:80])}",
            "group": f"idnews-{_sid(str(r.get('url', '')))}",
            "lang": "id",
            "label": "human",
            "domain": "news",
            "source": f"id_newspapers_2018 {date[:7]}",
            "model": "",
            "text": text,
        }
        n += 1
        if n >= limit:
            return


# Localized Stack Exchange dumps: the only dated forum writing available in any
# language other than English, and only these four have one. Every post carries a
# CreationDate, so the pre-2022 filter is per row rather than per snapshot. The archive
# is downloaded once into ~/.cache/botest/dumps and Posts.xml is streamed straight out
# of it into the parser, so the uncompressed XML never touches the disk.
SE_SITES = {
    "es": "es.stackoverflow.com",
    "pt": "pt.stackoverflow.com",
    "ru": "ru.stackoverflow.com",
    "ja": "ja.stackoverflow.com",
}
SE_URL = "https://archive.org/download/stackexchange/{site}.7z"
SE_CACHE = Path.home() / ".cache" / "botest" / "dumps"
_SE_CODE = re.compile(r"<(pre|code)\b.*?</\1>", re.S | re.I)
_SE_TAG = re.compile(r"<[^>]+>")


def _se_body(html_body: str) -> str:
    """Post HTML to prose: code blocks out, tags out, entities resolved."""
    return _clean(html.unescape(_SE_TAG.sub(" ", _SE_CODE.sub(" ", html_body))))


def _se_archive(site: str) -> Path:
    import urllib.request

    SE_CACHE.mkdir(parents=True, exist_ok=True)
    path = SE_CACHE / f"{site}.7z"
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    req = urllib.request.Request(SE_URL.format(site=site), headers=UA)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as out:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            out.write(chunk)
    tmp.rename(path)
    return path


def stackexchange_local(limit: int, seed: int, lang: str, keep_archive: bool = True) -> Iterator[dict]:
    """Questions and answers from the localized Stack Overflow of `lang`, created
    before 2022. Forum register, which most languages have no dated source for."""
    import subprocess
    import xml.etree.ElementTree as ET

    # The archive is kept in ~/.cache/botest/dumps: a language's data is built three
    # times in one run and re-downloading half a gigabyte each time is the slowest part
    # of the round. Delete that directory when the round is over.
    site = SE_SITES[lang]
    archive = _se_archive(site)
    proc = subprocess.Popen(
        ["7z", "e", "-so", str(archive), "Posts.xml"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    n = 0
    try:
        for _, el in ET.iterparse(proc.stdout, events=("end",)):
            if el.tag != "row":
                continue
            created = el.get("CreationDate", "")
            body = _se_body(el.get("Body", ""))
            post_id = el.get("Id", "")
            parent = el.get("ParentId") or post_id
            el.clear()
            if not created or created >= "2022-01-01":
                continue
            if not _ok(body, 50, 400) if lang not in NO_SPACES else not (150 <= len(body) <= 1200):
                continue
            if not looks_like(lang, body):
                continue
            yield {
                "id": f"se-{lang}-{post_id}",
                "group": f"se-{lang}-{parent}",  # a question and its answers stay together
                "lang": lang,
                "label": "human",
                "domain": "forum",
                "source": f"{site} {created[:4]}",
                "model": "",
                "text": body,
            }
            n += 1
            if n >= limit:
                return
    finally:
        proc.stdout.close()
        proc.terminate()
        if not keep_archive:
            archive.unlink(missing_ok=True)


GUTENBERG = {
    # Public domain by age. Ids checked on 2026-09-22.
    "en": [849, 8092, 205, 64317, 22381, 1342, 1661, 308, 2701, 74, 76, 84, 98, 158, 345, 768, 1080, 1260, 1400, 2542,
           2591, 2814, 3207, 4300, 5200, 6130, 11, 12, 16, 23, 43, 55, 120, 174, 219, 236, 244, 730, 996, 1232],
    "de": [22367, 5323, 34811, 2229, 21000, 7200, 6540, 12108, 19778, 24966, 8688, 30123, 13108, 16264, 34288, 20575,
           19244, 9515, 15768, 17140, 26073, 31402, 11292, 24329, 36531, 12904],
}


def gutenberg(limit: int, seed: int, lang: str) -> Iterator[dict]:
    """Literary and essayistic human prose, public domain, from Project Gutenberg.
    Fiction is the weakest domain in the round 0 evaluation and no literary text was
    in the training data."""
    import urllib.error

    rng = random.Random(seed)
    ids = list(GUTENBERG[lang])
    rng.shuffle(ids)
    per = max(1, limit // max(1, len(ids)))
    n = 0
    for book in ids:
        try:
            raw = _get(f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt").decode("utf-8-sig", "replace")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            continue
        import re as _re

        start = _re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw)
        end = _re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", raw)
        body = raw[start.end() if start else 0 : end.start() if end else len(raw)]
        paras = []
        for block in _re.split(r"\r?\n\s*\r?\n", body):
            text = _clean(_re.sub(r"_(.+?)_", r"\1", block))
            quotes = sum(text.count(q) for q in ['"', "\u201c", "\u201d", "\u201e", "\u00bb", "\u00ab"])
            if _ok(text, 50, 400) and quotes <= 4 and not text.isupper() and "[Illustration" not in text:
                paras.append(text)
        rng.shuffle(paras)
        for i, text in enumerate(paras[:per]):
            yield {
                "id": f"pg-{lang}-{book}-{i:04d}",
                "group": f"pg-{book}",
                "lang": lang,
                "label": "human",
                "domain": "literary",
                "source": f"gutenberg/{book}",
                "model": "",
                "text": text,
            }
            n += 1
            if n >= limit:
                return


# --- held-out evaluation only: human domains that never enter training ----------------


def arxiv_2021(limit: int, seed: int) -> Iterator[dict]:
    """arXiv abstracts up to 2021 (gfissore/arxiv-abstracts-2021). Technical human prose."""
    ds = _parquet("gfissore/arxiv-abstracts-2021", "default", "train", seed, 10_000)
    n = 0
    for r in ds:
        text = _clean(r["abstract"] or "")
        if not _ok(text, 60, 400):
            continue
        yield {
            "id": "arxiv-" + str(r["id"]),
            "group": "arxiv-" + str(r["id"]),
            "lang": "en",
            "label": "human",
            "domain": "technical",
            "source": "arxiv_abstracts_2021",
            "model": "",
            "dated": "<=2021 (dataset cutoff)",
            "text": text,
        }
        n += 1
        if n >= limit:
            return


def stackexchange_pre2022(limit: int, seed: int) -> Iterator[dict]:
    """Stack Exchange posts written before 2022 (common-pile/stackexchange, CC-BY-SA). Forum prose."""
    ds = _parquet("common-pile/stackexchange", "default", "train", seed, 10_000)
    n = 0
    for r in ds:
        if not str(r.get("created", "")).startswith(("2008", "2009", "201", "2020", "2021")):
            continue
        body = _clean((r["text"] or "").split("\n", 1)[-1])
        if not _ok(body, 60, 400) or "```" in body:
            continue
        yield {
            "id": "se-" + str(r["id"]),
            "group": "se-" + str(r["id"]),
            "lang": "en",
            "label": "human",
            "domain": "forum",
            "source": "stackexchange_pre2022",
            "model": "",
            "dated": str(r.get("created", ""))[:10],
            "text": body,
        }
        n += 1
        if n >= limit:
            return


def _se_site(r: dict) -> str:
    m = r.get("metadata")
    if isinstance(m, str):
        import ast

        try:
            m = ast.literal_eval(m)
        except (ValueError, SyntaxError):
            return ""
    return (m or {}).get("site", "") if isinstance(m, dict) else ""


# Sites whose posts make up the frozen held-out forum set. Training never draws from them.
HELDOUT_SE_SITES = {"stackoverflow.com", "superuser.com", "serverfault.com", "askubuntu.com", "unix.stackexchange.com"}


def stackexchange_train(limit: int, seed: int) -> Iterator[dict]:
    """Stack Exchange posts written before 2022, from sites outside the frozen held-out
    set (common-pile/stackexchange, CC-BY-SA). Forum prose for training: the held-out
    forum false-positive rate is 28% because no forum writing was in training."""
    ds = _parquet("common-pile/stackexchange", "default", "train", seed + 101, 10_000)
    n = 0
    for r in ds:
        created = str(r.get("created", ""))
        if not created.startswith(("2008", "2009", "201", "2020", "2021")):
            continue
        site = _se_site(r)
        if not site or site in HELDOUT_SE_SITES:
            continue
        body = _clean((r["text"] or "").split("\n", 1)[-1])
        if not _ok(body, 50, 400) or "```" in body:
            continue
        yield {
            "id": "setrain-" + str(r["id"]),
            "group": "setrain-" + str(r["id"]),
            "lang": "en",
            "label": "human",
            "domain": "forum",
            "source": f"stackexchange_train/{site}",
            "model": "",
            "dated": created[:10],
            "text": body,
        }
        n += 1
        if n >= limit:
            return


#: Subreddits whose language is the one named, for the casual register. They are picked
#: by community rather than by a language detector so a thread stays in one language, and
#: `looks_like` still checks each row. English draws from general-interest subreddits
#: rather than a national one.
CASUAL_SUBREDDITS = {
    "en": {"AskReddit", "explainlikeimfive", "todayilearned", "casualconversation", "relationships"},
    "de": {"de", "german", "Austria", "Switzerland", "FragReddit"},
    "fr": {"france", "rance", "AskFrance", "QuebecLibre"},
    "es": {"espanol", "es", "mexico", "argentina", "chile", "spain"},
    "pt": {"portugal", "brasil", "desabafos", "brasilivre"},
    "it": {"italy", "ItalyInformatica", "oknotizie"},
    "nl": {"thenetherlands", "Netherlands", "belgium", "nederlands"},
    "pl": {"Polska", "polish", "Polska_Wpz"},
    "tr": {"Turkey", "KGBTR", "turkish"},
    # Thin by construction: r/indonesia barely existed in 2012-2016, and a scan that
    # yields 3,000 comments in German returns under 60 in seven minutes here. Indonesian
    # keeps roughly 900 and its casual numbers carry a wider interval than the rest; the
    # era, not the loader, is the limit.
    "id": {"indonesia", "indonesian"},
}
#: Monthly files to draw from. Pushshift ships one parquet per month and every one of
#: these predates 2022 by construction, which is what makes the set usable as human
#: ground truth rather than only as training material.
#: This mirror ships 2012-01 to 2016-02, so every row predates 2022 by a wide margin.
CASUAL_MONTHS = ("2013-06", "2014-03", "2014-10", "2015-05", "2015-11", "2016-02")


def reddit_casual(limit: int, seed: int, lang: str) -> Iterator[dict]:
    """Reddit comments in `lang`, from the language's own subreddits, before 2022.

    The casual register: short, lowercase, run-on, unedited writing. Every other human
    source this project holds is a published document - encyclopaedia, news, legal,
    literary, forum answers - and a detector measured only on those says nothing about
    the register most people actually paste into it.

    Dating is per row (`created_utc`) and per file (Pushshift ships one parquet a month),
    so both hold. The dataset card carries no licence field; Frane ruled on 2026-10-06
    that a missing card field is not on its own a reason to reject a source, and the
    decision is recorded in LANGUAGES.md.
    """
    import datetime as _dt

    subs = {x.lower() for x in CASUAL_SUBREDDITS.get(lang, set())}
    if not subs:
        return
    rng = random.Random(seed + 909)
    months = list(CASUAL_MONTHS)
    rng.shuffle(months)
    n = 0
    for month in months:
        # Straight from the main branch: this set already ships parquet, one file a
        # month, so it needs neither the convert branch nor a loading script.
        try:
            from datasets import load_dataset

            ds = load_dataset(
                "fddemarco/pushshift-reddit-comments",
                data_files={"train": f"data/RC_{month}.parquet"},
                split="train",
                streaming=True,
            ).shuffle(seed=seed, buffer_size=50_000)
        except Exception:
            continue
        for r in ds:
            if str(r.get("subreddit", "")).lower() not in subs:
                continue
            body = _clean(r.get("body") or "")
            if body in ("[deleted]", "[removed]") or not _ok(body, 25, 300):
                continue
            if not looks_like(lang, body):
                continue
            try:
                when = _dt.datetime.utcfromtimestamp(int(r["created_utc"])).strftime("%Y-%m-%d")
            except Exception:
                when = month
            if when >= "2022-01-01":
                continue
            yield {
                "id": f"rc-{lang}-{r['id']}",
                "group": f"rc-{lang}-{r['link_id']}",   # one thread stays together
                "lang": lang,
                "label": "human",
                "domain": "casual",
                "source": f"pushshift/r/{r['subreddit']} {when[:7]}",
                "model": "",
                "dated": when,
                "text": body,
            }
            n += 1
            if n >= limit:
                return


def reddit_tldr(limit: int, seed: int) -> Iterator[dict]:
    """Reddit posts from the Webis-TLDR-17 corpus (webis/tldr-17, CC-BY-4.0), crawled
    from submissions up to 2016. Conversational human prose, pre-2022 by construction."""
    ds = _parquet("webis/tldr-17", "default", "train", seed + 202, 20_000)
    n = 0
    for r in ds:
        text = _clean(r.get("content") or r.get("body") or "")
        if not _ok(text, 50, 400):
            continue
        yield {
            "id": "tldr-" + str(r["id"]),
            "group": "tldr-" + str(r["id"]),
            "lang": "en",
            "label": "human",
            "domain": "forum",
            "source": "webis_tldr17/" + str(r.get("subreddit", "")),
            "model": "",
            "dated": "<=2016 (corpus crawl)",
            "text": text,
        }
        n += 1
        if n >= limit:
            return


def ubuntu_dialogue(limit: int, seed: int) -> Iterator[dict]:
    """Ubuntu Dialogue turns (sedthh/ubuntu_dialogue_qa), IRC logs from 2004 to 2015.
    Short conversational human text, pre-2022 by construction."""
    ds = _parquet("sedthh/ubuntu_dialogue_qa", "default", "train", seed + 303, 5_000)
    n = 0
    for i, r in enumerate(ds):
        text = _clean(f"{r['INSTRUCTION']} {r['RESPONSE']}")
        if not _ok(text, 40, 300):
            continue
        yield {
            "id": f"ubuntu-{i}",
            "group": f"ubuntu-{i}",
            "lang": "en",
            "label": "human",
            "domain": "conversational",
            "source": "ubuntu_dialogue",
            "model": "",
            "dated": "2004 to 2015 (IRC logs)",
            "text": text,
        }
        n += 1
        if n >= limit:
            return


def essay_mill(limit: int, seed: int) -> Iterator[dict]:
    """Template student essays written for an essay site (qwedsacf/ivypanda-essays).
    Formulaic human prose, the kind a detector most easily mistakes for generated text."""
    ds = _parquet("qwedsacf/ivypanda-essays", "default", "train", seed, 5_000)
    n = 0
    for i, r in enumerate(ds):
        paras = [p for p in (_clean(x) for x in (r["TEXT"] or "").split("\n")) if _ok(p, 60, 350)]
        for j, p in enumerate(paras[:2]):
            yield {
                "id": f"essay-{i}-{j}",
                "group": f"essay-{i}",
                "lang": "en",
                "label": "human",
                "domain": "essay_template",
                "source": "ivypanda_essays",
                "model": "",
                # No per-row dates and the dump was uploaded in January 2023, after
                # generated text entered essay sites. Provenance unverified.
                "dated": "unknown",
                "text": p,
            }
            n += 1
        if n >= limit:
            return


def raid_test(limit: int, seed: int) -> Iterator[dict]:
    """RAID's test split, which is unlabelled: the benchmark keeps the labels and scores
    submissions itself. It carries an id and a generation and nothing else, so it is not
    a training source and not an evaluation set we can score - it is only the input to
    `eval/raid_submit.py`. The rows below carry `label: "unknown"` to make that plain."""
    ds = _parquet("liamdugan/raid", "raid_test", "test", seed, 20_000)
    n = 0
    for r in ds:
        text = _clean(r.get("generation") or "")
        if not _ok(text):
            continue
        yield {
            "id": "raidtest-" + r["id"],
            "group": "raidtest-" + r["id"],
            "lang": "en",
            "label": "unknown",
            "domain": "unknown",
            "source": "raid_test",
            "model": "",
            "text": text,
        }
        n += 1
        if n >= limit:
            return


# --- this repository -------------------------------------------------------------------


def fixtures(limit: int, seed: int) -> Iterator[dict]:
    """The repository fixtures, including the polished pairs. Small; mainly for smoke runs."""
    fx = REPO / "fixtures"
    n = 0
    for sub, label in (("human", "human"), ("llm", "ai")):
        for lang in ("en", "de"):
            p = fx / sub / f"{lang}.jsonl"
            for line in p.read_text().splitlines() if p.exists() else []:
                r = json.loads(line)
                yield {
                    "id": "fx-" + r["id"],
                    "group": "fx-" + r["id"],
                    "lang": r["lang"],
                    "label": label,
                    "domain": r["domain"],
                    "source": "fixtures/" + sub,
                    "model": r.get("model", ""),
                    "text": r["text"],
                }
                n += 1
    pairs = fx / "polished" / "pairs.jsonl"
    for line in pairs.read_text().splitlines() if pairs.exists() else []:
        r = json.loads(line)
        yield {
            "id": f"fx-{r['id']}-{r['pass']}",
            "group": "fx-" + r["id"],
            "lang": r["lang"],
            "label": "polished",
            "domain": "polished",
            "source": f"fixtures/polished/{r['pass']}",
            "model": r["polish_model"],
            "text": r["polished"],
            "human_text": r["human"],
        }
        n += 1
        if n >= limit:
            return


def jsonl(path: str) -> Callable[[int, int], Iterator[dict]]:
    """Records already in the normalised shape, such as the output of gen.py or mine.py."""

    def load(limit: int, seed: int) -> Iterator[dict]:
        for i, line in enumerate(Path(path).read_text().splitlines()):
            if i >= limit:
                return
            yield json.loads(line)

    return load


SOURCES: dict[str, Source] = {
    "raid": Source("raid", "MIT", "PARTLY UNVERIFIED: human side mixes pre- and post-2022 text (2023 abstracts seen)", raid),
    "raid_adversarial": Source(
        "raid_adversarial",
        "MIT",
        "as raid",
        lambda limit, seed: raid(limit, seed, attacks=("paraphrase", "synonym", "homoglyph", "whitespace", "article_deletion")),
    ),
    "mage": Source("mage", "Apache-2.0", "human side collected before 2023 from pre-existing corpora", mage),
    "hc3": Source("hc3", "CC-BY-SA-4.0", "human answers predate ChatGPT; collected December 2022", hc3),
    "eurlex_en": Source("eurlex_en", "CC-BY-SA-4.0", "EU acts up to 2019", lambda l, s: eurlex(l, s, "en")),
    "eurlex_de": Source("eurlex_de", "CC-BY-SA-4.0", "EU acts up to 2019", lambda l, s: eurlex(l, s, "de")),
    "federal_register": Source("federal_register", "public domain", "2010 to 2021 by publication date", federal_register),
    "wiki_en": Source("wiki_en", "CC-BY-SA", "SQuAD Wikipedia passages (2016) and SciGen abstracts via MAGE", lambda l, s: wikipedia_2021(l, s, "en")),
    "wiki_de": Source(
        "wiki_de",
        "CC-BY-SA",
        "PARTLY UNVERIFIED: 2023-11 snapshot, lead paragraphs, most predate 2022 but no per-row date",
        lambda l, s: wikipedia_2021(l, s, "de"),
    ),
    "gutenberg_en": Source("gutenberg_en", "public domain", "books published before 1929", lambda l, s: gutenberg(l, s, "en")),
    "gutenberg_de": Source("gutenberg_de", "public domain", "authors dead more than 70 years", lambda l, s: gutenberg(l, s, "de")),
    "stackexchange_train": Source(
        "stackexchange_train", "CC-BY-SA", "posts created before 2022, sites outside the frozen held-out set", stackexchange_train
    ),
    "reddit_tldr": Source("reddit_tldr", "CC-BY-4.0", "Reddit submissions up to 2016 (Webis-TLDR-17)", reddit_tldr),
    **{
        f"casual_{l}": Source(
            f"casual_{l}",
            "none declared on the card; see LANGUAGES.md",
            f"Reddit comments in {l} from that language's own subreddits, 2012-2016",
            (lambda limit, seed, _l=l: reddit_casual(limit, seed, _l)),
        )
        for l in CASUAL_SUBREDDITS
    },
    "ubuntu_dialogue": Source("ubuntu_dialogue", "see dataset card", "IRC logs 2004 to 2015", ubuntu_dialogue),
    "arxiv_2021": Source("arxiv_2021", "arXiv terms", "submissions up to 2021", arxiv_2021),
    "stackexchange_pre2022": Source("stackexchange_pre2022", "CC-BY-SA", "posts created before 2022", stackexchange_pre2022),
    "essay_mill": Source(
        "essay_mill",
        "see dataset card",
        "UNVERIFIED: no per-row dates, dump uploaded 2023-01, so it may contain generated essays",
        essay_mill,
    ),
    "raid_test": Source(
        "raid_test", "MIT", "RAID test split: unlabelled, for submission only, never training", raid_test
    ),
    # One Wikipedia source per target language, from the dated 2021 dumps. See
    # training/LANGUAGES.md for what else each language has and what it lacks.
    **{
        f"wiki_{lang}_2021": Source(
            f"wiki_{lang}_2021",
            "CC-BY-SA-3.0",
            f"{WIKI_SNAPSHOT} dump: the snapshot date is in the item id and the file name",
            (lambda lang: lambda l, s: wikipedia_dump(l, s, lang))(lang),
        )
        for lang in ("es", "pt", "fr", "de", "it", "nl", "pl", "ru", "tr", "id", "zh", "ja", "ko", "ar")
    },
    **{
        f"mlsum_{lang}": Source(
            f"mlsum_{lang}",
            "research use; articles stay under the publishers' copyright",
            "per-row publication date, all before 2022 and checked per row",
            (lambda lang: lambda l, s: mlsum(l, s, lang))(lang),
        )
        for lang in MLSUM_CODE
    },
    **{
        f"mc4_{lang}": Source(
            f"mc4_{lang}",
            "ODC-BY",
            "per-row crawl timestamp, 2017 to 2020, checked per row",
            (lambda lang: lambda l, s: mc4(l, s, lang))(lang),
        )
        for lang in ("es", "pt", "fr", "de", "it", "nl", "pl", "ru", "tr", "id", "zh", "ja", "ko", "ar")
    },
    **{
        f"gutenberg_{lang}_multi": Source(
            f"gutenberg_{lang}_multi",
            "public domain (MIT packaging)",
            "prose published before 1930; the per-row date is the digitisation date",
            (lambda lang: lambda l, s: gutenberg_multi(l, s, lang))(lang),
        )
        for lang in GUTENBERG_MULTI_LANGS
    },
    **{
        f"eurlex_{lang}_multi": Source(
            f"eurlex_{lang}_multi",
            "MIT packaging; EU acts",
            "year inside the CELEX id, checked per row",
            (lambda lang: lambda l, s: eurlex_multi(l, s, lang))(lang),
        )
        for lang in EURLEX_MULTI_LANGS
    },
    "id_newspapers": Source(
        "id_newspapers", "CC-BY-4.0", "per-row publication date, 2016 to 2018", id_newspapers
    ),
    **{
        f"se_{lang}": Source(
            f"se_{lang}",
            "CC-BY-SA-4.0",
            "per-post CreationDate, filtered to before 2022",
            (lambda lang: lambda l, s: stackexchange_local(l, s, lang))(lang),
        )
        for lang in SE_SITES
    },
    "fixtures": Source("fixtures", "public domain and own", "see fixtures/README.md", fixtures),
}


def split_of(group: str, val: float = 0.1, test: float = 0.1) -> str:
    """Deterministic split by leakage group."""
    h = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"
