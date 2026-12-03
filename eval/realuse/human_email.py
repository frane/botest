#!/usr/bin/env python3
"""Build the human email sets: Enron sent mail (en, 2000-2002) and the localized Ubuntu
mailing lists (9 languages, before 2022). Both predate generated text.

Only the author's own words are kept: quoted lines, attribution lines, forwarded parts,
signatures and list footers are cut. Technical messages (logs, commands, code) are dropped.
The split is by author mailbox (Enron) or by thread (lists), so no thread or mailbox sits
on both sides: 20% held-out (test only, never trained on), 80% train.

    python -I eval/realuse/human_email.py training/runs/email/raw training/runs/email
"""
import collections, email, glob, gzip, hashlib, json, os, re, sys, random
from email.header import decode_header, make_header

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mojibake import fix as fix_mojibake  # noqa: E402

LISTS = {"ubuntu-users": "en", "ubuntu-de": "de", "kubuntu-de": "de", "ubuntu-es": "es",
         "kubuntu-es": "es", "ubuntu-fr": "fr", "ubuntu-it": "it", "ubuntu-nl": "nl",
         "ubuntu-pl": "pl", "ubuntu-br": "pt", "ubuntu-pt": "pt", "ubuntu-tr": "tr"}
STOP = {
    "en": "the and to of is that it for you have with this not be are on but can",
    "de": "und die der ich das ist nicht ein es zu mit den auf du sich auch",
    "es": "de que el la en y los se no un por con las una para es",
    "fr": "de la le et les des un une que pas je est en pour qui il",
    "it": "di che il la non per un una è con sono mi ho del si",
    "nl": "de het een en van ik is dat niet je op te met voor maar",
    "pl": "nie się i w na to jest że z do jak ale mam co tak",
    "pt": "de que não o a e do da um uma para com é em os",
    "tr": "bir ve bu için de da ne ile ama çok var mı ben olarak gibi",
}
STOP = {k: set(v.split()) for k, v in STOP.items()}
ATTRIB = re.compile(r"(wrote|schrieb|escribió|a écrit|ha scritto|schreef|napisał|napisała|escreveu|yazdı|"
                    r"écrit|scrisse|geschreven|Original Message|Forwarded by|Ursprüngliche Nachricht|"
                    r"Mensaje original|Message d'origine|Messaggio originale|Mensagem original)\b.*$", re.I)
CUT = re.compile(r"^(-- ?$|_{5,}|-{5,}|={5,}|.*mailing list$|From: |De: |Von: |Da: |Van: |Od: |Kimden: |Sent from my)")
TECH = re.compile(r"(\$ |# |sudo |apt|/dev/|/etc/|/usr/|/home/|\.conf|\.sh\b|0x[0-9a-f]|\[\s*\d+\.\d+\]|\w+\(\)|"
                  r"[{};]$|^\s{4,}\S|https?://|\w+@\w+|\bat\b \S+\.(com|org|net))", re.I)


LEGACY = {"pl": "iso-8859-2", "tr": "iso-8859-9"}
# A quote header: a line naming the quoted author's (obfuscated) address, or a date-led
# "On ... / Am ... / Op ..." line, possibly wrapped onto the next line.
QUOTE_HEAD = re.compile(r"(<?\S+ (at|op|en|chez|presso|w|em) \S+\.\w+>?|\b(writes|schreibt|escribe|écrit|scrive|schrijft|pisze|escreve|yazıyor):?$)", re.I)


def decode(payload: bytes, charset, lang: str) -> str:
    for cs in (charset, "utf-8"):
        if cs:
            try:
                return payload.decode(cs)
            except (LookupError, UnicodeDecodeError):
                pass
    return payload.decode(LEGACY.get(lang, "cp1252"), "replace")


def clean(body: str) -> str:
    out = []
    for line in body.replace("\r", "").split("\n"):
        s = line.strip()
        if CUT.match(s) or (ATTRIB.search(s) or QUOTE_HEAD.search(s)) and len(s) < 200:
            break
        if s.startswith(">") or s.startswith("|"):
            continue
        out.append(line.rstrip())
    return unwrap(re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip())


def unwrap(text: str) -> str:
    """Undo the hard wrap at ~72-80 columns that old mail clients add, and double spaces,
    so line breaks and spacing are not a cue for "human" that modern mail lacks."""
    paras = []
    for para in text.split("\n\n"):
        lines = para.split("\n")
        long = [l for l in lines[:-1] if len(l) >= 55]
        if len(lines) > 1 and len(long) >= 0.6 * (len(lines) - 1):
            para = " ".join(l.strip() for l in lines)
        paras.append(re.sub(r"(?<=\S) {2,}", " ", para))
    return "\n\n".join(paras)


def ok(text: str, lang: str) -> bool:
    words = text.split()
    if not 15 <= len(words) <= 400 or "\ufffd" in text:
        return False
    lines = [l for l in text.split("\n") if l.strip()]
    if sum(bool(TECH.search(l)) for l in lines) > 0:   # strict: any technical line drops the message
        return False
    letters = sum(c.isalpha() for c in text)
    if letters / max(1, len(text)) < 0.7:
        return False
    low = [w.strip(".,!?;:()\"'").lower() for w in words]
    share = {l: sum(w in s for w in low) / len(low) for l, s in STOP.items()}
    return max(share, key=share.get) == lang and share[lang] >= 0.12


def bucket(key: str) -> str:
    return "heldout" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 5 == 0 else "train"


def norm_subject(s: str) -> str:
    return re.sub(r"^((re|aw|r|rif|res|odp|ynt|fwd?|wg|tr)\s*:\s*|\[[^\]]*\]\s*)+", "", s.strip(), flags=re.I).lower()


def enron(raw: str):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(os.path.join(raw, "enron", "*.parquet"))):
        t = pq.read_table(f, columns=["file_name", "body", "subject"]).to_pylist()
        for r in t:
            folder = r["file_name"].split("/")
            if len(folder) < 2 or folder[1] not in ("_sent_mail", "sent", "sent_items"):
                continue
            yield "en", "enron", folder[0], clean(r["body"] or "")


def lists(raw: str):
    for name, lang in LISTS.items():
        for f in sorted(glob.glob(os.path.join(raw, "ubuntu", name, "*.txt*"))):
            data = gzip.open(f).read() if f.endswith(".gz") else open(f, "rb").read()
            for raw_msg in re.split(rb"(?m)^From \S.*\d{4}\r?\n", data):
                if not raw_msg.strip():
                    continue
                m = email.message_from_bytes(raw_msg)
                if True:
                    try:
                        subj = str(make_header(decode_header(m.get("subject", ""))))
                    except Exception:
                        subj = str(m.get("subject", ""))
                    part = m
                    if m.is_multipart():
                        part = next((p for p in m.walk() if p.get_content_type() == "text/plain"), None)
                        if part is None:
                            continue
                    payload = part.get_payload(decode=True) or b""
                    body = decode(payload, part.get_content_charset(), lang)
                    yield lang, name, name + "|" + norm_subject(subj), clean(body)


def main():
    raw, out = sys.argv[1], sys.argv[2]
    seen, rows = set(), collections.defaultdict(list)
    for gen in (enron(raw), lists(raw)):
        for lang, source, key, text in gen:
            text = fix_mojibake(text)
            if text is None:
                continue
            h = hashlib.sha1(" ".join(text.split()).lower().encode()).hexdigest()
            if h in seen or not ok(text, lang):
                continue
            seen.add(h)
            rows[bucket(key)].append({"id": f"email|{source}|{h[:12]}", "lang": lang, "label": "human",
                                      "source": source, "group": key, "text": text})
    for split, rs in rows.items():
        with open(os.path.join(out, f"human_email_{split}.jsonl"), "w") as fh:
            for r in rs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        c = collections.Counter((r["lang"]) for r in rs)
        print(split, len(rs), dict(sorted(c.items())))


if __name__ == "__main__":
    main()
