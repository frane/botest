"""Checks on the loaders that do not need the network."""

import pytest

from botest_training.sources import _mc4_ok, _mc4_paragraphs, _strip_wikitext, looks_like


def test_wikitext_becomes_prose():
    raw = (
        "'''Albert Speer''' was a German architect.&lt;ref name=&quot;x&quot;&gt;a source&lt;/ref&gt; "
        "He worked {{convert|3|km}} from [[Berlin|the capital]] and [[File:x.jpg|thumb]] later wrote about it."
    )
    out = _strip_wikitext(raw)
    assert "ref" not in out and "{{" not in out and "[[" not in out
    assert "Albert Speer was a German architect." in out
    assert "the capital" in out


def test_web_pages_are_cut_down_to_paragraphs():
    page = "Home | Shop | Contact\nNews\n" + " ".join(["palabra"] * 30) + "\nsiguiente\n" + " ".join(["frase"] * 20)
    kept = _mc4_paragraphs(page, "es")
    assert len(kept) == 2 and all(len(k.split()) >= 15 for k in kept)


@pytest.mark.parametrize(
    "text,ok",
    [
        ("Cookie policy: we use cookies. " + " ".join(["palabra"] * 80), False),
        ('El ayuntamiento aprobó ayer el nuevo plan de movilidad, que reduce el trafico en el centro y amplia las aceras de varias calles. Los comerciantes piden plazos mas largos para adaptarse, mientras los vecinos celebran la medida. La oposicion votó en contra y anuncia recursos.\nEl proyecto costará cerca de doce millones y empezará despues del verano, segun explicó la concejala de urbanismo durante la rueda de prensa celebrada en el salon de plenos. Las obras duraran dos años.', True),
        ("1 2 3 4 5 6 7 8 9 " * 40, False),
    ],
)
def test_spam_and_boilerplate_are_refused(text, ok):
    assert _mc4_ok(text, "es") is ok


@pytest.mark.parametrize(
    "lang,text,want",
    [
        ("nl", "subsequently annealing was performed in a diffusion furnace at high temperature and measured", False),
        ("nl", "Het kabinet heeft besloten dat de regels worden aangepast en dat niet iedereen daar blij mee is", True),
        ("zh", "セイコーサファイア サファイアネックレス 天然石サファイア パパラチアサファイア指輪", False),
        ("ja", "セイコーサファイア サファイアネックレス 天然石サファイア パパラチアサファイア指輪", True),
        ("ru", "На территории муниципального образования город Ирбит принято решение о поддержке", True),
    ],
)
def test_language_labels_are_checked(lang, text, want):
    assert looks_like(lang, text) is want


def test_generation_stats_accumulate_across_resumes(tmp_path):
    """A resumed run must describe the corpus, not its last attempt at it."""
    from botest_training.gen import write_gen_stats

    p = tmp_path / "mirror.jsonl.stats"
    write_gen_stats(p, lang="ja", mode="mirror", kept=400, too_short=900, failed=10, usd=0.6)
    second = write_gen_stats(p, lang="ja", mode="mirror", kept=290, too_short=700, failed=3, usd=1.11)
    assert second["kept"] == 690
    assert second["too_short"] == 1600
    assert second["failed"] == 13
    assert second["runs"] == 2
    # The spend ledger beside the output is already cumulative; adding it again would
    # overstate the budget, which has happened once.
    assert second["usd"] == 1.11


def test_generation_stats_survive_a_corrupt_file(tmp_path):
    from botest_training.gen import write_gen_stats

    p = tmp_path / "mirror.jsonl.stats"
    p.write_text("{not json")
    got = write_gen_stats(p, lang="zh", mode="mirror", kept=5, too_short=1, failed=0, usd=0.1)
    assert got["kept"] == 5 and got["runs"] == 1
