"""Every prompt file has to be usable, in every language, before anything is generated.

A broken prompt is not a crash: it is a run that produces plausible rows in the wrong
language or with a literal "{text}" in them, and costs money doing it.
"""

import pathlib

import pytest
import yaml

from botest_training.gen import PROMPT_DIR, prompt_languages, prompts_for

LEVELS = ("light", "medium", "heavy")
SECTIONS = ("train", "heldout")


def test_there_are_prompt_files():
    assert "en" in prompt_languages() and len(prompt_languages()) > 1


@pytest.mark.parametrize("lang", prompt_languages())
def test_shape_and_placeholders(lang):
    d = prompts_for(lang)  # raises on a missing placeholder
    for section in SECTIONS:
        # `chat` is optional: a language gains assistant-register generation by adding it,
        # and the languages that have not had that round yet are not broken for its want.
        # mirror and polish are required; chat, social and mail are added per language as
        # each register gets its round, and a language without one is not broken for it.
        assert {"mirror", "polish"} <= set(d[section]) <= {"mirror", "polish", "chat", "social", "mail"}
        assert set(d[section]["polish"]) == set(LEVELS)


@pytest.mark.parametrize("lang", prompt_languages())
def test_formatting_leaves_no_placeholder_behind(lang):
    d = prompts_for(lang)
    for section in SECTIONS:
        out = d[section]["mirror"].format(words=120, text="XYZZY")
        assert "XYZZY" in out and "{" not in out.replace("{{", "").replace("}}", "")
        for level in LEVELS:
            out = d[section]["polish"][level].format(text="XYZZY")
            assert "XYZZY" in out and "{" not in out
        if "chat" in d[section]:
            out = d[section]["chat"].format(words=120, question="XYZZY")
            assert "XYZZY" in out and "{" not in out
        for extra in ("social", "mail"):
            if extra in d[section]:
                out = d[section][extra].format(topic="XYZZY", words=60)
                assert "XYZZY" in out and "{" not in out


@pytest.mark.parametrize("lang", prompt_languages())
def test_held_out_wording_differs_from_training(lang):
    """Held-out prompts exist so the evaluation cannot reward a memorised prompt."""
    d = prompts_for(lang)
    assert d["train"]["mirror"] != d["heldout"]["mirror"]
    for level in LEVELS:
        assert d["train"]["polish"][level] != d["heldout"]["polish"][level]


@pytest.mark.parametrize("lang", [p for p in prompt_languages() if p != "en"])
def test_instructions_are_not_written_in_english(lang):
    """An English instruction asking for another language is a different distribution.

    Crude but effective: a non-English prompt file that is mostly English ASCII words
    from the English file has been copied rather than written.
    """
    en = yaml.safe_load((PROMPT_DIR / "en.yaml").read_text())
    other = yaml.safe_load((PROMPT_DIR / f"{lang}.yaml").read_text())
    en_words = {w.strip(".,;:!?").lower() for w in en["train"]["mirror"].split() if w.isalpha()}
    words = [w.strip(".,;:!?").lower() for w in other["train"]["mirror"].split() if w.isalpha()]
    shared = sum(1 for w in words if w in en_words)
    assert shared <= len(words) * 0.4, f"{lang}.yaml reads like the English file"


def test_every_yaml_in_the_directory_is_a_language_file():
    for p in PROMPT_DIR.glob("*.yaml"):
        assert yaml.safe_load(p.read_text()).keys() == {"train", "heldout"}, p
    assert (PROMPT_DIR / "README.md").exists()
    assert pathlib.Path(PROMPT_DIR).is_dir()
