from botest_training.labels import changed_char_spans, level_for_edit_ratio, onehot, token_targets, word_edit_ratio


def test_onehot_smoothing_sums_to_one():
    for k in range(4):
        assert abs(sum(onehot(k, 0.2)) - 1) < 1e-9


def test_edit_ratio_and_spans():
    h = "The cat sat on the mat."
    p = "The cat sat quietly on the mat."
    assert 0 < word_edit_ratio(h, p) < 0.2
    assert [p[a:b] for a, b in changed_char_spans(h, p)] == ["quietly"]


def test_levels_by_ratio():
    assert [level_for_edit_ratio(r) for r in (0.0, 0.1, 0.3, 0.9)] == [0, 1, 2, 3]


def test_polished_marks_only_changed_tokens():
    h = "The cat sat on the mat."
    p = "The cat sat quietly on the mat."
    offsets = [(0, 3), (4, 7), (8, 11), (12, 19), (20, 22), (23, 26), (27, 30), (30, 31)]
    t, mask = token_targets({"label": "polished", "human_text": h, "text": p}, offsets, smooth=0.0)
    levels = [v.index(max(v)) for v in t]
    assert levels[3] > 0 and all(levels[i] == 0 for i in range(8) if i != 3)
    assert all(mask)


def test_specials_masked():
    t, mask = token_targets({"label": "ai"}, [(0, 0), (0, 3), (0, 0)])
    assert mask == [False, True, False]
    assert t[1].index(max(t[1])) == 3


def test_target_spans_cover_each_label():
    from botest_training.labels import target_spans

    assert target_spans({"label": "human", "text": "x"})[0] == []
    assert target_spans({"label": "ai", "text": "abc"})[0] == [(0, 3)]
    assert target_spans({"label": "mixed", "text": "abc", "ai_spans": [[1, 2]]})[0] == [(1, 2)]


def test_attacked_spans_still_cover_the_same_content():
    import random

    from botest_training.attacks import ATTACKS, attack_spans

    text = "Human opening sentence here. GENERATED SENTENCE IN THE MIDDLE. Human closing here."
    spans = [(29, 62)]
    for name in ATTACKS:
        out, moved = attack_spans(text, spans, random.Random(7), [name])
        got = out[moved[0][0] : moved[0][1]]
        # An attack may change characters, even join two words; it must not move the
        # boundary onto the human text on either side.
        assert got.lstrip()[:3] == "GEN", (name, got)
        assert "MIDDLE" in got.replace("\u200b", ""), (name, got)
        assert out[: moved[0][0]].strip()[:2] == "Hu", (name, out)
        assert out[moved[0][1] :].strip()[:2] == "Hu", (name, out)


def test_attacked_targets_stay_on_the_generated_span():
    import random
    import re

    from botest_training.attacks import attack_spans
    from botest_training.labels import target_spans, token_targets

    r = {
        "label": "mixed",
        "text": "Human opening sentence here. GENERATED SENTENCE IN THE MIDDLE. Human closing here.",
        "ai_spans": [[29, 62]],
    }
    own = target_spans(r)[0]
    text, moved = attack_spans(r["text"], own, random.Random(3), ["typos", "invisible"])
    offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    t, _ = token_targets(r, offsets, smooth=0.0, spans=moved)
    a, b = moved[0]
    for (x, y), v in zip(offsets, t):
        want = 3 if x < b and a < y else 0
        assert v.index(max(v)) == want, (text[x:y], v)


def test_generator_family_groups_sizes_together():
    from botest_training.train import generator_family

    assert generator_family("openai/gpt-oss-120b") == generator_family("openai/gpt-oss-20b")
    assert generator_family("") == "none"
