from bloat_clearing_training.labels import changed_char_spans, level_for_edit_ratio, onehot, token_targets, word_edit_ratio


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
