import numpy as np

from shelfcheck.data.common import UNKNOWN
from shelfcheck.shelf.align import Obs, align_sequences, match_rows
from shelfcheck.shelf.rows import estimate_slant, group_rows


def grid(n_rows=3, n_cols=8, slant_deg=0.0, w=60, h=100, gap=30, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.tan(np.deg2rad(slant_deg))
    boxes = []
    for r in range(n_rows):
        for c in range(n_cols):
            x0 = c * (w + 4)
            y1 = 120 + r * (h + gap) + x0 * t + rng.normal(0, jitter)
            boxes.append([x0, y1 - h, x0 + w, y1])
    return np.array(boxes, float)


def test_rows_recovered_without_slant():
    rows = group_rows(grid())
    assert [len(r) for r in rows] == [8, 8, 8]
    assert all(r == sorted(r) for r in rows)


def test_rows_recovered_with_slant_and_sign():
    b = grid(slant_deg=6.0, jitter=1.0)
    assert estimate_slant(b) > np.deg2rad(3)
    rows = group_rows(b)
    assert [len(r) for r in rows] == [8, 8, 8]
    for ri, r in enumerate(rows):
        assert all(i // 8 == ri for i in r)          # every box in the row it was generated in


def test_rows_planogram_guided_uses_hint():
    rows = group_rows(grid(gap=4), mode="planogram", n_rows_hint=3)
    assert len(rows) == 3


def obs(*labels):
    return [Obs(label=l) for l in labels]


def kinds(ops):
    return [o.kind for o in ops]


def test_align_identical():
    from shelfcheck.config import load_config
    a = load_config(use_tuned=False).shelf.align
    assert kinds(align_sequences(list("ABCD"), obs(*"ABCD"), a)) == ["match"] * 4


def test_align_missing_extra_swap_unknown():
    from shelfcheck.config import load_config
    a = load_config(use_tuned=False).shelf.align
    assert kinds(align_sequences(list("ABCD"), obs(*"ABD"), a)).count("missing") == 1
    assert kinds(align_sequences(list("ABC"), obs(*"ABXC"), a)).count("extra") == 1
    k = kinds(align_sequences(list("ABCD"), obs(*"ACBD"), a))
    assert k.count("sub") == 2 and k.count("match") == 2          # a swap is two substitutions, not a gap pair
    k = kinds(align_sequences(list("ABC"), obs("A", UNKNOWN, "C"), a))
    assert k == ["match", "unknown", "match"]


def test_match_rows_pairs_rows_even_when_one_is_missing():
    from shelfcheck.config import load_config
    a = load_config(use_tuned=False).shelf.align
    plan = [list("ABC"), list("DEF"), list("GHI")]
    det = [obs(*"ABC"), obs(*"GHI")]
    pairs = {p for p in match_rows(plan, det, a) if p[0] is not None and p[1] is not None}
    assert pairs == {(0, 0), (2, 1)}
