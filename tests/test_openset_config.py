import numpy as np

from shelfcheck.config import load_config
from shelfcheck.recognition.base import Match
from shelfcheck.recognition.openset import OpenSetDecider, choose_threshold, curve


def test_decider_rejects_below_threshold():
    d = OpenSetDecider(0.6)
    assert d.decide([Match("a", 0.7)])[0] == "a"
    assert d.decide([Match("a", 0.5)])[0] != "a"
    assert d.decide([])[0] != "a"


def test_choose_threshold_separable_case_meets_both_targets():
    rng = np.random.default_rng(0)
    ks = np.concatenate([rng.normal(0.8, 0.05, 200)])
    kc = np.ones(200, bool)
    us = rng.normal(0.4, 0.05, 100)
    r = choose_threshold(ks, kc, us, 0.70, 5.0)
    assert r["feasible"] and r["unknown_rejection"] >= 0.70 and r["drop_pp"] <= 5.0


def test_choose_threshold_reports_infeasible_when_overlapping():
    rng = np.random.default_rng(1)
    ks, us = rng.normal(0.5, 0.1, 200), rng.normal(0.5, 0.1, 100)
    r = choose_threshold(ks, np.ones(200, bool), us, 0.95, 1.0)
    assert not r["feasible"]


def test_curve_is_monotone_in_rejection():
    rng = np.random.default_rng(2)
    rows = curve(rng.random(50), rng.random(50) > 0.3, rng.random(50), np.linspace(0, 1, 11))
    rej = [r["unknown_rejection"] for r in rows]
    assert rej == sorted(rej)


def test_config_layers_and_overrides(tmp_path):
    p = tmp_path / "o.yaml"
    p.write_text("seed: 5\nrecognition:\n  active: clip\n")
    c = load_config(p, use_tuned=False)
    assert c.seed == 5 and c.recognition.active == "clip" and c.recognition.top_k == load_config(use_tuned=False).recognition.top_k
    c2 = load_config(p, overrides=["seed=9"], use_tuned=False)
    assert c2.seed == 9
