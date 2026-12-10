import numpy as np

from shelfcheck.eval import protocol as P
from shelfcheck.planogram import Planogram
from shelfcheck.violations import inject_violations


def make_plan():
    rows = [[f"p{(r * 7 + c * 3) % 11}" for c in range(14)] for r in range(4)]
    return Planogram.from_text("\n".join(" | ".join(r) for r in rows))


def test_injection_is_deterministic_and_seed_dependent():
    plan = make_plan()
    p1, e1 = inject_violations(plan, 0.15, 7)
    p2, e2 = inject_violations(plan, 0.15, 7)
    p3, e3 = inject_violations(plan, 0.15, 8)
    assert [e.to_dict() for e in e1] == [e.to_dict() for e in e2] and p1.to_text() == p2.to_text()
    assert p1.to_text() != p3.to_text()
    assert plan.to_text() == make_plan().to_text()                       # the input planogram is never mutated


def test_injection_rate_and_kinds():
    plan = make_plan()
    _, edits = inject_violations(plan, 0.15, 3)
    assert 0.08 * plan.n_slots <= sum(1 for _ in edits) * 1.0 <= 0.30 * plan.n_slots
    assert {e.kind for e in edits} <= {"swap", "remove", "insert"}


def test_oracle_pipeline_detects_every_injected_violation_without_false_alarms(frozen):
    """Upper bound of the A5 protocol: with perfect detection and recognition the audit must be perfect.
    If this fails the injector, the aligner or the scoring is wrong - independent of any model."""
    items = P.gp180_items(frozen, "test")
    r = P.a5_violations(frozen, None, items, oracle=True, seeds=[11, 12])
    assert r["n_units"] > 10
    assert r["detection_rate"] == 1.0 and r["false_alarm_rate"] == 0.0
