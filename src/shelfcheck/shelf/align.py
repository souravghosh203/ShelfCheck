"""F4 (part 2): align detected facings with the planogram by sequence alignment (weighted edit distance).

Within a row the observed left-to-right SKU sequence is aligned to the planned sequence with Needleman-Wunsch:
    match (same SKU)            cost 0      -> slot status ``correct``
    substitution (other SKU)    cost sub    -> ``misplaced`` (a different known product stands in the slot)
    substitution (unknown)      cost < sub  -> ``unknown``   (detector found a facing, recogniser rejected it)
    planned slot, no facing     cost gap    -> ``missing``
    facing, no planned slot     cost gap    -> ``extra``      (reported separately from the slot statuses)
The recogniser's top-k list only *guides* which facing pairs with which slot (a cheaper substitution when the planned
SKU is among the candidates); the status always follows the final top-1 label, so a violation is never hidden.
Rows of the image are matched to rows of the planogram with an optimal assignment on the alignment costs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import Cfg
from ..data.common import UNKNOWN


@dataclass
class Obs:
    """One detected facing as seen by the aligner."""
    label: str                                   # final SKU id after open-set rejection, or UNKNOWN
    topk: dict[str, float] = field(default_factory=dict)


@dataclass
class Op:
    kind: str                                    # match | sub | unknown | missing | extra
    slot: int | None
    obs: int | None
    cost: float


def _sub_cost(exp: str, o: Obs, a: Cfg) -> float:
    if o.label == exp:
        return 0.0
    if o.label == UNKNOWN:
        return float(a.unknown_sub_cost)
    if a.use_topk and exp in o.topk:
        return float(a.sub_cost) * float(a.topk_floor)
    return float(a.sub_cost)


def align_sequences(expected: list[str], observed: list[Obs], a: Cfg) -> list[Op]:
    n, m = len(expected), len(observed)
    g = float(a.gap_cost)
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1) * g
    D[0, :] = np.arange(m + 1) * g
    sc = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            sc[i, j] = _sub_cost(expected[i], observed[j], a)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + sc[i - 1, j - 1], D[i - 1, j] + g, D[i, j - 1] + g)
    ops: list[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and abs(D[i, j] - (D[i - 1, j - 1] + sc[i - 1, j - 1])) < 1e-9:
            e, o = expected[i - 1], observed[j - 1]
            kind = "match" if o.label == e else ("unknown" if o.label == UNKNOWN else "sub")
            ops.append(Op(kind, i - 1, j - 1, sc[i - 1, j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and abs(D[i, j] - (D[i - 1, j] + g)) < 1e-9:
            ops.append(Op("missing", i - 1, None, g))
            i -= 1
        else:
            ops.append(Op("extra", None, j - 1, g))
            j -= 1
    ops.reverse()
    return ops


def alignment_cost(expected: list[str], observed: list[Obs], a: Cfg) -> float:
    return float(sum(op.cost for op in align_sequences(expected, observed, a)))


def match_rows(plan_rows: list[list[str]], det_rows: list[list[Obs]], a: Cfg) -> list[tuple[int | None, int | None]]:
    """Optimal pairing of planogram rows with detected rows; ``None`` = unmatched on that side."""
    R, D = len(plan_rows), len(det_rows)
    if R == 0 or D == 0:
        return [(r, None) for r in range(R)] + [(None, d) for d in range(D)]
    g = float(a.gap_cost)
    big = 1e6
    cost = np.full((R + D, D + R), big)
    for r in range(R):
        for d in range(D):
            cost[r, d] = alignment_cost(plan_rows[r], det_rows[d], a) + 1e-3 * abs(r - d)
        cost[r, D + r] = len(plan_rows[r]) * g                 # plan row left unmatched: all its slots are missing
    for d in range(D):
        cost[R + d, d] = len(det_rows[d]) * g                  # detected row left unmatched: all facings are extra
    cost[R:, D:] = 0.0
    ri, ci = linear_sum_assignment(cost)
    pairs: list[tuple[int | None, int | None]] = []
    for r, c in zip(ri, ci):
        if r < R and c < D:
            pairs.append((int(r), int(c)))
        elif r < R:
            pairs.append((int(r), None))
        elif c < D:
            pairs.append((None, int(c)))
    pairs.sort(key=lambda p: (p[0] if p[0] is not None else 10 ** 6, p[1] if p[1] is not None else 10 ** 6))
    return pairs
