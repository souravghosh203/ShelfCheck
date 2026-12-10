"""F5: seeded planogram violation injector with known answers.

The *shelf photo* stays the same and the *planogram* is edited, so the correct audit result is known exactly:
    swap    two slots exchange their SKUs     -> both slots must be reported ``misplaced``
    remove  a slot is deleted                 -> the facing that stood there must be reported ``extra``
    insert  a new slot with a SKU absent from that row is added -> the slot must be reported ``missing``
Edits are spread so that no two touch neighbouring slots, which keeps the expected alignment unambiguous.
Same seed + same inputs = same edits (fully reproducible).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np

from .planogram import Planogram, Slot

INSERT_UID_BASE = 100_000


@dataclass
class Edit:
    kind: str                       # swap | remove | insert
    uids: list[int]                 # affected slot uids (for insert: the new slot's uid)
    detail: dict

    def to_dict(self) -> dict:
        return asdict(self)


def inject_violations(plan: Planogram, rate: float = 0.15, seed: int = 7,
                      mix: dict | None = None, editable_uids: set[int] | None = None,
                      sku_pool: list[str] | None = None) -> tuple[Planogram, list[Edit]]:
    """Return ``(edited planogram, edits)``. ``rate`` is the share of slots affected (10-20 % in the brief)."""
    mix = mix or {"swap": 0.4, "remove": 0.3, "insert": 0.3}
    kinds = list(mix)
    probs = np.asarray([mix[k] for k in kinds], float)
    probs /= probs.sum()
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(plan)
    n_total = plan.n_slots
    target = max(1, int(round(rate * n_total)))
    editable = {s.uid for _, _, s in plan.flat()} if editable_uids is None else set(editable_uids)
    pool = sorted(sku_pool or plan.skus())

    where = {s.uid: (ri, ci) for ri, ci, s in plan.flat()}          # original coordinates
    touched: set[tuple[int, int]] = set()
    MARGIN = 2                                                       # slots of clearance between two edits

    def zone(uid: int, whole_run: bool) -> list[tuple[int, int]]:
        """Slots an edit 'occupies'. A removal inside a run of identical facings occupies the whole run, because
        which of the identical facings is the extra one is undefined; clearance is added on both sides."""
        ri, ci = where[uid]
        row = plan.rows[ri]
        lo = hi = ci
        if whole_run:
            while lo > 0 and row[lo - 1].sku == row[ci].sku:
                lo -= 1
            while hi + 1 < len(row) and row[hi + 1].sku == row[ci].sku:
                hi += 1
        return [(ri, c) for c in range(lo - MARGIN, hi + MARGIN + 1)]

    def free(uid: int, whole_run: bool = False) -> bool:
        return uid in editable and not any(z in touched for z in zone(uid, whole_run))

    edits: list[Edit] = []
    affected, tries, next_insert = 0, 0, INSERT_UID_BASE
    removed_uids: set[int] = set()
    pending_inserts: list[tuple[int, int, Slot]] = []                # (row, original position, slot)
    swaps: list[tuple[int, int]] = []
    while affected < target and tries < 400:
        tries += 1
        kind = str(rng.choice(kinds, p=probs))
        cand = [u for u in where if free(u, whole_run=(kind == "remove"))]
        if not cand:
            break
        if kind == "swap":
            a = int(rng.choice(cand))
            cb = [u for u in cand if u != a and plan_sku(plan, u) != plan_sku(plan, a)
                  and not (where[u][0] == where[a][0] and abs(where[u][1] - where[a][1]) <= 2 * MARGIN)]
            if not cb:
                continue
            b = int(rng.choice(cb))
            for u in (a, b):
                touched.update(zone(u, False))
            swaps.append((a, b))
            edits.append(Edit("swap", [a, b], {"skus": [plan_sku(plan, a), plan_sku(plan, b)]}))
            affected += 2
        elif kind == "remove":
            a = int(rng.choice(cand))
            touched.update(zone(a, True))
            removed_uids.add(a)
            edits.append(Edit("remove", [a], {"sku": plan_sku(plan, a)}))
            affected += 1
        else:                                                           # insert
            a = int(rng.choice(cand))
            ri, ci = where[a]
            row_skus = {s.sku for s in plan.rows[ri]}
            choices = [s for s in pool if s not in row_skus]
            if not choices:
                continue
            sku = str(rng.choice(choices))
            touched.update(zone(a, False))
            slot = Slot(sku=sku, uid=next_insert)
            pending_inserts.append((ri, ci, slot))                      # inserted right before original position ci
            edits.append(Edit("insert", [next_insert], {"sku": sku, "row": ri, "before_uid": a}))
            next_insert += 1
            affected += 1

    # apply: swaps (exchange SKUs, keep uids), removals, then insertions (high positions first so indices stay valid)
    by_uid = {s.uid: s for r in out.rows for s in r}
    for a, b in swaps:
        by_uid[a].sku, by_uid[b].sku = by_uid[b].sku, by_uid[a].sku
    for ri, row in enumerate(out.rows):
        out.rows[ri] = [s for s in row if s.uid not in removed_uids]
    for ri, ci, slot in sorted(pending_inserts, key=lambda t: (t[0], -t[1])):
        pos = next((k for k, s in enumerate(out.rows[ri]) if where.get(s.uid, (0, 10 ** 9))[1] >= ci), len(out.rows[ri]))
        out.rows[ri].insert(pos, slot)
    out.name = (plan.name + "_violated") if plan.name else "violated"
    return out, edits


def plan_sku(plan: Planogram, uid: int) -> str:
    return next(s.sku for r in plan.rows for s in r if s.uid == uid)
