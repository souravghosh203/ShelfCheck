"""Planogram data model plus readers for the Tonioni et al. (2017) GP-180 planogram JSON format.

A planogram is an ordered list of rows (top to bottom); each row is an ordered list of slots (left to right).
Every slot expects exactly one SKU facing. ``uid`` identifies a slot across edits (violation injection).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .data.common import normalize_sku_id


@dataclass
class Slot:
    sku: str
    width: float = 1.0
    height: float = 1.0
    uid: int = -1                      # stable id; assigned in reading order when the planogram is created
    meta: dict = field(default_factory=dict)


@dataclass
class Planogram:
    rows: list[list[Slot]]
    name: str = ""

    def __post_init__(self):
        if any(s.uid < 0 for r in self.rows for s in r):
            uid = 0
            for r in self.rows:
                for s in r:
                    s.uid = uid
                    uid += 1

    @property
    def n_slots(self) -> int:
        return sum(len(r) for r in self.rows)

    def flat(self) -> list[tuple[int, int, Slot]]:
        return [(ri, ci, s) for ri, r in enumerate(self.rows) for ci, s in enumerate(r)]

    def skus(self) -> set[str]:
        return {s.sku for r in self.rows for s in r}

    # ---- serialisation
    def to_dict(self) -> dict:
        return {"name": self.name,
                "rows": [[{"sku": s.sku, "w": s.width, "h": s.height, "uid": s.uid, **({"meta": s.meta} if s.meta else {})}
                          for s in r] for r in self.rows]}

    @staticmethod
    def from_dict(d: dict) -> "Planogram":
        rows = []
        for r in d["rows"]:
            row = []
            for s in r:
                if isinstance(s, str):
                    s = {"sku": s}
                row.append(Slot(sku=normalize_sku_id(s["sku"]), width=float(s.get("w", 1.0)),
                                height=float(s.get("h", 1.0)), uid=int(s.get("uid", -1)), meta=dict(s.get("meta", {}))))
            rows.append(row)
        return Planogram(rows=rows, name=d.get("name", ""))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def load(path: str | Path, north_is_up: bool = True) -> "Planogram":
        """Load our own JSON format or the original Tonioni (GP-180) graph format, auto-detected."""
        with open(path) as f:
            d = json.load(f)
        if "rows" in d:
            p = Planogram.from_dict(d)
        elif "graph" in d and "objects" in d:
            p = from_tonioni_dict(d, north_is_up=north_is_up)
        else:
            raise ValueError(f"{path}: not a recognised planogram file (need 'rows' or 'graph'+'objects')")
        if not p.name:
            p.name = Path(path).stem
        return p

    # ---- human-friendly text form (used for hand-editing at the viva): one row per line, SKUs separated by " | "
    def to_text(self) -> str:
        return "\n".join(" | ".join(s.sku for s in r) for r in self.rows)

    @staticmethod
    def from_text(text: str, name: str = "") -> "Planogram":
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sep = "|" if "|" in line else ("," if "," in line else None)     # ids with spaces need '|'; otherwise whitespace works too
            rows.append([Slot(sku=normalize_sku_id(t)) for t in line.split(sep) if t.strip()])
        return Planogram(rows=rows, name=name)


def _nb(entry: dict, key: str) -> int:
    v = entry.get(key, entry.get(key.upper(), -1))
    return int(v) if v is not None and int(v) >= 0 else -1


def from_tonioni_dict(d: dict, north_is_up: bool = True) -> Planogram:
    """Convert the GP-180 planogram graph (nodes with w/e/n/s neighbours) into ordered rows.

    Rows start at nodes without a western neighbour and follow the east links. Rows are ordered top to bottom by the
    number of northern neighbours above them (``north_is_up=False`` flips the meaning of n/s). The direction
    semantics were taken from the reference implementation (Laitala, 2021) and should be confirmed on the real
    files with scripts/inspect_data.py.
    """
    graph, objects = d["graph"], d["objects"]
    n = len(graph)
    starts = [i for i in range(n) if _nb(graph[i], "w") == -1]
    seen: set[int] = set()
    rows_idx: list[list[int]] = []
    for s in starts:
        row, cur = [], s
        while cur != -1 and cur not in seen:
            seen.add(cur)
            row.append(cur)
            cur = _nb(graph[cur], "e")
        if row:
            rows_idx.append(row)
    for i in range(n):                         # inconsistent leftovers become their own rows instead of vanishing
        if i not in seen:
            rows_idx.append([i])
            seen.add(i)

    up_key = "n" if north_is_up else "s"
    memo: dict[int, int] = {}

    def depth(i: int, stack: tuple = ()) -> int:
        if i in memo:
            return memo[i]
        j = _nb(graph[i], up_key)
        memo[i] = 0 if (j == -1 or j in stack) else 1 + depth(j, stack + (i,))
        return memo[i]

    def row_rank(r: list[int]) -> float:
        ds = sorted(depth(i) for i in r)
        return ds[len(ds) // 2]

    rows_idx.sort(key=row_rank)
    rows: list[list[Slot]] = []
    for r in rows_idx:
        row = []
        for i in r:
            obj = objects[graph[i]["ogg"]]
            row.append(Slot(sku=normalize_sku_id(obj.get("img_path", obj.get("sku", str(graph[i]["ogg"])))),
                            width=float(obj.get("width", 1.0)), height=float(obj.get("height", 1.0))))
        rows.append(row)
    return Planogram(rows=rows)
