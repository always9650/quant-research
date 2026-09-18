"""Folds + name-level hold-out for tw_stock_handbook_dl (design.md §2.2).

Time axis: `tools.tw_xsec.folds.folds(n_dev, purge=41)` on DEV 2019-01-02..2024-12-31
(1,452 days) -> 4 folds of TRAIN 711 / PURGE 41 / TEST 175; inner-train 495 /
PURGE 41 / inner-val 175.  Main readout face = TEST (user decision 4); every
selection (early-stop, isotonic, theta) happens on inner-val only.

Name axis: a fixed 20% of symbols (sha1(sym) mod 5 == 0, the same set for
every fold) is removed from TRAIN / inner-train entirely; the TEST-face panel
is computed on the full pool and the stability block reports unseen - seen.
Study B names (`Datas/tw_xsec_backfill_symbols_batch1.json`, trailing 'O'
stripped) are exposed for the `studyb_delta` column.

    from tools.tw_handbook_dl.folds_hd import Grading
    G = Grading(idx)               # idx = full daily index of the pools cache
    for f in G.folds: f.k, G.days(f, "inner_train"), G.days(f, "test") ...
    G.holdout_names(cols)          # boolean Series over cols
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.folds import Fold, folds  # noqa: E402

DATAS = os.path.join(PROJECT_ROOT, "Datas")
DEV_START, DEV_END = "2019-01-02", "2024-12-31"
PSEUDO_START, PSEUDO_END = "2025-01-02", "2026-08-06"
PURGE = 41
HOLDOUT_MOD, HOLDOUT_RESIDUE = 5, 0          # 20 % of names
STUDY_B_JSON = os.path.join(DATAS, "tw_xsec_backfill_symbols_batch1.json")
FACES = ("inner_train", "inner_val", "train", "test")


def name_hash(sym: str) -> int:
    return int(hashlib.sha1(str(sym).encode()).hexdigest(), 16)


def holdout_names(cols) -> pd.Series:
    """True for the fixed 20 % name hold-out (identical in every fold)."""
    return pd.Series([name_hash(c) % HOLDOUT_MOD == HOLDOUT_RESIDUE for c in cols], index=cols, name="holdout")


def study_b_names() -> list[str]:
    if not os.path.exists(STUDY_B_JSON):
        return []
    js = json.load(open(STUDY_B_JSON))
    return sorted({str(d["symbol"]).rstrip("O") for d in js["symbols"]})


@dataclass
class Grading:
    idx: pd.DatetimeIndex

    def __post_init__(self) -> None:
        self.dev = self.idx[(self.idx >= DEV_START) & (self.idx <= DEV_END)]
        self.pseudo = self.idx[(self.idx >= PSEUDO_START) & (self.idx <= PSEUDO_END)]
        self.folds: list[Fold] = folds(len(self.dev), PURGE)

    def days(self, f: Fold, face: str) -> pd.DatetimeIndex:
        return self.dev[getattr(f, face)]

    def describe(self) -> str:
        out = [f"DEV {len(self.dev)} days {self.dev[0].date()}..{self.dev[-1].date()} | "
               f"pseudo-test {len(self.pseudo)} days {self.pseudo[0].date() if len(self.pseudo) else '-'}.."
               f"{self.pseudo[-1].date() if len(self.pseudo) else '-'} | purge {PURGE}"]
        for f in self.folds:
            d = f.dates(self.dev)
            out.append(f"  f{f.k}: inner-train {d['inner_train'][0]}..{d['inner_train'][1]} | "
                       f"inner-val {d['inner_val'][0]}..{d['inner_val'][1]} | TEST {d['test'][0]}..{d['test'][1]}")
        return "\n".join(out)


if __name__ == "__main__":
    P = pd.read_pickle(os.path.join(DATAS, "tw_tristate_pools.pkl"))
    G = Grading(P["idx"])
    print(G.describe())
    h = holdout_names(P["cols"])
    print(f"name hold-out {int(h.sum())}/{len(h)} = {h.mean():.3f}; Study B {len(study_b_names())} names, "
          f"of which in hold-out {int(h.reindex(study_b_names()).fillna(False).sum())}")
