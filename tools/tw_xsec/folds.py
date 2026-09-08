"""Data grading for tw_stock_xsec_daily -- the saga protocol, applied here.

Carried over verbatim in structure from the BTC gbdt line (`gbdt_wf` ->
`gbdt_3class` -> `gbdt_tte_reg` -> `gbdt_hgbparam` -> `gbdt_execdom`, all of
which state "fold 幾何逐字沿用"), whose three tiers are:

  HEAD_DROP    warmup burned by feature rolling windows; never scored
  DEV          K=4 rolling folds. Each fold is TRAIN / PURGE / TEST, and each
               fold's TRAIN is itself split inner-train / PURGE / inner-val,
               with inner-val mirroring TEST_LEN and sitting at the tail so it
               is the part of train temporally closest to test.
               **Selection happens on inner-val only.** A fold's test face is
               spent on ONE pre-registered comparison.
  FROZEN TEST  zero contact. Consumed once, by name. L-FT01: once spent, that
               span is permanently in-sample -- "frozen test 已花費，此後任何
               調參/選點=in-sample".

Why folds and not one split: the BTC line measured fold-to-fold regime
heterogeneity of 3x (h60 score IC 0.146/0.135/0.089/0.046 across folds 0-3).
A single split therefore reports a regime, not a strategy, which is why the
gate is `median(4 folds) > null p95` AND `per-fold Q1 > 0`, never a pooled mean.

Geometry here (1811 evaluable days, 2019-01-29..2026-08-27):

    DEV     1432 days, 2019-01-29..2024-12-31
    FROZEN   379 days, 2025-01-02..2026-08-27   <- do not touch
    TRAIN 711 / PURGE 21 / TEST 175 / STRIDE 175, K=4
    inner: inner-train 515 / PURGE 21 / inner-val 175  (= TEST_LEN)

PURGE = 21 covers the longest feature rolling window (20) plus one day of
embargo for the overnight label, per design.md §3.

**Honesty note that must travel with every reading.** The BTC frozen test was
zero-contact by construction. This one is not: G0's census, G1's baselines and
G2.5's first pass all reported per-year numbers spanning 2025-2026 before this
grading existed. It has never been fitted on or selected on, but it has been
seen in aggregate, so it is a QUARANTINED test, not a virgin one. The only
genuinely clean holdouts available to this campaign are (a) trading days after
2026-09-02 as they accrue and (b) Study B's +51 symbols.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

FROZEN_START = "2025-01-01"
HEAD_DROP = 0          # the label frames already start after feature warmup
K_FOLDS = 4
TRAIN_LEN = 711
PURGE = 21
TEST_LEN = 175
STRIDE = 175
INNER_VAL_LEN = TEST_LEN
INNER_TRAIN_LEN = TRAIN_LEN - PURGE - INNER_VAL_LEN     # 515

_UNLOCK = "consume-frozen-test-once"


@dataclass(frozen=True)
class Fold:
    """Positional slices into the DEV index. Half-open, like every python slice."""

    k: int
    inner_train: slice
    inner_val: slice
    train: slice
    test: slice

    def dates(self, idx: pd.DatetimeIndex) -> dict:
        f = lambda s: (idx[s][0].date(), idx[s][-1].date())  # noqa: E731
        return {"inner_train": f(self.inner_train), "inner_val": f(self.inner_val),
                "train": f(self.train), "test": f(self.test)}


def dev_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Everything the campaign is allowed to look at without a named consumption."""
    return idx[(idx < FROZEN_START)][HEAD_DROP:]


def frozen_index(idx: pd.DatetimeIndex, unlock: str = "") -> pd.DatetimeIndex:
    """The frozen span. Refuses to hand it over without an explicit unlock.

    This is a speed bump, not a security control -- its job is to make spending
    the frozen test a deliberate, greppable act rather than something a helper
    function does by accident.
    """
    if unlock != _UNLOCK:
        raise PermissionError(
            "frozen test is sealed. Pass unlock='consume-frozen-test-once' and "
            "record the consumption in the report -- after it is spent, every "
            "later tuning or selection decision on this span is in-sample "
            "(L-FT01).")
    return idx[idx >= FROZEN_START]


def folds(n_dev: int, purge: int = PURGE) -> list[Fold]:
    """The K rolling folds. Test windows tile the tail of DEV exactly.

    `purge` must cover the longest feature window PLUS the label span: a label
    that looks H days ahead needs purge >= H + 1, otherwise the last H train
    rows share outcomes with the first test rows (tw_stock_strong_move design
    §3 / red line 7 uses 41 for its H=20 label). TRAIN_LEN and TEST_LEN are
    unchanged, so the TEST windows are identical for every purge value as long
    as DEV is long enough; only the train tail (and inner-val) moves.
    """
    need = STRIDE * (K_FOLDS - 1) + TRAIN_LEN + purge + TEST_LEN
    if n_dev < need:
        raise ValueError(f"DEV has {n_dev} rows, geometry needs {need} (purge={purge})")
    off = n_dev - need                     # left-align on the most recent DEV rows
    inner_train_len = TRAIN_LEN - purge - INNER_VAL_LEN
    out = []
    for k in range(K_FOLDS):
        a = off + k * STRIDE
        tr = slice(a, a + TRAIN_LEN)
        te = slice(a + TRAIN_LEN + purge, a + TRAIN_LEN + purge + TEST_LEN)
        it = slice(a, a + inner_train_len)
        iv = slice(a + inner_train_len + purge, a + TRAIN_LEN)
        out.append(Fold(k + 1, it, iv, tr, te))       # folds are named 1..4
    return out


def describe(idx: pd.DatetimeIndex) -> str:
    d = dev_index(idx)
    lines = [f"DEV    {len(d):5d} days {d[0].date()}..{d[-1].date()}",
             f"FROZEN {int((idx >= FROZEN_START).sum()):5d} days "
             f"{idx[idx >= FROZEN_START][0].date()}.."
             f"{idx[idx >= FROZEN_START][-1].date()}  [sealed]"]
    for f in folds(len(d)):
        x = f.dates(d)
        lines.append(
            f"  fold {f.k}: inner-train {x['inner_train'][0]}..{x['inner_train'][1]}"
            f" | inner-val {x['inner_val'][0]}..{x['inner_val'][1]}"
            f" | TEST {x['test'][0]}..{x['test'][1]}")
    return "\n".join(lines)


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from tools.tw_xsec.build_exec import to_panels
    from tools.tw_xsec.common import get_engine, load_daily_panels
    from tools.tw_xsec.g0_census import align
    from tools.tw_xsec.g2_5_gate import legs
    p = load_daily_panels("2015-01-01", engine=get_engine())
    p, ex = align(p, to_panels(pd.read_pickle("Datas/tw_xsec_exec.pkl")))
    print(describe(legs(p, ex, 100)[0].index))
