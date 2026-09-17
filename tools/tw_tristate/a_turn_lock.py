"""T004 -- A4: the short side's ONE number, p(lock | A-turn trigger) (design §4.5, frozen).

Decision 2 of §0.1: A4 is measured but never traded. This tool reports the
sealed-at-the-ceiling rate conditional on the handbook's "A 轉" pattern (8.7)
against the break-even lock rate 7.1% that L-OP02 established, plus its per-year
and four-fold breakdown. **No alpha, no net, no new data**: everything comes from
`Datas/tw_operator_short_exec_{dev,spent2025}.pkl` (09:31-12:30 close path and
the `lock` flag, both built on the 1min track).

A-turn on the close path (the frozen approximation -- the cache has closes only,
so "爆大量" is not testable and 09:01-09:30 is outside the path):

    1. the path maximum inside 09:31-10:30 is at least +5% over close(t-1)
    2. after it, a close falls at least 2% below that peak
    3. in the next 30 minutes no close gets back above the peak
    4. trigger = the first bar after that failed rebound (must be <= 12:30)

Nulls. §4.5's N1 ("the same name and day at a random minute") is DEGENERATE:
`lock` is a whole-day outcome, so any minute of the same (day, sym) returns the
same flag and N1 equals p_lock on the triggered names by construction. The
informative references are therefore the nested populations the trigger is a
subset of: all sampled cells, then the +5%-before-10:30 subset (what P-TS-10
actually claims is the highest-lock subset), then the trigger.

Kill (frozen, §4.5): p_lock | trigger >= 7.1% -> A-turn shorting joins
L-OP02/04 and ledger HB-08-11 is marked 已否證; < 7.1% -> the only permitted
sentence is "worth one more column in the forward short snapshot".

    uv run --no-sync python -m tools.tw_tristate.a_turn_lock \
        --out autoresearch/tw_stock_tristate/reports/t004_tables.md
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import load_panels
from tools.tw_tristate.common import DATAS, REPORTS, SPENT_END, SPENT_START, block_boot_ci, md, sign_str
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g2_5_gate import legs

BREAK_EVEN = 0.071                 # L-OP02: route A break-even lock rate
PEAK_LAST = 59                     # path index of 10:30 (path starts 09:31)
PEAK_GAIN = 0.05                   # handbook 8.7 "+5% 以上的強勢股"
PULLBACK = 0.02                    # close falls 2% off the peak
REBOUND_WIN = 30                   # minutes allowed to retake the peak
TRIG_LAST = 179                    # path index of 12:30
CACHE = os.path.join(DATAS, "tw_operator_short_exec_{tag}.pkl")


def a_turn(paths: np.ndarray, prev_close: np.ndarray, strict_day_high: np.ndarray | None = None) -> dict:
    """Trigger flags and diagnostics on the 09:31-12:30 close path."""
    n, m = paths.shape
    head = paths[:, :PEAK_LAST + 1]
    with np.errstate(all="ignore"):
        has = np.isfinite(head).any(axis=1)
        peak = np.where(has, np.nanmax(np.where(np.isfinite(head), head, -np.inf), axis=1), np.nan)
        pk_idx = np.where(has, np.nanargmax(np.where(np.isfinite(head), head, -np.inf), axis=1), -1)
        gain = peak / prev_close - 1.0
    strong = has & np.isfinite(gain) & (gain >= PEAK_GAIN)
    if strict_day_high is not None:
        strong = strong & (peak >= strict_day_high)
    trig = np.zeros(n, dtype=bool)
    trig_idx = np.full(n, -1)
    pull_idx = np.full(n, -1)
    pulled = np.zeros(n, dtype=bool)
    for i in np.where(strong)[0]:
        p, j0 = peak[i], pk_idx[i]
        row = paths[i]
        after = np.arange(j0 + 1, m)
        hit = after[np.isfinite(row[after]) & (row[after] <= p * (1.0 - PULLBACK))]
        if len(hit) == 0:
            continue
        j = int(hit[0])
        pulled[i], pull_idx[i] = True, j
        w = row[j + 1: j + 1 + REBOUND_WIN]
        w = w[np.isfinite(w)]
        if len(w) and np.nanmax(w) > p:
            continue                                   # the rebound retook the high
        t = j + 1 + REBOUND_WIN
        if t > TRIG_LAST:
            continue                                   # no trigger bar before 12:30
        trig[i], trig_idx[i] = True, t
    return {"strong": strong, "pulled": pulled, "trig": trig, "trig_idx": trig_idx,
            "peak_gain": gain, "peak_idx": pk_idx}


def rate_stats(flag: np.ndarray, lock: np.ndarray, d: pd.Series, dev: pd.DatetimeIndex | None,
               fold_days: list, rng) -> dict:
    """p_lock on the subset `flag`, with per-day CI, per-year and per-fold rates."""
    sub = flag & np.isfinite(lock)
    n = int(sub.sum())
    if n == 0:
        return {"n": 0, "p": np.nan, "ci5": np.nan, "ci95": np.nan, "years": pd.Series(dtype=float),
                "signs": "", "folds": np.array([np.nan] * 4), "fold_med": np.nan, "fold_q1": np.nan}
    s = pd.Series(lock[sub], index=pd.DatetimeIndex(d[sub]))
    per_day = s.groupby(level=0).mean()
    lo, hi = block_boot_ci(per_day.to_numpy(), 5, 1000, rng)
    yr = s.groupby(s.index.year).mean()
    fr = np.array([float(s[s.index.isin(f)].mean()) if s.index.isin(f).any() else np.nan
                   for f in fold_days])
    return {"n": n, "p": float(s.mean()), "ci5": lo, "ci95": hi, "years": yr,
            "signs": "".join("+" if v >= BREAK_EVEN else "-" for v in yr.to_numpy()),
            "folds": fr, "fold_med": float(np.nanmedian(fr)),
            "fold_q1": float(np.sort(fr[np.isfinite(fr)])[1]) if np.isfinite(fr).sum() >= 2 else np.nan}


def run_face(tag: str, fold_days: list, rng, end: str | None = None) -> tuple[pd.DataFrame, dict]:
    c = pd.read_pickle(CACHE.format(tag=tag))
    cells, paths = c["cells"].reset_index(drop=True), c["paths"]
    if end is not None:
        keep = (cells.d <= end).to_numpy()
        cells, paths = cells[keep].reset_index(drop=True), paths[keep]
    lock = cells.lock.to_numpy(dtype=float)
    A = a_turn(paths, cells.prev_close.to_numpy(dtype=float))
    As = a_turn(paths, cells.prev_close.to_numpy(dtype=float),
                strict_day_high=cells.day_high.to_numpy(dtype=float) - 1e-9)
    pops = {"all sampled cells": np.ones(len(cells), dtype=bool),
            "peak >= +5% before 10:30": A["strong"],
            "  + pullback >= 2%": A["pulled"],
            "  + failed rebound = A-TURN": A["trig"],
            "A-TURN, peak is the day high [NOT pre-registered]": As["trig"]}
    rows = []
    for lab, f in pops.items():
        st = rate_stats(f, lock, cells.d, None, fold_days, rng)
        rows.append(dict(face=tag, population=lab, cells=st["n"],
                         share=round(st["n"] / len(cells), 4),
                         p_lock=round(st["p"], 4) if st["n"] else np.nan,
                         vs_break_even=round(st["p"] - BREAK_EVEN, 4) if st["n"] else np.nan,
                         ci5=round(st["ci5"], 4), ci95=round(st["ci95"], 4),
                         fold_med=round(st["fold_med"], 4), fold_q1=round(st["fold_q1"], 4),
                         folds=" / ".join("" if not np.isfinite(v) else f"{v:.3f}" for v in st["folds"]),
                         years=" / ".join(f"{v:.3f}" for v in st["years"].to_numpy()),
                         ge_7_1pct=st["signs"]))
    extra = {"cells": cells, "A": A, "As": As, "lock": lock}
    return pd.DataFrame(rows), extra


def basket_table(extra: dict, tag: str) -> pd.DataFrame:
    cells, A, lock = extra["cells"], extra["A"], extra["lock"]
    rows = []
    for bl, bf in (("gap top-10", cells.top10.to_numpy()), ("prev-day sealed LU", cells.prev_lock.to_numpy()),
                   ("random pool 20", cells.random.to_numpy())):
        t = A["trig"] & bf
        rows.append(dict(face=tag, basket=bl, cells=int(bf.sum()), triggers=int(t.sum()),
                         trig_rate=round(float(t.sum() / max(bf.sum(), 1)), 4),
                         p_lock_all=round(float(np.nanmean(lock[bf])), 4),
                         p_lock_trig=round(float(np.nanmean(lock[t])), 4) if t.sum() else np.nan))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPORTS, "t004_tables.md"))
    ap.add_argument("--tsv", default=os.path.join(REPORTS, "t004_a_turn.tsv"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    p, ex = load_panels()
    V, _, _ = legs(p, ex, 100, "aprime")
    base_dev = dev_index(V.index)
    F = folds(len(base_dev))
    fold_days = [base_dev[f.test] for f in F]
    lines = [f"# T004 tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"break-even lock rate {BREAK_EVEN:.1%} (L-OP02). A-turn = path max inside 09:31-10:30 "
             f">= +{PEAK_GAIN:.0%} over close(t-1) -> a close {PULLBACK:.0%} below that peak -> no close "
             f"back above the peak within {REBOUND_WIN} minutes -> trigger at the next bar (<= 12:30). "
             f"`ge_7_1pct` marks each year + when its rate reaches break-even. Fold TEST faces "
             + "; ".join(f"{d[0].date()}..{d[-1].date()}" for d in fold_days)
             + f". The spent face is cut at {SPENT_END} (later days are untouched).", ""]
    out, baskets = [], []
    for tag, end in (("dev", None), ("spent2025", SPENT_END)):
        df, extra = run_face(tag, fold_days, rng, end)
        out.append(df)
        baskets.append(basket_table(extra, tag))
        print(md(df), flush=True)
    res = pd.concat(out, ignore_index=True)
    lines += ["## 1. p(lock | population), nested populations", "", md(res), "",
              "## 2. Trigger composition by sampling basket", "", md(pd.concat(baskets, ignore_index=True)), "",
              "## 3. N1 note", "",
              "§4.5's N1 (same name, same day, random minute) is degenerate: `lock` is a whole-day "
              "flag, so every minute of a (day, sym) carries the same value and N1 equals the "
              "trigger row exactly. The nested populations in table 1 are the informative reference.", ""]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines))
    res.to_csv(a.tsv, sep="\t", index=False)
    pd.concat(baskets, ignore_index=True).to_csv(a.tsv.replace(".tsv", "_basket.tsv"), sep="\t", index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
