"""T003 -- A3: the "do nothing" gate, three layers (design §4.4, frozen).

Not a strategy: a MEASUREMENT of whether the handbook's abstention conditions
carry selection information on top of the two carriers this campaign already
built, or whether they are the frequency effect G2.5 already named. All faces
are spent (DEV 2019-01-29..2024-12-31, 2025-01-02..2026-08-06), so every number
is exploratory (L-TWX09 / L-FT01); days after 2026-08-06 are untouched.

Carriers
    A1  the overnight leg V (vwpc(t) -> vw15(t+1)) under T001's frozen
        selection masks (`Datas/tw_tristate_t001_masks.pkl`), costs 58.5 / 38.0
    A2  T002's random-entry intraday column (20 hygiene names/day), costs 43.5,
        exit arms (a) / (c) / hold

Layers
    name   (i)  realised range before the decision / prev close < 2%   (7.7)
           (ii) that range / 20d ATR in the day's LOWEST TERCILE        (8.13)
    day    0050 close(t-1) < its own 20-day mean -> no trading all day  (6.2)
    path   3 consecutive losers / -5% on the day / at most 3 trades, on a
           SEQUENTIAL single-position trader inside the A2 column       (9.2, 8.13)

**Timing (red line 1).** (i) and (ii) are 11:30 quantities. For A1 the decision
is at 13:00, so both are legal and the tercile is a legal same-time cross
section. For A2 the frozen entry window is 09:30-11:30, so an 11:30 quantity is
NOT known at a 09:45 entry: the name layer there is evaluated at the entry bar
(range 09:01 -> entry bar / prev close < 2%), and the cross-sectional tercile
(ii) has no causal form inside that window -- ranking a trade against names that
enter later reads the future -- so it is reported on A1 only. This is stated in
the report, not silently dropped.

Accounting (L-TSM07/08, all three layers)
    capital neutral   an abstained slot earns 0 and still counts in the divisor
    scaled line       the ungated book x (1 - f): same exposure, zero timing
    same-f null       random abstention at the same per-day count (200 draws)
    order null        (path layer) permutation of the day's trade sequence
    judged on         per-fold Q1 of ann% and Sharpe, plus maxDD -- never on the
                      median, and never on "the median did not fall"

    uv run --no-sync python -m tools.tw_tristate.abstain \
        --out autoresearch/tw_stock_tristate/reports/t003_tables.md
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import load_panels
from tools.tw_tristate.common import POOLS_PKL, REPORTS, SPENT_END, SPENT_START, load_cp_panels, md
from tools.tw_tristate.intraday_exit import (CACHE, COSTS, I1300, NM, PRIMARY, RULE_ARMS, WIN_EDGES,
                                             apply_slip, draw_entry, prep, run_arm)
from tools.tw_xsec.common import COST_TIERS
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g2_5_gate import legs

ANN = 245
DRAWS_A1 = 200
DRAWS_A2 = 200
AMP_MIN = 0.02                      # handbook 7.7 "realised amplitude under 2% -> stand aside"
ATR_WIN = 20
MA_WIN = 20                         # design §4.4 day layer: 0050 prev close vs its 20d mean
LOSS_STREAK = 3                     # handbook 9.2
DAY_LOSS = 0.05                     # -5% of entry notional on the day
MAX_TRADES = 3                      # handbook 8.13 / 9.12
A1_ARMS = ("arm1 amp x S", "arm4 leader->laggard", "ref S (hygiene) all", "ref gainer1300 rank1-10")
A1_COSTS = {"58.5": COST_TIERS["no_discount"], "38.0": COST_TIERS["disc_28pct"]}
A2_ARMS = ("a", "c", "hold")
MASKS_PKL = os.path.join(os.path.dirname(POOLS_PKL), "tw_tristate_t001_masks.pkl")


# ── metrics ───────────────────────────────────────────────────────────────
def metrics(x: np.ndarray) -> dict:
    """Capital-neutral book statistics on a daily return array (NaN -> 0).

    ARITHMETIC accounting (1 unit of capital per day, no compounding), the same
    convention as every other bps reading in this campaign: `ann` = mean daily
    x 245, `maxdd` = deepest drop of the cumulative-sum curve. Compounding would
    saturate at -100% on books that lose >1%/day (the sequential path book does)
    and would make the gated / base / scaled lines incomparable."""
    r = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0)
    if len(r) == 0 or not np.isfinite(r).any():
        return {"ann": np.nan, "sharpe": np.nan, "maxdd": np.nan, "uw": np.nan}
    eq = np.cumsum(r)
    dd = eq - np.maximum.accumulate(eq)
    uw, cur = 0, 0
    for v in (dd < 0).astype(int):
        cur = cur + 1 if v else 0
        uw = max(uw, cur)
    sd = r.std(ddof=1)
    return {"ann": float(r.mean()) * ANN * 100,
            "sharpe": float(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else np.nan,
            "maxdd": float(dd.min()) * 100, "uw": int(uw)}


def fold_pertrade(book: np.ndarray, ntk: np.ndarray, fold_pos: list) -> dict:
    """Mean net bps per TAKEN trade -- the scale-free path-layer statistic: if the
    gate has path information the trades it skips must be worse than average."""
    v = np.array([np.nansum(book[f]) / max(ntk[f].sum(), 1) * 1e4 for f in fold_pos])
    return {"pt_med": float(np.median(v)), "pt_q1": float(np.sort(v)[1])}


def fold_metrics(book: np.ndarray, fold_pos: list) -> dict:
    m = [metrics(book[f]) for f in fold_pos]
    out = {}
    for k in ("ann", "sharpe", "maxdd", "uw"):
        v = np.array([x[k] for x in m], dtype=float)
        out[f"{k}_med"] = float(np.median(v))
        out[f"{k}_q1"] = float(np.sort(v)[1]) if k != "maxdd" else float(np.sort(v)[-2])
        out[f"{k}_folds"] = v
    return out


def null_pct(stat_draws: np.ndarray, q: float) -> float:
    return float(np.percentile(stat_draws[np.isfinite(stat_draws)], q))


# ── layer definitions ─────────────────────────────────────────────────────
def name_layer_panels(cp: dict, prev: pd.DataFrame, hyg: pd.DataFrame) -> dict:
    """A1 (13:00 decision, 11:30 information) name-layer masks. True = ABSTAIN."""
    rng1130 = cp["hi1130"] - cp["lo1130"]
    amp = rng1130 / prev
    atr20 = (cp["hi"] - cp["lo"]).rolling(ATR_WIN, min_periods=10).mean().shift(1)
    ratio = rng1130 / atr20
    q = ratio.where(hyg).rank(axis=1, pct=True)
    return {"amp_lt_2pct": amp.lt(AMP_MIN).fillna(False),
            "atr_ratio_T1": q.le(1.0 / 3.0).fillna(False),
            "amp": amp, "ratio": ratio}


def day_layer(p, idx: pd.DatetimeIndex) -> pd.Series:
    """True = ABSTAIN all day: 0050 close(t-1) below its own 20-day mean."""
    c = p.adj_close["0050"]
    prev = c.shift(1)
    ma = c.rolling(MA_WIN, min_periods=MA_WIN).mean().shift(1)
    return prev.lt(ma).reindex(idx).fillna(False)


# ── A1: the overnight carrier ─────────────────────────────────────────────
def a1_books(V: pd.DataFrame, M: pd.DataFrame, name_ab: pd.DataFrame | None,
             day_ab: np.ndarray | None, cost: float,
             days: pd.DatetimeIndex) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Capital-neutral daily book of the k selected slots; abstained slots earn 0
    but stay in the divisor. Returns (book, abstained slot share, per-day slot
    drop count of the NAME layer alone, per-day selected count)."""
    sel = (M & V.notna()).reindex(index=days).fillna(False)
    n = sel.sum(axis=1).to_numpy()
    take = sel if name_ab is None else (
        sel & ~name_ab.reindex(index=days, columns=sel.columns).fillna(False))
    kdrop = (sel.to_numpy() & ~take.to_numpy()).sum(axis=1)
    r = (V.reindex(index=days) - cost / 1e4).where(take)
    book = (r.sum(axis=1) / pd.Series(n, index=days).replace(0, np.nan)).to_numpy(dtype=float)
    if day_ab is not None:
        book = np.where(day_ab, 0.0, book)
    dropped = kdrop.sum() + (n[day_ab].sum() - kdrop[day_ab].sum() if day_ab is not None else 0)
    return book, float(dropped / max(n.sum(), 1)), kdrop, n


def a1_random_null(V: pd.DataFrame, M: pd.DataFrame, cost: float, days: pd.DatetimeIndex,
                   kdrop: np.ndarray, n_day_abstain: int, draws: int, fold_pos: list, rng) -> dict:
    """Null with the gate's own shape: the same per-day slot-drop COUNT at random
    slots, and the same NUMBER of fully abstained days at random days."""
    sel = (M & V.notna()).reindex(index=days).fillna(False).to_numpy()
    R = (V.reindex(index=days) - cost / 1e4).to_numpy(dtype=float)
    n = sel.sum(axis=1)
    nd = len(days)
    kd = np.minimum(kdrop, n)
    out = {"ann": [], "sharpe": [], "maxdd": []}
    for _ in range(draws):
        u = rng.random(sel.shape)
        u[~sel] = np.inf
        srt = np.sort(u, axis=1)
        thr = np.where(kd > 0, srt[np.arange(nd), np.maximum(kd - 1, 0)], -np.inf)
        take = sel & ~((u <= thr[:, None]) & (kd > 0)[:, None])
        with np.errstate(all="ignore"):
            book = np.where(take, R, 0.0).sum(axis=1) / np.where(n > 0, n, np.nan)
        if n_day_abstain > 0:
            off = rng.choice(nd, size=min(n_day_abstain, nd), replace=False)
            book = book.copy()
            book[off] = 0.0
        fm = fold_metrics(book, fold_pos)
        for k in out:
            out[k].append(fm[f"{k}_q1"])
    return {k: np.array(v) for k, v in out.items()}


# ── A2: the intraday carrier ──────────────────────────────────────────────
def a2_prep(A: dict, P: dict) -> dict:
    """Adds the running 09:01->m range and the per-cell previous close."""
    H, L = A["H"], A["L"]
    A["runH"] = np.maximum.accumulate(np.where(np.isfinite(H), H, -np.inf), axis=1)
    A["runL"] = np.minimum.accumulate(np.where(np.isfinite(L), L, np.inf), axis=1)
    idx = A["meta"]
    d = pd.DatetimeIndex(idx["d"])
    s = pd.Index(idx["sym"])
    A["prev"] = np.array([P["prev"].at[a, b] if (a in P["prev"].index and b in P["prev"].columns)
                          else np.nan for a, b in zip(d, s)], dtype=float)
    return A


def sequential_book(daycode: np.ndarray, e: np.ndarray, xit: np.ndarray, r: np.ndarray,
                    sel: np.ndarray, ndays: int, streak_rule=False, loss_rule=False,
                    count_rule=False) -> tuple[np.ndarray, np.ndarray]:
    """One position at a time, trades taken in entry order; the path rules stop
    the day. Daily book = sum of the taken trades' net returns (1 unit each)."""
    order = np.lexsort((e, daycode))
    order = order[sel[order]]
    dc, ee, xx, rr = daycode[order], e[order], xit[order], r[order]
    book = np.zeros(ndays)
    ntk = np.zeros(ndays)
    i, N = 0, len(order)
    while i < N:
        d = dc[i]
        j = i
        while j < N and dc[j] == d:
            j += 1
        free, streak, pnl, cnt, stop = -1, 0, 0.0, 0, False
        for k in range(i, j):
            if stop or ee[k] <= free:
                continue
            v = rr[k]
            free, cnt, pnl = xx[k], cnt + 1, pnl + v
            streak = streak + 1 if v < 0 else 0
            if (streak_rule and streak >= LOSS_STREAK) or (loss_rule and pnl <= -DAY_LOSS) \
                    or (count_rule and cnt >= MAX_TRADES):
                stop = True
        book[d], ntk[d] = pnl, cnt
        i = j
    return book, ntk


def capital_neutral(net: np.ndarray, sel: np.ndarray, take: np.ndarray, daycode: np.ndarray,
                    ndays: int) -> np.ndarray:
    """20-slot book: abstained slots earn 0 and stay in the divisor."""
    n = np.bincount(daycode[sel], minlength=ndays)
    s = np.bincount(daycode[sel & take], weights=net[sel & take], minlength=ndays)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def a2_run(A: dict, P: dict, p, mode: str, draws: int, seed: int, fold_pos: list,
           days: pd.DatetimeIndex, verbose: bool = True) -> dict:
    n = A["C"].shape[0]
    rows = np.arange(n)
    nd = len(days)
    dayc = A["daycode"]
    rng = np.random.default_rng(seed)
    dl = day_layer(p, days).to_numpy()
    pool = A["pool"]["hyg"]
    cost = COSTS[PRIMARY] / 1e4
    acc = {}                                     # (arm, variant) -> list of per-draw fold stats
    fshare = {}
    t0 = time.time()
    for r_i in range(draws):
        tau = draw_entry(n, rng, mode)
        e = A["nxt"][rows, tau].astype(int)
        A["entry_px"] = A["C"][rows, np.maximum(e, 0)]
        ok = (e >= 0) & (e < I1300) & np.isfinite(A["vwpc"]) & np.isfinite(A["entry_px"]) \
            & (A["entry_px"] > 0)
        sel = ok & pool
        rng_to_e = (A["runH"][rows, np.maximum(e, 0)] - A["runL"][rows, np.maximum(e, 0)]) / A["prev"]
        abst_name = np.isfinite(rng_to_e) & (rng_to_e < AMP_MIN)          # (i) at the entry bar
        abst_day = dl[np.clip(dayc, 0, nd - 1)]
        for arm in A2_ARMS:
            res = run_arm(arm, e, ok, A)
            net = res["gross"] - cost
            variants = {"base": np.ones(n, dtype=bool),
                        "name (i) amp<2%": ~abst_name,
                        "day 0050<MA20": ~abst_day,
                        "name (i) + day": ~(abst_name | abst_day)}
            book_base = capital_neutral(net, sel, variants["base"], dayc, nd)
            for lab, take in variants.items():
                book = capital_neutral(net, sel, take, dayc, nd)
                fv = 1.0 - float((sel & take).sum() / max(sel.sum(), 1))
                acc.setdefault((arm, lab), []).append(fold_metrics(book, fold_pos))
                fshare.setdefault((arm, lab), []).append(fv)
                if lab != "base":
                    acc.setdefault((arm, f"SCALED {lab}"), []).append(
                        fold_metrics(book_base * (1.0 - fv), fold_pos))
            # same-f random abstention null (one paired replicate per entry draw)
            for lab, take in (("name (i) amp<2%", ~abst_name),):
                kdrop = np.bincount(dayc[sel & ~take], minlength=nd)
                u = rng.random(n)
                u[~sel] = np.inf
                ordr = np.lexsort((u, dayc))
                rank = np.empty(n, dtype=int)
                cnt = np.bincount(dayc[sel], minlength=nd)
                pos = np.concatenate([[0], np.cumsum(cnt)[:-1]])
                oo = ordr[sel[ordr]]
                rank[oo] = np.arange(len(oo)) - np.repeat(pos, cnt)[np.arange(len(oo))]
                drop = sel & (rank < kdrop[np.clip(dayc, 0, nd - 1)])
                book = capital_neutral(net, sel, ~drop, dayc, nd)
                acc.setdefault((arm, f"NULL rand-f {lab}"), []).append(fold_metrics(book, fold_pos))
            # day layer: the matching null is the same NUMBER of random DAYS off
            nday = int(np.unique(dayc[sel & abst_day]).size)
            bnull = book_base.copy()
            off = rng.choice(nd, size=min(nday, nd), replace=False)
            bnull[off] = 0.0
            acc.setdefault((arm, "NULL rand-f day 0050<MA20"), []).append(
                fold_metrics(bnull, fold_pos))
            # combined layer: random days off AND the name gate's per-day slot count
            kd2 = np.bincount(dayc[sel & abst_name & ~abst_day], minlength=nd)
            u2 = rng.random(n)
            u2[~sel] = np.inf
            o2 = np.lexsort((u2, dayc))
            o2 = o2[sel[o2]]
            cnt2 = np.bincount(dayc[sel], minlength=nd)
            pos2 = np.concatenate([[0], np.cumsum(cnt2)[:-1]])
            rk2 = np.empty(n, dtype=int)
            rk2[o2] = np.arange(len(o2)) - np.repeat(pos2, cnt2)
            drop2 = sel & (rk2 < kd2[np.clip(dayc, 0, nd - 1)])
            b2 = capital_neutral(net, sel, ~drop2, dayc, nd)
            off2 = rng.choice(nd, size=min(nday, nd), replace=False)
            b2[off2] = 0.0
            acc.setdefault((arm, "NULL rand-f name (i) + day"), []).append(
                fold_metrics(b2, fold_pos))
            # path layer (sequential single-position trader), stop arms only
            if arm != "hold":
                xit = res["exit_idx"]
                base_b, base_n = sequential_book(dayc, e, xit, net, sel, nd)
                acc.setdefault((arm, "path base (sequential)"), []).append(
                    {**fold_metrics(base_b, fold_pos), **fold_pertrade(base_b, base_n, fold_pos)})
                fshare.setdefault((arm, "path base (sequential)"), []).append(0.0)
                rules = {"path 3 losers": dict(streak_rule=True),
                         "path -5% day": dict(loss_rule=True),
                         "path <=3 trades": dict(count_rule=True),
                         "path all three": dict(streak_rule=True, loss_rule=True, count_rule=True)}
                for lab, kw in rules.items():
                    b, ntk = sequential_book(dayc, e, xit, net, sel, nd, **kw)
                    fv = 1.0 - float(ntk.sum() / max(base_n.sum(), 1))
                    acc.setdefault((arm, lab), []).append(
                        {**fold_metrics(b, fold_pos), **fold_pertrade(b, ntk, fold_pos)})
                    fshare.setdefault((arm, lab), []).append(fv)
                    acc.setdefault((arm, f"SCALED {lab}"), []).append(
                        fold_metrics(base_b * (1.0 - fv), fold_pos))
                    # order-permutation null: same slots, shuffled outcome sequence
                    perm = net.copy()
                    o2 = np.lexsort((rng.random(n), dayc))
                    o2 = o2[sel[o2]]
                    src = np.lexsort((np.zeros(n), dayc))
                    src = src[sel[src]]
                    perm[src] = net[o2]
                    # the gate applied to a SHUFFLED outcome sequence: same rule, same
                    # candidate slots, the day's outcomes reassigned. If the rule carries
                    # no intraday autocorrelation, the observed gated book sits inside
                    # this distribution.
                    bn, nn = sequential_book(dayc, e, xit, perm, sel, nd, **kw)
                    acc.setdefault((arm, f"NULL order {lab}"), []).append(
                        {**fold_metrics(bn, fold_pos), **fold_pertrade(bn, nn, fold_pos)})
        if verbose and (r_i % 25 == 0 or r_i == draws - 1):
            print(f"  [A2/{mode}] draw {r_i + 1}/{draws} {time.time() - t0:.0f}s", flush=True)
    return {"acc": acc, "f": fshare, "days": days}


def a1_run(V: pd.DataFrame, masks: dict, NL: dict, dayl: pd.Series, days: pd.DatetimeIndex,
           fold_pos: list, draws: int, seed: int, verbose: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dab = dayl.reindex(days).fillna(False).to_numpy()
    both = NL["amp_lt_2pct"] | NL["atr_ratio_T1"]
    layers = {"name (i) amp<2%": (NL["amp_lt_2pct"], None),
              "name (ii) range/ATR20 T1": (NL["atr_ratio_T1"], None),
              "name (i) or (ii)": (both, None),
              "day 0050<MA20": (None, dab),
              "name (i or ii) + day": (both, dab)}
    rows = []
    for arm in A1_ARMS:
        M = masks[arm]
        for clab, cost in A1_COSTS.items():
            base, _, _, n_sel = a1_books(V, M, None, None, cost, days)
            bm = fold_metrics(base, fold_pos)
            rows.append(dict(carrier=arm, cost=clab, layer="base (no gate)", f=0.0,
                             **{k: v for k, v in bm.items() if not k.endswith("folds")},
                             ann_null_p95=np.nan, sharpe_null_p95=np.nan, maxdd_null_p5=np.nan,
                             ann_scaled_q1=np.nan, sharpe_scaled_q1=np.nan, pass_gate=""))
            for llab, (nab, dayab) in layers.items():
                book, f, kdrop, _ = a1_books(V, M, nab, dayab, cost, days)
                fm = fold_metrics(book, fold_pos)
                nday = int(dayab.sum()) if dayab is not None else 0
                nl = a1_random_null(V, M, cost, days, kdrop, nday, draws, fold_pos, rng)
                sm = fold_metrics(base * (1.0 - f), fold_pos)
                p95a, p95s = null_pct(nl["ann"], 95), null_pct(nl["sharpe"], 95)
                rows.append(dict(
                    carrier=arm, cost=clab, layer=llab, f=round(f, 3),
                    **{k: v for k, v in fm.items() if not k.endswith("folds")},
                    ann_null_p95=p95a, sharpe_null_p95=p95s, maxdd_null_p5=null_pct(nl["maxdd"], 5),
                    ann_scaled_q1=sm["ann_q1"], sharpe_scaled_q1=sm["sharpe_q1"],
                    pass_gate="PASS" if (fm["ann_q1"] > p95a and fm["sharpe_q1"] > p95s) else "fail"))
            if verbose:
                print(f"  [A1] {arm:26s} {clab}  base Q1 ann {bm['ann_q1']:+.1f}% "
                      f"sharpe {bm['sharpe_q1']:+.2f} maxDD {bm['maxdd_med']:.1f}%", flush=True)
    return pd.DataFrame(rows)


def a2_tables(R: dict) -> pd.DataFrame:
    rows = []
    for (arm, lab), lst in R["acc"].items():
        if lab.startswith("NULL") or lab.startswith("SCALED"):
            continue
        agg = {k: float(np.mean([x[k] for x in lst])) for k in lst[0] if not k.endswith("folds")}
        base = R["acc"].get((arm, "base" if not lab.startswith("path") else "path base (sequential)"))
        bagg = {k: float(np.mean([x[k] for x in base])) for k in base[0] if not k.endswith("folds")}
        nkey = (arm, f"NULL rand-f {lab}") if not lab.startswith("path") else (arm, f"NULL order {lab}")
        nl = R["acc"].get(nkey)
        f = float(np.mean(R["f"].get((arm, lab), [0.0])))
        r = dict(arm=arm, layer=lab, f=round(f, 3),
                 ann_med=round(agg["ann_med"], 2), ann_q1=round(agg["ann_q1"], 2),
                 sharpe_med=round(agg["sharpe_med"], 2), sharpe_q1=round(agg["sharpe_q1"], 2),
                 maxdd_med=round(agg["maxdd_med"], 1), maxdd_q1=round(agg["maxdd_q1"], 1),
                 uw_med=round(agg["uw_med"], 0),
                 scaled_ann_q1=np.nan, scaled_sharpe_q1=round(bagg["sharpe_q1"], 2))
        sc = R["acc"].get((arm, f"SCALED {lab}"))
        if sc is not None:
            r["scaled_ann_q1"] = round(float(np.mean([x["ann_q1"] for x in sc])), 2)
        if "pt_med" in agg:
            r["pt_bps_med"] = round(agg["pt_med"], 1)
            r["pt_bps_q1"] = round(agg["pt_q1"], 1)
            r["base_pt_bps_med"] = round(bagg.get("pt_med", np.nan), 1)
        if nl is not None:
            a95 = null_pct(np.array([x["ann_q1"] for x in nl]), 95)
            s95 = null_pct(np.array([x["sharpe_q1"] for x in nl]), 95)
            r.update(ann_null_p95=round(a95, 2), sharpe_null_p95=round(s95, 2),
                     pass_gate="PASS" if (agg["ann_q1"] > a95 and agg["sharpe_q1"] > s95) else "fail")
            if "pt_med" in agg and "pt_q1" in nl[0]:
                p95pt = null_pct(np.array([x["pt_q1"] for x in nl]), 95)
                r["pt_null_p95"] = round(p95pt, 1)
                r["pt_vs_p95"] = round(agg["pt_q1"] - p95pt, 1)
        else:
            r.update(ann_null_p95=np.nan, sharpe_null_p95=np.nan, pass_gate="")
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPORTS, "t003_tables.md"))
    ap.add_argument("--tsv", default=os.path.join(REPORTS, "t003_abstain.tsv"))
    ap.add_argument("--pools", default=POOLS_PKL)
    ap.add_argument("--draws-a1", type=int, default=DRAWS_A1)
    ap.add_argument("--draws-a2", type=int, default=DRAWS_A2)
    ap.add_argument("--modes", default="weighted")
    ap.add_argument("--faces", default="dev")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    P = pd.read_pickle(a.pools)
    p, ex = load_panels()
    Vfull, _, _ = legs(p, ex, 100, "aprime")
    base_dev = dev_index(Vfull.index)
    F = folds(len(base_dev))
    fold_days = [base_dev[f.test] for f in F]
    cp = load_cp_panels()
    idx, cols = P["idx"], P["cols"]
    cp = {k: v.reindex(index=idx, columns=cols) for k, v in cp.items()}
    NL = name_layer_panels(cp, P["prev"], P["hygiene"])
    dayl = day_layer(p, idx)

    lines = [f"# T003 tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"A1 nulls {a.draws_a1} draws, A2 {a.draws_a2} entry draws (one paired null replicate each); "
             f"fold TEST faces " + "; ".join(f"{d[0].date()}..{d[-1].date()}" for d in fold_days)
             + ". Capital-neutral: an abstained slot earns 0 and stays in the divisor. "
             "`q1` = 2nd lowest of the four folds (2nd WORST for maxDD). "
             f"Day layer f = {float(dayl.reindex(base_dev).mean()):.3f} of DEV days.", ""]

    # ── A1 ────────────────────────────────────────────────────────────────
    V = (ex["vw15"].shift(-1) / ex["vwpc"] - 1.0).reindex(index=idx, columns=cols)
    masks = pd.read_pickle(MASKS_PKL)
    days = base_dev
    fold_pos = [days.get_indexer(d) for d in fold_days]
    fold_pos = [x[x >= 0] for x in fold_pos]
    print(f"A1: {len(days)} DEV days, carriers {A1_ARMS}", flush=True)
    a1 = a1_run(V, masks, NL, dayl, days, fold_pos, a.draws_a1, a.seed)
    cols_a1 = ["carrier", "cost", "layer", "f", "ann_med", "ann_q1", "ann_null_p95", "ann_scaled_q1",
               "sharpe_med", "sharpe_q1", "sharpe_null_p95", "sharpe_scaled_q1",
               "maxdd_med", "maxdd_q1", "maxdd_null_p5", "uw_med", "pass_gate"]
    lines += ["## 1. A1 carriers (overnight leg V, k=10 slots) — name and day layers", "",
              md(a1[cols_a1].round(3)), ""]

    # ── A1 on the spent face (no folds there; whole-span lines only) ──────
    spent = idx[(idx >= SPENT_START) & (idx <= SPENT_END)]
    dab_sp = dayl.reindex(spent).fillna(False).to_numpy()
    both = NL["amp_lt_2pct"] | NL["atr_ratio_T1"]
    sp_rows = []
    for arm in A1_ARMS:
        for clab, cost in A1_COSTS.items():
            for llab, (nab, dayab) in (("base (no gate)", (None, None)),
                                       ("name (i) amp<2%", (NL["amp_lt_2pct"], None)),
                                       ("name (ii) range/ATR20 T1", (NL["atr_ratio_T1"], None)),
                                       ("day 0050<MA20", (None, dab_sp)),
                                       ("name (i or ii) + day", (both, dab_sp))):
                bk, f, _, _ = a1_books(V, masks[arm], nab, dayab, cost, spent)
                m = metrics(bk)
                sp_rows.append(dict(carrier=arm, cost=clab, layer=llab, f=round(f, 3),
                                    ann=round(m["ann"], 2), sharpe=round(m["sharpe"], 2),
                                    maxdd=round(m["maxdd"], 1), uw=m["uw"]))
    lines += ["## 1b. A1 on the spent face 2025-01-02..2026-08-06 (whole span, no folds, no nulls)", "",
              md(pd.DataFrame(sp_rows)), ""]

    # ── A2 ────────────────────────────────────────────────────────────────
    for tag in a.faces.split(","):
        f = CACHE.format(tag=tag)
        if not os.path.exists(f):
            print(f"  [{tag}] cache missing, skipped", flush=True)
            continue
        cache = pd.read_pickle(f)
        A = a2_prep(prep(cache, P), P)
        days2 = A["days"]
        fp2 = [days2.get_indexer(d) for d in fold_days]
        fp2 = [x[x >= 0] for x in fp2]
        for mode in a.modes.split(","):
            print(f"A2 [{tag}/{mode}] {A['C'].shape[0]:,} cells, {a.draws_a2} draws", flush=True)
            R = a2_run(A, P, p, mode, a.draws_a2, a.seed, fp2, days2)
            t = a2_tables(R)
            t.insert(0, "face", tag)
            t.insert(1, "mode", mode)
            lines += [f"## 2. A2 intraday carrier [{tag}/{mode}] — name, day and path layers "
                      "(20-slot book for name/day; sequential single-position book for path)", "",
                      md(t), ""]
            t.to_csv(a.tsv.replace(".tsv", f"_a2_{tag}_{mode}.tsv"), sep="\t", index=False)
        del A, cache
    a1.to_csv(a.tsv, sep="\t", index=False)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {a.out}  wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
