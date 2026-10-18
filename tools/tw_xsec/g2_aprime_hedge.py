"""Study A' exposure layer: beta-hedge arms on top of the f=0 holding accounting
(design.md §5.10.8, decision 15). Inner-val ONLY -- fold.test and FROZEN are
never touched.

Why
    The holding accounting (§5.7.1, decision 9) turns ~47% of slot-days into a
    24h long exposure; §6.5 says 60% of label variance is the common factor.
    Threshold executors failed twice to tell "hold" from "sell", so the fix is
    structural: hedge the common factor with 0050 as the futures proxy.

Arms (per (N, k, fold); nominator = arm-3 stage-1 model exactly as
g2_meta.section_c: fit_s1 on inner-train, top-10 buyable nominees on inner-val,
act = all True, k slots)

    unhedged        r_p                                  (= section_c "hold f=0")
    hedge-intraday  r_p - h_t * beta_held * W_0050(t) - cost
                    only the intraday leg (09:15 -> 13:25) of the HELD slots
    hedge-24h       r_p - [h_t*beta_held*((1+W)(1+V)-1) + (1-h_t)*beta_rot*V] - cost
                    exposure-matched: held slots are exposed over W then V,
                    rotated slots only over tonight's V (they sit in cash
                    09:15 -> 13:25 after the morning sell)

    h_t  = share of the filled slots that were HELD (not rotated) on day t
    W/V  = 0050's intraday / overnight leg on day t, UNMASKED by the pool rule
           (the ETF is the futures proxy, it need not be in the pool); a day
           where 0050 printed no bar contributes a zero hedge return (counted
           and printed).

Beta, both reported
    beta=1      zero-parameter
    beta_hat    per name: 60-day rolling OLS slope of its adj_close daily return
                on 0050's, using days <= t-1 only (shift(1): known at close t-1),
                clipped to [0, 3]; names without >= 40 days of history fall back
                to 1.0. Position-averaged per leg: beta_held = mean over held
                names, beta_rot = mean over rotated names (with beta=1 both
                collapse to the §5.10.8 formulas above).

Hedge cost convention (futures: 0.5 bps per SIDE on the notional traded; never
the 58.5 bps equity round trip)
    intraday arm  the hedge is opened at 09:15 and closed at 13:25 every day:
                  cost_t = 0.5e-4 * 2 * n_intra,  n_intra = h_t * beta_held
    24h arm       the futures position follows the exposure path
                  n_prev (overnight, from 13:25(t-1)) -> n_intra at 09:15(t)
                  -> n_over = beta_all at 13:25(t):
                  cost_t = 0.5e-4 * (|n_prev - n_intra| + |n_over - n_intra|)
                  with n_prev = 0 before the first day. With beta=1 this is
                  0.5e-4 * 2 * (1 - h_t): the daily notional reset of §5.10.8
                  charged on the notional actually moved (the rotated share),
                  which is the conservative reading of "名目每日重設，成本按
                  名目變動量計".

Nulls
    The same-persistence sticky-random nominator (g2_meta.sticky_random_nom,
    persist = 1 - realised rotation share) is re-run --draws times UNDER THE
    SAME HEDGE ACCOUNTING for each arm (its own h_t and its own names' betas);
    mean / p95 per arm are reported. Credit line unchanged (§5.10.8).

Criteria (§5.10.8): delta-Q1 vs unhedged is primary; delta-median must not fall
by more than hedge cost + the 0050 overnight premium. P-TWX-29 is scored per
clause at the §5.7.1 configuration N=60, k=5.

    .venv/bin/python tools/tw_xsec/g2_aprime_hedge.py --exec Datas/tw_xsec_exec.pkl --pool-def aprime
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import LEGACY_POOL  # noqa: E402
from tools.tw_xsec.folds import dev_index, folds  # noqa: E402
from tools.tw_xsec.g2_meta import (ANN, C, K_GRID, K_LABEL, M_NOMINATE,  # noqa: E402
                                   N_GRID, ann, bench_0050, fit_s1, nominate,
                                   simulate, sticky_random_nom, sub)

HEDGE_BPS_SIDE = 0.5                  # futures, per side
HCOST = HEDGE_BPS_SIDE / 1e4
BETA_WINDOW = 60
BETA_MIN_PERIODS = 40
BETA_CLIP = (0.0, 3.0)
ARMS = ("hedge-intraday", "hedge-24h")
BETAS = ("b=1", "b-hat")
MKT = "0050"

EXEC_COLS = ("vw30", "vw15", "vwpc", "p30_a", "p15_a", "ppc_a",
             "rs30", "rs15", "rspc", "v_day", "v30", "nb30",
             "ppc", "p15", "vpc", "v15", "fac", "pmid", "pmid_a", "vmid",
             "p1300", "hi1300", "lo1300")


# ── data ─────────────────────────────────────────────────────────────────
def to_panels_x(exec_df: pd.DataFrame) -> dict:
    """build_exec.to_panels, tolerant of an exec cache built before the 13:00
    snapshot columns existed (legacy pool only; §5.8.2 needs the real ones)."""
    pw = lambda c: exec_df.pivot_table(index="d", columns="sym", values=c)  # noqa: E731
    have = [c for c in EXEC_COLS if c in exec_df.columns]
    missing = [c for c in EXEC_COLS if c not in exec_df.columns]
    out = {c: pw(c) for c in have}
    for c in missing:
        out[c] = out[have[0]] * np.nan
    if missing:
        print(f"   NOTE exec cache lacks {missing}; filled with NaN "
              f"(pool_def=aprime would be WRONG on this cache)")
    return out


def load_all_x(exec_pkl: str, start: str, cache: str | None,
               pool_def: str = "aprime") -> dict:
    """g2_meta.load_all plus what the hedge needs: the aligned adj_close panel
    (for rolling beta) and 0050's unmasked W / V legs on the DEV index."""
    if cache and os.path.exists(cache):
        data = pd.read_pickle(cache)
        if "adj_close" not in data or "leg0050" not in data:
            raise ValueError(f"{cache} is a g2_meta cache without adj_close/leg0050; "
                             "build a fresh one with this tool")
        if data.get("pool_def") != pool_def:
            raise ValueError(f"cache pool_def={data.get('pool_def')} != {pool_def}")
        return data
    from tools.tw_xsec.common import get_engine, load_daily_panels, pool_mask
    from tools.tw_xsec.g0_census import align
    from tools.tw_xsec.g1_baselines import flags
    from tools.tw_xsec.g2_probe import build, stack
    t0 = time.time()
    p = load_daily_panels(start, engine=get_engine())
    p, ex = align(p, to_panels_x(pd.read_pickle(exec_pkl)))
    if MKT not in p.adj_close.columns or MKT not in ex["vwpc"].columns:
        raise RuntimeError(f"{MKT} missing from the aligned panels; the hedge proxy needs it")
    unb = flags(p, ex)["unbuyable"]
    ok = pool_mask(p, ex, pool_def, fixes=LEGACY_POOL)
    W_all = (ex["vwpc"] / ex["vw15"] - 1.0).where(ok)
    V_raw = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0        # unmasked, for the proxy
    W_raw = ex["vwpc"] / ex["vw15"] - 1.0
    out = {"pool_def": pool_def, "adj_close": p.adj_close,
           "leg0050": pd.DataFrame({"W": W_raw[MKT], "V": V_raw[MKT]})}
    for N in N_GRID:
        V, G, M, f = build(p, ex, N, pool_def)
        keep = M.sum(axis=1).ge(20) & V.notna().any(axis=1)
        dev = dev_index(V.index[keep])
        Vd = V.loc[dev].copy()
        Wd = W_all.reindex(index=dev, columns=V.columns).copy()
        if MKT in Vd.columns:            # benchmark legs never inherit the pool mask
            Vd[MKT] = V_raw[MKT].reindex(dev)
            Wd[MKT] = W_raw[MKT].reindex(dev)
        out[N] = {"dev": dev, "cols": list(f),
                  "V": Vd, "W": Wd,
                  "long": stack(V, G, M, f, dev, N, K_LABEL, "window", unb)}
    print(f"   loaded in {time.time() - t0:.0f}s")
    if cache:
        pd.to_pickle(out, cache)
    return out


def rolling_beta(adj_close: pd.DataFrame, window: int = BETA_WINDOW,
                 min_periods: int = BETA_MIN_PERIODS) -> pd.DataFrame:
    """Per-name rolling OLS beta vs 0050 on adj_close daily returns, shifted by
    one day so row t only uses days <= t-1. Clipped to BETA_CLIP; NaN (short
    history) -> 1.0 so the fallback is the zero-parameter arm, not zero hedge."""
    r = adj_close.pct_change()
    rm = r[MKT]
    rr = r.mul(rm, axis=0)
    cov = rr.rolling(window, min_periods=min_periods).mean() \
        - r.rolling(window, min_periods=min_periods).mean().mul(
            rm.rolling(window, min_periods=min_periods).mean(), axis=0)
    var = (rm ** 2).rolling(window, min_periods=min_periods).mean() \
        - rm.rolling(window, min_periods=min_periods).mean() ** 2
    beta = cov.div(var.replace(0, np.nan), axis=0).shift(1)
    return beta.clip(*BETA_CLIP).fillna(1.0)


# ── the holding simulator, instrumented ──────────────────────────────────
def simulate_x(nom: pd.DataFrame, act: pd.Series, k: int, Vw: pd.DataFrame,
               Ww: pd.DataFrame, cost: float = C) -> dict:
    """g2_meta.simulate, line for line, returning the same portfolio return
    series and rotation share PLUS, per day: n (filled slots), n_held, h_t =
    n_held / n, and the held / rotated column indices, so a hedge overlay can be
    computed on exactly the exposure the portfolio carried."""
    days = Vw.index
    Vn, Wn = Vw.to_numpy(), Ww.to_numpy()
    col = {s: i for i, s in enumerate(Vw.columns)}
    by_day = {d: g for d, g in nom.groupby(level=0, sort=False)}
    act_by_day = {d: g for d, g in act.groupby(level=0, sort=False)}
    held: list[int] = []
    out = np.zeros(len(days))
    h = np.full(len(days), np.nan)
    n_fill = np.zeros(len(days), dtype=int)
    held_idx: list[list[int]] = [[] for _ in days]
    rot_idx: list[list[int]] = [[] for _ in days]
    n_rot = 0
    for i, d in enumerate(days):
        g = by_day.get(d)
        if g is None:
            out[i] = np.nan
            continue
        cand = [col[s] for s in g.index.get_level_values(1)[:k]]
        a = act_by_day[d].to_numpy()[:k]
        ok_hold = [x for x in held if not (np.isnan(Vn[i, x]) or np.isnan(Wn[i, x]))]
        forced = len(held) - len(ok_hold)
        keep = [x for x in ok_hold if x in cand]
        free = [x for x in ok_hold if x not in cand]
        new = [c for c, do in zip(cand, a) if c not in ok_hold and do]
        n_slots = k - len(keep)
        rot = new[:n_slots]
        if forced or len(keep) + len(free) + len(rot) < k:
            need = k - len(keep) - len(free) - len(rot)
            pool = [c for c in cand if c not in keep and c not in rot]
            rot += pool[:max(need, 0)]
        free = free[:k - len(keep) - len(rot)]
        r = [(1 + Wn[i, x]) * (1 + Vn[i, x]) - 1 for x in keep + free]
        r += [Vn[i, c] - cost for c in rot]
        out[i] = float(np.nanmean(r)) if r else np.nan
        n_rot += len(rot)
        held = keep + free + rot
        n_fill[i] = len(r)
        held_idx[i] = keep + free
        rot_idx[i] = list(rot)
        if r:
            h[i] = len(keep + free) / len(r)
    return {"r": pd.Series(out, index=days), "rot": n_rot / max(k * len(days), 1),
            "h": pd.Series(h, index=days), "n": n_fill, "held": held_idx,
            "rotated": rot_idx}


def hedge(sim: dict, W0: np.ndarray, V0: np.ndarray, beta: np.ndarray | None,
          arm: str, hcost: float = HCOST) -> tuple[pd.Series, pd.Series]:
    """Hedge return to subtract and hedge cost, per day, for one arm.
    beta: (days x cols) array or None (= beta 1). Conventions in the module doc."""
    days = sim["r"].index
    ret = np.full(len(days), np.nan)
    cst = np.full(len(days), np.nan)
    n_prev = 0.0
    for i in range(len(days)):
        n = sim["n"][i]
        if n == 0 or np.isnan(sim["r"].iloc[i]):
            continue
        hd, rt = sim["held"][i], sim["rotated"][i]
        if beta is None:
            b_held, b_all = len(hd) / n, (len(hd) + len(rt)) / n
        else:
            b_held = float(sum(beta[i, x] for x in hd)) / n
            b_all = b_held + float(sum(beta[i, x] for x in rt)) / n
        w, v = W0[i], V0[i]
        if arm == "hedge-intraday":
            ret[i] = b_held * w
            cst[i] = hcost * 2.0 * b_held
        elif arm == "hedge-24h":
            ret[i] = b_held * ((1 + w) * (1 + v) - 1) + (b_all - b_held) * v
            cst[i] = hcost * (abs(n_prev - b_held) + abs(b_all - b_held))
            n_prev = b_all
        else:
            raise ValueError(arm)
    return pd.Series(ret, index=days), pd.Series(cst, index=days)


def all_arms(sim: dict, W0: np.ndarray, V0: np.ndarray, beta: np.ndarray) -> dict:
    """{'unhedged': r, (arm, beta_label): r_hedged} plus cost series."""
    out = {"unhedged": sim["r"]}
    costs = {}
    for arm in ARMS:
        for lab, b in zip(BETAS, (None, beta)):
            hr, hc = hedge(sim, W0, V0, b, arm)
            out[(arm, lab)] = sim["r"] - hr - hc
            costs[(arm, lab)] = hc
    return out, costs


# ── the study ────────────────────────────────────────────────────────────
def run(data: dict, seed: int, draws: int, n_grid, k_grid, fold_ids,
        beta_window: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    beta_panel = rolling_beta(data["adj_close"], beta_window)
    leg = data["leg0050"]
    rows = []
    checked = False
    keys = ["unhedged"] + [(a, b) for a in ARMS for b in BETAS]
    print(f"\n=== A'. beta-hedge arms on hold f=0 (inner-val only; hedge cost "
          f"{HEDGE_BPS_SIDE} bps/side; beta window {beta_window}d, clip {BETA_CLIP}) ===")
    hdr = (f"   {'N':>4s} {'k':>2s} {'fold':>4s} {'rot':>5s} {'h':>5s} | {'unhedged':>8s} | "
           f"{'intra b1':>8s} {'intra bh':>8s} {'24h b1':>8s} {'24h bh':>8s} | "
           f"{'null24 b1 mean':>14s} {'p95':>7s} | {'0050 o/n':>8s} {'0050 24h':>8s} "
           f"{'bh avg':>6s} {'0050 na':>7s}")
    print(hdr)
    for N in n_grid:
        d = data[N]
        F = [f for f in folds(len(d["dev"])) if f.k in fold_ids]
        for fd in F:
            tr = sub(d["long"], d["dev"][fd.inner_train])
            iv = sub(d["long"], d["dev"][fd.inner_val])
            m1 = fit_s1(tr, d["cols"])
            p1 = pd.Series(m1.predict_proba(iv[d["cols"]])[:, 1], index=iv.index)
            nom = nominate(iv, p1, M_NOMINATE)
            Vw = d["V"].loc[d["dev"][fd.inner_val]]
            Ww = d["W"].loc[d["dev"][fd.inner_val]]
            l0 = leg.reindex(Vw.index)
            n_na = int(l0.isna().any(axis=1).sum())
            W0, V0 = l0["W"].fillna(0.0).to_numpy(), l0["V"].fillna(0.0).to_numpy()
            beta = beta_panel.reindex(index=Vw.index, columns=Vw.columns).fillna(1.0).to_numpy()
            # benchmarks: masked = section_c / bench_0050 convention (0050's legs
            # only on days 0050 passes the pool rule -- under aprime it drops out
            # whenever it lacks a 1min bar in the last 20 days, which biases the
            # 24h line); raw = every day, the proxy the hedge actually uses.
            b_on = bench_0050(Vw)
            b24 = ann((1 + Ww[MKT]) * (1 + Vw[MKT]) - 1) if MKT in Vw.columns else np.nan
            b_on_raw, b24_raw = ann(l0["V"]), ann((1 + l0["W"]) * (1 + l0["V"]) - 1)
            n_masked = int(Vw[MKT].isna().sum()) if MKT in Vw.columns else len(Vw)
            for k in k_grid:
                always = pd.Series(True, index=nom.index)
                sim = simulate_x(nom, always, k, Vw, Ww)
                if not checked:
                    r_ref, rot_ref = simulate(nom, always, k, Vw, Ww)
                    ok = (np.allclose(sim["r"].to_numpy(), r_ref.to_numpy(), equal_nan=True,
                                      rtol=0, atol=0) and sim["rot"] == rot_ref)
                    assert ok, "simulate_x diverged from g2_meta.simulate"
                    print(f"   IDENTITY CHECK simulate_x vs g2_meta.simulate (N={N} k={k} "
                          f"fold {fd.k}): allclose(atol=0)=True, rot {sim['rot']:.4f}=="
                          f"{rot_ref:.4f}, ann {ann(sim['r']):+.2f}% == {ann(r_ref):+.2f}%  OK")
                    checked = True
                arms, costs = all_arms(sim, W0, V0, beta)
                # position-average beta-hat actually used (diagnostic)
                bh = [np.mean([beta[i, x] for x in sim["held"][i] + sim["rotated"][i]])
                      for i in range(len(Vw)) if sim["n"][i]]
                persist = 1.0 - sim["rot"]
                null = {key: [] for key in keys}
                for _ in range(draws):
                    nr = sticky_random_nom(iv, k, k, persist, rng)
                    sr = simulate_x(nr, pd.Series(True, index=nr.index), k, Vw, Ww)
                    na, _ = all_arms(sr, W0, V0, beta)
                    for key in keys:
                        null[key].append(ann(na[key]))
                row = dict(N=N, k=k, fold=fd.k, rot=sim["rot"], h=float(sim["h"].mean()),
                           b_on=b_on, b24=b24, bh_avg=float(np.mean(bh)), n0050_na=n_na,
                           persist=persist)
                for key in keys:
                    lab = key if isinstance(key, str) else f"{key[0]}/{key[1]}"
                    row[lab] = ann(arms[key])
                    row[f"null:{lab}:mean"] = float(np.mean(null[key]))
                    row[f"null:{lab}:p95"] = float(np.percentile(null[key], 95))
                    if key != "unhedged":
                        row[f"cost:{lab}"] = ann(costs[key])
                rows.append(row)
                print(f"   {N:4d} {k:2d} {fd.k:4d} {sim['rot']:5.2f} {row['h']:5.2f} | "
                      f"{row['unhedged']:+8.1f} | "
                      f"{row['hedge-intraday/b=1']:+8.1f} {row['hedge-intraday/b-hat']:+8.1f} "
                      f"{row['hedge-24h/b=1']:+8.1f} {row['hedge-24h/b-hat']:+8.1f} | "
                      f"{row['null:hedge-24h/b=1:mean']:+14.1f} {row['null:hedge-24h/b=1:p95']:+7.1f} | "
                      f"{b_on:+8.1f} {b24:+8.1f} {row['bh_avg']:6.2f} {n_na:7d}")
    return pd.DataFrame(rows)


def report(t: pd.DataFrame, draws: int) -> None:
    labs = ["unhedged"] + [f"{a}/{b}" for a in ARMS for b in BETAS]
    print(f"\n   per (arm, beta, N, k): per-fold ann% | median Q1 | delta vs unhedged | "
          f"same-persistence sticky-random null under the same accounting "
          f"(median over folds of mean / p95, {draws} draws) | hedge cost ann%")
    print(f"   {'arm/beta':24s} {'N':>4s} {'k':>2s} | {'folds':>31s} | {'median':>7s} {'Q1':>7s} | "
          f"{'d-med':>6s} {'d-Q1':>6s} | {'null mean':>9s} {'null p95':>8s} {'>p95':>4s} | "
          f"{'cost':>5s}")
    for (N, k), g in t.groupby(["N", "k"]):
        g = g.sort_values("fold")
        base = g["unhedged"]
        for lab in labs:
            v = g[lab]
            med, q1 = float(v.median()), float(v.quantile(0.25))
            dmed = med - float(base.median())
            dq1 = q1 - float(base.quantile(0.25))
            nm = float(g[f"null:{lab}:mean"].median())
            n95 = float(g[f"null:{lab}:p95"].median())
            wins = int((v > g[f"null:{lab}:p95"]).sum())
            cost = float(g[f"cost:{lab}"].median()) if lab != "unhedged" else 0.0
            fl = " ".join(f"{x:+7.1f}" for x in v)
            print(f"   {lab:24s} {N:4d} {k:2d} | {fl:>31s} | {med:+7.1f} {q1:+7.1f} | "
                  f"{dmed:+6.1f} {dq1:+6.1f} | {nm:+9.1f} {n95:+8.1f} {wins:>2d}/{len(g)} | "
                  f"{-cost:+5.1f}")
        print(f"   {'0050 o/n':24s} {N:4d} {k:2d} | "
              f"{' '.join(f'{x:+7.1f}' for x in g.b_on):>31s} | {g.b_on.median():+7.1f}")
        print(f"   {'0050 24h':24s} {N:4d} {k:2d} | "
              f"{' '.join(f'{x:+7.1f}' for x in g.b24):>31s} | {g.b24.median():+7.1f}")
        print(f"   {'(rot share / held share / beta-hat avg)':24s} {N:4d} {k:2d} | "
              f"{' '.join(f'{r:.2f}/{h:.2f}/{b:.2f}' for r, h, b in zip(g.rot, g.h, g.bh_avg))}")


def criteria(t: pd.DataFrame) -> None:
    """§5.10.8 criterion and P-TWX-29, at the §5.7.1 configuration N=60 k=5."""
    print("\n=== §5.10.8 criterion + P-TWX-29 (N=60, k=5, inner-val) ===")
    g = t[(t.N == 60) & (t.k == 5)].sort_values("fold")
    if g.empty:
        print("   N=60 k=5 not in this run; skipped")
        return
    if len(g) < 4:
        print(f"   only folds {list(g.fold)} present -- quantities below are partial")
    base_med, base_q1 = float(g.unhedged.median()), float(g.unhedged.quantile(0.25))
    prem = float(g.b_on.median())
    print(f"   unhedged median {base_med:+.1f}%  Q1 {base_q1:+.1f}%   0050 o/n premium (median) "
          f"{prem:+.1f}%")
    print(f"   {'arm/beta':24s} {'median':>7s} {'Q1':>7s} | {'d-med':>6s} {'d-Q1':>6s} | "
          f"{'allowed d-med >= -(cost+prem)':>30s} | {'verdict':8s}")
    for a in ARMS:
        for b in BETAS:
            lab = f"{a}/{b}"
            med, q1 = float(g[lab].median()), float(g[lab].quantile(0.25))
            cost = float(g[f"cost:{lab}"].median())
            floor = -(cost + max(prem, 0.0))
            ok_q1 = q1 > base_q1
            ok_med = (med - base_med) >= floor
            print(f"   {lab:24s} {med:+7.1f} {q1:+7.1f} | {med-base_med:+6.1f} {q1-base_q1:+6.1f} | "
                  f"{floor:+30.1f} | {'Q1 up' if ok_q1 else 'Q1 not up'}, "
                  f"{'med ok' if ok_med else 'med FELL too far'}")
    # P-TWX-29 clauses (hedge-24h / b=1)
    lab = "hedge-24h/b=1"
    f2 = g[g.fold == 2]
    print("\n   P-TWX-29 (hedge-24h / beta=1):")
    if len(f2):
        u2, h2 = float(f2.unhedged.iloc[0]), float(f2[lab].iloc[0])
        print(f"   [1] fold 2: unhedged {u2:+.1f}% -> hedged {h2:+.1f}%  (>= -10 ?)  "
              f"{'PASS' if h2 >= -10 else 'FAIL'}   (design cites A(408) -27.9)")
    else:
        print("   [1] fold 2 not in this run: N/A")
    q1h = float(g[lab].quantile(0.25))
    print(f"   [2] Q1: unhedged {base_q1:+.1f}% -> hedged {q1h:+.1f}%  (>= +30 ?)  "
          f"{'PASS' if q1h >= 30 else 'FAIL'}   (design cites A(408) +21.9)")
    medh = float(g[lab].median())
    print(f"   [3] median drop {medh - base_med:+.1f} pp  (<= 15 pp drop ?)  "
          f"{'PASS' if (base_med - medh) <= 15 else 'FAIL'}")
    bh = "hedge-24h/b-hat"
    bh_med, bh_q1 = float(g[bh].median()), float(g[bh].quantile(0.25))
    better = bh_med > medh and bh_q1 > q1h
    print(f"   [4] beta-hat not better than beta=1: b-hat median {bh_med:+.1f} Q1 {bh_q1:+.1f} vs "
          f"b=1 median {medh:+.1f} Q1 {q1h:+.1f}  {'FAIL (b-hat better on both)' if better else 'PASS'}")
    im = float(g["hedge-intraday/b=1"].median())
    lo, hi = sorted((base_med, medh))
    print(f"   [5] hedge-intraday between unhedged and hedge-24h (median): {im:+.1f} in "
          f"[{lo:+.1f}, {hi:+.1f}] -> {'yes' if lo <= im <= hi else 'no'}  (informational)")
    nl = float(g[f"null:{lab}:p95"].median())
    print(f"   credit line: {lab} median {medh:+.1f}% vs sticky-random-hedged p95 {nl:+.1f}%  "
          f"-> {'above' if medh > nl else 'NOT above'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--cache", default=None, help="pickle of the stacked frames (+adj_close)")
    ap.add_argument("--pool-def", default="aprime", choices=("legacy", "aprime"))
    ap.add_argument("--beta-window", type=int, default=BETA_WINDOW)
    ap.add_argument("--quick", action="store_true", help="fold 1, N=60, k=5, 10 draws")
    ap.add_argument("--out", default=None, help="optional TSV of the per-fold rows")
    a = ap.parse_args()
    t0 = time.time()
    data = load_all_x(a.exec_pkl, a.start, a.cache, a.pool_def)
    print(f"pool_def={data['pool_def']}  exec={a.exec_pkl}")
    for N in N_GRID:
        d = data[N]
        print(f"N={N}: DEV {len(d['dev'])} days {d['dev'][0].date()}..{d['dev'][-1].date()}  "
              f"rows={len(d['long'])}  features={len(d['cols'])}")
    if a.quick:
        n_grid, k_grid, fold_ids, draws = (60,), (5,), (1,), min(a.draws, 10)
    else:
        n_grid, k_grid, fold_ids, draws = N_GRID, K_GRID, (1, 2, 3, 4), a.draws
    t = run(data, a.seed, draws, n_grid, k_grid, fold_ids, a.beta_window)
    report(t, draws)
    criteria(t)
    if a.out:
        t.to_csv(a.out, sep="\t", index=False, float_format="%.4f")
        print(f"   rows -> {a.out}")
    print(f"\n   wall {time.time() - t0:.0f}s")
    print("\n   FROZEN + 4 TEST faces untouched.")


if __name__ == "__main__":
    main()
