"""T001 -- A1: the handbook overnight (隔日沖) carrier, design §4.2 (frozen).

Leg V: buy vwpc(t) (13:00-13:25 VWAP) -> sell vw15(t+1) (09:01-09:15 VWAP),
exec-cache adjusted track on both sides (same as tw_xsec / A'). State S and the
four pool arms come from `handbook_pool` (all <= 13:00 information):

    arm 1  amp(t) & S            pool for the random-k null = amp & not locked & gain >= -7%
    arm 2  hot_strong_A(13:00) & S
    arm 3  hot_strong_B(13:00) & S   (+ new_face / group_rally subsets)
    arm 4  leader -> laggard: in a hot group (P-A z-score industries, or the
           industry of any hot_strong_B name), the member that FIRST touched the
           limit-up before 13:00 (1min first-touch time, queried per day) is the
           leader; laggards = same industry, 13:00 gain < 3%, not locked, gain >= -7%
    ref    turnover rank1-10 (close t-1), gainer-1300 rank1-10, trust net-buy >= 3 days

k = 10 equal weight; fewer -> take all; more -> the 10 with the largest 13:00
cumulative turnover (a liquidity tie-break, not a signal; truncation rate is
reported). Accounting lines, all per calendar day of the selection:

    non-sticky (PRIMARY)  V only, one round trip every day (handbook 2.4 pure V)
    sticky                V only, no round trip on days the name is re-selected
                          (g1_rules cohort convention; OPTIMISTIC BOUND -- it assumes the
                          open-time seller already knows the 13:00(t+1) re-selection)
    f=0 hold              G2.5 sim_hold: always carried to 13:00(t+1), exits vwpc(t+1)
                          and pays the round trip unless re-selected (then rolls free);
                          no t+1 information is used before 13:00(t+1)

Costs 58.5 / 47.1 / 38.0 (primary = 58.5 AND 38.0 side by side), slippage line
= 0.5 rs_pm(t) + 0.5 rs_am(t+1). Nulls: same-pool random-k (200 draws, fold
median distribution and per-fold p95), circular roll of the selection mask
(20 offsets), 0050 24h unmasked (L-TWX08). Block bootstrap CI (block 5).
Seller tail: p(lockdown at t+1 open | selected), E[extra | lockdown] with the
exit pushed to vwpc(t+1); cross-day corporate-action mismatch (> 1% between the
daily adjusted track and the exec adjusted track) is excluded and counted.

Kill (frozen, §4.2): an arm is dead unless, at BOTH 58.5 and 38.0, the four-fold
median beats the random-k p95 AND Q1 > 0.

    uv run --no-sync python -m tools.tw_tristate.overnight_rules \
        --out autoresearch/tw_stock_tristate/reports/t001_tables.md
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

from tools.tw_strong_move.common import load_panels
from tools.tw_tristate.common import (DATAS, POOLS_PKL, REPORTS, SPENT_END, SPENT_START,
                                      block_boot_ci, industry_table, load_cp_panels, md, sign_str,
                                      tick_size)
from tools.tw_tristate.handbook_pool import GAIN_FLOOR, hot_industry
from tools.tw_xsec.common import LEGACY_POOL, COST_TIERS, get_engine, norm_symbol
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g2_5_gate import legs

ANN = 245
K = 10
DRAWS = 200
BOOT = 1000
ROLL_OFFSETS = tuple(range(25, 525, 25))
MIN_NAMES = 1
LAGGARD_GAIN = 0.03
EXDIV_TOL = 0.01
LEADER_PKL = os.path.join(DATAS, "tw_tristate_leader.pkl")
CP_KEYS = ("rs_c01", "rs_c10", "hi1300", "cumamt_c09", "px_last", "fac", "v_day",
           "vwap_c10", "vwap_c01")


# ── selection helpers ─────────────────────────────────────────────────────
def top_k(mask: pd.DataFrame, score: pd.DataFrame, k: int) -> tuple[pd.DataFrame, float]:
    """Keep at most k names/day from `mask`, ranked by `score` desc. Returns
    (selection, share of days truncated)."""
    mask = mask.fillna(False).astype(bool)
    n = mask.sum(axis=1)
    rk = score.where(mask).rank(axis=1, ascending=False, method="first")
    cut = (mask & rk.le(k)).fillna(False).astype(bool)
    sel = mask.where(n.le(k), cut)
    return sel.fillna(False).astype(bool), float((n.gt(k) & n.gt(0)).sum() / max(n.gt(0).sum(), 1))


def jaccard(a: pd.DataFrame, b: pd.DataFrame) -> float:
    inter = (a & b).sum(axis=1)
    union = (a | b).sum(axis=1)
    ok = union.gt(0)
    return float((inter[ok] / union[ok]).mean()) if ok.any() else np.nan


# ── accounting ────────────────────────────────────────────────────────────
def simulate(M: pd.DataFrame, V: pd.DataFrame, Wn: pd.DataFrame, slip: pd.DataFrame,
             cost_bps: float, mode: str = "nonsticky", use_slip: bool = False) -> pd.Series:
    """Daily portfolio return (simple) of the basket selected on day t."""
    M = M & V.notna()
    c = cost_bps / 1e4 + (slip.fillna(slip.stack().median()) if use_slip else 0.0)
    if mode == "nonsticky":
        r = (V - c).where(M)
        return r.mean(axis=1)
    roll = M & M.shift(-1).fillna(False)                     # re-selected tomorrow
    if mode == "sticky":
        r = (V - c * (~roll).astype(float)).where(M)
        return r.mean(axis=1)
    if mode == "hold":
        # G2.5 sim_hold: the basket is ALWAYS carried to 13:00(t+1) (no open sale, so no
        # information from t+1 is needed at the open); it exits at vwpc(t+1) and pays the
        # round trip unless re-selected at 13:00(t+1), in which case it rolls for free
        held = ((1.0 + V) * (1.0 + Wn) - 1.0)
        r = (held - c * (~roll).astype(float)).where(M)
        return r.mean(axis=1)
    raise ValueError(mode)


def series_stats(s: pd.Series, dev, fold_days, spent, rng) -> dict:
    d = s.reindex(dev)
    x = d.to_numpy(dtype=float)
    fm = np.array([np.nanmean(s.reindex(f).to_numpy(dtype=float)) * 1e4 for f in fold_days])
    lo, hi = block_boot_ci(x, 5, BOOT, rng)
    yr = d.groupby(d.index.year).mean() * 1e4
    sp = s.reindex(spent)
    spy = sp.groupby(sp.index.year).mean() * 1e4
    return {"mean": float(np.nanmean(x) * 1e4), "pos": float(np.nanmean(x[np.isfinite(x)] > 0)),
            "days": int(np.isfinite(x).sum()), "ci5": lo * 1e4, "ci95": hi * 1e4,
            "fold_med": float(np.median(fm)), "fold_q1": float(np.sort(fm)[1]), "folds": fm,
            "years": yr, "signs": sign_str(yr.to_numpy()), "spent_mean": float(np.nanmean(sp) * 1e4),
            "spent_years": spy, "spent_signs": sign_str(spy.to_numpy())}


def random_k_null(pool: pd.DataFrame, k_per_day: pd.Series, V: pd.DataFrame, cost_bps: float,
                  dev, fold_days, draws: int, rng) -> dict:
    """Same-size random baskets from `pool` (non-sticky accounting, no slippage).
    Returns fold-median distribution (p5/p50/p95) and per-fold p95."""
    ok = pool.reindex(dev).fillna(False).to_numpy(dtype=bool) & V.reindex(dev).notna().to_numpy()
    R = V.reindex(dev).to_numpy(dtype=float) - cost_bps / 1e4
    k = np.minimum(k_per_day.reindex(dev).fillna(0).to_numpy(dtype=int), ok.sum(axis=1))
    fpos = [dev.get_indexer(f) for f in fold_days]
    fpos = [f[f >= 0] for f in fpos]
    med = np.empty(draws)
    per_fold = np.empty((draws, len(fold_days)))
    rows = np.where(k >= MIN_NAMES)[0]
    for i in range(draws):
        u = rng.random(ok.shape)
        u[~ok] = -1.0
        srt = -np.sort(-u, axis=1)
        thr = np.full(len(k), 2.0)
        thr[rows] = srt[rows, k[rows] - 1]
        pick = u >= thr[:, None]
        with np.errstate(all="ignore"):
            dm = np.nanmean(np.where(pick, R, np.nan), axis=1)
        dm[k < MIN_NAMES] = np.nan
        fv = np.array([np.nanmean(dm[f]) for f in fpos]) * 1e4
        per_fold[i] = fv
        med[i] = np.median(fv)
    return {"p5": float(np.percentile(med, 5)), "p50": float(np.percentile(med, 50)),
            "p95": float(np.percentile(med, 95)), "fold_p95": np.percentile(per_fold, 95, axis=0),
            "q1_p95": float(np.percentile(np.sort(per_fold, axis=1)[:, 1], 95))}


def roll_null(M: pd.DataFrame, V: pd.DataFrame, cost_bps: float, dev, fold_days) -> dict:
    """Circular roll of the selection mask along time (keeps per-name frequency
    and clustering, destroys timing). Fold-median per offset -> p95 and z."""
    Md = M.reindex(dev).fillna(False).to_numpy(dtype=bool)
    R = V.reindex(dev).to_numpy(dtype=float) - cost_bps / 1e4
    fpos = [dev.get_indexer(f) for f in fold_days]
    fpos = [f[f >= 0] for f in fpos]
    vals = []
    for off in ROLL_OFFSETS:
        Mr = np.roll(Md, off, axis=0)
        with np.errstate(all="ignore"):
            dm = np.nanmean(np.where(Mr, R, np.nan), axis=1)
        vals.append(np.median([np.nanmean(dm[f]) for f in fpos]) * 1e4)
    vals = np.array(vals)
    return {"p95": float(np.percentile(vals, 95)), "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)), "vals": vals}


# ── arm 4: leader -> laggard ──────────────────────────────────────────────
def first_touch_times(cands: pd.DataFrame, thr: pd.DataFrame, engine, cache: str = LEADER_PKL) -> pd.DataFrame:
    """(date x sym) minute-of-day (float minutes after 09:00) of the first
    volume>0 bar whose high >= thr, at or before 13:00; NaN if never. Queried
    per day with a VALUES join for the candidate names only; cached."""
    if os.path.exists(cache):
        ft = pd.read_pickle(cache)
        if ft.shape == cands.shape and ft.index.equals(cands.index):
            return ft
    ft = pd.DataFrame(np.nan, index=cands.index, columns=cands.columns)
    days = cands.index[cands.any(axis=1)]
    t0 = time.time()
    with engine.connect() as con:
        for j, d in enumerate(days):
            syms = cands.columns[cands.loc[d].to_numpy()]
            vals = ", ".join(f"('{s}', {float(thr.at[d, s]):.4f})" for s in syms if np.isfinite(thr.at[d, s]))
            if not vals:
                continue
            q = text(f"""SELECT k.symbol, min(k.ts) ft FROM tw_min.klines k
                JOIN (VALUES {vals}) AS v(sym, thr) ON k.symbol = v.sym
                WHERE k.ts >= :a AND k.ts < :b AND k.ts::time <= '13:00' AND k.volume > 0
                  AND k.high >= v.thr GROUP BY k.symbol""")
            rows = con.execute(q, {"a": str(d.date()), "b": str((d + pd.Timedelta(days=1)).date())}).fetchall()
            for sym, t in rows:
                ft.at[d, norm_symbol(sym)] = t.hour * 60 + t.minute - 540
            if j % 200 == 0:
                print(f"    first-touch {j}/{len(days)} days {time.time()-t0:.0f}s", flush=True)
    pd.to_pickle(ft, cache)
    return ft


def leader_laggard(cp: dict, P: dict, ind_code: pd.Series, engine) -> dict:
    idx, cols = P["idx"], P["cols"]
    hyg, gain = P["hygiene"], P["gain1300"]
    elig = hyg & gain.notna()
    hotA = hot_industry(cp, ind_code, "1300", elig)                       # date x ind
    codes = ind_code.reindex(cols).fillna("--")
    hsB = P["hsB_1300"]
    hotB = hsB.T.groupby(codes.to_numpy()).any().T.reindex(index=idx).fillna(False)
    hot = (hotA.reindex(index=idx, columns=hotA.columns.union(hotB.columns)).fillna(False)
           | hotB.reindex(index=idx, columns=hotA.columns.union(hotB.columns)).fillna(False))
    hot = hot.drop(columns=[c for c in ("--", "17") if c in hot.columns], errors="ignore")
    in_hot = pd.DataFrame(hot.reindex(columns=codes.to_numpy(), fill_value=False).to_numpy(),
                          index=idx, columns=cols)
    tolU = pd.DataFrame(0.5 * tick_size(P["LU"].to_numpy()), index=idx, columns=cols).where(P["LU"].notna())
    thr = P["LU"] - tolU
    touched = in_hot & cp["hi1300"].ge(thr).fillna(False)
    ft = first_touch_times(touched, thr, engine)
    # leader per (day, industry) = earliest first touch; ties -> all tied names
    ft_hot = ft.where(touched)
    leader = pd.DataFrame(False, index=idx, columns=cols)
    grp_min = {}
    for code in codes.unique():
        if code in ("--", "17"):
            continue
        cs = codes.index[codes == code]
        m = ft_hot[cs].min(axis=1)
        grp_min[code] = m
        leader[cs] = ft_hot[cs].eq(m, axis=0)          # NaN never equals -> False
    has_leader = pd.DataFrame(
        np.column_stack([grp_min.get(c, pd.Series(np.nan, index=idx)).notna().to_numpy() for c in codes.to_numpy()]),
        index=idx, columns=cols)
    laggard = (has_leader & in_hot & hyg & gain.lt(LAGGARD_GAIN) & gain.ge(GAIN_FLOOR)
               & ~P["locked_1300_up"] & ~P["locked_1300_dn"] & ~leader)
    group_pool = has_leader & in_hot & hyg & gain.ge(GAIN_FLOOR) & ~P["locked_1300_up"] & ~leader
    return {"in_hot": in_hot, "touched": touched, "first_touch": ft, "leader": leader,
            "laggard": laggard.fillna(False).astype(bool), "group_pool": group_pool.fillna(False).astype(bool),
            "hot_ind": hot}


# ── main ──────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPORTS, "t001_tables.md"))
    ap.add_argument("--tsv", default=os.path.join(REPORTS, "t001_arms.tsv"))
    ap.add_argument("--pools", default=POOLS_PKL)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    engine = get_engine()

    p0, ex0 = load_panels()
    P = pd.read_pickle(a.pools)
    idx, cols = P["idx"], P["cols"]
    cp = load_cp_panels()                      # full key set: hot_industry needs the window sums
    cp = {k: v.reindex(index=idx, columns=cols) for k, v in cp.items()}
    ex = {k: v.reindex(index=idx, columns=cols) for k, v in ex0.items()}
    p = p0
    from tools.tw_xsec.common import Panels
    p = Panels(*(getattr(p, f).reindex(index=idx, columns=cols) for f in
                 ("raw_close", "raw_high", "raw_low", "volume", "adj_close", "adj_open")), dict(p.meta))
    ind = industry_table()
    ind_code = ind["ind"].reindex(cols)

    # fold geometry identical to A′ / M000
    Vx, _, _ = legs(p0, ex0, 100, "aprime")
    base_dev = dev_index(Vx.index)
    F = folds(len(base_dev))
    dev = base_dev
    fold_days = [base_dev[f.test] for f in F]
    spent = idx[(idx >= SPENT_START) & (idx <= SPENT_END)]
    print(f"loaded {time.time()-t0:.0f}s | DEV {len(dev)} d | spent {len(spent)} d", flush=True)

    # legs (exec adjusted track both sides)
    V = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0
    Wn = (ex["vwpc"] / ex["vw15"] - 1.0).shift(-1)
    slip = 0.5 * cp["rs_c10"] + 0.5 * cp["rs_c01"].shift(-1)
    # cross-day corporate-action mismatch between the two adjusted tracks
    a_daily = p.adj_close.shift(-1) / p.adj_close - 1.0
    a_exec = (cp["px_last"] * cp["fac"]).shift(-1) / (cp["px_last"] * cp["fac"]) - 1.0
    exdiv = (a_daily - a_exec).abs().gt(EXDIV_TOL) & V.notna()
    V_clean = V.where(~exdiv)

    gain = P["gain1300"]
    hyg = P["hygiene"]
    base = hyg & ~P["locked_1300_up"] & gain.ge(GAIN_FLOOR).fillna(False)
    S = P["S"]
    score = cp["cumamt_c09"]
    tolU_all = pd.DataFrame(0.5 * tick_size(P["LU"].to_numpy()), index=idx, columns=cols).where(P["LU"].notna())
    # hygiene with the liquidity / lots / weight statistics lagged one day (audit only)
    from tools.tw_xsec.common import LIQ_WINDOW, MIN_LIQ_TWD
    from tools.tw_tristate.handbook_pool import MIN_LOTS, TOP_WEIGHT
    liq_l = p.turnover.rolling(LIQ_WINDOW).median().shift(1)
    lots_l = cp["v_day"].rolling(LIQ_WINDOW, min_periods=LIQ_WINDOW).median().shift(1)
    heavy_l = liq_l.rank(axis=1, ascending=False, method="first").le(TOP_WEIGHT)
    hyg_lag = (liq_l.ge(MIN_LIQ_TWD) & lots_l.ge(MIN_LOTS) & ~heavy_l).fillna(False)
    LL = leader_laggard(cp, P, ind_code, engine)
    print(f"  leader/laggard built {time.time()-t0:.0f}s | days with a leader "
          f"{int(LL['leader'].any(axis=1).sum())} | laggards/day {LL['laggard'].sum(axis=1).mean():.1f}", flush=True)

    trust = pd.read_sql(text("SELECT date, symbol, trust_net FROM chips.daily WHERE date >= '2018-12-01'"), engine)
    trust["sym"] = trust.symbol.map(norm_symbol)
    trust["date"] = pd.to_datetime(trust["date"])
    tn = trust.pivot_table(index="date", columns="sym", values="trust_net", aggfunc="first").reindex(index=idx, columns=cols)
    trust3 = tn.shift(1).gt(0) & tn.shift(2).gt(0) & tn.shift(3).gt(0)

    arms = {
        "arm1 amp x S": (base & P["amp"] & S, base & P["amp"]),
        "arm2 hsA(13:00) x S": (base & P["hsA_1300"] & S, base & P["hsA_1300"]),
        "arm3 hsB(13:00) x S": (base & P["hsB_1300"] & S, base & P["hsB_1300"]),
        "arm3 new_face x S": (base & P["new_face_1300"] & S, base & P["hsB_1300"]),
        "arm3 group_rally x S": (base & P["group_rally_1300"] & S, base & P["hsB_1300"]),
        "arm4 leader->laggard": (LL["laggard"], LL["group_pool"]),
        "ref S (hygiene) all": (base & S, base),
        "ref turnover rank1-10": (None, base),
        "ref gainer1300 rank1-10": (None, base),
        "ref trust>=3d rank1-10": (base & trust3, base),
    }
    rank_scores = {"ref turnover rank1-10": p.turnover.shift(1), "ref gainer1300 rank1-10": gain}

    rows, sel_masks = [], {}
    lines = [f"# T001 tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"DEV {len(dev)} d {dev[0].date()}..{dev[-1].date()}; fold TEST faces "
             + "; ".join(f"{d[0].date()}..{d[-1].date()}" for d in fold_days)
             + f"; spent {spent[0].date()}..{spent[-1].date()}. Leg V = vwpc(t) -> vw15(t+1), exec adjusted track. "
             f"k={K} (excess names cut by 13:00 cumulative turnover). Ex-div mismatch cells excluded: "
             f"{int(exdiv.reindex(dev).sum().sum())} of {int(V.reindex(dev).notna().sum().sum())} DEV cells.", ""]
    # 0050
    b24 = (p.adj_close["0050"] / p.adj_close["0050"].shift(1) - 1.0)
    bon = V["0050"]
    lines += ["## 0. 0050 (unmasked)", "", "| series | DEV bps/day | folds %/yr | spent bps/day |", "|---|---|---|---|"]
    for lab, s in (("0050 24h close-close", b24), ("0050 same window o/n", bon)):
        fm = [np.nanmean(s.reindex(f)) * ANN * 100 for f in fold_days]
        lines.append(f"| {lab} | {np.nanmean(s.reindex(dev))*1e4:+.2f} | " + " / ".join(f"{v:+.1f}" for v in fm)
                     + f" | {np.nanmean(s.reindex(spent))*1e4:+.2f} |")
    lines.append("")

    for name, (mask, pool) in arms.items():
        if mask is None:
            sel_raw, trunc = top_k(pool, rank_scores[name], K)
        else:
            sel_raw, trunc = top_k(mask, score, K)
        sel = sel_raw & V_clean.notna()
        sel_masks[name] = sel
        n_day = sel.sum(axis=1)
        active = n_day.ge(MIN_NAMES)
        roll_share = float((sel & sel.shift(-1).fillna(False)).reindex(dev).sum().sum() / max(sel.reindex(dev).sum().sum(), 1))
        r = dict(arm=name, names_per_day=float(n_day.reindex(dev)[active.reindex(dev)].mean()),
                 active_days=float(active.reindex(dev).mean()), truncated=trunc, roll_share=roll_share)
        gross = simulate(sel, V_clean, Wn, slip, 0.0)
        st = series_stats(gross, dev, fold_days, spent, rng)
        r.update({f"gross_{k}": v for k, v in st.items()})
        for lab, c in COST_TIERS.items():
            for mode in ("nonsticky", "sticky", "hold"):
                for use_slip in (False, True):
                    s = simulate(sel, V_clean, Wn, slip, c, mode, use_slip)
                    stx = series_stats(s, dev, fold_days, spent, rng)
                    tag = f"{mode}_{lab}{'_slip' if use_slip else ''}"
                    r[f"{tag}_med"], r[f"{tag}_q1"], r[f"{tag}_mean"] = stx["fold_med"], stx["fold_q1"], stx["mean"]
                    r[f"{tag}_folds"] = stx["folds"]
                    r[f"{tag}_signs"] = stx["signs"]
                    r[f"{tag}_spent"] = stx["spent_mean"]
        # nulls on gross and the two primary nets (non-sticky)
        for lab, c in (("gross", 0.0), ("net58", COST_TIERS["no_discount"]), ("net38", COST_TIERS["disc_28pct"])):
            nl = random_k_null(pool, n_day, V_clean, c, dev, fold_days, a.draws, rng)
            r[f"rk_{lab}_p5"], r[f"rk_{lab}_p50"], r[f"rk_{lab}_p95"] = nl["p5"], nl["p50"], nl["p95"]
            r[f"rk_{lab}_fold_p95"] = nl["fold_p95"]
            r[f"rk_{lab}_q1_p95"] = nl["q1_p95"]
            rl = roll_null(sel, V_clean, c, dev, fold_days)
            r[f"roll_{lab}_p95"], r[f"roll_{lab}_mean"], r[f"roll_{lab}_sd"] = rl["p95"], rl["mean"], rl["sd"]
        # seller tail
        ld = P["lockdown_open"].shift(-1).fillna(False).astype(bool)
        cells = sel.reindex(dev)
        n_cells = int(cells.sum().sum())
        n_ld = int((cells & ld.reindex(dev)).sum().sum())
        extra = Wn.reindex(dev).where(cells & ld.reindex(dev)).stack()
        r["p_lockdown"] = n_ld / max(n_cells, 1)
        r["extra_lockdown_bps"] = float(extra.mean() * 1e4) if len(extra) else np.nan
        r["n_lockdown"] = n_ld
        r["exdiv_cells"] = int((sel_raw & exdiv).reindex(dev).sum().sum())
        # buyability audit (A′ §1.4): pm-window VWAP printed at the ceiling
        unbuy = (cp["vwap_c10"].ge(P["LU"] - tolU_all)).fillna(False)
        r["unbuy_share"] = float((sel.reindex(dev) & unbuy.reindex(dev)).sum().sum() / max(int(sel.reindex(dev).sum().sum()), 1))
        sel_b = sel & ~unbuy
        r["buyable_gross_med"] = series_stats(simulate(sel_b, V_clean, Wn, slip, 0.0), dev, fold_days, spent, rng)["fold_med"]
        r["buyable_net58_med"] = series_stats(simulate(sel_b, V_clean, Wn, slip, COST_TIERS["no_discount"]), dev, fold_days, spent, rng)["fold_med"]
        r["buyable_net38_med"] = series_stats(simulate(sel_b, V_clean, Wn, slip, COST_TIERS["disc_28pct"]), dev, fold_days, spent, rng)["fold_med"]
        # lagged-hygiene sensitivity: liquidity / lots / weight rules evaluated at t-1 (no day-t turnover)
        sel_l = sel & hyg_lag
        r["lag_names"] = float(sel_l.reindex(dev).sum(axis=1).mean())
        r["lag_gross_med"] = series_stats(simulate(sel_l, V_clean, Wn, slip, 0.0), dev, fold_days, spent, rng)["fold_med"]
        # kill
        def passes(lab):
            return (r[f"nonsticky_{lab}_med"] > r[f"rk_{'net58' if lab == 'no_discount' else 'net38'}_p95"]
                    and r[f"nonsticky_{lab}_q1"] > 0)
        r["pass_58"], r["pass_38"] = passes("no_discount"), passes("disc_28pct")
        r["kill"] = not (r["pass_58"] and r["pass_38"])
        rows.append(r)
        print(f"  {name:26s} n/day {r['names_per_day']:5.1f} active {r['active_days']:.2f} | gross med {st['fold_med']:+6.1f} "
              f"Q1 {st['fold_q1']:+6.1f} | rk p95 {r['rk_gross_p95']:+6.1f} roll p95 {r['roll_gross_p95']:+6.1f} | "
              f"net58 med {r['nonsticky_no_discount_med']:+6.1f} net38 med {r['nonsticky_disc_28pct_med']:+6.1f} | "
              f"p_lockdown {r['p_lockdown']:.3f} extra {r['extra_lockdown_bps']:+.0f} | {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)

    # ── tables ────────────────────────────────────────────────────────────
    def f1(x):
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.1f}"

    t1 = pd.DataFrame({
        "arm": df.arm, "n/day": df.names_per_day.round(1), "active": df.active_days.round(2),
        "trunc": df.truncated.round(2), "roll": df.roll_share.round(2),
        "gross mean": df.gross_mean.round(1), "gross med": df.gross_fold_med.round(1), "gross Q1": df.gross_fold_q1.round(1),
        "folds": df.gross_folds.map(lambda v: " / ".join(f"{x:+.0f}" for x in v)),
        "CI": [f"[{a_:+.0f}, {b_:+.0f}]" for a_, b_ in zip(df.gross_ci5, df.gross_ci95)],
        "%d>0": df.gross_pos.round(3), "yrs 19-24": df.gross_years.map(lambda v: " / ".join(f"{x:+.0f}" for x in v.to_numpy())),
        "sign": df.gross_signs, "spent 25/26": df.gross_spent_years.map(lambda v: " / ".join(f"{x:+.0f}" for x in v.to_numpy())),
        "rk p5/p50/p95": [f"{a_:+.0f} / {b_:+.0f} / {c_:+.0f}" for a_, b_, c_ in zip(df.rk_gross_p5, df.rk_gross_p50, df.rk_gross_p95)],
        "roll p95 (mean±sd)": [f"{a_:+.0f} ({b_:+.0f}±{c_:.0f})" for a_, b_, c_ in zip(df.roll_gross_p95, df.roll_gross_mean, df.roll_gross_sd)],
    })
    lines += ["## 1. Gross (non-sticky V leg, bps/day)", "", md(t1), ""]

    t2rows = []
    for _, r in df.iterrows():
        for lab, key in (("58.5", "no_discount"), ("47.1", "disc_60pct"), ("38.0", "disc_28pct")):
            nk = "net58" if key == "no_discount" else ("net38" if key == "disc_28pct" else None)
            t2rows.append({
                "arm": r.arm, "cost": lab,
                "non-sticky med / Q1": f"{r[f'nonsticky_{key}_med']:+.1f} / {r[f'nonsticky_{key}_q1']:+.1f}",
                "folds": " / ".join(f"{x:+.0f}" for x in r[f"nonsticky_{key}_folds"]),
                "sign": r[f"nonsticky_{key}_signs"], "spent": f"{r[f'nonsticky_{key}_spent']:+.1f}",
                "+slip med / Q1": f"{r[f'nonsticky_{key}_slip_med']:+.1f} / {r[f'nonsticky_{key}_slip_q1']:+.1f}",
                "sticky med / Q1": f"{r[f'sticky_{key}_med']:+.1f} / {r[f'sticky_{key}_q1']:+.1f}",
                "f=0 hold med / Q1": f"{r[f'hold_{key}_med']:+.1f} / {r[f'hold_{key}_q1']:+.1f}",
                "rk p95 (net)": f"{r[f'rk_{nk}_p95']:+.1f}" if nk else "",
                "roll p95 (net)": f"{r[f'roll_{nk}_p95']:+.1f}" if nk else "",
                "pass": ("PASS" if (key == "no_discount" and r.pass_58) or (key == "disc_28pct" and r.pass_38)
                         else ("FAIL" if nk else "")),
            })
    lines += ["## 2. Net by cost tier (bps/day; pass = fold-median > random-k p95 AND Q1 > 0, non-sticky)", "",
              md(pd.DataFrame(t2rows)), ""]

    t3 = pd.DataFrame({"arm": df.arm, "cells (DEV)": [int(sel_masks[n].reindex(dev).sum().sum()) for n in df.arm],
                       "p_lockdown(t+1 open)": df.p_lockdown.round(4), "n_lockdown": df.n_lockdown,
                       "E[extra | lockdown] bps (exit vwpc(t+1) vs vw15(t+1))": df.extra_lockdown_bps.round(1),
                       "ex-div excluded cells": df.exdiv_cells})
    lines += ["## 3. Seller tail and corporate-action exclusions", "", md(t3), ""]
    t3b = pd.DataFrame({"arm": df.arm, "unbuyable share (vwpc at ceiling)": df.unbuy_share.round(4),
                        "buyable-only gross med": df.buyable_gross_med.round(1),
                        "buyable-only net58 med": df.buyable_net58_med.round(1),
                        "buyable-only net38 med": df.buyable_net38_med.round(1),
                        "lagged-hygiene n/day": df.lag_names.round(1),
                        "lagged-hygiene gross med": df.lag_gross_med.round(1)})
    lines += ["## 3b. Audits: buyability (A′ §1.4) and lagged-hygiene sensitivity (gross fold-median, bps)", "", md(t3b), ""]
    # A′ reconciliation for the two rank arms: aprime pool + A′'s cross-track gain vs this pool + 1min-track gain
    from tools.tw_xsec.common import pool_mask
    ok_ap = pool_mask(p0, ex0, "aprime", fixes=LEGACY_POOL).reindex(index=idx, columns=cols).fillna(False)
    gain_x = ex["p1300"] / p.raw_close.shift(1) - 1.0                 # A′'s cross-track gainer board
    rec = []
    for lab, pool_, sc in (("aprime pool, A′ cross-track gain", ok_ap, gain_x),
                           ("aprime pool, 1min-track gain", ok_ap, gain),
                           ("this pool (base), A′ cross-track gain", base, gain_x),
                           ("this pool (base), 1min-track gain", base, gain),
                           ("aprime pool, turnover(t-1)", ok_ap, p.turnover.shift(1)),
                           ("this pool (base), turnover(t-1)", base, p.turnover.shift(1))):
        m_, _ = top_k(pool_, sc, K)
        m_ = m_ & V.notna()
        g_ = series_stats(simulate(m_, V, Wn, slip, 0.0), dev, fold_days, spent, rng)
        n58 = series_stats(simulate(m_, V, Wn, slip, COST_TIERS["no_discount"]), dev, fold_days, spent, rng)
        rec.append(dict(variant=lab, gross_med=round(g_["fold_med"], 1), gross_mean=round(g_["mean"], 1),
                        net58_med=round(n58["fold_med"], 1), folds=" / ".join(f"{x:+.0f}" for x in g_["folds"])))
    lines += ["## 3c. Reconciliation with tw_xsec A′ §1.1/§1.4 rank arms (k=10, non-sticky, DEV)", "", md(pd.DataFrame(rec)), ""]

    # overlap / gainer comparison
    ov = jaccard(sel_masks["arm2 hsA(13:00) x S"].reindex(dev), sel_masks["arm3 hsB(13:00) x S"].reindex(dev))
    g = df.set_index("arm")
    gap_null = g.loc["ref S (hygiene) all", "rk_gross_p95"] - g.loc["ref S (hygiene) all", "rk_gross_p50"]
    lines += ["## 4. Cross-arm readings", "",
              f"- arm2 vs arm3 gross fold-median diff: {g.loc['arm2 hsA(13:00) x S','gross_fold_med'] - g.loc['arm3 hsB(13:00) x S','gross_fold_med']:+.1f} bps; "
              f"daily Jaccard overlap of the two baskets (days with either non-empty): {ov:.3f}",
              f"- S (hygiene, all) gross fold-median {g.loc['ref S (hygiene) all','gross_fold_med']:+.1f} vs gainer-1300 rank1-10 "
              f"{g.loc['ref gainer1300 rank1-10','gross_fold_med']:+.1f} -> diff {g.loc['ref S (hygiene) all','gross_fold_med'] - g.loc['ref gainer1300 rank1-10','gross_fold_med']:+.1f}; "
              f"random-k (p95 - p50) gap of the S pool = {gap_null:+.1f} bps",
              f"- fee sensitivity (non-sticky, by construction): net@38.0 - net@58.5 = {COST_TIERS['no_discount'] - COST_TIERS['disc_28pct']:.1f} bps/day; "
              f"sticky saves cost on roll days only (roll share per arm in table 1)",
              f"- leader days {int(LL['leader'].any(axis=1).reindex(dev).sum())} of {len(dev)} DEV days; hot groups/day "
              f"{LL['hot_ind'].reindex(dev).sum(axis=1).mean():.1f}; first-touch minute of leaders (median) "
              f"{float(LL['first_touch'].where(LL['leader']).stack().median()):.0f} min after 09:00", ""]

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines))
    flat = df.copy()
    for c in flat.columns:
        if flat[c].map(lambda v: isinstance(v, (np.ndarray, pd.Series))).any():
            flat[c] = flat[c].map(lambda v: "/".join(f"{x:+.1f}" for x in np.asarray(v, dtype=float).ravel()))
    flat.to_csv(a.tsv, sep="\t", index=False, float_format="%.3f")
    pd.to_pickle({k: v for k, v in sel_masks.items()}, os.path.join(DATAS, "tw_tristate_t001_masks.pkl"))
    print(f"wrote {a.out}, {a.tsv}  wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
