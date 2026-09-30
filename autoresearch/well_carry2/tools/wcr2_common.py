"""well_carry2 (BTC4H-MAC-002) — shared layer for the cross-sectional funding carry arms.

Spec: autoresearch/well_carry2/design.md, frozen at 85a7140.

Everything except slot selection is inherited from BTC4H-MAC-001 by importing its code, not by
re-implementing it: the 4h grid, the funding PIT rule, the spot-hedge P&L and the fee sheet all come
from `tools/well_gen/wcr1_p2_carry.build_grid`. The only thing this module adds is the axis under test
-- which of the nine slots you occupy -- plus the null, the stress overlay and the W1/W1v2 comparison
series the card asks for.

Accounting is the parent's, verbatim: each held leg is 1 unit of notional, the daily basket is the
cross-symbol mean (so the capital base is the nine-symbol notional), and annualised = daily mean x 365.
That is what makes top-3 (3/9 structural occupancy) comparable with the parent's B1 tau=1.5 (0.3386
mean occupancy) without a conversion factor.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CAMP = Path(__file__).resolve().parents[1]
ROOT = CAMP.parents[1]
sys.path.insert(0, str(ROOT))

from tools.well_gen.wcr1_common import (MAKER, SPOT_FEE, SPOT_FEE_BNB, TAKER, UNIVERSE9,  # noqa: E402
                                        load_segments, md, sharpe)
from tools.well_gen.wcr1_p2_carry import MIN_HOLD, TAUS, build_grid, run as run_abs  # noqa: E402
from tools.well_gen.wf1_run import arm_net  # noqa: E402

REP = CAMP / "reports"
KS = [1, 2, 3, 5]
K_MAIN = 3
EXIT_MULT = 2                 # exit band = rank > EXIT_MULT * k (mirrors the parent's tau -> tau/2 hysteresis)
NULL_DRAWS = 200
NULL_SEED = 0
H_REF = 0.0625                # K1 reference: p = 1/8 per year x LGD 50%
STRESS_SIGMA = 3.0            # S1: 3-sigma funding reversal
STRESS_SETTLES = 3            # S1: for one full day (three 8h settlements)
BARS_PER_DAY = 6

#: Frozen predictions (design.md section 5). `check` is applied to the metric dict in wcr2_p2.
PREDICTIONS = [
    ("P-1", "X1_3 壓力前年化 >= +15.9%"),
    ("P-2", "X1_3 與 W1v2 日相關 <= 0.15"),
    ("P-3", "壓力後日 Sharpe >= 2.0"),
    ("P-4", "carry 收入單一標的佔比 < 70%"),
    ("P-5", "K1 break-even haircut h* 遠高於 6.25%/yr"),
    ("P-6", "2021 年對累積 carry 貢獻 < 90%"),
    ("P-7", "壓力後年化 +8%~+16% 且 Sharpe 1.5~3.0"),
    ("P-8", "X1_3 年化 > random-3 null p95"),
]


# ─────────────────────────── panel ───────────────────────────
def build_panel() -> dict[str, pd.DataFrame]:
    """Per-symbol 4h grids (parent's `build_grid`) re-indexed onto one common close-time axis.

    Returns wide frames keyed by field; NaN marks "this symbol had no tradable 4h bar at that time",
    which is what keeps the pre-listing period out of the cross-section instead of ranking zeros.
    """
    grids = {s: build_grid(s).set_index("close_t") for s in UNIVERSE9}
    idx = sorted(set().union(*(g.index for g in grids.values())))
    idx = pd.DatetimeIndex(idx)
    out = {}
    for field in ("fbar", "f_in", "r_perp", "r_spot"):
        out[field] = pd.DataFrame({s: g[field].reindex(idx) for s, g in grids.items()})[UNIVERSE9]
    out["live"] = pd.DataFrame({s: g["r_perp"].reindex(idx).notna() for s, g in grids.items()})[UNIVERSE9]
    return out


# ─────────────────────────── slot selection (the axis under test) ───────────────────────────
def select_xsec(panel: dict[str, pd.DataFrame], k: int, *, hysteresis: bool = True,
                positive_only: bool = True, rng: np.random.Generator | None = None) -> np.ndarray:
    """0/1 holding matrix for the cross-sectional rule.

    Enter when the symbol ranks in the top k of that bar's eligible set; leave only once it has fallen
    out of the top `EXIT_MULT * k` (or stopped being eligible) AND has been held for MIN_HOLD bars.
    `rng` is not None => the random-k null: same occupancy and same hysteresis, slots filled by lottery
    instead of by rank, so the only thing removed is the ordering information.
    """
    fbar = panel["fbar"].to_numpy()
    live = panel["live"].to_numpy()
    n, m = fbar.shape
    held = np.zeros(m, dtype=bool)
    age = np.zeros(m, dtype=int)
    out = np.zeros((n, m), dtype=float)
    for i in range(n):
        f = fbar[i]
        eligible = live[i] & np.isfinite(f)
        if positive_only:
            eligible = eligible & (f > 0)
        # rank 1 = richest funding; ineligible symbols are pushed past every band
        order = np.argsort(-np.where(eligible, f, -np.inf), kind="stable")
        rank = np.empty(m, dtype=float)
        rank[order] = np.arange(1, m + 1)
        rank[~eligible] = np.inf

        age[held] += 1
        if hysteresis:
            drop = held & (age >= MIN_HOLD) & (~eligible | (rank > EXIT_MULT * k))
        else:
            drop = held & (~eligible | (rank > k))
        held = held & ~drop
        age[drop] = 0

        free = k - int(held.sum())
        if free > 0:
            cand = np.flatnonzero(eligible & ~held)
            if len(cand):
                if rng is None:
                    cand = cand[np.argsort(rank[cand], kind="stable")]
                else:
                    cand = rng.permutation(cand)
                take = cand[:free]
                held[take] = True
                age[take] = 0
        out[i] = held
    return out


def select_abs(panel: dict[str, pd.DataFrame], tau: float) -> np.ndarray:
    """Parent B1: per-symbol absolute threshold, re-expressed on the common axis (control arm)."""
    fbar = panel["fbar"]
    out = np.zeros(fbar.shape, dtype=float)
    for j, s in enumerate(fbar.columns):
        g = pd.DataFrame({"fbar": fbar[s], "close_t": fbar.index}).dropna(subset=["fbar"])
        if not len(g):
            continue
        # replay the parent's state machine on this symbol's own bars, then place it back on the axis
        fb = g.fbar.to_numpy()
        on, hold, flags = False, 0, np.zeros(len(fb))
        for i in range(len(fb)):
            if not on and fb[i] > tau:
                on, hold = True, 0
            elif on:
                hold += 1
                if hold >= MIN_HOLD and fb[i] < tau / 2:
                    on = False
            flags[i] = 1.0 if on else 0.0
        out[fbar.index.get_indexer(g.close_t), j] = flags
    return out


# ─────────────────────────── P&L ───────────────────────────
def pnl_panel(panel: dict[str, pd.DataFrame], hold: np.ndarray, spot_fee: float = SPOT_FEE,
              perp_fee: float = MAKER) -> dict[str, pd.DataFrame]:
    """Per-symbol 4h P&L for a holding matrix — the parent's per-bar formula, applied column-wise."""
    f_in = panel["f_in"].fillna(0.0).to_numpy()
    rp = panel["r_perp"].fillna(0.0).to_numpy()
    rs = panel["r_spot"].fillna(0.0).to_numpy()
    legs = np.abs(np.diff(hold, axis=0, prepend=np.zeros((1, hold.shape[1]))))
    idx, cols = panel["fbar"].index, panel["fbar"].columns
    fund = hold * f_in
    basis = hold * (-rp + rs)
    cost = -legs * (spot_fee + perp_fee)
    return {"fund": pd.DataFrame(fund, idx, cols), "basis": pd.DataFrame(basis, idx, cols),
            "cost": pd.DataFrame(cost, idx, cols), "pnl": pd.DataFrame(fund + basis + cost, idx, cols),
            "inpos": pd.DataFrame(hold, idx, cols), "legs": pd.DataFrame(legs, idx, cols)}


def daily_basket(parts: dict[str, pd.DataFrame], live: pd.DataFrame) -> pd.DataFrame:
    """Daily cross-symbol mean over LIVE symbols only — the parent's `groupby(level=0).mean()` semantics."""
    day = parts["pnl"].index.floor("D")
    n_live = live.groupby(day).sum().gt(0).sum(axis=1).replace(0, np.nan)
    out = {}
    for key in ("pnl", "fund", "basis", "cost", "inpos"):
        out[key] = parts[key].groupby(day).sum().sum(axis=1) / n_live
    out["inpos"] = out["inpos"] / BARS_PER_DAY
    return pd.DataFrame(out).sort_index()


def per_symbol_ann(parts: dict[str, pd.DataFrame], field: str = "fund") -> pd.Series:
    """Annualised contribution of each symbol, on the same /9 basket basis."""
    day = parts[field].index.floor("D")
    d = parts[field].groupby(day).sum()
    return d.mean() * 365 * 100


# ─────────────────────────── W1 / W1v2 comparison series ───────────────────────────
def w1_series() -> tuple[pd.Series, pd.Series]:
    """(W1, W1v2) daily net-with-funding series on the dev window.

    W1 is the parent's independence anchor verbatim (`w1_net_mf`: raw sig1, maker, minus the funding
    leg). W1v2 adds wg2 arm 8's vol_size and sig1==sig7 agreement gate. Its third leg, meta-keep, is
    inert on this window by construction -- `wf1_run.KEEP_FOLDS` starts at DEV_END, so `keep` would be
    NaN throughout dev and `arm_net` reads NaN as 1.0. `use_keep=False` is therefore identical to
    `use_keep=True` here, and it avoids both a pointless GBDT fit and any read of the unconsumed frozen
    window.
    """
    seg = load_segments()
    w1 = seg.w1_net_mf.to_numpy()
    net_v2, pos_v2 = arm_net(seg, use_size=True, use_agree=True, use_keep=False)
    w1v2 = net_v2.to_numpy() - pos_v2 * seg.fund_sum.to_numpy()
    day = seg.day
    return (pd.Series(w1, index=seg.index).groupby(day).mean().sort_index(),
            pd.Series(w1v2, index=seg.index).groupby(day).mean().sort_index())


def corr_with(basket: pd.Series, other: pd.Series) -> float:
    a = basket.reindex(other.index).dropna()
    b = other.reindex(a.index)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 100 else np.nan


def tail_cooc(basket: pd.Series, other: pd.Series, exposure: pd.Series, q: float = 0.05) -> float:
    a = basket.reindex(other.index).dropna()
    b = other.reindex(a.index)
    live = exposure.reindex(a.index).fillna(0.0) > 0
    a, b = a[live], b[live]
    if len(a) <= 100:
        return np.nan
    bad_w, bad_c = b <= b.quantile(q), a <= a.quantile(q)
    return float((bad_w & bad_c).sum() / max(1, bad_w.sum()) / q)


# ─────────────────────────── stress overlay (design.md 6.2) ───────────────────────────
def funding_sigma(panel: dict[str, pd.DataFrame]) -> pd.Series:
    """Per-symbol sigma of the 8h funding rate, reconstructed from the 4h settlement series."""
    f = panel["f_in"]
    return f.where(f != 0).std()


def worst_adverse_basis(panel: dict[str, pd.DataFrame]) -> pd.Series:
    """Per-symbol worst single-bar adverse (r_spot - r_perp) move observed on dev (the liquidation gap)."""
    b = panel["r_spot"] - panel["r_perp"]
    return b.min()


def stress_daily(bask: pd.DataFrame, parts: dict[str, pd.DataFrame], panel: dict[str, pd.DataFrame],
                 live: pd.DataFrame) -> pd.DataFrame:
    """Inject S1 + S2 once per calendar year, onto that year's already-worst day (stress stacks on the tail)."""
    sig = funding_sigma(panel)
    gap = worst_adverse_basis(panel)
    day = parts["inpos"].index.floor("D")
    held_days = parts["inpos"].groupby(day).max()                  # symbols exposed that day
    n_live = live.groupby(day).sum().gt(0).sum(axis=1).replace(0, np.nan)
    s1 = -(held_days * (STRESS_SIGMA * STRESS_SETTLES * sig)).sum(axis=1) / n_live
    s2 = (held_days * gap).sum(axis=1) / n_live
    shock = (s1 + s2).reindex(bask.index).fillna(0.0)
    out = bask.copy()
    out["shock"] = 0.0
    for _, g in out.groupby(out.index.year):
        cand = g.index[shock.reindex(g.index).fillna(0.0) < 0]
        if not len(cand):
            continue
        worst = g.loc[cand, "pnl"].idxmin()
        out.loc[worst, "shock"] = float(shock.loc[worst])
    out["pnl_stressed"] = out.pnl + out.shock
    return out


# ─────────────────────────── metrics ───────────────────────────
def metrics(bask: pd.DataFrame, col: str = "pnl") -> dict:
    x = bask[col]
    cum = x.cumsum()
    yr = x.groupby(x.index.year).mean() * 365 * 100
    return dict(sharpe=sharpe(x), ann_pct=float(x.mean() * 365 * 100),
                fund_ann_pct=float(bask.fund.mean() * 365 * 100),
                basis_ann_pct=float(bask.basis.mean() * 365 * 100),
                cost_ann_pct=float(bask.cost.mean() * 365 * 100),
                mdd_pct=float((cum - cum.cummax()).min() * 100), inpos=float(bask.inpos.mean()),
                years_pos=int((yr > 0).sum()), n_years=int(len(yr)),
                yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yr.items()))


def year_share(parts: dict[str, pd.DataFrame], year: int = 2021, field: str = "fund") -> float:
    """That year's share of cumulative carry revenue (K2)."""
    s = parts[field].sum(axis=1)
    tot = float(s.sum())
    return float(s[s.index.year == year].sum() / tot) if abs(tot) > 1e-12 else np.nan


def concentration(parts: dict[str, pd.DataFrame], field: str = "fund") -> tuple[float, str, pd.Series]:
    """Max single-symbol share of carry revenue (P-4), plus the full split."""
    s = parts[field].sum()
    tot = float(s.sum())
    share = s / tot if abs(tot) > 1e-12 else s * np.nan
    return float(share.max()), str(share.idxmax()), share.sort_values(ascending=False)


def breakeven_haircut(ann_pct: float, inpos: float) -> tuple[float, float]:
    """K1: annual haircut on deployed inventory that zeroes the carry (notional basis, and x2 collateral)."""
    if inpos <= 1e-9:
        return (np.nan, np.nan)
    h_notional = ann_pct / 100.0 / inpos
    return (h_notional, h_notional / 2.0)


__all__ = ["MAKER", "TAKER", "SPOT_FEE", "SPOT_FEE_BNB", "UNIVERSE9", "TAUS", "MIN_HOLD", "KS", "K_MAIN",
           "EXIT_MULT", "NULL_DRAWS", "NULL_SEED", "H_REF", "REP", "PREDICTIONS", "md", "sharpe",
           "build_panel", "select_xsec", "select_abs", "pnl_panel", "daily_basket", "per_symbol_ann",
           "w1_series", "corr_with", "tail_cooc", "stress_daily", "metrics", "year_share",
           "concentration", "breakeven_haircut", "run_abs", "load_segments"]
