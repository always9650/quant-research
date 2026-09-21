"""Unified panel for tw_stock_handbook_dl (design.md §2.3; frozen 2026-09-18).

Every (label x model x representation) variant produces the same panel on the
same cells, the same folds and the same cost ladder.  This module is pure
accounting: it takes score panels (date x sym, higher = better) per fold and
face and returns the six blocks -- statistics / calibration / economics /
controls / stability / diagnostics -- plus a TSV row and markdown tables.

Faces: main readout = each fold's TEST face (user decision 4); inner-val is
reported as a secondary column and is the ONLY face used for isotonic
calibration and the theta (abstention threshold) inversion.

Action subset (design §4):
    selection = "theta" : p_hat = iso(score) >= theta, theta chosen on inner-val so
                          that the mean daily action count equals K_target, then
                          capped at K_max per day by score rank on the readout face
    selection = "topk"  : fixed top-K by score (the W4 anchor recipe; k = 10)

Per-trade net follows the W4 convention exactly (mean over days of the daily
mean net of acted names; days without an action are skipped) so the W4 anchor
numbers (+6.3 / +26.9 / -91.5 on inner-val) are reproducible.  Capital-neutral
accounting divides the daily sum by K_max (idle slots earn 0; L-TSM07).

Model-side control arms (junk / shuffle / positive control / fixed-epoch /
A-layer GBDT / W4 anchor) are score panels supplied by the trainer; data-side
nulls (random-K, same-f random abstention, circular roll, 0050) are built here.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_tristate.common import block_boot_ci, md  # noqa: E402,F401
from tools.tw_handbook_dl.folds_hd import Grading, holdout_names, study_b_names  # noqa: E402

FEE_BPS_FULL = 14.25          # 0.1425 % per side at full rate
MIN_FEE_TWD = 20.0            # broker floor per side (design §2.3, needs_regulatory_check for the exact broker)
LOT_SHARES = 1000             # unit size assumption for the min-fee line
N_DRAWS = 200
N_ROLL = 20
MI_BINS = 20
ECE_BINS = 10
MIN_NAMES = 30

LEG_SPECS = {
    # tax (bps) | cost ladder | main tier | K_max | hold minutes (approx, entry-window mid -> exit-window mid)
    "overnight": dict(tax=30.0, ladder=(58.5, 47.1, 38.0), main=38.0, k_max=10, hold_min=20 * 60 + 45 + 20),
    "overnight_c02": dict(tax=30.0, ladder=(58.5, 47.1, 38.0), main=38.0, k_max=10, hold_min=20 * 60 + 45 + 20 + 15),   # P3 HD010: exit 09:15-09:30
    "intraday_0930": dict(tax=15.0, ladder=(43.5, 32.1, 23.0), main=43.5, k_max=5, hold_min=3 * 60 + 25),
    "intraday_1000": dict(tax=15.0, ladder=(43.5, 32.1, 23.0), main=43.5, k_max=5, hold_min=2 * 60 + 55),
    "intraday_0930_c09": dict(tax=15.0, ladder=(43.5, 32.1, 23.0), main=43.5, k_max=5, hold_min=3 * 60),        # P4 exit c09 (12:30-13:00)
    "intraday_1000_c09": dict(tax=15.0, ladder=(43.5, 32.1, 23.0), main=43.5, k_max=5, hold_min=2 * 60 + 30),
}


def discount_for_tier(tax: float, tier: float) -> float:
    """Fee discount implied by a cost tier: tier = tax + 2 * 14.25 * discount."""
    return (tier - tax) / (2.0 * FEE_BPS_FULL)


@dataclass
class Leg:
    """Everything the accounting needs about one leg (all date x sym panels on the same index/columns)."""
    name: str
    R: pd.DataFrame                    # gross leg return (exit VWAP / entry VWAP - 1), 1min track
    slip: pd.DataFrame                 # 0.5 * (rs_entry + rs_exit), W4 formula
    ok: pd.DataFrame                   # pool mask (hygiene & not locked & buyable & R notna)
    entry_px: pd.DataFrame             # entry VWAP (TWD) -> notional for the min-fee line
    vol20_rank: pd.DataFrame           # pool rank-pct of vol20_t1 (diagnostic)
    amp30_rank: pd.DataFrame           # pool rank-pct of amp30 (diagnostic)
    lu_entry: pd.DataFrame             # True where the entry-window VWAP printed at limit-up (should be excluded)
    b0050_leg: pd.Series               # 0050 same-leg gross return per day
    b0050_24h: pd.Series               # 0050 24h (vwap_c01(t+1)/vwap_c01(t) - 1) per day
    tax: float
    ladder: tuple
    main: float
    k_max: int
    hold_min: float

    @classmethod
    def from_spec(cls, name: str, **panels) -> "Leg":
        s = LEG_SPECS[name]
        return cls(name=name, tax=s["tax"], ladder=s["ladder"], main=s["main"], k_max=s["k_max"],
                   hold_min=s["hold_min"], **panels)

    def net(self, cost_bps: float) -> pd.DataFrame:
        return self.R - cost_bps / 1e4

    def minfee_cost(self, tier: float) -> pd.DataFrame:
        """Per-cell cost (fraction) with the broker's per-side floor at the tier's discount, 1 lot."""
        disc = discount_for_tier(self.tax, tier)
        notional = self.entry_px * LOT_SHARES
        fee_side = np.maximum(FEE_BPS_FULL * disc / 1e4 * notional, MIN_FEE_TWD) / notional
        return self.tax / 1e4 + 2.0 * fee_side


@dataclass
class FoldScores:
    """Score panels for one fold.  `inner_val` and `test` are (date x sym) frames over the face days."""
    k: int
    inner_val: pd.DataFrame
    test: pd.DataFrame
    tail_y: pd.DataFrame | None = None        # tail label panel (for auc / prec@10); None for reg / cls
    n_epoch: float = np.nan                    # best iteration / epoch (diagnostic)


@dataclass
class Variant:
    trial: str
    leg: str
    tau: str
    repr: str
    model: str
    label: str                                  # 'tail2' | 'cls' | 'reg' | 'multi'
    label_kind: str                             # 'tail' | 'cls' | 'reg'
    c_bps: float                                # threshold for P(net > +c); = main tier
    selection: str = "theta"                    # 'theta' | 'topk'
    k_target: int | None = None                 # theta inversion target (defaults to leg.k_max)
    prereg: str = "Y"
    scores: list[FoldScores] = field(default_factory=list)
    # model-side control arms, each a list[FoldScores] (junk: list[list[FoldScores]])
    controls: dict = field(default_factory=dict)
    seed_nets: list[float] = field(default_factory=list)   # per-seed main net (for seed_spread)
    pseudo: pd.DataFrame | None = None          # score panel over the pseudo-test days (read once)
    notes: str = ""


# ── low-level helpers ──────────────────────────────────────────────────────
def _rank_rows(a: np.ndarray) -> np.ndarray:
    """Average-rank along axis 1 ignoring NaN (NaN stays NaN)."""
    out = np.full(a.shape, np.nan)
    for i in range(a.shape[0]):
        m = ~np.isnan(a[i])
        if m.sum() >= 2:
            out[i, m] = pd.Series(a[i, m]).rank().to_numpy()
    return out


def daily_spearman(score: pd.DataFrame, y: pd.DataFrame, ok: pd.DataFrame) -> pd.Series:
    s = score.where(ok).to_numpy(dtype=float)
    t = y.where(ok).to_numpy(dtype=float)
    both = ~np.isnan(s) & ~np.isnan(t)
    s, t = np.where(both, s, np.nan), np.where(both, t, np.nan)
    rs, rt = _rank_rows(s), _rank_rows(t)
    n = both.sum(axis=1)
    ms, mt = np.nanmean(rs, axis=1), np.nanmean(rt, axis=1)
    cov = np.nansum((rs - ms[:, None]) * (rt - mt[:, None]), axis=1)
    den = np.sqrt(np.nansum((rs - ms[:, None]) ** 2, axis=1) * np.nansum((rt - mt[:, None]) ** 2, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = np.where(n >= MIN_NAMES, cov / den, np.nan)
    return pd.Series(ic, index=score.index)


def _rank_pct_rows(df: pd.DataFrame, ok: pd.DataFrame) -> pd.DataFrame:
    return df.where(ok).rank(axis=1, pct=True)


def mutual_information(x_pct: np.ndarray, lab: np.ndarray, x_bins: int = MI_BINS) -> float:
    """Histogram MI between a rank-pct score (binned) and an integer label."""
    m = ~np.isnan(x_pct) & ~np.isnan(lab)
    if m.sum() < 1000:
        return np.nan
    xb = np.minimum((x_pct[m] * x_bins).astype(int), x_bins - 1)
    lb = lab[m].astype(int)
    h = np.zeros((x_bins, lb.max() + 1))
    np.add.at(h, (xb, lb), 1.0)
    p = h / h.sum()
    px, py = p.sum(axis=1, keepdims=True), p.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = p * np.log(p / (px @ py))
    return float(np.nansum(t))


def label_panel(kind: str, net: pd.DataFrame, ok: pd.DataFrame, c_frac: float, tail_y=None) -> pd.DataFrame:
    """Integer label panel used by the MI block, per design §2.3."""
    if kind == "reg":
        return np.minimum((_rank_pct_rows(net, ok) * MI_BINS).fillna(-1).astype(int), MI_BINS - 1).where(ok)
    if kind == "cls":
        lab = pd.DataFrame(1, index=net.index, columns=net.columns)
        lab = lab.mask(net > c_frac, 2).mask(net < -c_frac, 0)
        return lab.where(ok & net.notna())
    if kind == "tail":
        return tail_y.fillna(False).astype(int).where(ok)
    raise ValueError(kind)


def isotonic_fit(score_va: pd.DataFrame, target_va: pd.DataFrame, ok_va: pd.DataFrame):
    from sklearn.isotonic import IsotonicRegression
    s = score_va.where(ok_va).stack(future_stack=True)
    t = target_va.where(ok_va).stack(future_stack=True)
    m = s.notna() & t.notna()
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(s[m].to_numpy(), t[m].to_numpy().astype(float))
    return iso


def apply_iso(iso, score: pd.DataFrame) -> pd.DataFrame:
    a = score.to_numpy(dtype=float)
    out = np.full(a.shape, np.nan)
    m = ~np.isnan(a)
    out[m] = iso.predict(a[m])
    return pd.DataFrame(out, index=score.index, columns=score.columns)


def theta_for_frequency(p_va: pd.DataFrame, ok_va: pd.DataFrame, k_target: float) -> float:
    """Largest theta such that mean daily count of p >= theta is >= k_target (inner-val)."""
    pv = p_va.where(ok_va)
    cand = np.unique(np.round(pv.stack(future_stack=True).dropna().to_numpy(), 4))
    if cand.size == 0:
        return 1.0
    counts = np.array([(pv >= th).sum(axis=1).mean() for th in cand])
    ok_ = np.where(counts >= k_target)[0]
    return float(cand[ok_[-1]]) if ok_.size else float(cand[0])


def select_actions(score: pd.DataFrame, p_hat: pd.DataFrame | None, ok: pd.DataFrame, selection: str,
                   theta: float, k_max: int) -> pd.DataFrame:
    rank = score.where(ok).rank(axis=1, ascending=False, method="first")
    if selection == "topk":
        return rank.le(k_max)
    return rank.le(k_max) & (p_hat >= theta) & ok


def per_trade_net(net: pd.DataFrame, M: pd.DataFrame) -> tuple[float, pd.Series]:
    """W4 convention: daily mean over acted names, averaged over days with >= 1 action (bps)."""
    d = net.where(M).mean(axis=1)
    return float(d.mean() * 1e4), d * 1e4


def capital_neutral(net: pd.DataFrame, M: pd.DataFrame, k_max: int) -> dict:
    r = net.where(M).sum(axis=1) / k_max            # idle slots earn 0
    r = r.fillna(0.0)
    mu, sd = r.mean(), r.std(ddof=1)
    cum = r.cumsum()
    dd = (cum - cum.cummax()).min()
    yrs = r.groupby(r.index.year).mean()
    return dict(cn_ann=float(mu * 252 * 100), cn_sharpe=float(mu / sd * np.sqrt(252)) if sd > 0 else np.nan,
                cn_maxdd=float(dd * 100), pct_days_pos=float((r > 0).mean()),
                years_sign="".join("+" if v > 0 else "−" for v in yrs.values), daily=r)


def ece_score(p: pd.DataFrame, hit: pd.DataFrame, M_or_ok: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    pp = p.where(M_or_ok).stack(future_stack=True)
    hh = hit.where(M_or_ok).stack(future_stack=True)
    m = pp.notna() & hh.notna()
    pp, hh = pp[m].to_numpy(), hh[m].to_numpy().astype(float)
    if pp.size < 100:
        return np.nan, pd.DataFrame()
    b = np.minimum((pp * ECE_BINS).astype(int), ECE_BINS - 1)
    rows = []
    ece = 0.0
    for i in range(ECE_BINS):
        sel = b == i
        if sel.sum() == 0:
            continue
        conf, acc, w = pp[sel].mean(), hh[sel].mean(), sel.mean()
        ece += w * abs(conf - acc)
        rows.append(dict(bin=i, n=int(sel.sum()), p_hat=conf, realised=acc))
    return float(ece), pd.DataFrame(rows)


# ── data-side nulls ────────────────────────────────────────────────────────
def random_k_draws(net: pd.DataFrame, ok: pd.DataFrame, k: int, draws: int, rng, k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """draws x (per-trade net bps, capital-neutral Sharpe) for k uniformly random pool names per day."""
    Rn, okn = net.to_numpy(dtype=float), ok.to_numpy(dtype=bool)
    pt, sh = np.empty(draws), np.empty(draws)
    for i in range(draws):
        u = rng.random(okn.shape)
        u[~okn] = -1.0
        kth = -np.sort(-u, axis=1)[:, k - 1:k]
        M = (u >= kth) & okn
        pt[i], sh[i] = _null_stats(Rn, M, k_max)
    return pt, sh


def random_abstain_draws(net: pd.DataFrame, ok: pd.DataFrame, n_per_day: np.ndarray, draws: int, rng,
                         k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Same-f null: every day, the variant's own action count of uniformly random pool names
    (frequency AND exposure matched, L-TRI04)."""
    Rn, okn = net.to_numpy(dtype=float), ok.to_numpy(dtype=bool)
    n_per_day = np.minimum(n_per_day.astype(int), okn.sum(axis=1))
    pt, sh = np.empty(draws), np.empty(draws)
    for i in range(draws):
        u = rng.random(okn.shape)
        u[~okn] = -1.0
        order = np.argsort(-u, axis=1)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(okn.shape[1])[None, :].repeat(okn.shape[0], 0), axis=1)
        M = (rank < n_per_day[:, None]) & okn
        pt[i], sh[i] = _null_stats(Rn, M, k_max)
    return pt, sh


def _null_stats(Rn: np.ndarray, M: np.ndarray, k_max: int) -> tuple[float, float]:
    picked = np.where(M, Rn, np.nan)
    cnt = M.sum(axis=1)
    with np.errstate(invalid="ignore"):
        day_mean = np.nansum(picked, axis=1) / np.where(cnt > 0, cnt, np.nan)
    pt = float(np.nanmean(day_mean) * 1e4)
    r = np.nansum(picked, axis=1) / k_max
    sd = r.std(ddof=1)
    return pt, float(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan


def roll_null(score: pd.DataFrame, p_hat, leg: Leg, ok, days, selection, theta, k_max, cost, n_roll=N_ROLL) -> float:
    n = len(days)
    offs = np.unique(np.linspace(min(25, n // 4), max(n - 25, n // 2), n_roll).astype(int))   # >= 25 days, W4 convention
    vals = []
    net = leg.net(cost).loc[days]
    for off in offs:
        sr = pd.DataFrame(np.roll(score.to_numpy(), off, axis=0), index=score.index, columns=score.columns)
        pr = None if p_hat is None else pd.DataFrame(np.roll(p_hat.to_numpy(), off, axis=0), index=p_hat.index, columns=p_hat.columns)
        M = select_actions(sr, pr, ok, selection, theta, k_max)
        vals.append(per_trade_net(net, M)[0])
    return float(np.percentile(vals, 95))


# ── per-fold evaluation ────────────────────────────────────────────────────
def eval_face(leg: Leg, v: Variant, fs: FoldScores, face: str, G: Grading, iso, theta: float,
              rng, holdout: pd.Series, studyb: list[str], full_controls: bool = True) -> dict:
    f = G.folds[fs.k - 1]
    days = G.days(f, face)
    out = _eval_on(leg, v, getattr(fs, face), days, iso, theta, rng, holdout, studyb, fs.tail_y)
    out.update({"face": face, "fold": fs.k})
    return out


def _eval_on(leg: Leg, v: Variant, score_panel: pd.DataFrame, days: pd.DatetimeIndex, iso, theta: float,
             rng, holdout: pd.Series, studyb: list[str], tail_y: pd.DataFrame | None) -> dict:
    score = score_panel.reindex(index=days, columns=leg.R.columns)
    ok = leg.ok.loc[days] & score.notna()
    days_ok = ok.sum(axis=1).ge(MIN_NAMES)
    days, ok, score = days[days_ok.to_numpy()], ok[days_ok], score[days_ok]
    net_main = leg.net(v.c_bps).loc[days]
    c_frac = v.c_bps / 1e4
    out = {"n_days": len(days)}

    class _FS:      # minimal shim so the body below can keep reading fs.tail_y
        pass
    fs = _FS()
    fs.tail_y = tail_y

    # statistics
    ic = daily_spearman(score, net_main, ok)
    out["rank_ic"], out["ir"] = float(ic.mean()), float(ic.mean() / ic.std(ddof=1)) if ic.std(ddof=1) > 0 else np.nan
    lab = label_panel(v.label_kind, net_main, ok, c_frac, fs.tail_y.reindex(index=days, columns=leg.R.columns) if fs.tail_y is not None else None)
    xp = _rank_pct_rows(score, ok).to_numpy().ravel()
    lab_np = lab.to_numpy(dtype=float)
    mi = mutual_information(xp, lab_np.ravel())
    null = [mutual_information(xp, np.roll(lab_np, off, axis=0).ravel())
            for off in np.unique(np.linspace(5, len(days) - 5, N_ROLL).astype(int))]
    out["mi"], out["mi_null_mean"], out["mi_null95"] = mi, float(np.mean(null)), float(np.percentile(null, 95))
    out["mi_lb"] = mi - float(np.mean(null))
    if fs.tail_y is not None:
        yb = fs.tail_y.reindex(index=days, columns=leg.R.columns).fillna(False).astype(bool)
        M10 = select_actions(score, None, ok, "topk", 0.0, 10)
        out["prec10"] = float(((M10 & yb).sum(axis=1) / M10.sum(axis=1).replace(0, np.nan)).mean())
        from sklearn.metrics import roc_auc_score
        s_, y_ = score.where(ok).stack(future_stack=True), yb.where(ok).stack(future_stack=True)
        m_ = s_.notna() & y_.notna()
        out["auc"] = float(roc_auc_score(y_[m_].astype(int), s_[m_])) if y_[m_].nunique() == 2 else np.nan
    else:
        out["prec10"] = out["auc"] = np.nan

    # calibration + action subset
    p_hat = apply_iso(iso, score) if iso is not None else None
    hit = (net_main > c_frac).astype(float).where(ok & net_main.notna())
    out["ece"], out["reliability"] = (ece_score(p_hat, hit, ok) if p_hat is not None else (np.nan, pd.DataFrame()))
    M = select_actions(score, p_hat, ok, v.selection, theta, leg.k_max)
    n_day = M.sum(axis=1)
    out["f_daily"] = float(n_day.mean())
    out["n_actions"] = int(n_day.sum())
    out["win_rate"] = float((net_main.where(M) > 0).sum().sum() / max(n_day.sum(), 1))

    # economics
    for c in leg.ladder:
        out[f"net@{c:g}"], daily = per_trade_net(leg.net(c).loc[days], M)
        if c == v.c_bps:
            out["daily_main"] = daily
            ci = block_boot_ci(daily.dropna().to_numpy(), block=5, reps=1000, rng=rng)
            out["ci_lo"], out["ci_hi"] = ci
    out["gross"] = per_trade_net(leg.R.loc[days], M)[0]
    out["net_slip"] = per_trade_net((leg.R - leg.slip).loc[days] - v.c_bps / 1e4, M)[0]
    out["net_minfee"] = per_trade_net((leg.R - leg.minfee_cost(v.c_bps)).loc[days], M)[0]
    cn = capital_neutral(net_main, M, leg.k_max)
    out.update({k_: cn[k_] for k_ in ("cn_ann", "cn_sharpe", "cn_maxdd", "pct_days_pos", "years_sign")})
    out["cn_daily"] = cn["daily"]

    # data-side nulls
    pt, sh = random_k_draws(net_main, ok, leg.k_max, N_DRAWS, rng, leg.k_max)
    out["randk_p50"], out["randk_p95"], out["randk_sharpe_p95"] = float(np.percentile(pt, 50)), float(np.percentile(pt, 95)), float(np.nanpercentile(sh, 95))
    pa, sa = random_abstain_draws(net_main, ok, n_day.to_numpy(), N_DRAWS, rng, leg.k_max)
    out["randabst_p95"], out["randabst_sharpe_p95"] = float(np.percentile(pa, 95)), float(np.nanpercentile(sa, 95))
    out["roll_p95"] = roll_null(score, p_hat, leg, ok, days, v.selection, theta, leg.k_max, v.c_bps)
    out["etf0050_leg"] = float(leg.b0050_leg.reindex(days).mean() * 1e4)
    out["etf0050_24h"] = float(leg.b0050_24h.reindex(days).mean() * 1e4)

    # stability: unseen vs seen names, Study B names
    ho = holdout.reindex(leg.R.columns).fillna(False).astype(bool).to_numpy()
    nm = net_main.where(M)
    seen, unseen = nm.loc[:, ~ho].stack(future_stack=True).dropna(), nm.loc[:, ho].stack(future_stack=True).dropna()
    out["net_seen"], out["net_unseen"] = float(seen.mean() * 1e4), float(unseen.mean() * 1e4) if len(unseen) >= 30 else np.nan
    out["name_holdout_delta"] = out["net_unseen"] - out["net_seen"] if np.isfinite(out["net_unseen"]) else np.nan
    sb = [s for s in studyb if s in leg.R.columns]
    sbv = nm.loc[:, sb].stack(future_stack=True).dropna() if sb else pd.Series(dtype=float)
    out["net_studyb"] = float(sbv.mean() * 1e4) if len(sbv) >= 30 else np.nan
    out["studyb_delta"] = out["net_studyb"] - out[f"net@{v.c_bps:g}"] if np.isfinite(out["net_studyb"]) else np.nan
    out["n_studyb_actions"] = int(len(sbv))

    # diagnostics
    out["vol20_rank"] = float(leg.vol20_rank.loc[days].where(M).stack(future_stack=True).mean())
    out["amp30_rank"] = float(leg.amp30_rank.loc[days].where(M).stack(future_stack=True).mean())
    out["lu_entry_pct"] = float(leg.lu_entry.loc[days].where(M).stack(future_stack=True).mean()) if leg.lu_entry is not None else np.nan
    out["hold_min"] = leg.hold_min
    out["M"] = M
    return out


def eval_control_scores(leg: Leg, v: Variant, arm: list[FoldScores], G: Grading, face: str, rng,
                        selection: str | None = None, k: int | None = None) -> dict:
    """Light evaluation of a control arm's score panels: rank-IC and net@main per fold."""
    vals = {"rank_ic": [], "net": [], "prec10": []}
    for fs in arm:
        f = G.folds[fs.k - 1]
        days = G.days(f, face)
        score = getattr(fs, face).reindex(index=days, columns=leg.R.columns)
        ok = leg.ok.loc[days] & score.notna()
        keep = ok.sum(axis=1).ge(MIN_NAMES).to_numpy()
        days, ok, score = days[keep], ok[keep], score[keep]
        net = leg.net(v.c_bps).loc[days]
        vals["rank_ic"].append(float(daily_spearman(score, net, ok).mean()))
        sel = selection or ("topk" if v.selection == "topk" else "theta")
        if sel == "theta":
            # controls without their own calibration use the same frequency: top-k with k = k_target
            M = select_actions(score, None, ok, "topk", 0.0, k or (v.k_target or leg.k_max))
        else:
            M = select_actions(score, None, ok, "topk", 0.0, k or leg.k_max)
        vals["net"].append(per_trade_net(net, M)[0])
        if fs.tail_y is not None:
            yb = fs.tail_y.reindex(index=days, columns=leg.R.columns).fillna(False).astype(bool)
            M10 = select_actions(score, None, ok, "topk", 0.0, 10)
            vals["prec10"].append(float(((M10 & yb).sum(axis=1) / M10.sum(axis=1).replace(0, np.nan)).mean()))
    return {k_: np.array(v_) for k_, v_ in vals.items()}


# ── whole variant ──────────────────────────────────────────────────────────
def q1(v) -> float:
    v = np.sort(np.asarray(v, dtype=float))
    return float(v[1]) if len(v) >= 2 else float(v[0])


def med(v) -> float:
    return float(np.nanmedian(np.asarray(v, dtype=float)))


def evaluate(leg: Leg, v: Variant, G: Grading, seed: int = 0, faces=("test", "inner_val")) -> dict:
    rng = np.random.default_rng(seed)
    ho = holdout_names(leg.R.columns)
    sb = study_b_names()
    per_face = {face: [] for face in faces}
    thetas = []
    for fs in v.scores:
        f = G.folds[fs.k - 1]
        iv = G.days(f, "inner_val")
        sc_va = fs.inner_val.reindex(index=iv, columns=leg.R.columns)
        ok_va = leg.ok.loc[iv] & sc_va.notna()
        net_va = leg.net(v.c_bps).loc[iv]
        hit_va = (net_va > v.c_bps / 1e4).astype(float).where(ok_va & net_va.notna())
        iso = isotonic_fit(sc_va, hit_va, ok_va)
        theta = 0.0
        if v.selection == "theta":
            theta = theta_for_frequency(apply_iso(iso, sc_va), ok_va, v.k_target or leg.k_max)
        thetas.append(theta)
        for face in faces:
            per_face[face].append(eval_face(leg, v, fs, face, G, iso, theta, rng, ho, sb))
    res = {"variant": v, "leg": leg.name, "thetas": thetas, "per_face": per_face}

    # controls (model-side arms supplied by the trainer) on the main face
    ctl = {}
    main_face = faces[0]
    for arm_name, arm in v.controls.items():
        if isinstance(arm, dict):                  # precomputed scalars (e.g. poscontrol_ic, shuffle_ic)
            ctl.update(arm)
            continue
        if arm_name == "junk":                     # list of arms -> p95 across draws of the per-fold median
            if not arm:
                continue
            ics, nets = [], []
            for a_ in arm:
                r_ = eval_control_scores(leg, v, a_, G, main_face, rng)
                ics.append(r_["rank_ic"]); nets.append(r_["net"])
            ics, nets = np.array(ics), np.array(nets)            # draws x folds
            ctl["junk_p95_ic"] = float(np.median(np.percentile(ics, 95, axis=0)))
            ctl["junk_p95_net"] = float(np.median(np.percentile(nets, 95, axis=0)))
        else:
            r_ = eval_control_scores(leg, v, arm, G, main_face, rng,
                                     selection="topk" if arm_name == "w4_anchor" else None,
                                     k=10 if arm_name == "w4_anchor" else None)
            ctl[f"{arm_name}_ic"] = med(r_["rank_ic"])
            ctl[f"{arm_name}_net"] = med(r_["net"])
            ctl[f"{arm_name}_net_folds"] = r_["net"]
            if len(r_["prec10"]):
                ctl[f"{arm_name}_prec10"] = med(r_["prec10"])
    res["controls"] = ctl
    return res


# ── TSV row + markdown ─────────────────────────────────────────────────────
TSV_COLS = ("trial", "project_name", "sharpe", "sortino", "cagr", "max_dd", "win_rate", "total_trades", "decision",
            "report_link", "leg", "tau", "repr", "model", "label", "face", "cost_main", "prereg", "rank_ic_med",
            "rank_ic_q1", "ir_med", "mi_lb_med", "mi_null95", "auc_or_prec10", "ece_med", "f_daily", "net_main_med",
            "net_main_q1", "net_585_med", "net_471_med", "net_slip_med", "net_minfee_med", "cn_ann", "cn_sharpe",
            "cn_maxdd", "pct_days_pos", "years_sign", "randk_p50", "randk_p95", "randabst_p95", "roll_p95",
            "junk_p95_ic", "junk_p95_net", "shuffle_ic", "poscontrol_ic", "fixed_epoch_net", "a_layer_net",
            "a_layer_ic", "w4_anchor_net", "etf0050_24h", "folds_sign", "innerval_net_med", "pseudo_sign",
            "studyb_delta", "name_holdout_delta", "vol20_rank", "amp30_rank", "hold_min", "lu_entry_pct",
            "seed_spread", "ladder_stage")


def _fmt(x, nd=1) -> str:
    if x is None or (isinstance(x, str)):
        return x if isinstance(x, str) else "-"
    if isinstance(x, float) and not np.isfinite(x):
        return "-"
    return f"{x:+.{nd}f}" if nd == 1 else f"{x:.{nd}f}"


def sortino_of(daily: pd.Series) -> float:
    dn = daily[daily < 0].std(ddof=1)
    return float(daily.mean() / dn * np.sqrt(252)) if dn > 0 else np.nan


def tsv_row(res: dict, leg: Leg, decision: str, report_link: str, ladder_stage: str, pseudo_sign: str = "-") -> dict:
    v: Variant = res["variant"]
    T = res["per_face"]["test"]
    IV = res["per_face"].get("inner_val", [])
    ctl = res["controls"]
    main = f"net@{v.c_bps:g}"
    g = lambda key: [r[key] for r in T]  # noqa: E731
    cn_daily = pd.concat([r["cn_daily"] for r in T]).sort_index()
    other = [c for c in leg.ladder if c != v.c_bps]
    row = dict(
        trial=v.trial, project_name="tw_stock_handbook_dl",
        sharpe=_fmt(med(g("cn_sharpe")), 2), sortino=_fmt(sortino_of(cn_daily), 2), cagr=_fmt(med(g("cn_ann")), 2),
        max_dd=_fmt(med(g("cn_maxdd")), 2), win_rate=_fmt(med(g("win_rate")), 3), total_trades=str(int(sum(g("n_actions")))),
        decision=decision, report_link=report_link, leg=leg.name, tau=v.tau, repr=v.repr, model=v.model, label=v.label,
        face="test", cost_main=f"{v.c_bps:g}", prereg=v.prereg,
        rank_ic_med=_fmt(med(g("rank_ic")), 4), rank_ic_q1=_fmt(q1(g("rank_ic")), 4), ir_med=_fmt(med(g("ir")), 3),
        mi_lb_med=_fmt(med(g("mi_lb")), 4), mi_null95=_fmt(med([r["mi_null95"] - r["mi_null_mean"] for r in T]), 4),
        auc_or_prec10=(_fmt(med(g("prec10")), 3) if np.isfinite(med(g("prec10"))) else "-"),
        ece_med=_fmt(med(g("ece")), 3), f_daily=_fmt(med(g("f_daily")), 2),
        net_main_med=_fmt(med(g(main))), net_main_q1=_fmt(q1(g(main))),
        net_585_med=_fmt(med(g(f"net@{other[0]:g}"))) if len(other) > 0 else "-",
        net_471_med=_fmt(med(g(f"net@{other[1]:g}"))) if len(other) > 1 else "-",
        net_slip_med=_fmt(med(g("net_slip"))), net_minfee_med=_fmt(med(g("net_minfee"))),
        cn_ann=_fmt(med(g("cn_ann")), 2), cn_sharpe=_fmt(med(g("cn_sharpe")), 2), cn_maxdd=_fmt(med(g("cn_maxdd")), 2),
        pct_days_pos=_fmt(med(g("pct_days_pos")), 2), years_sign="/".join(r["years_sign"] for r in T),
        randk_p50=_fmt(med(g("randk_p50"))), randk_p95=_fmt(med(g("randk_p95"))), randabst_p95=_fmt(med(g("randabst_p95"))),
        roll_p95=_fmt(med(g("roll_p95"))),
        junk_p95_ic=_fmt(ctl.get("junk_p95_ic", np.nan), 4), junk_p95_net=_fmt(ctl.get("junk_p95_net", np.nan)),
        shuffle_ic=_fmt(ctl.get("shuffle_ic", np.nan), 4), poscontrol_ic=_fmt(ctl.get("poscontrol_ic", np.nan), 3),
        fixed_epoch_net=_fmt(ctl.get("fixed_epoch_net", np.nan)), a_layer_net=_fmt(ctl.get("a_layer_net", np.nan)),
        a_layer_ic=_fmt(ctl.get("a_layer_ic", np.nan), 4), w4_anchor_net=_fmt(ctl.get("w4_anchor_net", np.nan)),
        etf0050_24h=_fmt(med(g("etf0050_24h"))), folds_sign="".join("+" if x > 0 else "−" for x in g(main)),
        innerval_net_med=_fmt(med([r[main] for r in IV])) if IV else "-", pseudo_sign=pseudo_sign,
        studyb_delta=_fmt(med(g("studyb_delta"))), name_holdout_delta=_fmt(med(g("name_holdout_delta"))),
        vol20_rank=_fmt(med(g("vol20_rank")), 3), amp30_rank=_fmt(med(g("amp30_rank")), 3), hold_min=f"{leg.hold_min:g}",
        lu_entry_pct=_fmt(med(g("lu_entry_pct")), 4),
        seed_spread=(f"{min(v.seed_nets):+.1f}..{max(v.seed_nets):+.1f}" if v.seed_nets else "-"),
        ladder_stage=ladder_stage)
    return {c: row.get(c, "-") for c in TSV_COLS}


def append_tsv(row: dict, path: str) -> None:
    with open(path, "a") as fh:
        fh.write("\t".join(str(row[c]) for c in TSV_COLS) + "\n")


def fold_table(res: dict, leg: Leg, face: str = "test") -> str:
    v: Variant = res["variant"]
    rows = []
    for r in res["per_face"][face]:
        d = {"fold": r["fold"], "days": r["n_days"], "rank_ic": round(r["rank_ic"], 4), "ir": round(r["ir"], 3),
             "mi_lb": round(r["mi_lb"], 4), "mi_null95": round(r["mi_null95"] - r["mi_null_mean"], 4),
             "ece": round(r["ece"], 3) if np.isfinite(r["ece"]) else np.nan, "f": round(r["f_daily"], 2), "gross": round(r["gross"], 1)}
        for c in leg.ladder:
            d[f"net@{c:g}"] = round(r[f"net@{c:g}"], 1)
        d.update({"slip": round(r["net_slip"], 1), "minfee": round(r["net_minfee"], 1), "cn_sharpe": round(r["cn_sharpe"], 2),
                  "cn_maxdd%": round(r["cn_maxdd"], 2), "randk_p50": round(r["randk_p50"], 1), "randk_p95": round(r["randk_p95"], 1),
                  "randabst_p95": round(r["randabst_p95"], 1), "roll_p95": round(r["roll_p95"], 1), "0050_24h": round(r["etf0050_24h"], 1),
                  "vol20_rk": round(r["vol20_rank"], 3), "unseen−seen": round(r["name_holdout_delta"], 1) if np.isfinite(r["name_holdout_delta"]) else np.nan,
                  "prec10": round(r["prec10"], 3) if np.isfinite(r["prec10"]) else np.nan})
        rows.append(d)
    return f"**{v.trial} — {face} face, cost {v.c_bps:g}, selection {v.selection}**\n\n" + md(pd.DataFrame(rows))


def ladder_stage(res: dict, leg: Leg) -> tuple[str, dict]:
    """Design §6 stages 1-4 on the TEST face; returns the highest passed stage and the per-stage flags."""
    v: Variant = res["variant"]
    T = res["per_face"]["test"]
    ctl = res["controls"]
    main = f"net@{v.c_bps:g}"
    g = lambda key: np.array([r[key] for r in T], dtype=float)  # noqa: E731
    s1 = (med(g("mi")) > med(g("mi_null95"))) and (med(g("mi_lb")) > 0.002)
    if "poscontrol_ic" in ctl:
        s1 &= ctl["poscontrol_ic"] >= 0.3
    if "shuffle_ic" in ctl:      # leak tripwire: a shuffled-label model is still a function of strong-IC features,
        # so its |IC| floor is ~0.03 with random sign; a leak shows as same-magnitude, same-sign IC (§13 note)
        s1 &= abs(ctl["shuffle_ic"]) <= max(0.01, 0.3 * abs(med(g("rank_ic"))))
    if "junk_p95_ic" in ctl:
        s1 &= med(g("rank_ic")) > ctl["junk_p95_ic"]
    s2 = None
    if "a_layer_net_folds" in ctl and v.repr.find("B") >= 0:
        a_net = ctl["a_layer_net_folds"]
        s2 = (med(g(main)) > med(a_net)) and (med(g("rank_ic")) > ctl["a_layer_ic"]) and (q1(g(main)) >= q1(a_net))
    s3 = (med(g(main)) > 0 and med(g("cn_sharpe")) > med(g("randabst_sharpe_p95")) and med(g(main)) > med(g("randk_p95"))
          and med(g(main)) > med(g("roll_p95")) and med(g("net_slip")) > 0 and med(g("net_minfee")) > 0 and med(g("vol20_rank")) <= 0.8)
    flags = dict(stage1=bool(s1), stage2=s2, stage3=bool(s3))
    passed2 = bool(s1) and (True if s2 is None else bool(s2))
    passed3 = passed2 and bool(s3)
    stage = "3" if passed3 else ("2" if (passed2 and s2 is not None) else ("1" if s1 else "0"))
    return stage, flags


def eval_pseudo(leg: Leg, v: Variant, score_val: pd.DataFrame, score_pseudo: pd.DataFrame, val_days: pd.DatetimeIndex,
                G: Grading, seed: int = 0) -> dict:
    """One read of the pseudo-test face (2025-01-02..2026-08-06): iso / theta from the DEV-tail inner-val."""
    rng = np.random.default_rng(seed)
    sc_va = score_val.reindex(index=val_days, columns=leg.R.columns)
    ok_va = leg.ok.loc[val_days] & sc_va.notna()
    net_va = leg.net(v.c_bps).loc[val_days]
    hit_va = (net_va > v.c_bps / 1e4).astype(float).where(ok_va & net_va.notna())
    iso = isotonic_fit(sc_va, hit_va, ok_va)
    theta = theta_for_frequency(apply_iso(iso, sc_va), ok_va, v.k_target or leg.k_max) if v.selection == "theta" else 0.0
    ho = holdout_names(leg.R.columns)
    tail_y = None
    if v.label_kind == "tail":                   # W4 tail label on the pseudo days (prec@10 / AUC / MI block)
        Rp = leg.R.where(leg.ok)
        pct = Rp.sub(Rp.mean(axis=1), axis=0).rank(axis=1, pct=True)
        tail_y = pct.ge(0.98).where(pct.notna())
    return _eval_on(leg, v, score_pseudo, G.pseudo, iso, theta, rng, ho, study_b_names(), tail_y)
