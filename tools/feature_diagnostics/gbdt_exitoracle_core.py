"""Constants, rule grid/engine and episode helpers of gbdt_exitoracle_probe.

Moved verbatim out of gbdt_exitoracle_probe.py (file-size split, no behaviour
change); gbdt_exitoracle_probe re-exports every name defined here.
"""
from __future__ import annotations

import os


import numpy as np

import gbdt_hgbparam_probe as h7    # frozen: TSV helpers, inner geometry
import gbdt_topq_probe as t9        # frozen: costs, cluster accounting
import gbdt_execdom_probe as x10    # frozen: coord_masks, battery, npz IO


OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_exit_oracle")
REP_DIR = os.path.join(OUT_DIR, "reports")

H_FROZEN = 60                       # frozen baseline = h60 Close exit
W_MAIN, W_SENS = 60, 240            # design decision A
UNIVERSES = {"U60": W_MAIN, "U240": W_SENS}

# R-TH01 operating point (round-11 closure literal; never re-selected)
TAU_STAR = {0: 0.700, 1: 0.480, 2: 0.620, 3: 0.600}

# round-11 results_frontier.tsv heldout-face literals at tau* (smoke anchors)
N_CLU_ANCHOR = {0: 417, 1: 6231, 2: 517, 3: 1144}
NET_CLU_ANCHOR = {0: "+4.13", 1: "+6.97", 2: "+7.61", 3: "+5.31"}
# R-TH01 test-face cluster-dedup literals (slf1 frozen-row anchor)
NET_CLU_TEST_ANCHOR = {0: "+24.72", 1: "-1.45", 2: "-1.97", 3: "+3.04"}

# design decision E: A/B split of the 115k inner-val segment
A_LEN, AB_PURGE = 56_780, 1_440
B_START = A_LEN + AB_PURGE          # 58,220
IV_LEN = h7.INNER_VAL               # 115,000

MAKER, TAKER = t9.MAKER_BPS, t9.TAKER_BPS
MIN_CLU = 50                        # design decision L
N_DRAWS = 200                       # design decision F
NULL_SEED = 20_260_721
RV_WIN = 60                         # trailing realized-vol window (bars)
N_VOL_BINS = 10

ORACLE_COLUMNS = ["universe", "grid", "fold", "half", "n_clu",
                  "frozen_mk2_med", "frozen_mk2_q1", "frozen_mk2_mean",
                  "frozen_tk10_med", "oracle_mk2_med", "oracle_mk2_q1",
                  "oracle_mk2_mean", "prem_med", "prem_q1"]
RULES_COLUMNS = ["rule_id", "family", "universe", "T", "slfam", "grid",
                 "fold", "half", "n_clu", "net_mk2_med", "net_mk2_q1",
                 "net_mk2_mean", "net_tk10_med", "prem_med", "prem_q1"]
NULL_COLUMNS = ["null_type", "statistic", "universe", "grid", "level",
                "real", "p50", "p95", "p99", "n_draws"]
SIZING_COLUMNS = ["fold", "n", "spearman_rho", "dbps_w_minus_eq",
                  "bin1", "bin2", "bin3", "bin4", "bin5"]
SLF1_COLUMNS = ["rule_id", "family", "universe", "grid", "fold", "n_clu",
                "net_mk2_med", "net_mk2_q1", "net_mk2_mean", "prem_med"]


# ------------------------------------------------------------- rule grid
def build_rules():
    """Design decision D: the 92-config literal grid. T=60 -> U60,
    T=240 -> U240 (time-stops 30/60 -> U60, 120/240 -> U240)."""
    rules = []
    for k, uni in ((30, "U60"), (60, "U60"), (120, "U240"), (240, "U240")):
        rules.append(dict(rid=f"ts{k}", family="F1_timestop", universe=uni,
                          tp=None, sl=None, trail=None, be=None, T=k,
                          slfam=False))
    for T in (60, 240):
        uni = "U60" if T == 60 else "U240"
        for d in (10, 20, 30, 50, 75, 100):
            rules.append(dict(rid=f"tr{d}_T{T}", family="F2_trail",
                              universe=uni, tp=None, sl=None, trail=d,
                              be=None, T=T, slfam=True))
        for tp in (20, 35, 50, 75, 100, None):
            for sl in (15, 25, 40, 60, 100, None):
                if tp is None and sl is None:
                    continue
                rid = (f"tp{tp if tp is not None else 'inf'}"
                       f"_sl{sl if sl is not None else 'inf'}_T{T}")
                rules.append(dict(rid=rid, family="F3_tpsl", universe=uni,
                                  tp=tp, sl=sl, trail=None, be=None, T=T,
                                  slfam=sl is not None))
        for b in (15, 30, 50):
            rules.append(dict(rid=f"be{b}_T{T}", family="F4_breakeven",
                              universe=uni, tp=None, sl=None, trail=None,
                              be=b, T=T, slfam=True))
    assert len(rules) == 92, len(rules)
    assert len({r["rid"] for r in rules}) == 92
    return rules


RULES = build_rules()
RULE_BY_ID = {r["rid"]: r for r in RULES}


# ------------------------------------------------------------ rule engine
def _first_true(mask):
    """First True column per row, or mask.shape[1] when the row has none."""
    hit = mask.any(axis=1)
    idx = np.argmax(mask, axis=1)
    idx[~hit] = mask.shape[1]
    return idx


def rule_exit_col(lrc, rule):
    """Exit column (0-based; col j <-> bar offset u=j+1) on the signed
    close path lrc (n x >=T, bps). Design decision C semantics: triggers
    on the Close series only; terminal exit at u=T. Same-bar TP/SL tie ->
    SL priority (vacuous under Close triggers: one close cannot be both
    >= tp and <= -sl; kept for literal completeness)."""
    T = rule["T"]
    m = lrc[:, :T]
    n = m.shape[0]
    if rule["family"] == "F1_timestop":
        return np.full(n, T - 1, dtype=np.int64)
    if rule["family"] == "F3_tpsl":
        ftp = (_first_true(m >= rule["tp"]) if rule["tp"] is not None
               else np.full(n, T, dtype=np.int64))
        fsl = (_first_true(m <= -rule["sl"]) if rule["sl"] is not None
               else np.full(n, T, dtype=np.int64))
        trig = np.where(fsl <= ftp, fsl, ftp)     # tie -> SL priority
        return np.minimum(trig, T - 1)
    if rule["family"] == "F2_trail":
        peak = np.maximum(np.maximum.accumulate(m, axis=1), 0.0)
        trig = _first_true(peak - m >= rule["trail"])
        return np.minimum(trig, T - 1)
    if rule["family"] == "F4_breakeven":
        arm = _first_true(m >= rule["be"])        # col of arming bar
        cols = np.arange(T, dtype=np.int64)[None, :]
        trig = _first_true((m <= 0.0) & (cols > arm[:, None]))
        return np.minimum(trig, T - 1)
    raise ValueError(rule["family"])


# --------------------------------------------------------- episode paths
def episode_paths(arr, pos_e, side, w=W_SENS):
    """Signed close path lrc and signed worst-in-bar path lrw (n x w,
    bps, float64) for entries at absolute rows pos_e with sides side.
    Entry price = Close_t (decision C); worst-in-bar = Low for longs,
    High for shorts."""
    rows = pos_e[:, None] + np.arange(1, w + 1)[None, :]
    p0 = np.asarray(arr[pos_e, 4], dtype=np.float64)[:, None]
    c = np.asarray(arr[rows, 4], dtype=np.float64)
    hi = np.asarray(arr[rows, 2], dtype=np.float64)
    lo = np.asarray(arr[rows, 3], dtype=np.float64)
    s = side[:, None].astype(np.float64)
    lrc = s * np.log(c / p0) * 1e4
    worst = np.where(s > 0, lo, hi)
    lrw = s * np.log(worst / p0) * 1e4
    return lrc, lrw


def gross_at(lrc, lrw, col):
    """(optimistic, pessimistic) gross bps at exit column `col`."""
    rows = np.arange(len(col))
    return lrc[rows, col], lrw[rows, col]


def oracle_gross(lrc, lrw, w):
    """Perfect-hindsight exit within [1, w], per grid; the pessimistic
    oracle maximizes the worst-in-bar-priced path itself (honest upper
    bound under that pricing)."""
    return lrc[:, :w].max(axis=1), lrw[:, :w].max(axis=1)


# ------------------------------------------------------- episode extract
def fold_entries(z, fold):
    """Cluster-first-bar entries from the held-out inner-val stream at
    tau* (decision B): absolute rows, sides, and A/B half labels
    ('A'/'B'/'P' for the purge zone, dropped downstream)."""
    p, pos = z["p_iv"], z["pos_iv"]
    sgn, _sel, live = x10.coord_masks(p, "pside", TAU_STAR[fold])
    pos_l, sgn_l = pos[live], sgn[live]
    first = np.concatenate([[True], np.diff(pos_l) > 1]) \
        if len(pos_l) else np.zeros(0, bool)
    pos_e, side = pos_l[first], sgn_l[first].astype(np.int64)
    rel = pos_e - pos[0]
    half = np.where(rel < A_LEN, "A",
                    np.where(rel >= B_START, "B", "P"))
    return pos_e, side, half, (pos, live, sgn)


def _q(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def med_q1_mean(v):
    if len(v) < MIN_CLU:
        return float("nan"), float("nan"), float("nan")
    return float(np.median(v)), _q(v, 25), float(np.mean(v))
