#!/usr/bin/env python
"""btcusdt_1min_label_redesign Phase 1 — label-layer entry redesign probe.

design FROZEN 2026-07-27. Label family = triple-barrier (TP/SL/time, T=60,
widths max(k_j * sigma60 * sqrt(T), c)) x CUSUM event sampling
(theta in {OFF, 10, 20} bps, train AND deploy restricted to event bars)
x uniqueness sample weights (Lopez de Prado average uniqueness) —
30 configs. Hysteresis k in {1,2,3} is a zero-fit deployment axis
(entry at the k-th consecutive live same-sgn event bar of a cluster).

Frozen carriers (verbatim, never re-derived here):
  v3-94 npy / fold geometry HEAD_DROP 5000 / TRAIN 460k / PURGE 1440 /
  TEST 115k / 4 folds / inner 343,560+1,440+115,000 / HGB C00 /
  TAU_GRID 12-pt / selection floors +10bps & n_live>=200 / MIN_CLU 50.

Stages (sequential, budget 46 fits = 30 + 12 + 4):
  --stage smoke     zero fit. anchors: raw<->v3 alignment; degenerate-limit
                    label == frozen 3C h60 bit-identical (fold0 TRAIN);
                    hand-computed TB/CUSUM/uniqueness toys; k=1 accounting
                    reproduces round-11 heldout net_clu/n_clu literals in
                    t9-cluster mode + quantified same-sgn divergence.
  --stage stagea    30 fits: all configs x fold0 inner. Ranks by heldout
                    net_clu@mk2 at (tau*, best k). Writes results_stageA.tsv.
  --stage stageb    12 fits: top-4 configs x folds 1-3 inner. Names the
                    champion (config, k) = max med4(net_clu@mk2 at tau*_f),
                    4/4 folds valid. Writes results_heldout.tsv +
                    champion.json (frozen thereafter).
  --stage champion  4 fits: champion config x 4 folds full-TRAIN. Produces
                    test + insample faces, writes preds npz + battery at
                    tau*_f single point + one-grid neighbors (GT-F' (4)).
                    Writes results_test.tsv. Single pre-registered test read.

Heldout p-streams for every fitted (config, fold) are cached under
preds_heldout/ (git-ignored) so the compete stage and champion naming
never refit. Costs: net@mk2 = gross - 2, net@tk10 = gross - 10 (bps RT).
"""
import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3       # frozen: load_dev, fold_rows, labels
import gbdt_hgbparam_probe as h7     # frozen: inner_rows
import gbdt_topq_probe as t9         # frozen: MAKER/TAKER bps
import gbdt_execdom_probe as x10     # frozen: coord_streams, r64_at, npz
import gbdt_tauheldout_probe as th   # frozen: TAU_GRID

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_label_redesign")
PREDS_HELD = os.path.join(OUT_DIR, "preds_heldout")
PREDS_DIR = os.path.join(OUT_DIR, "preds")

H = 60                               # accounting exit horizon (Close)
T_BAR = 60                           # time barrier (= h60 comparability)
C_BPS = 10                           # label cost threshold c
C_THR = C_BPS * 1e-4
RV_WIN = 60                          # trailing sigma window (exit_oracle F)
MAKER, TAKER = t9.MAKER_BPS, t9.TAKER_BPS       # 2.0 / 10.0 bps RT
SEL_NET_MIN, SEL_N_MIN = 10.0, 200   # round-11 selection floors (verbatim)
MIN_CLU = 50
TAU_GRID = th.TAU_GRID               # 12-pt literal
K_GRID = (1, 2, 3)                   # hysteresis (deployment axis, 0 fits)
CHUNK = 100_000

# design section 3.2/3.3 grids (frozen)
BARRIERS = ((1.0, 1.0), (1.5, 1.5), (2.0, 2.0), (2.0, 1.0), (3.0, 1.5))
CUSUM_BPS = (0.0, 10.0, 20.0)        # 0.0 == OFF (every bar an event)
UNIQ = (1, 0)

# round-11 closure literals (smoke anchor 4; never re-selected)
TAU_STAR_TH = {0: 0.700, 1: 0.480, 2: 0.620, 3: 0.600}
NET_CLU_ANCHOR = {0: 4.13, 1: 6.97, 2: 7.61, 3: 5.31}
N_CLU_ANCHOR = {0: 417, 1: 6231, 2: 517, 3: 1144}
ANCHOR_TOL = 0.006

STAGEA_COLS = ["config", "fold", "k", "tau_star", "n_ev_train", "n_ev_val",
               "n_live", "n_clu", "netclu_mk2", "netclu_tk10",
               "netclu_med", "netclu_q1", "fit_s"]


def cfg_id(ktp, ksl, theta, uw):
    return f"tb{ktp:g}x{ksl:g}_cu{theta:g}_uw{uw}"


def all_configs():
    return [dict(ktp=a, ksl=b, theta=c, uw=u,
                 id=cfg_id(a, b, c, u))
            for a, b in BARRIERS for c in CUSUM_BPS for u in UNIQ]


# ---------------------------------------------------------------- engine
def trailing_sigma(close):
    """sigma_t = std(ddof=1) of the last RV_WIN 1-bar log returns, valued
    AT bar t (same alignment as gbdt_exitoracle_probe.trailing_rv)."""
    sig = np.full(len(close), np.nan)
    lr = pd.Series(np.log(close[1:] / close[:-1]))
    sig[1:] = lr.rolling(RV_WIN).std().to_numpy()
    return sig


def cusum_events(close, theta_bps):
    """Symmetric CUSUM filter on 1-bar log close returns; event marks the
    bar whose return crosses the threshold; both sides reset on event.
    theta_bps == 0 -> every bar is an event (OFF arm)."""
    n = len(close)
    if theta_bps == 0.0:
        return np.ones(n, dtype=bool)
    theta = theta_bps * 1e-4
    lr = np.log(close[1:] / close[:-1])
    ev = np.zeros(n, dtype=bool)
    sp = sn = 0.0
    for i in range(len(lr)):
        v = lr[i]
        sp = sp + v
        if sp < 0.0:
            sp = 0.0
        sn = sn + v
        if sn > 0.0:
            sn = 0.0
        if sp >= theta or sn <= -theta:
            ev[i + 1] = True
            sp = sn = 0.0
    return ev


def tb_scan(rows, w_tp, w_sl, high, low, close):
    """First-touch scan over u in (t, t+T]. Returns (ft, fs) offsets in
    [0, T-1] for the first TP/SL touch (T = no touch), using High/Low
    intrabar conservative detection against log-space barriers."""
    n = len(rows)
    ft = np.full(n, T_BAR, dtype=np.int64)
    fs = np.full(n, T_BAR, dtype=np.int64)
    up = close[rows] * np.exp(w_tp)
    dn = close[rows] * np.exp(-w_sl)
    off = np.arange(1, T_BAR + 1)
    for c0 in range(0, n, CHUNK):
        sl_ = slice(c0, min(c0 + CHUNK, n))
        idx = rows[sl_][:, None] + off[None, :]
        hh, ll = high[idx], low[idx]
        tpm = hh >= up[sl_][:, None]
        slm = ll <= dn[sl_][:, None]
        ft[sl_] = np.where(tpm.any(1), tpm.argmax(1), T_BAR)
        fs[sl_] = np.where(slm.any(1), slm.argmax(1), T_BAR)
    return ft, fs


def tb_labels(rows, w_tp, w_sl, high, low, close):
    """Triple-barrier 3-class label + actual window end per event row.

    +1 TP first / -1 SL first / 0 on same-bar double touch (ambiguous
    path) / time expiry -> 3C sign(r_T) vs +-c (degenerate limit ==
    frozen 3C h60 when barriers are unreachable)."""
    ft, fs = tb_scan(rows, w_tp, w_sl, high, low, close)
    y = np.zeros(len(rows), dtype=np.int64)
    y[ft < fs] = 1
    y[fs < ft] = -1
    touched = (ft < T_BAR) | (fs < T_BAR)
    if (~touched).any():
        rT = np.log(close[rows[~touched] + T_BAR] / close[rows[~touched]])
        y[~touched] = g3.label_3class(rT, C_BPS)
    t_end = np.where(touched, rows + 1 + np.minimum(ft, fs), rows + T_BAR)
    return y, t_end


def uniqueness_weights(t, e):
    """Average uniqueness per label window [t_i, e_i] (absolute bars)."""
    lo, hi = int(t.min()), int(e.max())
    conc = np.zeros(hi - lo + 2)
    np.add.at(conc, t - lo, 1.0)
    np.add.at(conc, e - lo + 1, -1.0)
    conc = np.cumsum(conc)[:-1]
    inv = np.zeros_like(conc)
    m = conc > 0
    inv[m] = 1.0 / conc[m]
    cs = np.concatenate([[0.0], np.cumsum(inv)])
    return (cs[e - lo + 1] - cs[t - lo]) / (e - t + 1)


# ------------------------------------------------------------ accounting
def cluster_entries(pos_ev, sgn_ev, live_ev, k, same_sgn=True):
    """Entry bars under hysteresis k on the deployment event stream.

    Cluster = maximal run of consecutive live event bars; same_sgn=True
    (design section 3.5 semantics) additionally breaks on sign flip;
    same_sgn=False replicates the frozen t9 cluster (breaks only on a
    non-live event between; under the OFF arm == pos-gap > 1). Entry =
    the k-th event bar of the cluster; clusters shorter than k -> none."""
    lv = live_ev.astype(bool)
    if not lv.any():
        return (np.empty(0, dtype=np.int64),) * 2
    cont = lv[1:] & lv[:-1]
    if same_sgn:
        cont = cont & (sgn_ev[1:] == sgn_ev[:-1])
    start = lv & np.concatenate([[True], ~cont])
    idx = np.arange(len(lv))
    cid = np.cumsum(start) - 1
    first_idx = idx[start]
    rank = idx - first_idx[cid]
    m = lv & (rank == k - 1)
    return pos_ev[m], sgn_ev[m]


def hyst_battery(pos_ev, p_ev, r_ev, tau, k, same_sgn=True):
    """Cluster-deduped hysteresis accounting on one deployment stream.

    r_ev = h60 forward log return at the event bars (Close exit, frozen
    design decision M: entry population changes, exit does not)."""
    _, sgn, p_side = x10.coord_streams(p_ev)
    live = (p_side >= tau) & (sgn != 0)
    out = dict(n_live=int(live.sum()), n_clu=0, netclu_mk2=float("nan"),
               netclu_tk10=float("nan"), netclu_med=float("nan"),
               netclu_q1=float("nan"))
    ent_pos, ent_sgn = cluster_entries(pos_ev, sgn, live, k, same_sgn)
    keep = np.isfinite(r_ev[np.searchsorted(pos_ev, ent_pos)])
    ent_pos, ent_sgn = ent_pos[keep], ent_sgn[keep]
    out["n_clu"] = len(ent_pos)
    if len(ent_pos) < MIN_CLU:
        return out
    net = ent_sgn * r_ev[np.searchsorted(pos_ev, ent_pos)] * 1e4
    out["netclu_mk2"] = float(net.mean() - MAKER)
    out["netclu_tk10"] = float(net.mean() - TAKER)
    out["netclu_med"] = float(np.median(net) - MAKER)
    out["netclu_q1"] = float(np.quantile(net, 0.25) - MAKER)
    return out


def tau_pick_stream(pos_ev, p_ev, r_ev, k):
    """min{tau in TAU_GRID: netclu_mk2 >= +10 and n_live >= 200 and
    n_clu >= MIN_CLU} (design section 3.6; floors never relaxed)."""
    for tau in TAU_GRID:
        b = hyst_battery(pos_ev, p_ev, r_ev, float(tau), k)
        if (np.isfinite(b["netclu_mk2"]) and b["netclu_mk2"] >= SEL_NET_MIN
                and b["n_live"] >= SEL_N_MIN):
            return float(tau), b
    return float("nan"), None


# ------------------------------------------------------------------ data
class Dev:
    def __init__(self):
        t0 = time.time()
        self.feat_names, self.close, self.feats = g3.load_dev("v3")
        arr = x10.v3_arr()
        n = len(self.close)
        self.high = np.asarray(arr[:n, 2], dtype=np.float64)
        self.low = np.asarray(arr[:n, 3], dtype=np.float64)
        assert np.array_equal(np.asarray(arr[:n, 4], dtype=np.float64),
                              self.close)
        self.sigma = trailing_sigma(self.close)
        self.r60 = g3.forward_return(self.close, H)
        self._ev = {}
        print(f"[dev] loaded {n} bars x {self.feats.shape[1]} feats "
              f"({time.time()-t0:.0f}s)", flush=True)

    def events(self, theta):
        if theta not in self._ev:
            t0 = time.time()
            self._ev[theta] = cusum_events(self.close, theta)
            print(f"[cusum theta={theta:g}] {int(self._ev[theta].sum())} "
                  f"event bars ({time.time()-t0:.0f}s)", flush=True)
        return self._ev[theta]


def sample_rows(dev, rows, cfg):
    """Training event rows + TB labels + weights for one config."""
    ev = dev.events(cfg["theta"])
    m = ev[rows] & np.isfinite(dev.sigma[rows]) \
        & (rows + T_BAR < len(dev.close))
    rr = rows[m]
    w_tp = np.maximum(cfg["ktp"] * dev.sigma[rr] * np.sqrt(T_BAR), C_THR)
    w_sl = np.maximum(cfg["ksl"] * dev.sigma[rr] * np.sqrt(T_BAR), C_THR)
    y, t_end = tb_labels(rr, w_tp, w_sl, dev.high, dev.low, dev.close)
    w = uniqueness_weights(rr, t_end) if cfg["uw"] else None
    return rr, y, w


def fit_predict(dev, cfg, rows_tr, rows_eval):
    """One C00 fit on the config's event-sampled training rows; deploy
    stream = event bars of rows_eval (train/deploy same-frame, design
    decision D). Returns stream dict + fit seconds."""
    t0 = time.time()
    rr, y, w = sample_rows(dev, rows_tr, cfg)
    clf = HistGradientBoostingClassifier(**g3.HGB_KW)
    clf.fit(dev.feats[rr], y, sample_weight=w)
    ev = dev.events(cfg["theta"])
    pe = rows_eval[ev[rows_eval]]
    p = g3.proba_full(clf, dev.feats[pe])
    r = dev.r60[pe]
    return dict(pos=pe, p=p.astype(np.float32), r=r, clf=clf,
                n_ev_train=len(rr),
                cls_counts=[int((y == c).sum()) for c in (-1, 0, 1)],
                secs=time.time() - t0)


# ------------------------------------------------------------------ smoke
def stage_smoke(dev):
    print("[smoke 1] raw<->v3 alignment + OHLC sanity")
    tr0, _ = g3.fold_rows(0)
    sub = tr0[:: 1000]
    assert np.all(dev.high[sub] >= dev.low[sub])
    assert np.all(dev.high[sub] >= dev.close[sub] - 1e-9)
    assert np.all(dev.low[sub] <= dev.close[sub] + 1e-9)
    print("    OK (close bit-equal asserted at load; H/L envelope holds)")

    print("[smoke 2] degenerate-limit label == frozen 3C h60 (fold0 TRAIN)")
    rows = tr0[tr0 + T_BAR < len(dev.close)]
    big = np.full(len(rows), 1e9)
    y_deg, _ = tb_labels(rows, big, big, dev.high, dev.low, dev.close)
    y_ref = g3.label_3class(dev.r60[rows], C_BPS)
    assert np.array_equal(y_deg, y_ref), "degenerate limit broken"
    print(f"    bit-identical on {len(rows)} rows")

    print("[smoke 3] hand-computed toys (TB / CUSUM / uniqueness)")
    # TB toy: 5 events on a synthetic tape, T=60 with touches inside the
    # first bars; barriers passed as explicit widths (log space).
    n = 400
    close = np.full(n, 100.0)
    high = np.full(n, 100.05)
    low = np.full(n, 99.95)
    logw = np.log(101.0 / 100.0)      # +-1% barriers around 100
    rows = np.array([0, 80, 160, 240, 320])
    # A: TP at t+2 -> +1        B: SL at t+1 -> -1
    high[2] = 101.2
    low[81] = 98.9
    # C: double touch at t+3 -> 0
    high[243], low[243] = 101.5, 98.5
    # D: no touch, r_T = +30bps -> +1   E: no touch, +5bps -> 0
    close[240 + T_BAR] = 100.0         # keep C's expiry irrelevant
    close[320 + T_BAR] = 100.0 * np.exp(30e-4)
    high[320 + T_BAR] = low[320 + T_BAR] = close[320 + T_BAR]
    y, t_end = tb_labels(rows, np.full(5, logw), np.full(5, logw),
                         high, low, close)
    exp_y = np.array([1, -1, 0, 0, 1])   # rows 160/240: E-type / C-type
    # row 160: nothing touched, r_T = 0 -> 0 ; row 240: double touch -> 0
    assert np.array_equal(y, exp_y), (y, exp_y)
    assert t_end[0] == 2 and t_end[1] == 81 and t_end[3] == 243
    assert t_end[2] == 160 + T_BAR and t_end[4] == 320 + T_BAR
    # CUSUM toy: returns (bps) +4 +4 +3 -2 -9 +1, theta=10 -> events {3,5}
    c = 100.0 * np.exp(np.cumsum(
        np.array([0.0, 4e-4, 4e-4, 3e-4, -2e-4, -9e-4, 1e-4])))
    ev = cusum_events(c, 10.0)
    assert list(np.where(ev)[0]) == [3, 5], np.where(ev)[0]
    # uniqueness toy: windows [0,4] and [2,6] -> both ubar = 0.7
    w = uniqueness_weights(np.array([0, 2]), np.array([4, 6]))
    assert np.allclose(w, [0.7, 0.7]), w
    print("    OK (TB 5 cases, CUSUM {3,5}, uniqueness 0.7/0.7)")

    print("[smoke 4] k=1 accounting reproduces round-11 heldout literals")
    arr = x10.v3_arr()
    for f in g3.FOLDS:
        z = x10.load_npz(H, f, need_tail=True)
        pos, p = z["pos_iv"], z["p_iv"]
        r64 = x10.r64_at(arr, pos, H)
        b_t9 = hyst_battery(pos, p, r64, TAU_STAR_TH[f], 1, same_sgn=False)
        assert b_t9["n_clu"] == N_CLU_ANCHOR[f], (f, b_t9["n_clu"])
        assert abs(b_t9["netclu_mk2"] - NET_CLU_ANCHOR[f]) < ANCHOR_TOL, \
            (f, b_t9["netclu_mk2"])
        b_ds = hyst_battery(pos, p, r64, TAU_STAR_TH[f], 1, same_sgn=True)
        d = b_ds["n_clu"] - b_t9["n_clu"]
        assert d >= 0
        print(f"    f{f}: t9-mode n_clu={b_t9['n_clu']} "
              f"netclu={b_t9['netclu_mk2']:+.2f} (literal "
              f"{NET_CLU_ANCHOR[f]:+.2f}) | design same-sgn mode "
              f"n_clu delta +{d}")
    print("[smoke] ALL PASS")


# ---------------------------------------------------------------- stages
def write_rows(path, header, rows, append=False):
    mode = "a" if append and os.path.exists(path) else "w"
    with open(path, mode) as fh:
        if mode == "w":
            fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join(str(v) for v in r) + "\n")


def eval_config_fold(dev, cfg, fold, split):
    """Fit + heldout battery for one (config, fold). split: 'inner' fits
    inner-train and deploys inner-val; caches the stream npz."""
    tr, _ = g3.fold_rows(fold)
    itr, ival = h7.inner_rows(fold)
    st = fit_predict(dev, cfg, itr, ival)
    np.savez_compressed(
        os.path.join(PREDS_HELD, f"{cfg['id']}_f{fold}.npz"),
        pos=st["pos"], p=st["p"], r=st["r"],
        meta=f"label_redesign heldout;cfg={cfg['id']};fold={fold};"
             f"fit=inner-train event rows n={st['n_ev_train']}")
    rows = []
    for k in K_GRID:
        tau, b = tau_pick_stream(st["pos"], st["p"], st["r"], k)
        if b is None:
            rows.append([cfg["id"], fold, k, "nan", st["n_ev_train"],
                         len(st["pos"]), 0, 0, "nan", "nan", "nan", "nan",
                         f"{st['secs']:.1f}"])
            continue
        rows.append([cfg["id"], fold, k, f"{tau:.3f}", st["n_ev_train"],
                     len(st["pos"]), b["n_live"], b["n_clu"],
                     g3._f(b["netclu_mk2"], 2), g3._f(b["netclu_tk10"], 2),
                     g3._f(b["netclu_med"], 2), g3._f(b["netclu_q1"], 2),
                     f"{st['secs']:.1f}"])
    print(f"    [{cfg['id']} f{fold}] n_tr_ev={st['n_ev_train']} "
          f"cls={st['cls_counts']} fit={st['secs']:.0f}s "
          + " ".join(f"k{k}:tau={r[3]} net={r[8]}"
                     for k, r in zip(K_GRID, rows)), flush=True)
    return rows


def stage_a(dev):
    os.makedirs(PREDS_HELD, exist_ok=True)
    cfgs = all_configs()
    print(f"[stageA] {len(cfgs)} configs x fold0 inner ({len(cfgs)} fits)")
    out = os.path.join(OUT_DIR, "results_stageA.tsv")
    first = True
    for cfg in cfgs:
        rows = eval_config_fold(dev, cfg, 0, "inner")
        write_rows(out, STAGEA_COLS, rows, append=not first)
        first = False
    df = pd.read_csv(out, sep="\t")
    best = (df.assign(net=pd.to_numeric(df.netclu_mk2, errors="coerce"))
              .dropna(subset=["net"])
              .sort_values("net", ascending=False)
              .groupby("config", as_index=False).first()
              .sort_values("net", ascending=False))
    print("\n[stageA] config ranking (fold0, best k):")
    for _, r in best.head(10).iterrows():
        print(f"    {r.config:24s} k={int(r.k)} tau={r.tau_star} "
              f"net_clu={r.netclu_mk2} n_clu={int(r.n_clu)}")
    top4 = list(best.head(4).config)
    json.dump(top4, open(os.path.join(OUT_DIR, "stageA_top4.json"), "w"))
    print(f"[stageA] top-4 -> {top4}")


def stage_b(dev):
    top4 = json.load(open(os.path.join(OUT_DIR, "stageA_top4.json")))
    cfgs = [c for c in all_configs() if c["id"] in top4]
    print(f"[stageB] {len(cfgs)} configs x folds 1-3 (12 fits)")
    out = os.path.join(OUT_DIR, "results_heldout.tsv")
    first = True
    for cfg in cfgs:
        for fold in (1, 2, 3):
            rows = eval_config_fold(dev, cfg, fold, "inner")
            write_rows(out, STAGEA_COLS, rows, append=not first)
            first = False
    # champion naming: med4(netclu_mk2 at tau*_f) over (config, k), 4/4
    # folds valid (tau* exists and n_clu >= MIN_CLU enforced upstream)
    dfa = pd.read_csv(os.path.join(OUT_DIR, "results_stageA.tsv"), sep="\t")
    dfb = pd.read_csv(out, sep="\t")
    df = pd.concat([dfa[dfa.config.isin(top4)], dfb], ignore_index=True)
    df["net"] = pd.to_numeric(df.netclu_mk2, errors="coerce")
    best, best_med = None, -np.inf
    for (c, k), g in df.groupby(["config", "k"]):
        if len(g) != 4 or g.net.isna().any():
            continue
        med = float(g.net.median())
        if med > best_med:
            best_med = med
            best = dict(config=c, k=int(k),
                        tau={int(r.fold): float(r.tau_star)
                             for _, r in g.iterrows()},
                        heldout_netclu={int(r.fold): float(r.net)
                                        for _, r in g.iterrows()},
                        med4=med)
    if best is None:
        print("[stageB] NO (config, k) valid on 4/4 folds -> heldout NoGo")
        json.dump({"champion": None},
                  open(os.path.join(OUT_DIR, "champion.json"), "w"))
        return
    json.dump(best, open(os.path.join(OUT_DIR, "champion.json"), "w"),
              indent=1)
    print(f"[stageB] CHAMPION {best['config']} k={best['k']} "
          f"med4={best['med4']:+.2f} tau={best['tau']}")


def stage_champion(dev):
    ch = json.load(open(os.path.join(OUT_DIR, "champion.json")))
    assert ch.get("config"), "no champion named"
    cfg = next(c for c in all_configs() if c["id"] == ch["config"])
    kk = ch["k"]
    os.makedirs(PREDS_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "results_test.tsv")
    cols = ["config", "k", "fold", "face", "tau", "point", "n_live",
            "n_clu", "netclu_mk2", "netclu_tk10", "netclu_med",
            "netclu_q1"]
    rows = []
    for fold in g3.FOLDS:
        tr, te = g3.fold_rows(fold)
        st = fit_predict(dev, cfg, tr, te)          # test face (4 fits)
        ev = dev.events(cfg["theta"])
        tail = tr[-t9.TAIL_LEN:]                    # insample face bars
        pe_tail = tail[ev[tail]]
        p_tail = g3.proba_full(st["clf"], dev.feats[pe_tail])
        r_tail = dev.r60[pe_tail]
        np.savez_compressed(
            os.path.join(PREDS_DIR, f"lr_{cfg['id']}_h60_f{fold}.npz"),
            pos=st["pos"], p=st["p"], r=st["r"],
            pos_tr=pe_tail, p_tr=p_tail.astype(np.float32), r_tr=r_tail,
            meta=f"label_redesign champion;cfg={cfg['id']};k={kk};"
                 f"fold={fold};p/pos/r=test face, p_tr=insample "
                 f"train-tail face (bias arm);design FROZEN 2026-07-27")
        tau_f = float(ch["tau"][str(fold)])
        gi = list(TAU_GRID).index(round(tau_f, 3))
        points = [("star", tau_f, "test")]
        if gi > 0:
            points.append(("lo", float(TAU_GRID[gi - 1]), "test"))
        if gi < len(TAU_GRID) - 1:
            points.append(("hi", float(TAU_GRID[gi + 1]), "test"))
        points.append(("star", tau_f, "insample"))
        for name, tau, face in points:
            if face == "test":
                b = hyst_battery(st["pos"], st["p"], st["r"], tau, kk)
            else:
                b = hyst_battery(pe_tail, p_tail, r_tail, tau, kk)
            rows.append([cfg["id"], kk, fold, face, f"{tau:.3f}", name,
                         b["n_live"], b["n_clu"],
                         g3._f(b["netclu_mk2"], 2),
                         g3._f(b["netclu_tk10"], 2),
                         g3._f(b["netclu_med"], 2),
                         g3._f(b["netclu_q1"], 2)])
        print(f"    [champion f{fold}] fit={st['secs']:.0f}s "
              f"test star netclu_mk2: {rows[-len(points)][8]}", flush=True)
    write_rows(out, cols, rows)
    df = pd.DataFrame(rows, columns=cols)
    star = df[(df.point == "star") & (df.face == "test")]
    q1 = pd.to_numeric(star.netclu_q1, errors="coerce")
    mk2 = pd.to_numeric(star.netclu_mk2, errors="coerce")
    tk10 = pd.to_numeric(star.netclu_tk10, errors="coerce")
    nclu = pd.to_numeric(star.n_clu, errors="coerce")
    ok3 = bool((nclu >= MIN_CLU).all())
    print(f"\n[champion test] netclu_mk2 per fold: "
          f"{[g3._f(v,2) for v in mk2]}  med4={g3._f(mk2.median(),2)}")
    print(f"    R1-a(1) Q1_4>0: min {g3._f(q1.min(),2)} -> "
          f"{'PASS' if q1.min() > 0 else 'FAIL'}")
    print(f"    R1-a(2) tk10 med4>0: {g3._f(tk10.median(),2)} -> "
          f"{'PASS' if tk10.median() > 0 else 'FAIL'}")
    print(f"    R1-a(3) n_clu>=50 4/4: {list(star.n_clu)} -> "
          f"{'PASS' if ok3 else 'FAIL'}")


def stage_bridge(dev):
    """Zero-fit descriptive bridge readout (design section 7): on the
    heldout face, how does the champion's label family re-classify the
    R-TH01 entry population? type-(a) proxy = SL-first against the TH
    side (killed at the label layer), type-(b) proxy = TP-first with it."""
    ch = json.load(open(os.path.join(OUT_DIR, "champion.json")))
    cfg = next(c for c in all_configs() if c["id"] == ch["config"])
    print(f"[bridge] champion label {cfg['id']} applied to R-TH01 "
          "heldout clusters (t9 mode, k=1, tau*_TH literal)")
    arr = x10.v3_arr()
    rows = []
    for f in g3.FOLDS:
        z = x10.load_npz(H, f, need_tail=True)
        pos, p = z["pos_iv"], z["p_iv"]
        _, sgn, p_side = x10.coord_streams(p)
        live = (p_side >= TAU_STAR_TH[f]) & (sgn != 0)
        ent, es = cluster_entries(pos, sgn, live, 1, same_sgn=False)
        m = np.isfinite(dev.sigma[ent]) & (ent + T_BAR < len(dev.close))
        ent, es = ent[m], es[m]
        w_tp = np.maximum(cfg["ktp"] * dev.sigma[ent] * np.sqrt(T_BAR),
                          C_THR)
        w_sl = np.maximum(cfg["ksl"] * dev.sigma[ent] * np.sqrt(T_BAR),
                          C_THR)
        y, _ = tb_labels(ent, w_tp, w_sl, dev.high, dev.low, dev.close)
        fa = float((y == -es).mean())      # SL-first vs TH side (type a)
        fb = float((y == es).mean())       # TP-first with TH side (type b)
        f0_ = float((y == 0).mean())
        rows.append([f, len(ent), g3._f(fa), g3._f(fb), g3._f(f0_)])
        print(f"    f{f}: n_clu={len(ent)} SL-first(vs side)={fa:.3f} "
              f"TP-first(with side)={fb:.3f} zero={f0_:.3f}")
    write_rows(os.path.join(OUT_DIR, "results_bridge.tsv"),
               ["fold", "n_clu", "frac_sl_first", "frac_tp_first",
                "frac_zero"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "stagea", "stageb", "champion", "bridge"])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = Dev()
    if args.stage == "smoke":
        stage_smoke(dev)
    elif args.stage == "stagea":
        stage_a(dev)
    elif args.stage == "stageb":
        stage_b(dev)
    elif args.stage == "champion":
        stage_champion(dev)
    else:
        stage_bridge(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
