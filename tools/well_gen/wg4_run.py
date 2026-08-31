"""well_gen4 — 「新 label／新目標框架」象限：A meta-label→W2 / B crypto9 4H CS rank / C 事件條件化 label
（spec: autoresearch/well_gen4/PROMPT_well_gen4.md，P-WG4-1..5 凍結）。

窗口紀律：全讀數 dev < 2024-12-11、零 frozen 接觸。
Cell A 會計 = W2 口徑（日報酬、crypto 2bps/equity 10bps、√252）；樣本 date ≤ DEV_END−21d
（避免 fwd_radj label 尾端跨越凍結邊界）。
Cell B/C 會計 = wg2 4H 段口徑（24h 段=6 bars、maker 2bps/taker 7bps、√365）。

執行：uv run python tools/well_gen/wg4_run.py
輸出：autoresearch/well_gen4/reports/wg4_{a,b,c}.tsv + console
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.alloc_a1_supervised import sharpe as sharpe252  # noqa: E402
from tools.universal_probe.alloc_b1_supervised import (  # noqa: E402
    portfolio_from_weights, softmax_weights)
from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

REP = ROOT / "autoresearch" / "well_gen4" / "reports"
PKL = ROOT / "autoresearch" / "cross_asset_alloc" / "_a1_samples_v3.pkl"
DEV_END = pd.Timestamp("2024-12-11")
RNG = np.random.default_rng(20260831)
N_NULL = 20
MAKER, TAKER = 2.0 / 1e4, 7.0 / 1e4
H, L24, L168 = 6, 6, 42          # 24h 段 / 短反轉 lookback / 168h 動量 lookback（4H bars）
SEG_PER_YEAR = 365.0
W2_W, W2_V, W2_TAU = 48, 6, 1.5  # W2 champion 協定（不掃描）
META_START, META_STEP = 36, 6
META_FEATS = ["score_std", "score_iqr", "mean_absz", "breadth", "trail6", "eq_vol20"]


def sharpe(x, bpy=SEG_PER_YEAR) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(bpy)) if len(x) > 2 and sd > 1e-12 else np.nan


# ───────────────────────── Cell A：meta-label → W2 ─────────────────────────
def run_a():
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor)
    with open(PKL, "rb") as f:
        d = pickle.load(f)
    samples, feat_cols = d["samples"], d["feat_cols"]
    close, ret, is_crypto = d["close"], d["ret"], d["is_crypto"]
    feats = feat_cols + ["rank_mom", "rank_absmom", "rank_vol"]
    s = samples[samples.fwd_radj.notna()].copy()
    s = s[s.date <= DEV_END - pd.Timedelta(days=21)]     # label 尾端不跨凍結邊界
    reb_dates = sorted(s.date.unique())

    # W2 champion walk-forward 重放（W=48/V=6，GBDT 同參數）
    oos = []                                              # [(t, DataFrame with score)]
    i = W2_W
    while i + W2_V <= len(reb_dates):
        tr_d, va_d = reb_dates[i - W2_W:i], reb_dates[i:i + W2_V]
        tr, va = s[s.date.isin(tr_d)], s[s.date.isin(va_d)]
        if len(tr) >= 50 and len(va) >= 10:
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                              min_samples_leaf=40, l2_regularization=1.0,
                                              random_state=0)
            m.fit(tr[feats], tr.fwd_radj)
            va = va.assign(score=m.predict(va[feats]))
            for t in sorted(va.date.unique()):
                oos.append((pd.Timestamp(t), va[va.date == t]))
        i += W2_V
    rebs = [t for t, _ in oos]
    lo, hi = rebs[0] + pd.Timedelta(days=1), DEV_END - pd.Timedelta(days=1)

    def make_wdicts(abstain: set):
        wt, we = {}, {}
        for t, g in oos:
            sc = g.score.to_numpy()
            z = (sc - sc.mean()) / (sc.std() + 1e-9) if len(sc) > 1 else np.zeros(len(sc))
            w_tilt = softmax_weights(z, W2_TAU)
            w_eq = np.full(len(g), 1.0 / len(g))
            wt[t] = list(zip(g.sym, g.dir, w_eq if t in abstain else w_tilt))
            we[t] = list(zip(g.sym, g.dir, w_eq))
        return wt, we

    wd_plain, wd_eq = make_wdicts(set())
    ser_plain = portfolio_from_weights(wd_plain, close, ret, is_crypto, lo, hi)
    ser_eq = portfolio_from_weights(wd_eq, close, ret, is_crypto, lo, hi)

    def block_sum(ser, t0, t1):
        return float(ser[(ser.index > t0) & (ser.index <= t1)].sum())

    # per-rebalance Δr（tilt − equal）＝ meta-label 原料
    bounds = rebs + [hi]
    delta_r = {t: block_sum(ser_plain, t, bounds[k + 1]) - block_sum(ser_eq, t, bounds[k + 1])
               for k, t in enumerate(rebs)}

    # meta-features（t 時點可得，6 個，不掃描）
    rows = []
    for k, (t, g) in enumerate(oos):
        sc = g.score.to_numpy()
        z = (sc - sc.mean()) / (sc.std() + 1e-9) if len(sc) > 1 else np.zeros(len(sc))
        past6 = [delta_r[rebs[j]] for j in range(max(0, k - 6), k - 1)]  # lag1：排除進行中 block
        evol = ser_eq[(ser_eq.index <= t)].tail(20)
        rows.append({"t": t, "score_std": float(sc.std()), "score_iqr": float(np.subtract(*np.percentile(sc, [75, 25]))),
                     "mean_absz": float(np.abs(z).mean()), "breadth": float((g.dir > 0).mean()),
                     "trail6": float(np.mean(past6)) if past6 else np.nan,
                     "eq_vol20": float(evol.std()) if len(evol) >= 10 else np.nan,
                     "y": int(delta_r[t] > 0)})
    meta = pd.DataFrame(rows)

    # meta 二階 walk-forward：train [0,i) → predict [i,i+6)；p(win) 底部 20%（train 分位）棄權
    abstain = set()
    i = META_START
    while i < len(meta):
        tr, va = meta.iloc[:i], meta.iloc[i:i + META_STEP]
        if tr.y.nunique() > 1:
            mc = HistGradientBoostingClassifier(max_depth=2, max_iter=100, learning_rate=0.05,
                                                min_samples_leaf=8, l2_regularization=1.0,
                                                random_state=0)
            mc.fit(tr[META_FEATS], tr.y)
            thr = float(np.quantile(mc.predict_proba(tr[META_FEATS])[:, 1], 0.20))
            p_va = mc.predict_proba(va[META_FEATS])[:, 1]
            abstain |= {va.t.iloc[j] for j in range(len(va)) if p_va[j] < thr}
        i += META_STEP
    eval_rebs = [t for t in rebs if t >= rebs[META_START]]
    eval_lo = rebs[META_START] + pd.Timedelta(days=1)

    def eval_sharpe(abst: set) -> float:
        wt, _ = make_wdicts(abst)
        ser = portfolio_from_weights(wt, close, ret, is_crypto, lo, hi)
        return sharpe252(ser[ser.index >= eval_lo])

    s_plain = eval_sharpe(set())
    s_gated = eval_sharpe(abstain)
    d_pool = s_gated - s_plain
    n_abst = len(abstain & set(eval_rebs))
    nulls = []
    for _ in range(N_NULL):
        pick = set(RNG.choice(len(eval_rebs), size=n_abst, replace=False)) if n_abst else set()
        nulls.append(eval_sharpe({eval_rebs[j] for j in pick}) - s_plain)
    p95 = float(np.quantile(nulls, 0.95))

    # 年折 Δ（gated − plain，同 eval span）
    wt_g, _ = make_wdicts(abstain)
    ser_g = portfolio_from_weights(wt_g, close, ret, is_crypto, lo, hi)
    yr_rows, wins, nfold = [], 0, 0
    for yr, seg in ser_plain[ser_plain.index >= eval_lo].groupby(ser_plain[ser_plain.index >= eval_lo].index.year):
        if len(seg) < 60:
            continue
        dy = sharpe252(ser_g.loc[seg.index]) - sharpe252(seg)
        yr_rows.append({"fold": str(yr), "delta_sharpe": round(dy, 3)})
        nfold += 1
        wins += int(dy > 0)
    gate = bool(d_pool > p95 and wins * 2 > nfold)
    out = pd.DataFrame(yr_rows + [
        {"fold": "POOLED", "delta_sharpe": round(d_pool, 3)},
        {"fold": f"plain={s_plain:.3f} gated={s_gated:.3f} abstain={n_abst}/{len(eval_rebs)}",
         "delta_sharpe": np.nan},
        {"fold": f"GATE_A(d>{p95:+.3f} & wins{wins}/{nfold})",
         "delta_sharpe": "PASS" if gate else "FAIL"}])
    out.to_csv(REP / "wg4_a.tsv", sep="\t", index=False)
    print("[Cell A meta-label→W2]")
    print(f"  eval span {eval_rebs[0].date()} → {hi.date()}，rebalances={len(eval_rebs)}，棄權 {n_abst}")
    print(out.to_string(index=False))
    print(f"  -> G-A {'PASS' if gate else 'FAIL'} (Δ={d_pool:+.3f} null_p95={p95:+.3f})")
    return gate


# ───────────────────────── Cell B：crypto9 4H CS rank ─────────────────────────
def _cs_ic(P: np.ndarray, F: np.ndarray) -> float:
    """per-timestamp Spearman（axis=1，n=9）之 pooled mean。"""
    rp = rankdata(P, axis=1)
    rf = rankdata(F, axis=1)
    rp = rp - rp.mean(axis=1, keepdims=True)
    rf = rf - rf.mean(axis=1, keepdims=True)
    num = (rp * rf).sum(axis=1)
    den = np.sqrt((rp ** 2).sum(axis=1) * (rf ** 2).sum(axis=1))
    ok = den > 1e-12
    return float((num[ok] / den[ok]).mean())


def _cs_econ(P: np.ndarray, SF: np.ndarray, cost: float):
    """top3-bottom3 dollar-neutral（±1/6），24h rebalance，實算換手。"""
    r = rankdata(P, axis=1)
    wgt = np.where(r >= 7, 1.0 / 6, np.where(r <= 3, -1.0 / 6, 0.0))
    gross = (wgt * SF).sum(axis=1)
    prev = np.vstack([np.zeros((1, wgt.shape[1])), wgt[:-1]])
    turn = np.abs(wgt - prev).sum(axis=1)
    return gross - turn * cost, float(turn.mean())


def run_b():
    closes = {sym: load_close(sym, "4hour") for sym in UNIVERSE9}
    df = pd.concat(closes, axis=1).dropna()
    df = df[df.index < DEV_END]
    logc = np.log(df)
    r24 = logc.diff(L24)
    r168 = logc.diff(L168)
    fwd = logc.shift(-H) - logc
    grid = np.arange(L168, len(df) - H, H)
    ts = df.index[grid]
    F = fwd.to_numpy()[grid]
    SF = (df.shift(-H) / df - 1.0).to_numpy()[grid]
    preds = {"REV": -r24.to_numpy()[grid], "MOM": r168.to_numpy()[grid]}
    preds["MIX"] = (rankdata(preds["REV"], axis=1) + rankdata(preds["MOM"], axis=1)) / 2.0

    def null_preds(P):
        offs = RNG.integers(30, P.shape[0] - 30, size=P.shape[1])
        return np.column_stack([np.roll(P[:, j], int(offs[j])) for j in range(P.shape[1])])

    rows = []
    any_stat = any_econ = False
    for name, P in preds.items():
        ic = _cs_ic(P, F)
        net_mk, turn = _cs_econ(P, SF, MAKER)
        net_tk, _ = _cs_econ(P, SF, TAKER)
        n_ic, n_sh = [], []
        for _ in range(N_NULL):
            Pn = null_preds(P)
            n_ic.append(abs(_cs_ic(Pn, F)))
            n_sh.append(sharpe(_cs_econ(Pn, SF, MAKER)[0]))
        ic_p95, sh_p95 = float(np.quantile(n_ic, 0.95)), float(np.quantile(n_sh, 0.95))
        s_mk, s_tk = sharpe(net_mk), sharpe(net_tk)
        g_stat = bool(abs(ic) > ic_p95)
        g_econ = bool(s_mk > 0 and s_mk > sh_p95)
        any_stat |= g_stat
        any_econ |= g_econ
        rows.append({"arm": name, "pooled_cs_ic": round(ic, 4), "ic_null_p95": round(ic_p95, 4),
                     "gate_stat": "PASS" if g_stat else "fail",
                     "sharpe_maker": round(s_mk, 3), "sharpe_taker": round(s_tk, 3),
                     "ann_maker_pct": round(float(np.nanmean(net_mk)) * SEG_PER_YEAR * 100, 1),
                     "turnover_per_seg": round(turn, 3), "sharpe_null_p95": round(sh_p95, 3),
                     "gate_econ": "PASS" if g_econ else "fail"})
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wg4_b.tsv", sep="\t", index=False)
    print(f"\n[Cell B crypto9 4H CS rank]  共同窗 {ts[0].date()} → {ts[-1].date()}，段數={len(grid)}")
    print(out.to_string(index=False))
    print(f"  -> G-B-stat {'PASS' if any_stat else 'FAIL'} / G-B-econ {'PASS' if any_econ else 'FAIL'}")
    return any_stat, any_econ


# ───────────────────────── Cell C：事件條件化 direction label ─────────────────────────
def run_c():
    btc = load_close("BTCUSDT", "4hour");  btc = btc[btc.index < DEV_END]
    eth = load_close("ETHUSDT", "4hour");  eth = eth[eth.index < DEV_END]
    rb, re_ = np.log(btc).diff(), np.log(eth).diff()
    sig_b = rb.ewm(span=180, min_periods=60).std()
    event_b = (rb.abs() > 1.5 * sig_b)
    frames = []
    for sym in [x for x in UNIVERSE9 if x != "BTCUSDT"]:
        c = load_close(sym, "4hour");  c = c[c.index < DEV_END]
        r1 = np.log(c).diff()
        d = pd.DataFrame({
            "label": np.log(c).shift(-H) - np.log(c), "sym": sym,
            "btc_lag1": rb.reindex(c.index), "eth_lag1": re_.reindex(c.index),
            "own_lag1": r1, "own_mom168": np.log(c) - np.log(c).shift(L168),
            "sigma_alt": r1.ewm(span=180, min_periods=60).std(),
            "event": event_b.reindex(c.index).fillna(False),
        })
        frames.append(d.iloc[::H].dropna(subset=["label", "btc_lag1", "eth_lag1",
                                                 "own_lag1", "own_mom168", "sigma_alt"]))
    pool = pd.concat(frames)
    ev = pool[pool.event]
    ev_ts = pd.Index(ev.index.unique())
    all_ts = pd.Index(pool.index.unique())
    print(f"\n[Cell C 事件條件化]  pooled n={len(pool)}，event n={len(ev)}"
          f"（占比 {len(ev)/len(pool)*100:.1f}%，事件時戳 {len(ev_ts)}/{len(all_ts)}）")

    feats = ["btc_lag1", "eth_lag1", "own_lag1", "own_mom168"]
    # null：size-matched 隨機「時戳子母體」×20（保留橫斷面聚簇，控制估計噪音）
    null_ic = {k: [] for k in feats}
    for _ in range(N_NULL):
        pick = pd.Index(RNG.choice(all_ts, size=len(ev_ts), replace=False))
        sub = pool[pool.index.isin(pick)]
        for k in feats:
            null_ic[k].append(abs(float(spearmanr(sub[k], sub.label).statistic)))
    rows, any_pass = [], False
    for k in feats:
        ic_f = float(spearmanr(pool[k], pool.label).statistic)
        ic_e = float(spearmanr(ev[k], ev.label).statistic)
        p95 = float(np.quantile(null_ic[k], 0.95))
        g = bool(abs(ic_e) > p95 and abs(ic_e) > 2 * abs(ic_f))
        any_pass |= g
        rows.append({"feature": k, "ic_full": round(ic_f, 4), "ic_event": round(ic_e, 4),
                     "null_p95_sizematched": round(p95, 4),
                     "ratio_e_over_f": round(abs(ic_e) / max(abs(ic_f), 1e-9), 2),
                     "gate": "PASS" if g else "fail"})
    # supplementary：幅度面（|fwd| label，必配 EWMA-σ partial；不 gating，L-WG3-03 合規）
    for scope, dd in [("full", pool), ("event", ev)]:
        alab = dd.label.abs()
        rs = rankdata(dd.sigma_alt)
        ra = rankdata(alab)
        resid = ra - np.polyval(np.polyfit(rs, ra, 1), rs)
        for k in ["btc_lag1", "own_lag1"]:
            rows.append({"feature": f"SUPP_mag_{k}_{scope}",
                         "ic_full": round(float(spearmanr(dd[k].abs(), alab).statistic), 4),
                         "ic_event": round(float(spearmanr(rankdata(dd[k].abs()), resid).statistic), 4),
                         "null_p95_sizematched": np.nan, "ratio_e_over_f": np.nan,
                         "gate": "supp(ic_full=raw|r|IC, ic_event=σ-partial)"})
        rows.append({"feature": f"SUPP_mag_QVcontrol_{scope}",
                     "ic_full": round(float(spearmanr(dd.sigma_alt, alab).statistic), 4),
                     "ic_event": np.nan, "null_p95_sizematched": np.nan,
                     "ratio_e_over_f": np.nan, "gate": "supp(σ 自身=支配對照)"})
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wg4_c.tsv", sep="\t", index=False)
    print(out.to_string(index=False))
    print(f"  -> G-C {'PASS' if any_pass else 'FAIL'}")
    return any_pass


def main():
    REP.mkdir(parents=True, exist_ok=True)
    ga = run_a()
    gb_stat, gb_econ = run_b()
    gc = run_c()
    print(f"\n=== well_gen4: G-A={'PASS' if ga else 'FAIL'} "
          f"G-B-stat={'PASS' if gb_stat else 'FAIL'} G-B-econ={'PASS' if gb_econ else 'FAIL'} "
          f"G-C={'PASS' if gc else 'FAIL'} ===")


if __name__ == "__main__":
    main()
