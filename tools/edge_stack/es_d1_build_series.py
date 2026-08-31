"""edge_stack D1 — 三口井 OOS 日報酬序列重建 + 對帳（spec: autoresearch/edge_stack/PROMPT_edge_stack.md §0-1）。

三口井（凍結參數逐字重放，零新選擇）：
  W1 crypto_universal : rule TSMOM 4H, sig=sign(r_168h), rebalance 24h, vol-sizing overlay,
                        等權 universe9, maker 2bps —— 逐字複用 tools/universal_probe/final_oos.build()。
                        OOS = 2024-12-11 → 2026-06-11。對帳基準（uni_007）：ann +12.59% / Sharpe 0.219。
  W2 cross_asset_alloc: seqwin_tilt tf=1（= snapshot 冠軍）, w∝softmax(z/τ=1.5), W=48/V=6,
                        方向固定 TSMOM，成本 crypto 2bps/equity 10bps —— 逐字複用
                        tools/universal_probe/alloc_b1_seqwin.run_frozen 的路徑（tf=1）。
                        frozen test span 2024-01-11 → 2026-04-09。對帳基準（cae_alloc_016）：
                        Sharpe +0.646 / ann +24.2%。
  W3 R-CT01           : calib_pi0.5107 maker-chain —— 不重跑 tape；直接消費既有
                        autoresearch/btcusdt_1min_calib_tape/results_e3_m1m4.tsv 的逐 event
                        net_chain（bps，maker-chain 2/6bps 會計，NaN = 進場未成交排除）。
                        對帳基準（closure）：per-fold chain_med [+14.369,+3.805,+6.668,+9.980] /
                        chain_mean [+6.242,-2.112,+18.140,+4.528] / n_ev [2308,6684,117,289]。
                        日聚合主口徑 = 每 event 等名目 1 單位，日報酬 = Σ net_chain / 1e4。

對帳紀律（spec §0）：重建 Sharpe/ann 與 closure 記載誤差 <10% 才進入相關性分析；
對不上 → 剔出該井（spec §4），不改參數硬湊。

輸出：
  autoresearch/edge_stack/reports/es_d1_series_{w1,w2,w3}.tsv   (date, ret)
  autoresearch/edge_stack/reports/es_d1_freq.tsv                頻率帳
  autoresearch/edge_stack/reports/_es_d1_recon.tsv              對帳表（供 read.md 引用）
  autoresearch/edge_stack/reports/_es_d1_w1_dev_daily.tsv       (supplementary) W1 dev 窗
                                                                （2018-2021，in-sample）日序列，
                                                                僅供 W1×W3 補充重疊讀數，不入主裁決。
執行：uv run python tools/edge_stack/es_d1_build_series.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe import final_oos as fo                      # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9                 # noqa: E402
from tools.universal_probe.alloc_a1_features import build_feature_panels  # noqa: E402
from tools.universal_probe import alloc_b1_seqwin as sw                # noqa: E402

REP = ROOT / "autoresearch" / "edge_stack" / "reports"
E3_M1M4 = ROOT / "autoresearch" / "btcusdt_1min_calib_tape" / "results_e3_m1m4.tsv"

# 對帳基準（closure 記載，literal）
W1_ANN, W1_SHARPE = 12.59, 0.219
W2_ANN, W2_SHARPE = 24.2, 0.646
W3_CHAIN_MED = [14.369, 3.805, 6.668, 9.980]
W3_CHAIN_MEAN = [6.242, -2.112, 18.140, 4.528]
W3_N_EV = [2308, 6684, 117, 289]

recon_rows = []


def _recon(well, metric, rebuilt, recorded, tol_pct=10.0):
    if recorded == 0:
        err = abs(rebuilt - recorded)
        ok = err < 1e-9
    else:
        err = abs(rebuilt - recorded) / abs(recorded) * 100
        ok = err < tol_pct
    recon_rows.append({"well": well, "metric": metric, "rebuilt": round(rebuilt, 4),
                       "recorded": recorded, "err_pct": round(err, 3), "pass": bool(ok)})
    print(f"  [{well}] {metric:16s} rebuilt={rebuilt:+.4f} recorded={recorded:+.4f} "
          f"err={err:.2f}% {'PASS' if ok else 'FAIL'}")
    return ok


# ───────────────────────── W1 ─────────────────────────
def build_w1():
    print("=== W1 crypto_universal — final_oos.build() 逐字重放 ===")
    G, T = {}, {}
    for s in UNIVERSE9:
        g, t = fo.build(s)
        G[s], T[s] = g, t
    gp_all = pd.DataFrame(G).mean(axis=1, skipna=True).dropna()
    tp_all = pd.DataFrame(T).mean(axis=1, skipna=True).reindex(gp_all.index)
    net_all = gp_all - tp_all * fo.MAKER

    m = net_all.index >= fo.OOS_START
    net = net_all[m]
    sd = net.std()
    ann = float(net.mean() * fo.BARS_PER_YEAR * 100)
    shp = float(net.mean() / sd * np.sqrt(fo.BARS_PER_YEAR))
    ok = _recon("W1", "ann_pct", ann, W1_ANN) & _recon("W1", "sharpe", shp, W1_SHARPE)

    daily = net.groupby(net.index.normalize()).sum()
    daily.index.name = "date"

    # supplementary: dev 窗（<OOS_START，in-sample）日序列，僅供 W1×W3 補充重疊
    dev = net_all[net_all.index < fo.OOS_START]
    dev_daily = dev.groupby(dev.index.normalize()).sum()
    dev_daily.index.name = "date"

    # 頻率帳：per-symbol rebalance target（重放 build 內部邏輯取 target 序列）
    n_signflip, n_reb5, n_reb_days = 0, 0, 0
    week_span = None
    from tools.universal_probe.tsmom_scan import load_close
    for s in UNIVERSE9:
        # 直接重放 final_oos.build 的 target 計算（同碼路徑、只取 target）
        cs = load_close(s, "4hour")
        arr = cs.to_numpy()
        r1 = pd.Series(np.log(arr)).diff()
        sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
        sigma_star = float(np.nanmedian(sigma[np.asarray(cs.index < fo.OOS_START)]))
        reb = np.arange(fo.L_BARS, len(arr), fo.H_BARS)
        sig = np.sign(arr[reb] - arr[reb - fo.L_BARS])
        size = np.clip(sigma_star / np.where(sigma[reb] > 0, sigma[reb], np.nan), 0.25, 1.5)
        target = sig * np.nan_to_num(size, nan=1.0)
        reb_ts = cs.index[reb]
        oos_m = np.asarray(reb_ts >= fo.OOS_START)
        tgt = target[oos_m]
        prev = np.concatenate([[0.0], tgt[:-1]])
        n_signflip += int((np.sign(tgt) != np.sign(prev)).sum())
        n_reb5 += int((np.abs(tgt - prev) > 0.05).sum())
        n_reb_days = max(n_reb_days, int(oos_m.sum()))
        ts = reb_ts[oos_m]
        week_span = (ts[-1] - ts[0]).days / 7.0
    freq = {"w1_signflips_per_week": n_signflip / week_span,
            "w1_rebal_gt5pct_per_week": n_reb5 / week_span,
            "w1_rebalance_events_per_week": n_reb_days * 1.0 / week_span}
    return daily, dev_daily, ok, freq


# ───────────────────────── W2 ─────────────────────────
def build_w2():
    print("\n=== W2 cross_asset_alloc — seqwin frozen tf=1 逐字重放 ===")
    import pickle
    with open(ROOT / "autoresearch" / "cross_asset_alloc" / "_a1_samples_v3.pkl", "rb") as f:
        d = pickle.load(f)
    samples, feat_cols = d["samples"], d["feat_cols"]
    close, ret, is_crypto = d["close"], d["ret"], d["is_crypto"]
    meta = samples[samples.fwd_radj.notna()].copy()
    print(f"building v3 feature panels for {len(close.columns)} symbols ...")
    panels, panel_feat_cols = build_feature_panels("v3", close.index)
    feat_cols = [c for c in feat_cols if c in panel_feat_cols]

    tf = 1
    df, feats = sw.build_seqwin_df(meta, panels, feat_cols, close.index, tf)
    reb_dates = sorted(df.date.unique())
    start = next(i for i, t in enumerate(reb_dates) if pd.Timestamp(t) >= sw.TEST_START)
    folds = sw._fit_folds(df, feats, reb_dates, sw.W, sw.V, start_idx=start)
    lo = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
    hi = pd.Timestamp(folds[-1][0][-1])
    tilt = sw._series(folds, lambda g: sw._tilt_fn(g, sw.TAU), close, ret, is_crypto, lo, hi)
    m = sw.full_metrics(tilt)
    print(f"  span {lo.date()} → {hi.date()}")
    ok = _recon("W2", "ann_pct", m["ann"], W2_ANN) & _recon("W2", "sharpe", m["sharpe"], W2_SHARPE)

    daily = tilt.dropna()
    daily.index.name = "date"

    # 頻率帳：rebalance 事件 + 每次 rebalance 觸及的 symbol 腿數
    test_rebs = sorted({t for va_d, _ in folds for t in va_d})
    n_legs = 0
    prev_w: dict = {}
    for va_d, va in folds:
        for t in sorted(va.date.unique()):
            g = va[va.date == t]
            legs = dict(zip(g.sym, g.dir))
            # 腿數 = 本次 rebalance 持倉標的數（每檔權重皆變動 → 每檔一單）
            n_legs += len(legs)
            prev_w = legs
    span_weeks = (pd.Timestamp(test_rebs[-1]) - pd.Timestamp(test_rebs[0])).days / 7.0
    freq = {"w2_rebalance_events_per_week": len(test_rebs) / span_weeks,
            "w2_orders_per_week": n_legs / span_weeks,
            "w2_rebalance_interval_days": (pd.Timestamp(test_rebs[-1]) - pd.Timestamp(test_rebs[0])).days / max(len(test_rebs) - 1, 1)}
    return daily, ok, freq


# ───────────────────────── W3 ─────────────────────────
def build_w3():
    print("\n=== W3 R-CT01 — results_e3_m1m4.tsv 逐 event net_chain 聚合 ===")
    ev = pd.read_csv(E3_M1M4, sep="\t")
    ev = ev[ev["set"] == "E3"].copy()
    ev["net_chain"] = pd.to_numeric(ev["net_chain"], errors="coerce")
    ok = True
    for k in range(4):
        g = ev[ev["fold"] == k]
        ch = g["net_chain"].dropna()
        ok &= _recon("W3", f"f{k}_n_ev", float(len(g)), float(W3_N_EV[k]), tol_pct=0.01)
        ok &= _recon("W3", f"f{k}_chain_med", float(ch.median()), W3_CHAIN_MED[k])
        ok &= _recon("W3", f"f{k}_chain_mean", float(ch.mean()), W3_CHAIN_MEAN[k])
    ev["date"] = pd.to_datetime(ev["date"])
    filled = ev.dropna(subset=["net_chain"])
    # 主口徑：每 event 等名目 1 單位 → 日報酬 = Σ net_chain(bps)/1e4
    daily_sum = filled.groupby("date")["net_chain"].sum() / 1e4
    daily_mean = filled.groupby("date")["net_chain"].mean() / 1e4
    daily_sum.index.name = "date"

    # 頻率帳：events / fold-span 週數
    spans = filled.groupby("fold")["date"].agg(["min", "max"])
    weeks = float(((spans["max"] - spans["min"]).dt.days + 1).sum()) / 7.0
    freq = {"w3_events_per_week": len(ev) / weeks,
            "w3_filled_events_per_week": len(filled) / weeks,
            "w3_event_days_per_week": filled["date"].nunique() / weeks,
            "w3_tape_weeks_total": weeks}
    print(f"  events={len(ev)} filled={len(filled)} event_days={filled['date'].nunique()} "
          f"fold-span weeks={weeks:.1f}")
    # sensitivity：mean 口徑 daily 序列統計（僅記錄）
    print(f"  daily(sum) mean={daily_sum.mean()*1e4:+.1f}bps sd={daily_sum.std()*1e4:.1f}bps; "
          f"daily(mean-of-events) mean={daily_mean.mean()*1e4:+.1f}bps")
    return daily_sum, daily_mean, ok, freq


def main():
    REP.mkdir(parents=True, exist_ok=True)
    w1, w1_dev, ok1, f1 = build_w1()
    w2, ok2, f2 = build_w2()
    w3, w3_mean, ok3, f3 = build_w3()

    for name, s in [("w1", w1), ("w2", w2), ("w3", w3)]:
        out = REP / f"es_d1_series_{name}.tsv"
        pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "ret": s.values}).to_csv(
            out, sep="\t", index=False)
        print(f"wrote {out.name}: {len(s)} days [{s.index[0].date()} → {s.index[-1].date()}]")
    pd.DataFrame({"date": w1_dev.index.strftime("%Y-%m-%d"), "ret": w1_dev.values}).to_csv(
        REP / "_es_d1_w1_dev_daily.tsv", sep="\t", index=False)
    pd.DataFrame({"date": w3_mean.index.strftime("%Y-%m-%d"), "ret": w3_mean.values}).to_csv(
        REP / "_es_d1_w3_meanagg.tsv", sep="\t", index=False)

    pd.DataFrame(recon_rows).to_csv(REP / "_es_d1_recon.tsv", sep="\t", index=False)

    freq_rows = []
    for well, fr, note in [("W1", f1, "TSMOM 24h rebalance x9 syms"),
                           ("W2", f2, "tilt rebalance (H=20 trading days) x34 syms"),
                           ("W3", f3, "calib_pi0.5107 cluster-head events")]:
        for k, v in fr.items():
            freq_rows.append({"well": well, "metric": k, "value": round(float(v), 3), "note": note})
    pd.DataFrame(freq_rows).to_csv(REP / "es_d1_freq.tsv", sep="\t", index=False)
    print(f"\nreconciliation: W1={'PASS' if ok1 else 'FAIL'} W2={'PASS' if ok2 else 'FAIL'} "
          f"W3={'PASS' if ok3 else 'FAIL'}")


if __name__ == "__main__":
    main()
