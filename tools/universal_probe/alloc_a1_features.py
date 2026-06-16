"""cross_asset_alloc Stage A1（feature-rich 臂）— 完整 V3 processor 特徵餵 GBDT。

回應用戶：別只用 6 個手工特徵；用 RL 實際會看到的「完整 processor 特徵」（V3，109 維）重測，
看 valid IC 是否被推過 ~0.05 天花板。

兩組特徵對照：
  - proc_only      ：per-symbol V3 processor 109 特徵（= MultiTargetEnv 每標的 obs 所見）
  - proc_plus_xs   ：proc_only + cross-sectional 排名（rank_mom / rank_absmom / rank_vol；RL 未明示給）

協定（全離線、causal ffill 對齊，無 look-ahead 於特徵；normalize 沿用 processor 全期 zscore=與訓練同口徑）：
  - 池 34、載體 TSMOM L=120/H=20、union 日曆每 H=20 rebalance、equity long_only / crypto long_short。
  - 每 symbol：raw OHLCV → RealTimeDataProcessorV3.process → 109 特徵，reindex union 日曆 ffill。
  - target = 方向化前瞻 H 日風險調整報酬（與 cae_alloc_001 同）。
  - 診斷：GBDT train-IC vs valid-IC（兩 split × 兩特徵組）。IC 明顯 > 0.05 才續跑 portfolio gate。

執行：uv run python tools/universal_probe/alloc_a1_features.py [--pv v3|v2] [--gate]
輸出：autoresearch/cross_asset_alloc/cae_alloc_002_a1_features.tsv + console
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.params import Hyperparameters  # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.universal_probe.alloc_stage0 import EQUITY25, SPLITS, START  # noqa: E402
from tools.universal_probe.alloc_a1_supervised import (  # noqa: E402
    build_panel, sharpe, portfolio_from_picks, L, H, VOL_TRAIL, EPS, TOPK,
)

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
DATA = Path(__file__).resolve().parents[2] / "Datas" / "universal"


def load_raw_df(sym: str) -> pd.DataFrame:
    arr = np.load(DATA / f"{sym}_1day.npy", allow_pickle=True)
    cols = (DATA / f"{sym}_1day.txt").read_text().split()
    df = pd.DataFrame(arr, columns=cols)
    df["Date"] = pd.to_datetime(df["Date"], unit="s")
    return df


def build_processor(pv: str):
    hp = Hyperparameters()
    hp.data.processor_version = pv
    hp.data.enable_data_volume = True
    hp.data.kline_freq = "1DAY"
    if pv == "v3":
        from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3
        return RealTimeDataProcessorV3(hp=hp), hp
    from modules.processors.realtime_dataprocessor_v2 import RealTimeDataProcessorV2
    return RealTimeDataProcessorV2(hp=hp), hp


def build_feature_panels(pv: str, union_idx: pd.DatetimeIndex):
    """每 symbol 跑 processor → reindex union ffill。回傳 dict[sym]->DataFrame, feature_cols。"""
    panels, feat_cols = {}, None
    for sym in EQUITY25 + UNIVERSE9:
        proc, hp = build_processor(pv)
        df = load_raw_df(sym)
        pr = proc.process(df)
        pr = pr.set_index("Date").sort_index()
        pr = pr[~pr.index.duplicated(keep="last")]
        fc = proc.get_feature_columns()
        fc = [c for c in fc if c in pr.columns]
        if feat_cols is None:
            feat_cols = fc
        panels[sym] = pr[fc].reindex(union_idx, method="ffill")
    return panels, feat_cols


def make_feature_samples(close, ret, is_crypto, panels, feat_cols):
    """每 rebalance × 合格標的 → 完整 processor 特徵 + xs 排名 + dir + target。"""
    cols = list(close.columns)
    idx = close.index
    reb_pos = np.arange(L, len(idx), H)
    vol = ret.rolling(VOL_TRAIL, min_periods=30).std()
    rows = []
    for rp in reb_pos:
        t = idx[rp]
        cands = {}
        for s in cols:
            c_t, c_tL = close[s].iloc[rp], close[s].iloc[rp - L]
            if np.isnan(c_t) or np.isnan(c_tL) or c_tL <= 0:
                continue
            cands[s] = c_t / c_tL - 1.0
        if len(cands) < 3:
            continue
        moms = pd.Series(cands)
        rank_mom = moms.rank(pct=True)
        rank_absmom = moms.abs().rank(pct=True)
        vols_t = pd.Series({s: vol[s].iloc[rp] for s in cands})
        rank_vol = vols_t.rank(pct=True)
        for s, mom in cands.items():
            if is_crypto[s]:
                d = np.sign(mom)
                if d == 0:
                    continue
            else:
                if mom <= 0:
                    continue
                d = 1.0
            v = vol[s].iloc[rp]
            if np.isnan(v) or v <= 0:
                continue
            feat_row = panels[s].loc[t]
            if feat_row.isna().all():
                continue
            rp_fwd = min(rp + H, len(idx) - 1)
            c_t, c_fwd = close[s].iloc[rp], close[s].iloc[rp_fwd]
            fwd_ret = d * (c_fwd / c_t - 1.0) if c_t > 0 and not np.isnan(c_fwd) else np.nan
            fwd_radj = fwd_ret / (v * np.sqrt(H) + EPS) if not np.isnan(fwd_ret) else np.nan
            rec = {"date": t, "sym": s, "dir": d, "fwd_radj": fwd_radj,
                   "rank_mom": rank_mom[s], "rank_absmom": rank_absmom[s], "rank_vol": rank_vol[s]}
            for fc in feat_cols:
                rec[fc] = feat_row[fc]
            rows.append(rec)
    return pd.DataFrame(rows)


def gbdt_ic(tr, va, feats):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from scipy.stats import spearmanr
    m = HistGradientBoostingRegressor(max_depth=3, max_iter=300, learning_rate=0.05,
                                      min_samples_leaf=50, l2_regularization=1.0, random_state=0)
    m.fit(tr[feats], tr["fwd_radj"])
    ic_tr = spearmanr(m.predict(tr[feats]), tr["fwd_radj"]).correlation
    ic_va = spearmanr(m.predict(va[feats]), va["fwd_radj"]).correlation
    return m, ic_tr, ic_va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="v3", choices=["v2", "v3"])
    ap.add_argument("--gate", action="store_true", help="IC 有起色才跑 portfolio gate")
    args = ap.parse_args()

    close, ret, is_crypto = build_panel()
    close = close[close.index >= START]
    ret = ret[ret.index >= START]
    print(f"building {args.pv} feature panels for 34 symbols ...")
    panels, feat_cols = build_feature_panels(args.pv, close.index)
    print(f"  processor 特徵數={len(feat_cols)}")
    samples = make_feature_samples(close, ret, is_crypto, panels, feat_cols)
    samples = samples.replace([np.inf, -np.inf], np.nan)
    s_lab = samples[samples.fwd_radj.notna()].copy()
    print(f"=== A1 feature-rich（{args.pv}）samples={len(s_lab)} rebalances={s_lab.date.nunique()} ===")

    XS = ["rank_mom", "rank_absmom", "rank_vol"]
    FEATSETS = {"proc_only": feat_cols, "proc_plus_xs": feat_cols + XS}

    rows = []
    for sk, (tr_end, va_end) in SPLITS.items():
        tr_end, va_end = pd.Timestamp(tr_end), pd.Timestamp(va_end)
        tr = s_lab[s_lab.date <= tr_end]
        va = s_lab[(s_lab.date > tr_end) & (s_lab.date <= va_end)]
        print(f"\n┌─ Split {sk}  train={len(tr)} valid={len(va)}")
        for fsname, feats in FEATSETS.items():
            _, ic_tr, ic_va = gbdt_ic(tr, va, feats)
            flag = "  <-- 推過 0.05!" if ic_va > 0.08 else ("" if ic_va > 0 else "  (≤0 退化)")
            print(f"│  {fsname:13s} nfeat={len(feats):3d} | train IC={ic_tr:+.4f}  valid IC={ic_va:+.4f}{flag}")
            rows.append({"split": sk, "featset": fsname, "n_feat": len(feats),
                         "train_ic": round(ic_tr, 4), "valid_ic": round(ic_va, 4)})
    print("\n對照基準（cae_alloc_001 手工6特徵）：split A valid IC=+0.0475 / split B 類同")

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_002_a1_features_{args.pv}.tsv", sep="\t", index=False)
    print(f"寫入 cae_alloc_002_a1_features_{args.pv}.tsv")

    # portfolio gate（僅當任一 valid IC 明顯 > 手工基準時）
    best_va = max(r["valid_ic"] for r in rows)
    if args.gate and best_va > 0.08:
        print(f"\n>>> best valid IC={best_va:.4f} > 0.08，續跑 portfolio gate ...")
        _run_gate(s_lab, close, ret, is_crypto, FEATSETS)
    else:
        print(f"\n>>> best valid IC={best_va:.4f}：未顯著超過手工基準(0.0475) → 特徵豐富化未破天花板，"
              f"portfolio gate 略過（先驗 NoGo 不變）。")


def _run_gate(s_lab, close, ret, is_crypto, FEATSETS):
    feats = FEATSETS["proc_plus_xs"]
    for sk, (tr_end, va_end) in SPLITS.items():
        tr_end, va_end = pd.Timestamp(tr_end), pd.Timestamp(va_end)
        tr = s_lab[s_lab.date <= tr_end]
        va = s_lab[(s_lab.date > tr_end) & (s_lab.date <= va_end)]
        m, _, _ = gbdt_ic(tr, va, feats)
        s_lab["score"] = m.predict(s_lab[feats])
        wsamp = s_lab[(s_lab.date > tr_end) & (s_lab.date <= va_end)]
        for k in TOPK:
            picks = {}
            for t in sorted(wsamp.date.unique()):
                g = wsamp[wsamp.date == t].sort_values("score", ascending=False).head(k)
                picks[t] = list(zip(g.sym, g.dir))
            S = sharpe(portfolio_from_picks(picks, close, ret, is_crypto,
                                            tr_end + pd.Timedelta(days=1), va_end))
            print(f"  [{sk}] k={k} model Sharpe={S:+.3f}")


if __name__ == "__main__":
    main()
