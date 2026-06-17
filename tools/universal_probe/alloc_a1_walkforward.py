"""cross_asset_alloc A1 診斷 2 — walk-forward IC × rolling window 大小。

用戶問：① 分布差異是否因「單一時間切割」？walk-forward 還會有嗎？② rolling window 大小的影響？

設計（用 cae_004 快取樣本，秒級）：
  - rebalance 為單位（每 20 交易日≈月）。rolling：train=W 個 rebalance → valid=V 個（相鄰、OOS）→ 滑動 V。
  - 每 fold：GBDT(112 特徵) fit train → valid IC（Spearman）；domain-AUC(train vs valid 可分性=covariate shift)；
    valid 期 equal-weight 報酬（regime 代理：>0 偏多頭 / <0 偏空頭）。
  - sweep window W ∈ {12,24,36,48} rebalance（≈1/2/3/4 年），V=6（≈半年）。
  - 彙總每 W：median valid IC + IQR + %pos folds + mean domain-AUC（對比單切割 0.64-0.69）。

判讀：
  - walk-forward 每 fold domain-AUC 若 < 單切割 → 相鄰 train/valid 的 covariate shift 確實較小（答①）。
  - 但 median IC 仍 ~0.05 且 fold IC 隨 regime 變號（IQR 大、%pos≈50-65%）→ concept drift 未消，只是被平均。
  - 短 W：domain-AUC↓（更局部）但 IC variance↑（樣本少、過擬合當前 regime）；
    長 W：樣本多較穩但含跨 regime 舊資料 → 平穩性與樣本量的權衡，受 regime cycle 數上限約束。

執行：uv run python tools/universal_probe/alloc_a1_walkforward.py [--pv v3]
輸出：autoresearch/cross_asset_alloc/cae_alloc_006_walkforward.tsv + console
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
XS = ["rank_mom", "rank_absmom", "rank_vol"]
WINDOWS = [12, 24, 36, 48]
V = 6


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr

    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="v3")
    args = ap.parse_args()

    with open(OUT / f"_a1_samples_{args.pv}.pkl", "rb") as f:
        d = pickle.load(f)
    samples, feat_cols, ret = d["samples"], d["feat_cols"], d["ret"]
    feats = feat_cols + XS
    s = samples[samples.fwd_radj.notna()].copy()
    reb_dates = sorted(s.date.unique())
    print(f"=== A1 walk-forward（{args.pv}）rebalances={len(reb_dates)} "
          f"{pd.Timestamp(reb_dates[0]).date()}→{pd.Timestamp(reb_dates[-1]).date()} V={V} ===")

    # 單切割對照（cae_005）：domain AUC A=0.636 B=0.690；valid IC A≈0 B≈+0.04
    print("對照（單一時間切割 cae_005）：domain-AUC 0.64-0.69、valid IC A≈0 / B≈+0.04\n")

    rows = []
    for W in WINDOWS:
        fold_ic, fold_auc, fold_reg = [], [], []
        i = W
        while i + V <= len(reb_dates):
            tr_d = reb_dates[i - W:i]
            va_d = reb_dates[i:i + V]
            tr = s[s.date.isin(tr_d)]
            va = s[s.date.isin(va_d)]
            if len(tr) < 50 or len(va) < 10:
                i += V
                continue
            # valid IC
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=0)
            m.fit(tr[feats], tr.fwd_radj)
            ic = spearmanr(m.predict(va[feats]), va.fwd_radj).correlation
            # domain AUC（train vs valid 可分性）
            Xd = pd.concat([tr[feats], va[feats]]).fillna(0).to_numpy()
            yd = np.r_[np.zeros(len(tr)), np.ones(len(va))]
            Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.3, random_state=0, stratify=yd)
            c = HistGradientBoostingClassifier(max_depth=3, max_iter=120, learning_rate=0.08,
                                               min_samples_leaf=40, random_state=0)
            c.fit(Xtr, ytr)
            auc = roc_auc_score(yte, c.predict_proba(Xte)[:, 1])
            # regime 代理：valid 期所有標的平均日報酬
            lo, hi = pd.Timestamp(va_d[0]), pd.Timestamp(va_d[-1])
            seg = ret[(ret.index >= lo) & (ret.index <= hi)]
            reg = float(seg.mean(axis=1).mean()) if len(seg) else np.nan
            fold_ic.append(ic); fold_auc.append(auc); fold_reg.append(reg)
            i += V
        fold_ic = np.array(fold_ic); fold_auc = np.array(fold_auc); fold_reg = np.array(fold_reg)
        med = np.nanmedian(fold_ic)
        q25, q75 = np.nanpercentile(fold_ic, [25, 75])
        pos = float(np.mean(fold_ic > 0) * 100)
        auc_m = np.nanmean(fold_auc)
        # IC 與 regime 的相關（fold IC 是否隨多/空頭擺）
        msk = ~(np.isnan(fold_ic) | np.isnan(fold_reg))
        ic_reg_corr = float(np.corrcoef(fold_ic[msk], fold_reg[msk])[0, 1]) if msk.sum() > 2 else np.nan
        print(f"W={W:2d} reb (≈{W//12}y) | folds={len(fold_ic):2d} | "
              f"median IC={med:+.3f} IQR=[{q25:+.3f},{q75:+.3f}] | %pos={pos:.0f}% | "
              f"mean domain-AUC={auc_m:.3f} | IC~regime corr={ic_reg_corr:+.2f}")
        rows.append({"window_reb": W, "approx_years": W // 12, "n_folds": len(fold_ic),
                     "median_ic": round(med, 3), "ic_q25": round(q25, 3), "ic_q75": round(q75, 3),
                     "pct_pos_folds": round(pos, 0), "mean_domain_auc": round(auc_m, 3),
                     "ic_regime_corr": round(ic_reg_corr, 2)})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_006_walkforward_{args.pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_006_walkforward_{args.pv}.tsv")


if __name__ == "__main__":
    main()
