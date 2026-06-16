"""cross_asset_alloc Stage A1 診斷 — train vs valid 特徵分布差異是否導致 valid IC ~0.05？

用戶問：valid IC 僅 ~0.05 是「無訊號」還是「train/valid 輸入特徵分布差太大」？
三個量化檢查（用 cae_004 快取樣本，秒級）：
  1. domain-classifier AUC：GBDT 分辨 train vs valid 樣本的 5-fold CV AUC。
     ≈0.5 → 分布相同；→1.0 → 強 covariate shift（特徵分布大幅漂移）。
  2. per-feature PSI（population stability index）：哪些特徵漂移最大。
     <0.1 穩定 / 0.1-0.25 中度 / >0.25 顯著漂移。
  3. **per-feature IC train vs valid（concept drift）**：強 train-IC 特徵在 valid 是否變號。
     covariate shift（分布移動但關係穩）≠ concept drift（feature→return 關係本身翻）。
     後者才是 valid IC 崩的真因；前者單獨不致命。

執行：uv run python tools/universal_probe/alloc_a1_shift.py [--pv v3]
輸出：autoresearch/cross_asset_alloc/cae_alloc_005_shift.tsv + console
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.alloc_stage0 import SPLITS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
XS = ["rank_mom", "rank_absmom", "rank_vol"]


def psi(tr, va, bins=10):
    """population stability index（用 train 分位數切桶）。"""
    qs = np.quantile(tr, np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    qs = np.unique(qs)
    if len(qs) < 3:
        return 0.0
    tc = np.histogram(tr, qs)[0] / len(tr)
    vc = np.histogram(va, qs)[0] / len(va)
    tc = np.clip(tc, 1e-4, None)
    vc = np.clip(vc, 1e-4, None)
    return float(np.sum((vc - tc) * np.log(vc / tc)))


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    from scipy.stats import spearmanr

    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="v3")
    args = ap.parse_args()

    with open(OUT / f"_a1_samples_{args.pv}.pkl", "rb") as f:
        d = pickle.load(f)
    samples, feat_cols = d["samples"], d["feat_cols"]
    feats = feat_cols + XS
    s = samples[samples.fwd_radj.notna()].copy()
    print(f"=== A1 shift 診斷（{args.pv}）nfeat={len(feats)} samples={len(s)} ===")

    rows = []
    for sk, (tr_end, va_end) in SPLITS.items():
        tr_end, va_end = pd.Timestamp(tr_end), pd.Timestamp(va_end)
        tr = s[s.date <= tr_end]
        va = s[(s.date > tr_end) & (s.date <= va_end)]

        # 1) domain classifier AUC（train=0 / valid=1）
        X = pd.concat([tr[feats], va[feats]]).fillna(0).to_numpy()
        y = np.r_[np.zeros(len(tr)), np.ones(len(va))]
        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                             min_samples_leaf=50, random_state=0)
        auc = float(np.mean(cross_val_score(clf, X, y, cv=5, scoring="roc_auc")))

        # 2) PSI per feature
        psis = {f: psi(tr[f].fillna(0).to_numpy(), va[f].fillna(0).to_numpy()) for f in feats}
        psi_ser = pd.Series(psis).sort_values(ascending=False)
        n_big = int((psi_ser > 0.25).sum())
        n_mod = int(((psi_ser > 0.1) & (psi_ser <= 0.25)).sum())

        # 3) per-feature IC train vs valid（concept drift）
        ic_tr = {f: spearmanr(tr[f], tr.fwd_radj).correlation for f in feats}
        ic_va = {f: spearmanr(va[f], va.fwd_radj).correlation for f in feats}
        ic_tr = pd.Series(ic_tr); ic_va = pd.Series(ic_va)
        # 取 |train IC| 最強的 top10，看 valid 是否同號
        top = ic_tr.abs().sort_values(ascending=False).head(10).index
        flips = int((np.sign(ic_tr[top]) != np.sign(ic_va[top])).sum())
        corr_ic = float(np.corrcoef(ic_tr.fillna(0), ic_va.fillna(0))[0, 1])

        # label 分布
        lab_tr = (tr.fwd_radj.mean(), tr.fwd_radj.std())
        lab_va = (va.fwd_radj.mean(), va.fwd_radj.std())

        print(f"\n┌─ Split {sk}  (train={len(tr)} valid={len(va)})")
        print(f"│  ① domain-classifier 5-fold AUC = {auc:.3f}  "
              f"({'分布幾乎相同' if auc<0.6 else '中度 shift' if auc<0.75 else '強 covariate shift'})")
        print(f"│  ② PSI: 顯著漂移(>0.25)={n_big} / 中度(0.1-0.25)={n_mod} / 共{len(feats)}特徵")
        print(f"│     top5 漂移特徵: {', '.join(f'{k}={v:.2f}' for k,v in psi_ser.head(5).items())}")
        print(f"│  ③ concept drift: top10 |train-IC| 特徵在 valid 變號數 = {flips}/10")
        print(f"│     全特徵 IC(train) vs IC(valid) 相關 = {corr_ic:+.3f}  "
              f"({'關係穩定' if corr_ic>0.3 else '關係漂移' if corr_ic>0 else '關係反轉'})")
        print(f"│  label fwd_radj: train μ={lab_tr[0]:+.3f}σ={lab_tr[1]:.2f} | "
              f"valid μ={lab_va[0]:+.3f}σ={lab_va[1]:.2f}")
        rows.append({"split": sk, "domain_auc": round(auc, 3),
                     "psi_big": n_big, "psi_mod": n_mod,
                     "ic_top10_flips": flips, "ic_train_valid_corr": round(corr_ic, 3),
                     "label_mu_tr": round(lab_tr[0], 3), "label_mu_va": round(lab_va[0], 3)})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_005_shift_{args.pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_005_shift_{args.pv}.tsv")
    print("\n判讀：")
    print("  - AUC 高 + IC(train,valid) 相關仍正/穩 → 純 covariate shift，模型該能泛化，valid IC 低另有因。")
    print("  - IC(train,valid) 相關 ≤0 或 top 特徵大量變號 → concept drift（regime 翻）= valid IC 低的真因，")
    print("    且非『特徵不足』可解——是 feature→return 關係本身不穩。")


if __name__ == "__main__":
    main()
