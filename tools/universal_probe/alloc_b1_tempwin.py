"""cross_asset_alloc B1 — 時序窗 (temporal window K) sweep：snapshot 是否漏掉時序訊號？

用戶質疑：input 是 (樣本, 112 特徵) 的單時點 snapshot，沒有顯式時間維。V3 特徵雖內建多尺度 lookback，
但「過去 K 個 rebalance 的快照序列」可能帶額外時序訊號。本工具用 GBDT 顯式堆疊過去 K 個 rebalance
的特徵，sweep K∈{1,2,3}，看 Path B tilt 的 Δ vs equal / valid IC 是否隨時序深度改善。

  - K=1：現況（單 snapshot，112 維）。
  - K=2：concat[feat@t, feat@t-1]（同標的前一 rebalance），+xs@t → 109×2+3 維。
  - K=3：+feat@t-2 → 109×3+3 維。
判讀：Δ/IC 隨 K 上升 → snapshot 漏訊號、時序維有料（且暗示真實序列 RL 值得建）；
      持平/下降（過擬合）→ 時序訊號已被 V3 多尺度特徵吸收，snapshot 充分。

注意：GBDT 仍是 2D（堆疊=攤平時間進特徵）；真實序列模型（LSTM/Transformer 吃 3D）需 env，未在此測。
kline_freq 軸（日線 vs 週線 vs 分鐘）為另一獨立軸，需重建 npy，不在此工具範圍。

執行：uv run python tools/universal_probe/alloc_b1_tempwin.py [--pv v3]
輸出：autoresearch/cross_asset_alloc/cae_alloc_015_tempwin.tsv + console
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.alloc_a1_supervised import sharpe  # noqa: E402
from tools.universal_probe.alloc_b1_supervised import softmax_weights, portfolio_from_weights, XS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
V, W, TAU = 6, 48, 1.5
KS = [1, 2, 3]


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from scipy.stats import spearmanr
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="v3")
    args = ap.parse_args()
    d = pickle.load(open(OUT / f"_a1_samples_{args.pv}.pkl", "rb"))
    samples, feat_cols = d["samples"], d["feat_cols"]
    close, ret, is_crypto = d["close"], d["ret"], d["is_crypto"]
    s = samples[samples.fwd_radj.notna()].copy().sort_values(["sym", "date"])

    # 建立每標的的 rebalance 序列 lag（同 sym 前 K-1 個 rebalance 的特徵）
    reb_order = {t: i for i, t in enumerate(sorted(s.date.unique()))}
    s["ridx"] = s.date.map(reb_order)
    print(f"=== B1 時序窗 sweep（{args.pv}）K∈{KS}；K=1 即現況 snapshot ===")
    print("對照：K=1 已知 Path B Δ+0.128（cae_009）。\n")

    rows = []
    for K in KS:
        # 對每 sym 建 lag 特徵，且要求連續（ridx 連續才能堆疊真實時序）
        lag_cols = list(feat_cols)
        df = s.copy()
        ok = pd.Series(True, index=df.index)
        for j in range(1, K):
            sh = df.groupby("sym")[feat_cols + ["ridx"]].shift(j)
            cont = (df["ridx"] - sh["ridx"]) == j      # 嚴格連續 rebalance
            for c in feat_cols:
                df[f"{c}_lag{j}"] = sh[c]
                lag_cols.append(f"{c}_lag{j}")
            ok &= cont.fillna(False)
        df = df[ok].copy()
        feats = lag_cols + XS
        reb_dates = sorted(df.date.unique())

        # walk-forward tilt
        folds = []
        i = W
        while i + V <= len(reb_dates):
            tr_d = reb_dates[i - W:i]; va_d = reb_dates[i:i + V]
            tr = df[df.date.isin(tr_d)]; va = df[df.date.isin(va_d)]
            if len(tr) >= 50 and len(va) >= 10:
                m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                                  min_samples_leaf=40, l2_regularization=1.0, random_state=0)
                m.fit(tr[feats], tr.fwd_radj)
                folds.append((va_d, va.assign(score=m.predict(va[feats]))))
            i += V
        lo = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
        hi = pd.Timestamp(folds[-1][0][-1])
        # valid IC（pooled）
        allva = pd.concat([va for _, va in folds])
        ic = spearmanr(allva.score, allva.fwd_radj).correlation

        def build(fn):
            wd = {}
            for va_d, va in folds:
                for t in sorted(va.date.unique()):
                    g = va[va.date == t]; wd[t] = fn(g)
            return sharpe(portfolio_from_weights(wd, close, ret, is_crypto, lo, hi))
        S_eq = build(lambda g: list(zip(g.sym, g.dir, np.full(len(g), 1.0 / len(g)))))

        def tilt(g):
            sc = g.score.to_numpy(); z = (sc - sc.mean()) / (sc.std() + 1e-9) if len(sc) > 1 else np.zeros(len(sc))
            return list(zip(g.sym, g.dir, softmax_weights(z, TAU)))
        S_t = build(tilt)
        nfeat = len(feats)
        print(f"K={K} (nfeat={nfeat:3d}, samples={len(df)}) | tilt={S_t:+.3f} equal={S_eq:+.3f} "
              f"Δ={S_t - S_eq:+.3f} | valid IC={ic:+.4f}")
        rows.append({"K": K, "n_feat": nfeat, "n_samples": len(df),
                     "tilt_sharpe": round(S_t, 3), "equal_sharpe": round(S_eq, 3),
                     "delta": round(S_t - S_eq, 3), "valid_ic": round(ic, 4)})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_015_tempwin_{args.pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_015_tempwin_{args.pv}.tsv")
    print("判讀：Δ/IC 隨 K 升→時序維有料(snapshot漏訊號,真實序列RL值得建)；持平/降→V3多尺度已吸收,snapshot充分。")


if __name__ == "__main__":
    main()
