"""cross_asset_alloc Stage B2 — Path B 開放方向（模型決定 sign+權重），walk-forward。

B1（cae_009-012）：方向由 TSMOM 規則固定，模型只 tilt 權重 → frozen GO（Δ+0.129）。
B2：**模型也決定方向**——target 改未定向 signed 風險調整報酬，position = sign(pred)×softmax(|z|/τ)，
可做空、可推翻規則 sign。納入全部標的（含 equity 負動量＝潛在空單候選）。

誠實先驗：saga+G2+Path A 證模型不勝規則方向；cae_006 證 equity 空單腿結構虧 → 預期 B2 ≤ B1。

協定（walk-forward W∈{48,60}/V=6，與 B1 同骨架，gate = 同一 fixed-dir TSMOM equal-weight）：
  - B2 樣本：每 rebalance × 全標的（|mom|>0），target = signed_radj = (fwd/now−1)/(vol·√H)（無 dir）。
  - 配置：GBDT 預測 signed_radj → position_i = sign(pred_i)·softmax(|z_i|/τ)（gross |w| 和=1，long-short book）。
  - 對照：① equal-weight（fixed-dir TSMOM，campaign gate）② B1 Δ（cae_009/012）。

執行：uv run python tools/universal_probe/alloc_b2.py [--pv v3]
輸出：autoresearch/cross_asset_alloc/cae_alloc_013_b2.tsv + console
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.universal_probe.alloc_stage0 import EQUITY25, START  # noqa: E402
from tools.universal_probe.alloc_a1_supervised import sharpe, L, H, VOL_TRAIL, EPS  # noqa: E402
from tools.universal_probe.alloc_a1_features import build_panel, build_feature_panels  # noqa: E402
from tools.universal_probe.alloc_b1_supervised import softmax_weights, portfolio_from_weights, XS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
B2CACHE = OUT / "_b2_samples_{pv}.pkl"
V = 6
WINDOWS = [48, 60]
TAUS = [3.0, 1.5]


def make_b2_samples(close, ret, is_crypto, panels, feat_cols):
    """每 rebalance × 全標的（|mom|>0，無 eligibility 過濾）。target = 未定向 signed radj。"""
    cols = list(close.columns); idx = close.index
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
        rank_mom = moms.rank(pct=True); rank_absmom = moms.abs().rank(pct=True)
        vols_t = pd.Series({s: vol[s].iloc[rp] for s in cands}); rank_vol = vols_t.rank(pct=True)
        for s, mom in cands.items():
            if mom == 0:
                continue
            v = vol[s].iloc[rp]
            if np.isnan(v) or v <= 0:
                continue
            feat_row = panels[s].loc[t]
            if feat_row.isna().all():
                continue
            rp_fwd = min(rp + H, len(idx) - 1)
            c_t, c_fwd = close[s].iloc[rp], close[s].iloc[rp_fwd]
            fwd = (c_fwd / c_t - 1.0) if c_t > 0 and not np.isnan(c_fwd) else np.nan
            signed_radj = fwd / (v * np.sqrt(H) + EPS) if not np.isnan(fwd) else np.nan   # 未定向
            rec = {"date": t, "sym": s, "tsmom_dir": float(np.sign(mom)),
                   "rank_mom": rank_mom[s], "rank_absmom": rank_absmom[s], "rank_vol": rank_vol[s],
                   "signed_radj": signed_radj}
            for fc in feat_cols:
                rec[fc] = feat_row[fc]
            rows.append(rec)
    return pd.DataFrame(rows)


def get_b2_samples(pv):
    cache = Path(str(B2CACHE).format(pv=pv))
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    close, ret, is_crypto = build_panel()
    close = close[close.index >= START]; ret = ret[ret.index >= START]
    panels, feat_cols = build_feature_panels(pv, close.index)
    samples = make_b2_samples(close, ret, is_crypto, panels, feat_cols)
    samples = samples.replace([np.inf, -np.inf], np.nan)
    d = {"samples": samples, "feat_cols": feat_cols, "close": close, "ret": ret, "is_crypto": is_crypto}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(d, f)
    return d


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="v3")
    args = ap.parse_args()
    d = get_b2_samples(args.pv)
    samples, feat_cols = d["samples"], d["feat_cols"]
    close, ret, is_crypto = d["close"], d["ret"], d["is_crypto"]
    feats = feat_cols + XS
    s = samples[samples.signed_radj.notna()].copy()
    reb_dates = sorted(s.date.unique())
    print(f"=== B2 開放方向（{args.pv}）samples={len(s)}（含 equity 負動量空單候選）rebalances={len(reb_dates)} ===")
    print("對照：B1 frozen GO Δ+0.129；equal-weight = fixed-dir TSMOM gate。\n")

    rows = []
    for Wn in WINDOWS:
        # folds
        folds = []
        i = Wn
        while i + V <= len(reb_dates):
            tr_d = reb_dates[i - Wn:i]; va_d = reb_dates[i:i + V]
            tr = s[s.date.isin(tr_d)]; va = s[s.date.isin(va_d)]
            if len(tr) >= 50 and len(va) >= 10:
                m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                                  min_samples_leaf=40, l2_regularization=1.0, random_state=0)
                m.fit(tr[feats], tr.signed_radj)
                folds.append((va_d, va.assign(score=m.predict(va[feats]))))
            i += V
        lo = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
        hi = pd.Timestamp(folds[-1][0][-1])

        # equal-weight gate：fixed-dir TSMOM（tsmom_dir），但只取 long-eligible 對齊 B1
        # 為與 campaign gate 一致：equity long_only(tsmom_dir>0 才入)、crypto 全入(tsmom_dir 任意)
        def eq_gate():
            wd = {}
            for va_d, va in folds:
                for t in sorted(va.date.unique()):
                    g = va[va.date == t]
                    elig = g[(g.tsmom_dir > 0) | (g.sym.isin(UNIVERSE9))]
                    if len(elig) == 0:
                        continue
                    wd[t] = list(zip(elig.sym, elig.tsmom_dir, np.full(len(elig), 1.0 / len(elig))))
            return sharpe(portfolio_from_weights(wd, close, ret, is_crypto, lo, hi))
        S_eq = eq_gate()

        for tau in TAUS:
            wd = {}
            for va_d, va in folds:
                for t in sorted(va.date.unique()):
                    g = va[va.date == t]
                    sc = g.score.to_numpy()
                    z = (np.abs(sc) - np.abs(sc).mean()) / (np.abs(sc).std() + 1e-9) if len(sc) > 1 else np.zeros(len(sc))
                    mag = softmax_weights(z, tau)          # 幅度權重（gross 和=1）
                    sign = np.sign(sc)                      # 模型決定方向
                    wd[t] = list(zip(g.sym, sign, mag))
            S = sharpe(portfolio_from_weights(wd, close, ret, is_crypto, lo, hi))
            delta = S - S_eq
            print(f"W={Wn} τ={tau} | B2 Sharpe={S:+.3f} vs equal={S_eq:+.3f}  Δ={delta:+.3f}  "
                  f"(B1 同設定 Δ≈+0.10~0.23)")
            rows.append({"window_reb": Wn, "tau": tau, "b2_sharpe": round(S, 3),
                         "equal_sharpe": round(S_eq, 3), "delta_vs_equal": round(delta, 3)})
        print()

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_013_b2_{args.pv}.tsv", sep="\t", index=False)
    print(f"寫入 cae_alloc_013_b2_{args.pv}.tsv")
    print("判讀：B2 Δ ≥ B1 Δ → 開放方向加分；B2 Δ < B1 → 模型方向不勝規則（預期）→ B1 固定方向為最終配方。")


if __name__ == "__main__":
    main()
