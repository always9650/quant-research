"""well_gen1 — SUPPLEMENTARY 機制對照（post-hoc 診斷，不改 gate 裁決；報告明標）。

S1（C1 載體歸因）：pooled test p(pay) 對五特徵的 Spearman——若 |ρ(sigma_ratio)| 壓倒性，
    載體=vol-regime（與 W1 既有 vol-sizing overlay 部分重複，升格價值降）。
S2（C2 自身反轉控制）：alt 自身 lag1 報酬 own_lag1 的 pooled IC；以及 btc_lag1 對 label 的
    partial IC（雙方 rank 先對 own_lag1 rank OLS 殘差化）——若 partial 後塌縮，
    「lead-lag」實為 alt 自身短期反轉的相關代理（單標的假設沒被打破）。

執行：uv run python tools/well_gen/wg1_supp.py
輸出：autoresearch/well_gen1/reports/_wg1_supp.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.well_gen.wg1_run import DEV_END, H, L720, RNG, build_segments  # noqa: E402

REP = ROOT / "autoresearch" / "well_gen1" / "reports"
FEATS = ["sigma_ratio", "mom_strength", "trend_r6", "breadth", "flip_age"]


def s1_c1_attribution(rows):
    from sklearn.ensemble import HistGradientBoostingClassifier
    df = build_segments(warmup=L720)
    df = df[df.sig1 != 0].copy()
    df["y"] = (df.seg_net > 0).astype(int)
    parts = []
    for yr in (2021, 2022, 2023, 2024):
        tr = df[df.ts < pd.Timestamp(f"{yr}-01-01")]
        te = df[(df.ts >= pd.Timestamp(f"{yr}-01-01")) & (df.ts < pd.Timestamp(f"{yr + 1}-01-01"))]
        m = HistGradientBoostingClassifier(random_state=0, max_iter=200)
        m.fit(tr[FEATS], tr.y)
        parts.append(te.assign(p=m.predict_proba(te[FEATS])[:, 1]))
    pooled = pd.concat(parts, ignore_index=True)
    for f in FEATS:
        rho = float(spearmanr(pooled.p, pooled[f]).statistic)
        rows.append({"probe": "S1_c1_p_vs_feature", "item": f, "value": round(rho, 4), "note": ""})
    print("[S1] p(pay) vs features:",
          {f: round(float(spearmanr(pooled.p, pooled[f]).statistic), 3) for f in FEATS})


def s2_c2_ownlag(rows):
    btc = load_close("BTCUSDT", "4hour"); btc = btc[btc.index < DEV_END]
    rb = np.log(btc).diff()
    alts = [s for s in UNIVERSE9 if s != "BTCUSDT"]
    frames = []
    for s in alts:
        c = load_close(s, "4hour"); c = c[c.index < DEV_END]
        d = pd.DataFrame({
            "sym": s,
            "label": np.log(c).shift(-H) - np.log(c),
            "btc_lag1": rb.reindex(c.index),
            "own_lag1": np.log(c).diff(),
        })
        frames.append(d.iloc[::H].dropna())
    pool = pd.concat(frames, ignore_index=True)
    ic_btc = float(spearmanr(pool.btc_lag1, pool.label).statistic)
    ic_own = float(spearmanr(pool.own_lag1, pool.label).statistic)
    # partial：三變數 rank 化後，btc/label 各對 own 殘差化再相關
    rk = pool[["btc_lag1", "own_lag1", "label"]].rank()
    def resid(y, x):
        b = np.polyfit(x, y, 1)
        return y - np.polyval(b, x)
    r_btc = resid(rk.btc_lag1.to_numpy(), rk.own_lag1.to_numpy())
    r_lab = resid(rk.label.to_numpy(), rk.own_lag1.to_numpy())
    ic_partial = float(spearmanr(r_btc, r_lab).statistic)
    # partial 的 shift null（24 offsets，per symbol）
    nulls = []
    for _ in range(24):
        sh = []
        for _, g in pool.groupby("sym"):
            off = int(RNG.integers(100, len(g) - 100))
            sh.append(np.roll(g.label.to_numpy(), off))
        lab_n = pd.Series(np.concatenate(sh)).rank().to_numpy()
        r_lab_n = resid(lab_n, rk.own_lag1.to_numpy())
        nulls.append(abs(float(spearmanr(r_btc, r_lab_n).statistic)))
    p95 = float(np.quantile(nulls, 0.95))
    for item, v, note in [
        ("ic_btc_lag1", ic_btc, "C2 主讀數複現口徑"),
        ("ic_own_lag1", ic_own, "alt 自身短期反轉"),
        ("ic_btc_partial_own", ic_partial, "own_lag1 殘差化後"),
        ("partial_null_p95", p95, "24 offsets"),
        ("partial_exceeds", float(abs(ic_partial) > p95), "1=lead-lag 獨立成分存活"),
    ]:
        rows.append({"probe": "S2_c2_ownlag", "item": item, "value": round(v, 4), "note": note})
    print(f"[S2] ic_btc={ic_btc:+.4f} ic_own={ic_own:+.4f} "
          f"partial={ic_partial:+.4f} null_p95={p95:.4f} "
          f"-> {'lead-lag 獨立成分存活' if abs(ic_partial) > p95 else '塌縮為自身反轉代理'}")


def main():
    rows = []
    s1_c1_attribution(rows)
    s2_c2_ownlag(rows)
    pd.DataFrame(rows).to_csv(REP / "_wg1_supp.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
