"""well_gen2 — SUPPLEMENTARY 對照（post-hoc 診斷，不改 gate 裁決；報告明標）。

S1（overlay 拖累一致性）：臂 7（agree+abstain）vs 臂 8（full）逐年 Sharpe——
    overlay 在雙濾網下的邊際是否逐年一致為負（或僅個別年）。
S2（A2-R2 時間穩健性）：R2 conviction 臂 net@maker 逐年 Sharpe/ann——
    lead-lag 文獻性衰減檢查：正報酬是否全押 2018–2020 早期。

執行：uv run python tools/well_gen/wg2_supp.py
輸出：autoresearch/well_gen2/reports/_wg2_supp.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.well_gen.wg2_run import (  # noqa: E402
    DEV_END, H, L168, MAKER, SEG_PER_YEAR, arm_net, build_segments, fit_keep, sharpe,
)

REP = ROOT / "autoresearch" / "well_gen2" / "reports"


def s1(rows):
    d = fit_keep(build_segments())
    net7, _ = arm_net(d, False, True, True)
    net8, _ = arm_net(d, True, True, True)
    dd = d.assign(n7=net7, n8=net8)
    for yr in (2021, 2022, 2023, 2024):
        m = (dd.ts >= pd.Timestamp(f"{yr}-01-01")) & (dd.ts < pd.Timestamp(f"{yr + 1}-01-01"))
        s7 = sharpe(dd[m].groupby("ts").n7.mean())
        s8 = sharpe(dd[m].groupby("ts").n8.mean())
        rows.append({"probe": "S1_arm7_vs_arm8", "item": str(yr),
                     "value": round(s7 - s8, 3), "note": f"s7={s7:.3f} s8={s8:.3f}"})
        print(f"[S1] {yr}: arm7={s7:+.3f} arm8={s8:+.3f} Δ(7-8)={s7 - s8:+.3f}")


def s2(rows):
    btc = load_close("BTCUSDT", "4hour"); btc = btc[btc.index < DEV_END]
    eth = load_close("ETHUSDT", "4hour"); eth = eth[eth.index < DEV_END]
    rb, re_ = np.log(btc).diff(), np.log(eth).diff()
    sig_b = rb.ewm(span=180, min_periods=60).std()
    parts = []
    for a in [s for s in UNIVERSE9 if s != "BTCUSDT"]:
        c = load_close(a, "4hour"); c = c[c.index < DEV_END]
        arr = c.to_numpy()
        pi = np.arange(L168, len(arr) - H, H)
        idx = c.index[pi]
        s = -np.sign(np.nan_to_num((rb + re_).reindex(idx).to_numpy(), nan=0.0))
        gate = (rb.abs().reindex(idx) > 1.5 * sig_b.reindex(idx)).fillna(False).to_numpy()
        s = np.where(gate, s, 0.0)
        fwd = arr[pi + H] / arr[pi] - 1.0
        prev = np.concatenate([[0.0], s[:-1]])
        parts.append(pd.DataFrame({"ts": idx, "net": s * fwd - np.abs(s - prev) * MAKER}).dropna())
    pp = pd.concat(parts)
    b = pp.groupby("ts").net.mean()
    for yr in range(2018, 2025):
        y = b[(b.index >= pd.Timestamp(f"{yr}-01-01")) & (b.index < pd.Timestamp(f"{yr + 1}-01-01"))]
        if len(y) < 60:
            continue
        rows.append({"probe": "S2_r2_yearly", "item": str(yr),
                     "value": round(sharpe(y), 3),
                     "note": f"ann={float(y.mean() * SEG_PER_YEAR * 100):+.1f}%"})
        print(f"[S2] {yr}: Sharpe={sharpe(y):+.3f} ann={float(y.mean() * SEG_PER_YEAR * 100):+.1f}%")


def main():
    rows = []
    s1(rows)
    s2(rows)
    pd.DataFrame(rows).to_csv(REP / "_wg2_supp.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
