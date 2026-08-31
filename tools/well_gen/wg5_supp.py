"""well_gen5 SUPPLEMENTARY — O1 FAIL 後的家族定位量化（非 gating）。

MOM spread 對 W1 錨（sign168 等權籃）OLS 正交化：β、年化 α、殘差 Sharpe（=扣掉 W1
成分後的增量 edge），含逐年殘差 Sharpe。供「併入 W1 家族附錄」的裁決桌面。

執行：uv run python tools/well_gen/wg5_supp.py
輸出：autoresearch/well_gen5/reports/_wg5_supp.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.well_gen.wg4_run import MAKER, SEG_PER_YEAR, sharpe  # noqa: E402
from tools.well_gen.wg5_run import REP, crypto9_base, cs_econ  # noqa: E402


def main():
    df, grid, ts, P, SF = crypto9_base()
    net_mom, _ = cs_econ(P, SF, MAKER)
    sig = np.sign(P)
    wgt = sig / sig.shape[1]
    prev = np.vstack([np.zeros((1, sig.shape[1])), wgt[:-1]])
    net_w1 = (wgt * SF).sum(axis=1) - np.abs(wgt - prev).sum(axis=1) * MAKER
    a, b = pd.Series(net_mom, index=ts), pd.Series(net_w1, index=ts)
    beta = float(a.cov(b) / b.var())
    resid = a - beta * b
    alpha_ann = float(resid.mean()) * SEG_PER_YEAR * 100
    rows = [{"probe": "beta_on_w1", "value": round(beta, 3), "note": f"corr={a.corr(b):.3f}"},
            {"probe": "alpha_ann_pct", "value": round(alpha_ann, 1), "note": "OLS 截距年化"},
            {"probe": "resid_sharpe", "value": round(sharpe(resid), 3),
             "note": "扣 W1 成分後的增量 edge"}]
    for yr, seg in resid.groupby(resid.index.year):
        if len(seg) >= 60:
            rows.append({"probe": f"resid_sharpe_{yr}", "value": round(sharpe(seg), 3),
                         "note": f"ann={seg.mean()*SEG_PER_YEAR*100:.1f}%"})
    out = pd.DataFrame(rows)
    out.to_csv(REP / "_wg5_supp.tsv", sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
