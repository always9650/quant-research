"""well_gen4 SUPPLEMENTARY — B/C 兩個 PASS 面的誠實拆解（非 gating、無選擇）。

S1  Cell B MOM 經濟面：逐年 Sharpe、排除 2021、市場中性（vs equal-weight 9-coin β/ρ）、
    長短腿分解（哪一腿載 edge）。
S2  Cell C：gate null 由 20 draws 加密到 100 draws 重讀 p95（順位統計穩定性檢查；
    gate 本身仍以凍結 20-draw 讀數為準，此處只報告是否翻面）。

執行：uv run python tools/well_gen/wg4_supp.py
輸出：autoresearch/well_gen4/reports/_wg4_supp.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.well_gen.wg4_run import (DEV_END, H, L24, L168, MAKER,  # noqa: E402
                                    SEG_PER_YEAR, _cs_econ, sharpe)

REP = ROOT / "autoresearch" / "well_gen4" / "reports"
RNG = np.random.default_rng(20260901)   # supp 用獨立 seed（不重播 gate 亂數）
rows = []


def s1():
    closes = {sym: load_close(sym, "4hour") for sym in UNIVERSE9}
    df = pd.concat(closes, axis=1).dropna()
    df = df[df.index < DEV_END]
    logc = np.log(df)
    grid = np.arange(L168, len(df) - H, H)
    ts = df.index[grid]
    SF = (df.shift(-H) / df - 1.0).to_numpy()[grid]
    P = logc.diff(L168).to_numpy()[grid]                      # MOM
    net, _ = _cs_econ(P, SF, MAKER)
    ser = pd.Series(net, index=ts)

    # 逐年 + 排除 2021
    for yr, seg in ser.groupby(ser.index.year):
        rows.append({"probe": f"S1_MOM_maker_{yr}", "value": round(sharpe(seg), 3),
                     "note": f"ann={seg.mean()*SEG_PER_YEAR*100:.1f}% n={len(seg)}"})
    ex21 = ser[ser.index.year != 2021]
    rows.append({"probe": "S1_MOM_maker_ex2021", "value": round(sharpe(ex21), 3),
                 "note": f"ann={ex21.mean()*SEG_PER_YEAR*100:.1f}%"})

    # 市場中性：vs equal-weight 9-coin 同段報酬
    mkt = pd.Series(SF.mean(axis=1), index=ts)
    rho = float(ser.corr(mkt))
    beta = float(ser.cov(mkt) / mkt.var())
    rows.append({"probe": "S1_MOM_corr_mkt", "value": round(rho, 3), "note": f"beta={beta:+.3f}"})

    # 腿分解（同 rank、同成本口徑；長腿 +1/3、短腿 −1/3 各自獨立會計）
    r = rankdata(P, axis=1)
    for leg, wgt in [("long_top3", np.where(r >= 7, 1.0 / 3, 0.0)),
                     ("short_bot3", np.where(r <= 3, -1.0 / 3, 0.0))]:
        gross = (wgt * SF).sum(axis=1)
        prev = np.vstack([np.zeros((1, wgt.shape[1])), wgt[:-1]])
        nets = gross - np.abs(wgt - prev).sum(axis=1) * MAKER
        rows.append({"probe": f"S1_MOM_leg_{leg}", "value": round(sharpe(nets), 3),
                     "note": f"ann={np.nanmean(nets)*SEG_PER_YEAR*100:.1f}%"})
    # 對照：等權 buy-and-hold 9-coin（β 錨）
    rows.append({"probe": "S1_mkt_equalweight", "value": round(sharpe(mkt), 3),
                 "note": f"ann={mkt.mean()*SEG_PER_YEAR*100:.1f}%"})


def s2():
    btc = load_close("BTCUSDT", "4hour");  btc = btc[btc.index < DEV_END]
    eth = load_close("ETHUSDT", "4hour");  eth = eth[eth.index < DEV_END]
    rb, re_ = np.log(btc).diff(), np.log(eth).diff()
    sig_b = rb.ewm(span=180, min_periods=60).std()
    event_b = (rb.abs() > 1.5 * sig_b)
    frames = []
    for sym in [x for x in UNIVERSE9 if x != "BTCUSDT"]:
        c = load_close(sym, "4hour");  c = c[c.index < DEV_END]
        r1 = np.log(c).diff()
        d = pd.DataFrame({"label": np.log(c).shift(-H) - np.log(c), "sym": sym,
                          "btc_lag1": rb.reindex(c.index), "eth_lag1": re_.reindex(c.index),
                          "own_lag1": r1,
                          "own_mom168": np.log(c) - np.log(c).shift(L168),
                          "event": event_b.reindex(c.index).fillna(False)})
        frames.append(d.iloc[::H].dropna(subset=["label", "btc_lag1", "eth_lag1",
                                                 "own_lag1", "own_mom168"]))
    pool = pd.concat(frames)
    ev = pool[pool.event]
    ev_ts = pd.Index(ev.index.unique())
    all_ts = pd.Index(pool.index.unique())
    feats = ["btc_lag1", "eth_lag1", "own_lag1", "own_mom168"]
    null_ic = {k: [] for k in feats}
    for _ in range(100):
        pick = pd.Index(RNG.choice(all_ts, size=len(ev_ts), replace=False))
        sub = pool[pool.index.isin(pick)]
        for k in feats:
            null_ic[k].append(abs(float(spearmanr(sub[k], sub.label).statistic)))
    for k in feats:
        ic_e = abs(float(spearmanr(ev[k], ev.label).statistic))
        p95 = float(np.quantile(null_ic[k], 0.95))
        p99 = float(np.quantile(null_ic[k], 0.99))
        rows.append({"probe": f"S2_null100_{k}", "value": round(p95, 4),
                     "note": f"|ic_event|={ic_e:.4f} p99={p99:.4f} "
                             f"{'still>p95' if ic_e > p95 else 'FLIP(<p95)'}"})
    # 事件母體逐年 IC（own_lag1 主載體時間穩定性）
    for yr, g in ev.groupby(ev.index.year):
        if len(g) < 80:
            continue
        rows.append({"probe": f"S2_own_lag1_event_{yr}",
                     "value": round(float(spearmanr(g.own_lag1, g.label).statistic), 4),
                     "note": f"n={len(g)}"})


def main():
    s1()
    s2()
    out = pd.DataFrame(rows)
    out.to_csv(REP / "_wg4_supp.tsv", sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
