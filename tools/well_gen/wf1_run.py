"""well_frozen1 — W 家族 frozen 一次性監測讀取（spec: autoresearch/well_frozen1/PROMPT_well_frozen1.md，
commit 0fca0cc；用戶裁決授權消費 frozen 窗 2024-12-11 → 資料端）。

配方零改動：W1/W1v2 = wg2 臂 2/臂 8；R2 = wg2 A2；CS = wg4 Cell B。
live-forward 語意：vol_size σ* 固定 dev 中位；meta-keep 年度 walk-forward 續訓
（train 一律只用預測時點前資料）。會計同 wg2/wg4；疊加以 calendar-daily 聚合對齊。

執行：uv run python tools/well_gen/wf1_run.py
輸出：autoresearch/well_frozen1/reports/wf1.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

REP = ROOT / "autoresearch" / "well_frozen1" / "reports"
DEV_END = pd.Timestamp("2024-12-11")
L168, L720, H = 42, 180, 6
MAKER, TAKER = 2.0 / 1e4, 7.0 / 1e4
SEG_PER_YEAR = 365.0
FEATS = ["sigma_ratio", "mom_strength", "trend_r6", "breadth", "flip_age"]
# meta-keep walk-forward 折（train 一律 < 折起點）
KEEP_FOLDS = [(DEV_END, pd.Timestamp("2025-01-01")),
              (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")),
              (pd.Timestamp("2026-01-01"), pd.Timestamp("2027-01-01"))]


def sharpe(x, bpy=SEG_PER_YEAR) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(bpy)) if len(x) > 2 and sd > 1e-12 else np.nan


def build_segments_full() -> pd.DataFrame:
    """wg2 build_segments 同構，但不截 DEV_END；σ*（vol_size）僅用 dev 部分估計。"""
    rows, sig_series = [], {}
    for s in UNIVERSE9:
        c = load_close(s, "4hour")
        arr = c.to_numpy()
        n = len(arr)
        if n <= L720 + H:
            continue
        r1 = pd.Series(np.log(arr)).diff()
        sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
        dev_m = (c.index < DEV_END).to_numpy() if hasattr(c.index < DEV_END, "to_numpy") else (c.index < DEV_END)
        sigma_dev = sigma[np.asarray(dev_m)]
        sigma_star_dev = float(np.nanmedian(sigma_dev[~np.isnan(sigma_dev)]))
        reb = np.arange(L720, n - H, H)
        sig1 = np.sign(arr[reb] - arr[reb - L168])
        sig7 = np.sign(arr[reb] - arr[reb - L720])
        seg_fwd = arr[reb + H] / arr[reb] - 1.0
        mom = np.abs(np.log(arr[reb] / arr[reb - L168])) / (sigma[reb] * np.sqrt(L168))
        r6 = np.log(arr[reb] / arr[reb - H]) / (sigma[reb] * np.sqrt(H))
        flip = np.zeros(len(reb))
        age = 0
        for i in range(len(reb)):
            age = 0 if (i > 0 and sig1[i] != sig1[i - 1]) else age + 1
            flip[i] = age
        ts = c.index[reb]
        sig_series[s] = pd.Series(sig1, index=ts)
        rows.append(pd.DataFrame({
            "sym": s, "ts": ts, "sig1": sig1, "sig7": sig7,
            "seg_fwd": seg_fwd, "sigma_t": sigma[reb],
            "vol_size": np.clip(sigma_star_dev / np.where(sigma[reb] > 0, sigma[reb], np.nan), 0.25, 1.5),
            "mom_strength": mom, "trend_r6": sig1 * r6, "flip_age": np.log1p(flip),
        }))
    df = pd.concat(rows, ignore_index=True)
    panel = pd.DataFrame(sig_series).sort_index().ffill()
    aligned = panel.reindex(df.ts.unique()).ffill()
    breadth = []
    for _, r in df.iterrows():
        row = aligned.loc[r.ts]
        others = row.drop(labels=[r.sym]).dropna()
        breadth.append(float((others == r.sig1).mean()) if len(others) else np.nan)
    df["breadth"] = breadth
    return df.dropna(subset=["sigma_t", "mom_strength", "trend_r6", "breadth", "vol_size"])


def fit_keep_frozen(df: pd.DataFrame) -> pd.DataFrame:
    """meta-keep：年度 walk-forward 續訓（wg2 fit_keep 同參數；train < 折起點）。"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = df[df.sig1 != 0].copy()
    prev = d.groupby("sym").sig1.shift(1).fillna(0.0)
    d["y"] = ((d.sig1 * d.seg_fwd - (d.sig1 - prev).abs() * MAKER) > 0).astype(int)
    d["keep"] = np.nan
    for lo, hi in KEEP_FOLDS:
        tr_m = d.ts < lo
        te_m = (d.ts >= lo) & (d.ts < hi)
        if te_m.sum() == 0:
            continue
        sstar = d[tr_m].groupby("sym").sigma_t.median()
        for part in (tr_m, te_m):
            d.loc[part, "sigma_ratio"] = d.loc[part, "sigma_t"] / d.loc[part, "sym"].map(sstar)
        m = HistGradientBoostingClassifier(random_state=0, max_iter=200)
        m.fit(d.loc[tr_m, FEATS], d.loc[tr_m, "y"])
        tau = float(np.quantile(m.predict_proba(d.loc[tr_m, FEATS])[:, 1], 0.2))
        d.loc[te_m, "keep"] = (m.predict_proba(d.loc[te_m, FEATS])[:, 1] >= tau).astype(float)
    return df.merge(d[["sym", "ts", "keep"]], on=["sym", "ts"], how="left")


def arm_net(d: pd.DataFrame, use_size: bool, use_agree: bool, use_keep: bool, cost=MAKER):
    pos = d.sig1.to_numpy().astype(float).copy()
    if use_agree:
        pos = np.where(d.sig1 == d.sig7, pos, 0.0)
    if use_keep:
        pos = pos * np.nan_to_num(d.keep.to_numpy(), nan=1.0)
    if use_size:
        pos = pos * d.vol_size.to_numpy()
    prev = d.assign(pos=pos).groupby("sym").pos.shift(1).fillna(0.0).to_numpy()
    net = pd.Series(pos * d.seg_fwd.to_numpy() - np.abs(pos - prev) * cost, index=d.index)
    return net, pos


def r2_frozen():
    btc = load_close("BTCUSDT", "4hour")
    eth = load_close("ETHUSDT", "4hour")
    rb, re_ = np.log(btc).diff(), np.log(eth).diff()
    sig_b = rb.ewm(span=180, min_periods=60).std()
    out = {}
    for tag, cost in [("maker", MAKER), ("taker", TAKER)]:
        parts = []
        for a in [s for s in UNIVERSE9 if s != "BTCUSDT"]:
            c = load_close(a, "4hour")
            arr = c.to_numpy()
            pi = np.arange(L168, len(arr) - H, H)
            idx = c.index[pi]
            x = (rb + re_).reindex(idx)
            s = -np.sign(np.nan_to_num(x.to_numpy(), nan=0.0))
            gate = (rb.abs().reindex(idx) > 1.5 * sig_b.reindex(idx)).fillna(False).to_numpy()
            s = np.where(gate, s, 0.0)
            fwd = arr[pi + H] / arr[pi] - 1.0
            prev = np.concatenate([[0.0], s[:-1]])
            net = s * fwd - np.abs(s - prev) * cost
            parts.append(pd.DataFrame({"ts": idx, "net": net}).dropna())
        b = pd.concat(parts).groupby("ts").net.mean()
        out[tag] = b[b.index >= DEV_END]
    return out


def cs_frozen():
    closes = {sym: load_close(sym, "4hour") for sym in UNIVERSE9}
    df = pd.concat(closes, axis=1).dropna()
    logc = np.log(df)
    grid = np.arange(L168, len(df) - H, H)
    ts = df.index[grid]
    P = logc.diff(L168).to_numpy()[grid]
    SF = (df.shift(-H) / df - 1.0).to_numpy()[grid]
    from scipy.stats import rankdata
    r = rankdata(P, axis=1)
    wgt = np.where(r >= 7, 1.0 / 6, np.where(r <= 3, -1.0 / 6, 0.0))
    gross = (wgt * SF).sum(axis=1)
    prev = np.vstack([np.zeros((1, 9)), wgt[:-1]])
    turn = np.abs(wgt - prev).sum(axis=1)
    out = {}
    for tag, cost in [("maker", MAKER), ("taker", TAKER)]:
        ser = pd.Series(gross - turn * cost, index=ts)
        out[tag] = ser[ser.index >= DEV_END]
    return out


def daily(ser: pd.Series) -> pd.Series:
    return ser.groupby(ser.index.floor("D")).sum()


def yearly_rows(name, ser, rows):
    for yr, seg in ser.groupby(ser.index.year):
        rows.append({"arm": f"{name}_y{yr}", "sharpe": round(sharpe(seg), 3),
                     "ann_pct": round(float(seg.mean() * SEG_PER_YEAR * 100), 1),
                     "n_seg": len(seg), "note": "yearly"})


def main():
    REP.mkdir(parents=True, exist_ok=True)
    rows = []
    d = fit_keep_frozen(build_segments_full())
    fz = d.ts >= DEV_END
    arms = {"W1_overlay": (True, False, False), "W1v2_full": (True, True, True),
            "base_sign_only": (False, False, False), "ov+agree_info": (True, True, False)}
    baskets = {}
    for name, (sz, ag, kp) in arms.items():
        net, pos = arm_net(d, sz, ag, kp)
        dd = d.assign(net=net, pos=pos)[fz]
        b = dd.groupby("ts").net.mean()
        baskets[name] = b
        rows.append({"arm": name, "sharpe": round(sharpe(b), 3),
                     "ann_pct": round(float(b.mean() * SEG_PER_YEAR * 100), 1),
                     "n_seg": len(b),
                     "note": f"expo={float((dd.pos != 0).mean()):.2f}"})
        if name in ("W1_overlay", "W1v2_full"):
            yearly_rows(name, b, rows)
    r2 = r2_frozen()
    for tag in ("maker", "taker"):
        rows.append({"arm": f"R2_{tag}", "sharpe": round(sharpe(r2[tag]), 3),
                     "ann_pct": round(float(r2[tag].mean() * SEG_PER_YEAR * 100), 1),
                     "n_seg": len(r2[tag]), "note": ""})
    yearly_rows("R2_maker", r2["maker"], rows)
    cs = cs_frozen()
    for tag in ("maker", "taker"):
        rows.append({"arm": f"CS_{tag}", "sharpe": round(sharpe(cs[tag]), 3),
                     "ann_pct": round(float(cs[tag].mean() * SEG_PER_YEAR * 100), 1),
                     "n_seg": len(cs[tag]), "note": ""})
    yearly_rows("CS_maker", cs["maker"], rows)

    # D1
    s_w1, s_w1v2 = sharpe(baskets["W1_overlay"]), sharpe(baskets["W1v2_full"])
    d1_winner = "W1v2_full" if s_w1v2 > s_w1 else "W1_overlay"
    # D3：疊加（daily 對齊）
    dw = daily(baskets[d1_winner])
    dc = daily(cs["maker"])
    both = pd.concat([dw, dc], axis=1, keys=["w", "c"]).dropna()
    combo = 0.5 * both.w + 0.5 * both.c
    s_w_d, s_c_d, s_combo = sharpe(both.w), sharpe(both.c), sharpe(combo)
    rows += [{"arm": f"daily_{d1_winner}", "sharpe": round(s_w_d, 3),
              "ann_pct": round(float(both.w.mean() * 365 * 100), 1), "n_seg": len(both), "note": "daily 口徑"},
             {"arm": "daily_CS_maker", "sharpe": round(s_c_d, 3),
              "ann_pct": round(float(both.c.mean() * 365 * 100), 1), "n_seg": len(both), "note": "daily 口徑"},
             {"arm": "combo_50_50", "sharpe": round(s_combo, 3),
              "ann_pct": round(float(combo.mean() * 365 * 100), 1), "n_seg": len(combo), "note": "daily 口徑"}]
    for yr, seg in combo.groupby(combo.index.year):
        rows.append({"arm": f"combo_y{yr}", "sharpe": round(sharpe(seg), 3),
                     "ann_pct": round(float(seg.mean() * 365 * 100), 1), "n_seg": len(seg), "note": "yearly"})

    s_cs_mk = sharpe(cs["maker"])
    d1 = f"D1: {'W1v2 換裝' if s_w1v2 > s_w1 else '維持 W1'}（W1 {s_w1:+.3f} vs W1v2 {s_w1v2:+.3f}）"
    s_r2 = sharpe(r2["maker"])
    d2 = f"D2: {'R2 入觀察清單' if s_r2 > 0 else 'R2 衰減確認、不部署'}（maker {s_r2:+.3f}）"
    if s_cs_mk > 0 and s_combo >= s_w_d:
        d3 = f"D3: CS 納入 50:50 疊加腿（CS {s_cs_mk:+.3f}、combo {s_combo:+.3f} ≥ 單臂 {s_w_d:+.3f}）"
    elif s_cs_mk > 0:
        d3 = f"D3: CS 入觀察清單不疊加（CS {s_cs_mk:+.3f} 正但 combo {s_combo:+.3f} < 單臂 {s_w_d:+.3f}）"
    else:
        d3 = f"D3: CS 不納入（frozen maker {s_cs_mk:+.3f} ≤ 0）"
    for t in (d1, d2, d3):
        rows.append({"arm": t, "sharpe": np.nan, "ann_pct": np.nan, "n_seg": np.nan, "note": "DECISION"})
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wf1.tsv", sep="\t", index=False)
    print(f"frozen 窗：{DEV_END.date()} → 資料端；W 段表 frozen n={int(fz.sum())}")
    print(out.to_string(index=False))
    print("\n" + "\n".join((d1, d2, d3)))


if __name__ == "__main__":
    main()
