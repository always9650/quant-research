#!/usr/bin/env python
"""§B — regime gate × crypto_universal TSMOM 4H 條件化 premium（dev 窗、零訓練）。

spec：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_rule_exit_regime.md §B（預註冊）。

載體逐字沿 final_oos.build：4H、sig=sign(C_t−C_{t−42})、rebalance 6 bars、vol-sizing
clip(σ*/σ, 0.25, 1.5)（σ*=dev 窗中位）、等權 universe9、maker 2bp / taker 7bp per-side×|Δpos|。
窗：ts < 2022-01-01（紅線 2；OOS 2024-12-11+ 不重讀；2022-01-01～2024-12-10 本輪不讀）。
regime（各標的、backward-only、rebalance bar 讀取並持有 H bars）：
  vol 三分位：4H Wilder ATR(20)/Close rolling pct（540 bars=90 天、min_periods 120）
  trend 象限：sign(C−SMA_42) × VolHigh(pct ≥ 2/3) → BullHigh/BullLow/BearHigh/BearLow
讀數：per (axis × regime × fold) pooled net@maker/@taker、Sharpe@maker、breakeven、n_bars；
  premium = Sharpe(regime) − Sharpe(all)；null = per-symbol block-shuffle regime（180 bars）99 draws p95。
判準：某 regime premium > null p95 於 ≥3/4 folds → 呈報；否則 regime gate 軸對此載體關閉。
附：HGB 探針 regime 可測性（持出 fold 3-way OVR AUC），不進判準。
輸出：autoresearch/crypto_universal/reports/regime_tsmom_gate.tsv（＋_null.tsv、_probe.tsv）

執行（repo root）：uv run python tools/universal_probe/regime_tsmom_gate.py
  addendum §C.2（窗擴至 crypto_universal 自身 dev，OOS 仍不讀）：
    ... --dev-end 2024-12-11 --tag dev2024   → regime_tsmom_gate_dev2024*.tsv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, DATA_DIR  # noqa: E402
from tools.mcts_oracle.s6_ta_scanner import wilder_atr  # noqa: E402

OUT_DIR = REPO_ROOT / "autoresearch" / "crypto_universal" / "reports"
DEV_END = pd.Timestamp("2022-01-01")   # 預設；--dev-end 覆寫（flag-gated）
OOS_START = pd.Timestamp("2024-12-11")  # final_oos.py 一次性 OOS 起點：--dev-end 不得超過
TAG = ""
L_BARS, H_BARS = 42, 6
MAKER, TAKER = 2.0 / 1e4, 7.0 / 1e4
BARS_PER_YEAR = 2190
PCT_WINDOW, PCT_MINP = 540, 120
SMA_W = 42
BLOCK = 180
N_DRAWS = 99
SEED = 20260903
N_FOLDS = 4
VOL_NAMES = {0: "low", 1: "mid", 2: "high"}
QUAD_NAMES = {0: "BullHigh", 1: "BullLow", 2: "BearHigh", 3: "BearLow"}


def load_ohlc(symbol: str) -> pd.DataFrame:
    arr = np.load(DATA_DIR / f"{symbol}_4hour.npy")
    idx = pd.to_datetime(arr[:, 0], unit="s")
    df = pd.DataFrame(arr[:, 1:5], index=idx, columns=["O", "H", "L", "C"])
    df = df[df.index < DEV_END]
    assert (df.index < DEV_END).all()
    return df


def regimes(df: pd.DataFrame):
    """per-bar (vol_code 0/1/2 or −1, quad_code 0..3 or −1)，純 backward。"""
    C = df["C"].to_numpy()
    atr = wilder_atr(df["H"].to_numpy(), df["L"].to_numpy(), C)
    pct = pd.Series(atr / C).rolling(PCT_WINDOW, min_periods=PCT_MINP).rank(pct=True).to_numpy()
    ok = np.isfinite(pct)
    vol = np.full(len(C), -1, dtype=np.int8)
    vol[ok & (pct < 1 / 3)] = 0
    vol[ok & (pct >= 1 / 3) & (pct < 2 / 3)] = 1
    vol[ok & (pct >= 2 / 3)] = 2
    sma = pd.Series(C).rolling(SMA_W, min_periods=SMA_W).mean().to_numpy()
    bull = C >= sma
    quad = np.full(len(C), -1, dtype=np.int8)
    m = ok & np.isfinite(sma)
    hi = pct >= 2 / 3
    quad[m & bull & hi] = 0
    quad[m & bull & ~hi] = 1
    quad[m & ~bull & hi] = 2
    quad[m & ~bull & ~hi] = 3
    return vol, quad, pct


def build(symbol: str):
    """沿 final_oos.build（σ* 以本輪 dev 窗中位），另回傳 rebalance-held regime 與探針特徵。"""
    df = load_ohlc(symbol)
    arr = df["C"].to_numpy()
    n = len(arr)
    r1 = pd.Series(np.log(arr)).diff()
    sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
    sigma_star = float(np.nanmedian(sigma))
    reb = np.arange(L_BARS, n, H_BARS)
    sig = np.sign(arr[reb] - arr[reb - L_BARS])
    size = np.clip(sigma_star / np.where(sigma[reb] > 0, sigma[reb], np.nan), 0.25, 1.5)
    target = sig * np.nan_to_num(size, nan=1.0)
    vol, quad, pct = regimes(df)
    pos = np.full(n, np.nan)
    vol_h = np.full(n, -1, dtype=np.int8)
    quad_h = np.full(n, -1, dtype=np.int8)
    for i, t in enumerate(reb):
        e = min(t + H_BARS, n)
        pos[t:e] = target[i]
        vol_h[t:e] = vol[t]
        quad_h[t:e] = quad[t]
    ret = np.empty(n)
    ret[0] = 0.0
    ret[1:] = arr[1:] / arr[:-1] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    turnover = np.zeros(n)
    prev = np.concatenate([[0.0], target[:-1]])
    turnover[reb] = np.abs(target - prev)
    # regime 對齊 gross 所用倉位（pos_prev）→ 同樣 shift 1
    vol_p = np.concatenate([[-1], vol_h[:-1]]).astype(np.int8)
    quad_p = np.concatenate([[-1], quad_h[:-1]]).astype(np.int8)
    gross = pd.Series(pos_prev * ret, index=df.index)
    ok = gross.notna().to_numpy()
    frame = pd.DataFrame({"gross": gross.to_numpy(), "turn": turnover,
                          "vol": vol_p, "quad": quad_p}, index=df.index)[ok]
    # 探針特徵（rebalance bars；預測當根 vol regime；持出 fold）
    r6 = pd.Series(np.log(arr)).diff(6).to_numpy()
    r42 = pd.Series(np.log(arr)).diff(42).to_numpy()
    probe = pd.DataFrame({
        "atr_c": (wilder_atr(df["H"].to_numpy(), df["L"].to_numpy(), arr) / arr)[reb],
        "abs_r1": np.abs(r1.to_numpy())[reb],
        "abs_r6": np.abs(r6)[reb],
        "r42_z": (r42 / (sigma * np.sqrt(42)))[reb],
        "y": vol[reb],
    }, index=df.index[reb])
    probe = probe[(probe.y >= 0) & np.isfinite(probe.drop(columns="y")).all(axis=1)]
    return frame, probe


def pooled_series(G: pd.DataFrame, T: pd.DataFrame, R: pd.DataFrame, code):
    """code=None → 全樣本；否則只平均當時處於該 regime 的標的。"""
    if code is None:
        g = G.mean(axis=1, skipna=True)
        t = T.mean(axis=1, skipna=True)
    else:
        m = R == code
        g = G.where(m).mean(axis=1, skipna=True)
        t = T.where(m).mean(axis=1, skipna=True)
    ok = g.notna()
    return g[ok], t[ok].fillna(0.0)


def sharpe(g: pd.Series, t: pd.Series, cost: float) -> float:
    net = g - t * cost
    sd = net.std()
    return float(net.mean() / sd * np.sqrt(BARS_PER_YEAR)) if sd > 0 and len(net) > 10 else np.nan


def fold_masks(index: pd.DatetimeIndex):
    iv = index.asi8
    edges = np.linspace(iv[0], iv[-1], N_FOLDS + 1)
    return [(iv >= edges[i]) & (iv <= edges[i + 1]) for i in range(N_FOLDS)]


def readings(G, T, R, names, folds):
    out = {}
    for f, m in enumerate(folds):
        Gf, Tf, Rf = G[m], T[m], R[m]
        g_all, t_all = pooled_series(Gf, Tf, Rf, None)
        s_all = sharpe(g_all, t_all, MAKER)
        for code, name in names.items():
            g, t = pooled_series(Gf, Tf, Rf, code)
            s = sharpe(g, t, MAKER)
            st = t.sum()
            out[(name, f)] = dict(
                n_bars=int(len(g)), sharpe_maker=s, sharpe_all=s_all,
                premium=s - s_all,
                net_maker_bps=float((g - t * MAKER).sum() * 1e4),
                net_taker_bps=float((g - t * TAKER).sum() * 1e4),
                ann_maker_pct=float((g - t * MAKER).mean() * BARS_PER_YEAR * 100),
                breakeven_bps=float(1e4 * g.sum() / st) if st > 0 else np.nan,
            )
    return out


def block_shuffle(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(arr)
    nb = int(np.ceil(n / BLOCK))
    order = rng.permutation(nb)
    out = np.concatenate([arr[b * BLOCK:(b + 1) * BLOCK] for b in order])
    return out[:n]


def probe_auc(P: pd.DataFrame, folds_by_time):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    rows = []
    iv = P.index.asi8
    edges = np.linspace(iv.min(), iv.max(), N_FOLDS + 1)
    X = P.drop(columns="y").to_numpy()
    y = P["y"].to_numpy()
    for f in range(N_FOLDS):
        te = (iv >= edges[f]) & (iv <= edges[f + 1])
        tr = ~te
        if len(np.unique(y[te])) < 3 or len(np.unique(y[tr])) < 3:
            rows.append(dict(fold=f, auc=np.nan, n_te=int(te.sum())))
            continue
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                             max_depth=3, random_state=0)
        clf.fit(X[tr], y[tr])
        pr = clf.predict_proba(X[te])
        rows.append(dict(fold=f, auc=float(roc_auc_score(y[te], pr, multi_class="ovr")),
                         n_te=int(te.sum())))
    return pd.DataFrame(rows)


def main():
    global DEV_END, TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-end", default=str(DEV_END.date()))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    DEV_END = pd.Timestamp(args.dev_end)
    assert DEV_END <= OOS_START, "dev-end must not read the consumed OOS window"
    TAG = f"_{args.tag}" if args.tag else ""
    print(f"window: ts < {DEV_END.date()}  tag={TAG or '-'}")
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames, probes = {}, {}
    for s in UNIVERSE9:
        frames[s], probes[s] = build(s)
        print(f"{s:>9s}: {len(frames[s])} bars {frames[s].index[0].date()} → "
              f"{frames[s].index[-1].date()}", flush=True)
    G = pd.DataFrame({s: f["gross"] for s, f in frames.items()})
    T = pd.DataFrame({s: f["turn"] for s, f in frames.items()})
    RV = pd.DataFrame({s: f["vol"] for s, f in frames.items()}).fillna(-1).astype(np.int8)
    RQ = pd.DataFrame({s: f["quad"] for s, f in frames.items()}).fillna(-1).astype(np.int8)
    assert (G.index < DEV_END).all()
    folds = fold_masks(G.index)
    edges = [G.index[m][[0, -1]] for m in folds]

    obs = {"vol": readings(G, T, RV, VOL_NAMES, folds),
           "quad": readings(G, T, RQ, QUAD_NAMES, folds)}
    print(f"observed done ({time.time() - t0:.0f}s)", flush=True)

    # null：per-symbol block shuffle regime 標籤（vol 與 quad 同一置換，保持相依）
    null = {"vol": {k: [] for k in obs["vol"]}, "quad": {k: [] for k in obs["quad"]}}
    rng = np.random.default_rng(SEED)
    for d in range(N_DRAWS):
        RVs, RQs = RV.copy(), RQ.copy()
        for s in UNIVERSE9:
            sub = rng.integers(0, 2**31)
            r_ = np.random.default_rng(sub)
            RVs[s] = block_shuffle(RV[s].to_numpy(), r_)
            RQs[s] = block_shuffle(RQ[s].to_numpy(), np.random.default_rng(sub))
        for axis, R_, names in (("vol", RVs, VOL_NAMES), ("quad", RQs, QUAD_NAMES)):
            rd = readings(G, T, R_, names, folds)
            for k, v in rd.items():
                null[axis][k].append(v["premium"])
        if (d + 1) % 10 == 0:
            print(f"  null draw {d + 1}/{N_DRAWS} ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for axis in ("vol", "quad"):
        for (name, f), v in obs[axis].items():
            nl = np.array(null[axis][(name, f)], dtype=float)
            nl = nl[np.isfinite(nl)]
            p95 = float(np.percentile(nl, 95)) if len(nl) else np.nan
            p = float((1 + (nl >= v["premium"]).sum()) / (1 + len(nl))) if len(nl) else np.nan
            rows.append(dict(axis=axis, regime=name, fold=f,
                             fold_start=str(edges[f][0].date()), fold_end=str(edges[f][1].date()),
                             **{k: (round(x, 4) if isinstance(x, float) else x)
                                for k, x in v.items()},
                             null_p95=round(p95, 4), null_p=round(p, 4),
                             null_n=int(len(nl)),
                             beats_null=bool(np.isfinite(v["premium"]) and v["premium"] > p95)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"regime_tsmom_gate{TAG}.tsv", sep="\t", index=False)

    # 判準彙總
    summ = (df.groupby(["axis", "regime"])
              .agg(folds_beat=("beats_null", "sum"),
                   premium_mean=("premium", "mean"),
                   premium_min=("premium", "min"),
                   n_bars=("n_bars", "sum"),
                   net_maker_bps=("net_maker_bps", "sum"),
                   net_taker_bps=("net_taker_bps", "sum"))
              .reset_index())
    summ["report_flag"] = summ.folds_beat >= 3
    summ.to_csv(OUT_DIR / f"regime_tsmom_gate_summary{TAG}.tsv", sep="\t", index=False)

    # 探針
    P = pd.concat(probes.values()).sort_index()
    pr = probe_auc(P, folds)
    pr.to_csv(OUT_DIR / f"regime_tsmom_gate_probe{TAG}.tsv", sep="\t", index=False)

    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(df[["axis", "regime", "fold", "n_bars", "sharpe_maker", "sharpe_all",
                  "premium", "null_p95", "null_p", "beats_null", "net_maker_bps",
                  "breakeven_bps"]].to_string(index=False))
        print("\n== summary ==")
        print(summ.to_string(index=False))
        print("\n== probe (vol regime 3-way OVR AUC, held-out fold) ==")
        print(pr.to_string(index=False))
    print(f"\nreport_flag: {int(summ.report_flag.sum())}/{len(summ)}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
