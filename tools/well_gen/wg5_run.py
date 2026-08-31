"""well_gen5 — B MOM 升格輪：O1 W1 重疊度 / P1 dynamic universe19 壓測 / S1 慢速容量 / LOO 集中度
（spec: autoresearch/well_gen5/PROMPT_well_gen5.md，P-WG5-1..5 凍結）。

升格對象（wg4 凍結配方，不動）：crypto9 4H r_168h CS rank、top3-bottom3 dollar-neutral、
24h rebalance、實算換手。窗口紀律：dev < 2024-12-11、零 frozen 接觸。

執行：uv run python tools/well_gen/wg5_run.py
輸出：autoresearch/well_gen5/reports/wg5_{o1,p1,s1,loo}.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.well_gen.wg4_run import (DEV_END, H, L168, MAKER, TAKER,  # noqa: E402
                                    SEG_PER_YEAR, sharpe)

REP = ROOT / "autoresearch" / "well_gen5" / "reports"
RNG = np.random.default_rng(20260831)
N_NULL = 20
DATA_DIR = ROOT / "Datas" / "universal"
UNIVERSE19 = sorted(p.name.replace("_4hour.npy", "") for p in DATA_DIR.glob("*_4hour.npy"))
MIN_N = 6
BASE_NULL_P95 = 0.464          # wg4 基線 MOM null p95（G-LOO 門檻）


def cs_econ(P: np.ndarray, SF: np.ndarray, cost: float, k: int = 3):
    """top-k / bottom-k dollar-neutral（每腿 gross 0.5），實算換手。n=9,k=3 ≡ wg4 _cs_econ。"""
    n = P.shape[1]
    r = rankdata(P, axis=1)
    wgt = np.where(r >= n - k + 1, 0.5 / k, np.where(r <= k, -0.5 / k, 0.0))
    gross = (wgt * SF).sum(axis=1)
    prev = np.vstack([np.zeros((1, n)), wgt[:-1]])
    turn = np.abs(wgt - prev).sum(axis=1)
    return gross - turn * cost, wgt


def crypto9_base():
    closes = {sym: load_close(sym, "4hour") for sym in UNIVERSE9}
    df = pd.concat(closes, axis=1).dropna()
    df = df[df.index < DEV_END]
    logc = np.log(df)
    grid = np.arange(L168, len(df) - H, H)
    ts = df.index[grid]
    P = logc.diff(L168).to_numpy()[grid]
    SF = (df.shift(-H) / df - 1.0).to_numpy()[grid]
    return df, grid, ts, P, SF


# ───────────────────────── O1：W1 重疊度／疊加定位 ─────────────────────────
def run_o1(P, SF, ts):
    net_mom, _ = cs_econ(P, SF, MAKER)
    sig = np.sign(P)                                   # W1 錨：sign(r168) 等權籃
    wgt = sig / sig.shape[1]
    prev = np.vstack([np.zeros((1, sig.shape[1])), wgt[:-1]])
    net_w1 = (wgt * SF).sum(axis=1) - np.abs(wgt - prev).sum(axis=1) * MAKER
    a, b = pd.Series(net_mom, index=ts), pd.Series(net_w1, index=ts)
    corr = float(a.corr(b))
    qa, qb = a.quantile(0.10), b.quantile(0.10)
    co = int(((a <= qa) & (b <= qb)).sum())
    co_ratio = co / (0.01 * len(a))
    combo = 0.5 * a + 0.5 * b
    s_mom, s_w1, s_combo = sharpe(a), sharpe(b), sharpe(combo)
    g = bool(abs(corr) < 0.5)
    out = pd.DataFrame([
        {"metric": "corr_net", "value": round(corr, 3), "note": f"gate |corr|<0.5 → {'PASS' if g else 'FAIL'}"},
        {"metric": "sharpe_mom", "value": round(s_mom, 3), "note": ""},
        {"metric": "sharpe_w1_sign168", "value": round(s_w1, 3), "note": "wg1 C3 base 口徑"},
        {"metric": "sharpe_combo_5050", "value": round(s_combo, 3),
         "note": f"{'>' if s_combo > max(s_mom, s_w1) else '<='} max(單臂) [informational]"},
        {"metric": "lefttail_cooccur_x", "value": round(co_ratio, 2),
         "note": f"{co} 段 / 獨立期望 {0.01*len(a):.1f} [informational]"}])
    out.to_csv(REP / "wg5_o1.tsv", sep="\t", index=False)
    print("[O1 W1 重疊度]"); print(out.to_string(index=False))
    print(f"  -> G-O1 {'PASS' if g else 'FAIL'}")
    return g


# ───────────────────────── P1：dynamic-entry universe19 ─────────────────────────
def run_p1():
    closes = {sym: load_close(sym, "4hour") for sym in UNIVERSE19}
    df = pd.concat(closes, axis=1).sort_index()
    df = df[df.index < DEV_END]
    logc = np.log(df)
    r168 = logc.diff(L168)
    sf = df.shift(-H) / df - 1.0
    grid = np.arange(L168, len(df) - H, H)
    P0 = r168.to_numpy()[grid]
    SF0 = sf.to_numpy()[grid]
    ts0 = df.index[grid]
    elig = (~np.isnan(P0)) & (~np.isnan(SF0))
    keep = elig.sum(axis=1) >= MIN_N
    P, SF, EL, ts = P0[keep], SF0[keep], elig[keep], ts0[keep]

    def econ_dyn(Pm):
        T, n = Pm.shape
        wgt = np.zeros((T, n))
        for i in range(T):
            e = EL[i]
            ne = int(e.sum())
            k = int(np.ceil(ne / 3))
            r = rankdata(Pm[i, e])
            w = np.where(r >= ne - k + 1, 0.5 / k, np.where(r <= k, -0.5 / k, 0.0))
            wgt[i, e] = w
        gross = np.nansum(wgt * np.nan_to_num(SF), axis=1)
        prev = np.vstack([np.zeros((1, n)), wgt[:-1]])
        turn = np.abs(wgt - prev).sum(axis=1)
        return gross - turn * MAKER, gross - turn * TAKER, float(turn.mean())

    net_mk, net_tk, turn = econ_dyn(P)
    ser = pd.Series(net_mk, index=ts)
    nulls = []
    for _ in range(N_NULL):
        Pn = P.copy()
        for j in range(P.shape[1]):
            m = EL[:, j]
            v = Pn[m, j]
            if len(v) > 60:
                Pn[m, j] = np.roll(v, int(RNG.integers(30, len(v) - 30)))
        nulls.append(sharpe(econ_dyn(Pn)[0]))
    p95 = float(np.quantile(nulls, 0.95))
    s_full = sharpe(net_mk)
    g = bool(s_full > 0 and s_full > p95)
    sub = ser[ser.index >= "2020-09-29"]
    early = ser[ser.index < "2020-09-29"]
    rows = [{"window": f"full({ts[0].date()}→{ts[-1].date()})", "sharpe_maker": round(s_full, 3),
             "sharpe_taker": round(sharpe(net_tk), 3),
             "ann_maker_pct": round(float(np.nanmean(net_mk)) * SEG_PER_YEAR * 100, 1),
             "turnover_per_seg": round(turn, 3), "null_p95": round(p95, 3),
             "gate": "PASS" if g else "FAIL"},
            {"window": "sub_2020-09-29+（wg4 可比）", "sharpe_maker": round(sharpe(sub), 3),
             "sharpe_taker": np.nan, "ann_maker_pct": round(float(sub.mean()) * SEG_PER_YEAR * 100, 1),
             "turnover_per_seg": np.nan, "null_p95": np.nan, "gate": "info"},
            {"window": "early_→2020-09-29", "sharpe_maker": round(sharpe(early), 3),
             "sharpe_taker": np.nan, "ann_maker_pct": round(float(early.mean()) * SEG_PER_YEAR * 100, 1),
             "turnover_per_seg": np.nan, "null_p95": np.nan, "gate": "info"}]
    for yr, seg in ser.groupby(ser.index.year):
        if len(seg) >= 60:
            rows.append({"window": f"y{yr}", "sharpe_maker": round(sharpe(seg), 3),
                         "sharpe_taker": np.nan,
                         "ann_maker_pct": round(float(seg.mean()) * SEG_PER_YEAR * 100, 1),
                         "turnover_per_seg": np.nan, "null_p95": np.nan, "gate": "info"})
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wg5_p1.tsv", sep="\t", index=False)
    print("\n[P1 dynamic universe19]")
    print(f"  段數={len(ts)}，池 {MIN_N}~{int(EL.sum(axis=1).max())} 檔")
    print(out.to_string(index=False))
    print(f"  -> G-P1 {'PASS' if g else 'FAIL'}")
    return g


# ───────────────────────── S1：慢速變體容量讀數 ─────────────────────────
def run_s1(df):
    logc = np.log(df)
    rows, ok = [], True
    for label, stride in [("base_24h", H), ("slow_48h", 12), ("slow_72h", 18)]:
        grid = np.arange(L168, len(df) - stride, stride)
        P = logc.diff(L168).to_numpy()[grid]
        SF = (df.shift(-stride) / df - 1.0).to_numpy()[grid]
        bpy = 8760.0 / (4 * stride)
        net_mk, _ = cs_econ(P, SF, MAKER)
        net_tk, _ = cs_econ(P, SF, TAKER)
        s_mk = sharpe(net_mk, bpy=bpy)
        rows.append({"variant": label, "sharpe_maker": round(s_mk, 3),
                     "sharpe_taker": round(sharpe(net_tk, bpy=bpy), 3),
                     "ann_maker_pct": round(float(np.nanmean(net_mk)) * bpy * 100, 1),
                     "gate": "-" if label == "base_24h" else ("PASS" if s_mk > 0 else "FAIL")})
        if label != "base_24h":
            ok &= s_mk > 0
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wg5_s1.tsv", sep="\t", index=False)
    print("\n[S1 慢速變體]"); print(out.to_string(index=False))
    print(f"  -> G-S1 {'PASS' if ok else 'FAIL'}")
    return ok


# ───────────────────────── LOO：集中度檢查 ─────────────────────────
def run_loo(df):
    logc = np.log(df)
    grid = np.arange(L168, len(df) - H, H)
    rows = []
    vals = []
    for drop in [None] + list(df.columns.get_level_values(0).unique()
                              if isinstance(df.columns, pd.MultiIndex) else df.columns):
        cols = [c for c in df.columns if c != drop]
        P = logc[cols].diff(L168).to_numpy()[grid]
        SF = (df[cols].shift(-H) / df[cols] - 1.0).to_numpy()[grid]
        net, _ = cs_econ(P, SF, MAKER)
        s = sharpe(net)
        rows.append({"dropped": drop or "(none)", "sharpe_maker": round(s, 3)})
        if drop is not None:
            vals.append(s)
    mn = float(np.min(vals))
    g = bool(mn > BASE_NULL_P95)
    out = pd.DataFrame(rows + [{"dropped": f"GATE_LOO(min={mn:.3f}>{BASE_NULL_P95})",
                                "sharpe_maker": "PASS" if g else "FAIL"}])
    out.to_csv(REP / "wg5_loo.tsv", sep="\t", index=False)
    print("\n[LOO 集中度]"); print(out.to_string(index=False))
    print(f"  -> G-LOO {'PASS' if g else 'FAIL'}")
    return g


def main():
    REP.mkdir(parents=True, exist_ok=True)
    df, grid, ts, P, SF = crypto9_base()
    go1 = run_o1(P, SF, ts)
    gp1 = run_p1()
    gs1 = run_s1(df)
    gloo = run_loo(df)
    print(f"\n=== well_gen5: G-O1={'PASS' if go1 else 'FAIL'} G-P1={'PASS' if gp1 else 'FAIL'} "
          f"G-S1={'PASS' if gs1 else 'FAIL'} G-LOO={'PASS' if gloo else 'FAIL'} ===")


if __name__ == "__main__":
    main()
