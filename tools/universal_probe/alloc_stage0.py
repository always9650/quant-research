"""cross_asset_alloc Stage 0 — train/valid/test 切分 + 四個配置 benchmark。

本 campaign 的核心問題：模型能否學一個 {趨勢強度, 波動, 排名} → 權重 的函數，
打贏 vol-parity（只用 1/σ）的「配置」？方向維持零參數 TSMOM 規則（saga+G2 證 ML 不勝方向），
模型只決定**配置**（capital allocation across per-asset strategies）。

Stage 0 = 先把問題的「上界 / 主對手 / 地板」量出來，並固定 train/valid/test 切分。

協定（承襲 cross_asset_equity 載體與成本口徑）：
  - 池 = 25 美股（long_only）+ 9 crypto（long_short）= 34 標的（依 cae_006 方向）。
  - 載體 = 零參數 TSMOM，L=120 / H=20（與 g3 共同日線載體一致），per-asset net 日報酬。
  - 成本 per-side：crypto 2bps（maker）、equity 10bps（cae closure 保守口徑，已證不 binding）。
  - 配置作用於「per-asset 策略報酬矩陣」（方向已由規則固定），權重 = 在 simplex 上分配資本。

四個 benchmark（每個 split 各算）：
  1. equal_weight   — w_i = 1/N_avail（等權，地板對照）
  2. vol_parity_wf  — w_i ∝ 1/σ_{trailing 60d, shift1}（**主對手**，walk-forward 可實作）
  3. random_null    — Dirichlet 隨機靜態權重 × N_DRAW → Sharpe 分佈（null 地板；vol-parity 應位居高百分位）
  4. ex_post_optimal— 該 split 上 in-sample max-Sharpe simplex 權重（**上界**，含 look-ahead）

兩種切法（plan §test 切分兩種都跑當 ablation，比顯著差異）：
  split_A（primary）: train ≤2021-12-31 | valid 2022..2023 | test 2024-01-01..（frozen）
  split_B（ablation）: train ≤2022-12-31 | valid 2023..2024-06 | test 2024-07-01..（frozen）

執行：uv run python tools/universal_probe/alloc_stage0.py
輸出：autoresearch/cross_asset_alloc/cae_alloc_000_benchmarks.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
BPY = 252
L, H = 120, 20
MAKER_BPS = 2.0    # crypto per-side
EQUITY_BPS = 10.0  # equity per-side（cae closure 保守，已證不 binding）
TRAIL_VOL = 60     # vol-parity trailing 窗
TRAIL_MIN = 20
N_DRAW = 2000      # random null 抽樣數
VOL_FLOOR = 1e-6
START = pd.Timestamp("2018-01-01")  # crypto 有意義介入起點（截前 crypto 純美股期，保跨資產框架）

# 25 美股全集（含 cae G1 5 檔負 edge 輸家，保留破 survivorship — 配置層要能在含輸家的池裡運作）
EQUITY25 = [
    "AAPL", "ADBE", "ADI", "AMAT", "AMD", "AMZN", "AVGO", "CRM", "CSCO", "GOOGL",
    "HPQ", "IBM", "INTC", "INTU", "KLAC", "LRCX", "META", "MSFT", "MU", "NFLX",
    "NOW", "NVDA", "ORCL", "QCOM", "TXN",
]

# 切分（兩種）：(name, train_end, valid_end)；test = valid_end 之後到資料尾
SPLITS = {
    "A": ("2021-12-31", "2023-12-31"),  # primary：valid 含 2022 熊市
    "B": ("2022-12-31", "2024-06-30"),  # ablation：較晚邊界
}


def strat_net(close: pd.Series, long_only: bool, cost_bps: float) -> pd.Series:
    """零參數 TSMOM net 日報酬。long_only → pos∈{0,+1}；否則 pos∈{-1,+1}。"""
    arr = close.to_numpy()
    n = len(arr)
    if n <= L + H:
        return pd.Series(dtype=float)
    pos = np.full(n, np.nan)
    reb = np.arange(L, n, H)
    sig = np.sign(arr[reb] - arr[reb - L])
    if long_only:
        sig = np.maximum(sig, 0.0)
    for i, t in enumerate(reb):
        pos[t:min(t + H, n)] = sig[i]
    ret = np.empty(n)
    ret[0] = 0.0
    ret[1:] = arr[1:] / arr[:-1] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    turn = np.zeros(n)
    prev = np.concatenate([[0.0], sig[:-1]])
    turn[reb] = np.abs(sig - prev)
    net = pos_prev * ret - turn * cost_bps / 1e4
    return pd.Series(net, index=close.index).dropna()


def build_matrix() -> pd.DataFrame:
    """34 標的 per-asset net 日報酬寬表（NaN = 無倉/未上市）。"""
    cols = {}
    for s in EQUITY25:
        r = strat_net(load_close(s, "1day"), long_only=True, cost_bps=EQUITY_BPS)
        if len(r):
            cols[s] = r
    for s in UNIVERSE9:
        r = strat_net(load_close(s, "1day"), long_only=False, cost_bps=MAKER_BPS)
        if len(r):
            cols[s] = r
    df = pd.DataFrame(cols).sort_index()
    # tz-naive 對齊
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[df.index >= START]
    return df


def sharpe(x: pd.Series | np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(BPY)) if sd > VOL_FLOOR else np.nan


def ann(x: pd.Series | np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.mean() * BPY * 100) if len(x) else np.nan


def eq_weight_port(R: pd.DataFrame) -> pd.Series:
    """等權：每日對當日有倉標的平均。"""
    return R.mean(axis=1, skipna=True)


def vol_parity_port(R_full: pd.DataFrame) -> pd.Series:
    """walk-forward inverse-vol：w_i ∝ 1/σ_{trailing,t-1}，每日對有效標的 renorm。"""
    vol = R_full.rolling(TRAIL_VOL, min_periods=TRAIL_MIN).std().shift(1)
    inv = 1.0 / vol.clip(lower=VOL_FLOOR)
    inv = inv.where(R_full.notna())          # 只配當日有倉標的
    w = inv.div(inv.sum(axis=1), axis=0)
    return (w * R_full).sum(axis=1, skipna=True).where(w.sum(axis=1) > 0)


def random_null(R: pd.DataFrame, seed0: int = 12345) -> dict:
    """Dirichlet 靜態隨機權重 × N_DRAW → Sharpe 分佈。只用該 split 內有效標的（≥30 obs）。"""
    cols = [c for c in R.columns if R[c].notna().sum() >= 30]
    sub = R[cols].fillna(0.0)
    arr = sub.to_numpy()                      # (T, K)
    K = arr.shape[1]
    rng = np.random.default_rng(seed0)
    shs = np.empty(N_DRAW)
    for i in range(N_DRAW):
        w = rng.dirichlet(np.ones(K))
        port = arr @ w
        shs[i] = sharpe(port)
    shs = shs[~np.isnan(shs)]
    return {
        "p5": float(np.percentile(shs, 5)),
        "p50": float(np.percentile(shs, 50)),
        "p95": float(np.percentile(shs, 95)),
        "mean": float(shs.mean()),
        "max": float(shs.max()),
        "n_assets": K,
    }


def ex_post_optimal(R: pd.DataFrame) -> dict:
    """該 split in-sample max-Sharpe over simplex（w>=0, sum=1）→ 上界（look-ahead）。"""
    from scipy.optimize import minimize
    cols = [c for c in R.columns if R[c].notna().sum() >= 30]
    sub = R[cols].fillna(0.0)
    mu = sub.mean().to_numpy()
    cov = sub.cov().to_numpy()
    K = len(cols)

    def neg_sharpe(w):
        port_mu = w @ mu
        port_sd = np.sqrt(max(w @ cov @ w, 1e-18))
        return -port_mu / port_sd

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    bnds = [(0.0, 1.0)] * K
    w0 = np.ones(K) / K
    res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-10})
    w = res.x
    port = sub.to_numpy() @ w
    top = sorted(zip(cols, w), key=lambda kv: -kv[1])[:5]
    return {
        "sharpe": sharpe(port),
        "ann_pct": ann(port),
        "n_assets": K,
        "top5": ", ".join(f"{s}:{wt:.2f}" for s, wt in top),
    }


def slice_window(s: pd.Series, lo: pd.Timestamp | None, hi: pd.Timestamp | None) -> pd.Series:
    if lo is not None:
        s = s[s.index >= lo]
    if hi is not None:
        s = s[s.index <= hi]
    return s


def main() -> None:
    np.seterr(all="ignore")  # Dirichlet/SLSQP matmul 的 BLAS 雜訊（已確認無 inf，max|ret|≈3.9 DOGE 2021 真實暴漲）
    R = build_matrix()
    print(f"=== Stage 0 矩陣：{R.shape[1]} 標的 × {R.shape[0]} 日 "
          f"({R.index[0].date()} → {R.index[-1].date()}) ===")
    print(f"載體 L={L}/H={H}；成本 crypto={MAKER_BPS}bps equity={EQUITY_BPS}bps；"
          f"vol-parity trail={TRAIL_VOL}d")

    # 全期 vol-parity（walk-forward 連續，避免邊界 warmup 丟失）
    vp_full = vol_parity_port(R)
    eq_full = eq_weight_port(R)

    rows = []
    for sk, (tr_end, va_end) in SPLITS.items():
        tr_end = pd.Timestamp(tr_end)
        va_end = pd.Timestamp(va_end)
        windows = {
            "train": (None, tr_end),
            "valid": (tr_end + pd.Timedelta(days=1), va_end),
            "test": (va_end + pd.Timedelta(days=1), None),
        }
        print(f"\n┌─ Split {sk}: train ≤{tr_end.date()} | "
              f"valid →{va_end.date()} | test {(va_end + pd.Timedelta(days=1)).date()}→ (frozen)")
        for wname, (lo, hi) in windows.items():
            Rw = R.loc[(R.index >= (lo or R.index[0])) & (R.index <= (hi or R.index[-1]))]
            eqw = slice_window(eq_full, lo, hi)
            vpw = slice_window(vp_full, lo, hi)
            null = random_null(Rw)
            opt = ex_post_optimal(Rw)
            n_days = len(Rw)
            S_eq = sharpe(eqw)
            S_vp = sharpe(vpw)
            vp_pct = float((np.asarray([null["p5"], null["p50"], null["p95"]]) < S_vp).sum())  # 粗略位階
            print(f"│  {wname:5s} [{n_days:4d}d] | "
                  f"equal={S_eq:+.3f} | **vol-parity={S_vp:+.3f}** | "
                  f"null p50={null['p50']:+.3f} p95={null['p95']:+.3f} max={null['max']:+.3f} | "
                  f"**opt(上界)={opt['sharpe']:+.3f}**")
            rows.append({
                "split": sk, "window": wname, "n_days": n_days,
                "n_assets": opt["n_assets"],
                "equal_sharpe": round(S_eq, 3),
                "volparity_sharpe": round(S_vp, 3),
                "volparity_ann_pct": round(ann(vpw), 1),
                "null_p50": round(null["p50"], 3),
                "null_p95": round(null["p95"], 3),
                "null_max": round(null["max"], 3),
                "optimal_sharpe": round(opt["sharpe"], 3),
                "optimal_ann_pct": round(opt["ann_pct"], 1),
                "vp_beats_eq": S_vp > S_eq,
                "vp_above_null_p95": S_vp > null["p95"],
                "opt_top5": opt["top5"],
            })
        print(f"└─ Split {sk} opt test top5: {[r['opt_top5'] for r in rows if r['split']==sk and r['window']=='test'][0]}")

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cae_alloc_000_benchmarks.tsv", sep="\t", index=False)
    print(f"\n寫入 {OUT / 'cae_alloc_000_benchmarks.tsv'}")
    print("\n判讀指引：")
    print("  - vol-parity 為主對手；模型 valid Sharpe 須顯著 > vol-parity 才往下一 gate。")
    print("  - opt(上界) − vol-parity = 配置層理論可榨空間；空間小 → 先驗 NoGo 機率高。")
    print("  - vol-parity vs null p95：vol-parity 若已 > null p95，代表 1/σ 本身已是強配置 → 更難贏。")


if __name__ == "__main__":
    main()
