"""crypto_universal Phase A3 (G3) — breadth：跨標的訊號相關 → 有效寬度 B_eff。

假設（design.md §2 G3 + Grinold–Kahn IR ≈ IC·√B_eff）：crypto 高相關，若 9 標的
TSMOM 策略報酬近乎同一條曲線（ρ̄→1，B_eff→1），breadth 無組合價值（假 breadth）。
Gate：B_eff > 2。

方法：G2 勝出載體 = 規則 `sign(r_{42bars})`（≈L=168h TSMOM）、rebalance 24h、4H bars、
net@maker per-bar 報酬序列（G1/G2 同口徑）；**dev only**（< 2024-12-11）。
  - ρ̄ = 九標的策略報酬兩兩 Pearson 相關的平均（pairwise overlap ≥ 1000 bars）
  - B_eff = N / (1 + (N−1)·ρ̄)
  - 等權組合 Sharpe vs 單標的 median Sharpe（理論增益 ≈ √B_eff）

執行：uv run python tools/universal_probe/g3_breadth.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

DEV_END = pd.Timestamp("2024-12-11")
L_BARS, H_BARS = 42, 6           # 4H bars：L=168h，rebalance=24h
MAKER = 2.0 / 1e4
BARS_PER_YEAR = 2190


def strat_net_returns(close: pd.Series) -> pd.Series:
    c = close[close.index < DEV_END]
    arr = c.to_numpy()
    n = len(arr)
    pos = np.full(n, np.nan)
    reb = np.arange(L_BARS, n, H_BARS)
    sig = np.sign(arr[reb] - arr[reb - L_BARS])
    for i, t in enumerate(reb):
        pos[t:min(t + H_BARS, n)] = sig[i]
    ret = np.empty(n)
    ret[0] = 0.0
    ret[1:] = arr[1:] / arr[:-1] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    turnover = np.zeros(n)
    prev = np.concatenate([[0.0], sig[:-1]])
    turnover[reb] = np.abs(sig - prev)
    net = pos_prev * ret - turnover * MAKER
    s = pd.Series(net, index=c.index)
    return s.dropna()


def sharpe(x: pd.Series) -> float:
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(BARS_PER_YEAR)) if sd > 0 else np.nan


def main() -> None:
    rets = pd.DataFrame({s: strat_net_returns(load_close(s, "4hour")) for s in UNIVERSE9})

    corr = rets.corr(min_periods=1000)
    off = corr.to_numpy()[~np.eye(len(corr), dtype=bool)]
    rho_bar = float(off.mean())
    n = len(UNIVERSE9)
    b_eff = n / (1 + (n - 1) * rho_bar)

    sym_sharpes = {s: sharpe(rets[s].dropna()) for s in UNIVERSE9}
    port = rets.mean(axis=1, skipna=True).dropna()
    port_sharpe = sharpe(port)
    med = float(np.median(list(sym_sharpes.values())))

    print("=== G3 breadth（rule L=168h/H=24h, 4H, net@maker, dev<2024-12-11）===")
    print("per-symbol Sharpe:", {k: round(v, 3) for k, v in sym_sharpes.items()})
    print(f"pairwise corr: mean={rho_bar:.3f} min={off.min():.3f} max={off.max():.3f}")
    print(f"B_eff = {n}/(1+{n - 1}·{rho_bar:.3f}) = {b_eff:.2f}")
    print(f"組合 Sharpe={port_sharpe:.3f} vs 單標的 median={med:.3f} "
          f"→ 實測增益 {port_sharpe / med:.2f}×（理論 √B_eff={np.sqrt(b_eff):.2f}×）")
    print(f"\nGATE G3: B_eff = {b_eff:.2f}（需 >2）→ {'PASS' if b_eff > 2 else 'FAIL'}")

    out = Path(__file__).resolve().parents[2] / "autoresearch/crypto_universal/reports/uni_005_g3_corr.tsv"
    corr.round(3).to_csv(out, sep="\t")
    print(f"corr matrix → {out}")


if __name__ == "__main__":
    main()
