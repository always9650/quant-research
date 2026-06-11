"""crypto_universal — 最終 OOS 一次性評估（Q2 協定：winner 確認後對 test 評一次）。

凍結載體（G1–A4 在 dev 上定案，OOS 前不得再動）：
  rule TSMOM：4H，sig = sign(r_{42bars})（L=168h），rebalance 每 6 bars（24h）
  vol-sizing overlay（A4 勝出）：pos = sig × clip(σ*_s/σ_t, 0.25, 1.5)，σ*_s = dev 中位 EWMA σ
  成本：maker 2bps per-side × |Δpos|（G1 同口徑）；對照亦報 taker 7bps。

OOS = 2024-12-11 → 2026-06-11（18 個月，僅此一次）。
誠實註記：rule family 經 G1 全歷史統計選出（G1 曾以聚合統計掃過此窗）；
但 L≥168h 是寬 family 非單格、且本檔不再做任何選擇。

執行：uv run python tools/universal_probe/final_oos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

OOS_START = pd.Timestamp("2024-12-11")
L_BARS, H_BARS = 42, 6
MAKER, TAKER = 2.0 / 1e4, 7.0 / 1e4
BARS_PER_YEAR = 2190


def build(symbol: str):
    c = load_close(symbol, "4hour")
    arr = c.to_numpy()
    r1 = pd.Series(np.log(arr)).diff()
    sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
    dev_mask = np.asarray(c.index < OOS_START)
    sigma_star = float(np.nanmedian(sigma[dev_mask]))
    reb = np.arange(L_BARS, len(arr), H_BARS)
    sig = np.sign(arr[reb] - arr[reb - L_BARS])
    size = np.clip(sigma_star / np.where(sigma[reb] > 0, sigma[reb], np.nan), 0.25, 1.5)
    target = sig * np.nan_to_num(size, nan=1.0)
    n = len(arr)
    pos = np.full(n, np.nan)
    for i, t in enumerate(reb):
        pos[t:min(t + H_BARS, n)] = target[i]
    ret = np.empty(n)
    ret[0] = 0.0
    ret[1:] = arr[1:] / arr[:-1] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    turnover = np.zeros(n)
    prev = np.concatenate([[0.0], target[:-1]])
    turnover[reb] = np.abs(target - prev)
    gross = pd.Series(pos_prev * ret, index=c.index)
    turn = pd.Series(turnover, index=c.index)
    return gross.dropna(), turn.reindex(gross.dropna().index)


def stats(g: pd.Series, t: pd.Series, cost: float) -> dict:
    net = g - t * cost
    sd = net.std()
    be = 1e4 * g.sum() / t.sum() if t.sum() > 0 else np.nan
    return {"ann_pct": round(float(net.mean() * BARS_PER_YEAR * 100), 2),
            "sharpe": round(float(net.mean() / sd * np.sqrt(BARS_PER_YEAR)), 3) if sd > 0 else np.nan,
            "breakeven_bps": round(be, 2)}


def main() -> None:
    G, T = {}, {}
    print("=== 最終 OOS（2024-12-11 → 2026-06-11，凍結 rule+vol-sizing）per-symbol net@maker ===")
    for s in UNIVERSE9:
        g, t = build(s)
        m = g.index >= OOS_START
        G[s], T[s] = g[m], t[m]
        st = stats(G[s], T[s], MAKER)
        print(f"{s:>9s}: ann={st['ann_pct']:+8.2f}%  Sharpe={st['sharpe']:+.3f}  "
              f"breakeven={st['breakeven_bps']:+.2f}bps")

    gp = pd.DataFrame(G).mean(axis=1, skipna=True).dropna()
    tp = pd.DataFrame(T).mean(axis=1, skipna=True).reindex(gp.index)
    print("\n=== 組合（等權 universe9）===")
    for tag, c in [("maker2", MAKER), ("taker7", TAKER)]:
        st = stats(gp, tp, c)
        print(f"{tag}: ann={st['ann_pct']:+.2f}%  Sharpe={st['sharpe']:+.3f}  "
              f"breakeven={st['breakeven_bps']:+.2f}bps")
    net = gp - tp * MAKER
    yearly = net.groupby(net.index.year).sum() * 100
    print("per-year net@maker %:", {int(k): round(v, 2) for k, v in yearly.items()})
    # 對照：dev 同載體
    gd = pd.DataFrame({s: build(s)[0] for s in UNIVERSE9})
    print("\n（對照）dev 同載體組合 Sharpe@maker：", end="")
    gdev = gd[gd.index < OOS_START].mean(axis=1, skipna=True).dropna()
    tdev = pd.DataFrame({s: build(s)[1] for s in UNIVERSE9}).reindex(gdev.index).mean(axis=1)
    print(stats(gdev, tdev, MAKER))


if __name__ == "__main__":
    main()
