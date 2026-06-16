"""cross_asset_equity Phase 3 (G3, 主獎) — crypto × 美股 跨資產 breadth。

問題：把美股 TSMOM 加入 crypto 池，ρ̄ 是否下降、B_eff 是否上升？
關鍵 = crypto-equity 交叉相關塊（≈0 → 訊號跨資產類別真去相關，B_eff 大漲）。

協定：
  - 共同日線載體（apples-to-apples，隔離「同一訊號跨資產分散」）：L/H 由 CLI（預設 L=120 H=20）。
  - per-symbol net@maker 日線策略報酬（與 g3_breadth 同口徑，MAKER=2bps）。
  - 入池資格：crypto9 全 + 美股 G1 正 edge 20 檔（剔 HPQ/INTC/TXN/IBM/ADI）。
  - ρ̄ pairwise overlap（min_periods=250 日 ≈1y），拆 crypto-crypto / equity-equity / cross 三塊。
  - B_eff = N/(1+(N−1)ρ̄)；組合等權 Sharpe vs 單標的 median。
  - corr 用全重疊窗（crypto 2018→2026 主導交叉塊範圍）。

執行：uv run python tools/universal_probe/equity_g3.py [--l-days 120] [--h-days 20]
輸出：autoresearch/cross_asset_equity/cae_003_g3_breadth.tsv + console
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_equity"
MAKER = 2.0 / 1e4
BARS_PER_YEAR = 252
MIN_OVERLAP = 250
# 美股入池 = G1 正 edge 20 檔（剔 5 檔負 edge 輸家）
EQUITY_POS = [
    "AAPL", "MSFT", "NVDA", "ADBE", "ORCL", "CSCO", "QCOM", "AMAT", "MU",
    "AMZN", "GOOGL", "INTU", "LRCX", "KLAC", "NFLX", "CRM", "AVGO", "META", "NOW", "AMD",
]


def strat_net_returns(close: pd.Series, l_bars: int, h_bars: int) -> pd.Series:
    arr = close.to_numpy()
    n = len(arr)
    if n <= l_bars + h_bars:
        return pd.Series(dtype=float)
    pos = np.full(n, np.nan)
    reb = np.arange(l_bars, n, h_bars)
    sig = np.sign(arr[reb] - arr[reb - l_bars])
    for i, t in enumerate(reb):
        pos[t:min(t + h_bars, n)] = sig[i]
    ret = np.empty(n)
    ret[0] = 0.0
    ret[1:] = arr[1:] / arr[:-1] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    turnover = np.zeros(n)
    prev = np.concatenate([[0.0], sig[:-1]])
    turnover[reb] = np.abs(sig - prev)
    net = pos_prev * ret - turnover * MAKER
    return pd.Series(net, index=close.index).dropna()


def sharpe(x: pd.Series) -> float:
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(BARS_PER_YEAR)) if sd > 0 else np.nan


def block_rho(corr: pd.DataFrame, rows: list, cols: list, same: bool) -> float:
    sub = corr.loc[rows, cols].to_numpy()
    if same:
        vals = sub[~np.eye(len(rows), dtype=bool)]
    else:
        vals = sub.flatten()
    vals = vals[~np.isnan(vals)]
    return float(vals.mean()) if len(vals) else np.nan


def b_eff(rho: float, n: int) -> float:
    return n / (1 + (n - 1) * rho)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l-days", type=int, default=120)
    ap.add_argument("--h-days", type=int, default=20)
    args = ap.parse_args()
    L, H = args.l_days, args.h_days

    rets = {}
    for s in UNIVERSE9:
        r = strat_net_returns(load_close(s, "1day"), L, H)
        if len(r):
            rets[s] = r
    for s in EQUITY_POS:
        r = strat_net_returns(load_close(s, "1day"), L, H)
        if len(r):
            rets[s] = r
    df = pd.DataFrame(rets)
    cr = [s for s in UNIVERSE9 if s in df.columns]
    eq = [s for s in EQUITY_POS if s in df.columns]

    corr = df.corr(min_periods=MIN_OVERLAP)
    rho_cc = block_rho(corr, cr, cr, same=True)
    rho_ee = block_rho(corr, eq, eq, same=True)
    rho_ce = block_rho(corr, cr, eq, same=False)
    rho_all = block_rho(corr, cr + eq, cr + eq, same=True)

    n_c, n_all = len(cr), len(cr) + len(eq)
    beff_c = b_eff(rho_cc, n_c)
    beff_all = b_eff(rho_all, n_all)

    # 組合 Sharpe（重疊窗）：crypto-only vs combined
    port_c = df[cr].mean(axis=1, skipna=True).dropna()
    port_all = df[cr + eq].mean(axis=1, skipna=True).dropna()
    sym_sh = {s: sharpe(df[s].dropna()) for s in cr + eq}
    med_all = float(np.nanmedian(list(sym_sh.values())))

    print(f"=== G3 crypto×equity breadth（common daily carrier L={L} H={H}, net@maker）===")
    print(f"pool: crypto={n_c}, equity={len(eq)}, total={n_all}")
    print(f"\nρ̄ blocks:")
    print(f"  crypto-crypto   = {rho_cc:+.3f}")
    print(f"  equity-equity   = {rho_ee:+.3f}")
    print(f"  crypto-equity   = {rho_ce:+.3f}   <-- 跨資產類別交叉塊（關鍵）")
    print(f"  combined (all)  = {rho_all:+.3f}")
    print(f"\nB_eff:")
    print(f"  crypto-only  = {n_c}/(1+{n_c-1}·{rho_cc:.3f}) = {beff_c:.2f}")
    print(f"  combined     = {n_all}/(1+{n_all-1}·{rho_all:.3f}) = {beff_all:.2f}   ({beff_all/beff_c:.2f}× crypto-only)")
    print(f"\n組合 Sharpe（重疊窗）:")
    print(f"  crypto-only  = {sharpe(port_c):.3f}")
    print(f"  combined     = {sharpe(port_all):.3f}  vs 單標的 median={med_all:.3f}")
    print(f"\nGATE G3: combined B_eff={beff_all:.2f} > crypto-only {beff_c:.2f}? "
          f"{'PASS' if beff_all > beff_c else 'FAIL'}；交叉 ρ̄={rho_ce:+.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    corr.round(3).to_csv(OUT / "cae_003_corr_matrix.tsv", sep="\t")
    pd.DataFrame([{
        "L_days": L, "H_days": H, "n_crypto": n_c, "n_equity": len(eq),
        "rho_cc": round(rho_cc, 3), "rho_ee": round(rho_ee, 3),
        "rho_ce": round(rho_ce, 3), "rho_all": round(rho_all, 3),
        "beff_crypto": round(beff_c, 2), "beff_combined": round(beff_all, 2),
        "sharpe_crypto_port": round(sharpe(port_c), 3),
        "sharpe_combined_port": round(sharpe(port_all), 3),
        "sym_median_sharpe": round(med_all, 3),
    }]).to_csv(OUT / "cae_003_g3_breadth.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
