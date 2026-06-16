"""cross_asset_equity Phase 1 (G1) — 美股日線 TSMOM edge 掃描（breadth 前提）。

複用 tsmom_scan 核心（symbol_strategy/stats/fold_signs/four_checks）改跑美股 universe + 日線。
目的：判定哪些美股標的 TSMOM net@cost > 0 → 只有 edge 正的標的才有資格入 breadth 池
（TRX/API3 殷鑑：負 edge 入池拖累組合 Sharpe）。

口徑（對齊 G1 crypto，但日線）：
  - lookback L_bars（交易日）∈ {5,10,20,40,120,250}（≈1w…1y），hold H_bars ∈ {1,5,20}（日/週/月 reb）。
  - 成本 decoupled：breakeven_bps = 1e4·Σgross/Σturnover；net@cost = breakeven − c。
    股票日線成本暫用 maker≈2bps / taker≈7bps 對照（Phase 4 再以真實 spread+commission 校準）。
  - per-fold 4 段 robustness（n_pos_folds ≥3/4）+ 四檢查（per-year / median-per-sym / %pos / 去牛市）。

執行：uv run python tools/universal_probe/equity_g1.py
輸出：autoresearch/cross_asset_equity/cae_001_g1_equity.tsv + console 摘要
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.equity_fetch import EQUITY_UNIVERSE  # noqa: E402
from tools.universal_probe.tsmom_scan import (  # noqa: E402
    load_close, symbol_strategy, pooled_frame, stats, fold_signs,
)

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_equity"
BARS_PER_YEAR = 252
MAKER_BPS, TAKER_BPS = 2.0, 7.0
L_GRID = [5, 10, 20, 40, 120, 250]
H_GRID = [1, 5, 20]


def per_symbol_breakeven(closes, l, h):
    out = {}
    for s, c in closes.items():
        df = symbol_strategy(c, l, h)
        st = df["turnover"].sum()
        out[s] = 1e4 * df["gross"].sum() / st if st > 0 else np.nan
    return out


def main():
    closes = {s: load_close(s, "1day") for s in EQUITY_UNIVERSE}
    rows = []
    for l in L_GRID:
        for h in H_GRID:
            if h > l:
                continue
            pooled, gross_w = pooled_frame(closes, l, h)
            if len(pooled) < BARS_PER_YEAR:
                continue
            st = stats(pooled, BARS_PER_YEAR)
            npos, nets = fold_signs(pooled)
            persym = per_symbol_breakeven(closes, l, h)
            n_pos_sym = sum(1 for v in persym.values() if not np.isnan(v) and v > MAKER_BPS)
            rows.append({
                "L_days": l, "H_days": h,
                "breakeven_bps": round(st["breakeven_bps"], 2),
                "net_maker_bps": round(st["net_maker_bps"], 2),
                "net_taker_bps": round(st["net_taker_bps"], 2),
                "sharpe_maker": round(st["sharpe_maker"], 3),
                "ann_ret_maker_pct": round(st["ann_ret_maker_pct"], 2),
                "turnover_per_year": round(st["turnover_per_year"], 1),
                "n_pos_folds": npos, "fold_nets": nets,
                "n_pos_sym_maker": f"{n_pos_sym}/{len(persym)}",
            })
    df = pd.DataFrame(rows).sort_values("net_maker_bps", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cae_001_g1_equity.tsv", sep="\t", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("=== Equity G1 TSMOM scan (daily, pooled 25-stock) — sorted by net@maker ===")
    print(df.to_string(index=False))

    # 冠軍格 per-symbol edge 分布（breadth 入池資格）
    best = df.iloc[0]
    l, h = int(best["L_days"]), int(best["H_days"])
    persym = per_symbol_breakeven(closes, l, h)
    ser = pd.Series(persym).sort_values(ascending=False)
    print(f"\n=== per-symbol breakeven_bps @ best grid L={l} H={h} (maker={MAKER_BPS}bps line) ===")
    print(ser.round(1).to_string())
    print(f"\nedge>maker: {int((ser > MAKER_BPS).sum())}/{len(ser)} symbols  |  "
          f"edge>0: {int((ser > 0).sum())}/{len(ser)}  |  median={ser.median():.1f}bps")


if __name__ == "__main__":
    main()
