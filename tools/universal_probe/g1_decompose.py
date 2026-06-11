"""crypto_universal G1 對抗驗證（P-METHO-03）— TSMOM 是否只是變相 Buy&Hold beta？

對代表性組合分解：
  - 時間佔比：long / short / flat
  - long 腿 vs short 腿各自的 PnL 貢獻（short 腿虧錢 → 策略≈稀釋版 B&H）
  - Buy&Hold 基準（pooled 等權恆多）：ann return / Sharpe / 與策略相關
  - beta-adjusted alpha：strategy − β×market 殘差的 ann return / Sharpe

執行：uv run python tools/universal_probe/g1_decompose.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import (
    BARS_PER_YEAR, FREQ_HOURS, MAKER_BPS, UNIVERSE9, load_close, symbol_strategy,
)

# (freq, lookback_h, hold_h)：fast / mid / slow 代表組合
COMBOS = [("4hour", 72, 4), ("4hour", 168, 4), ("1day", 720, 168)]
BULL_YEARS = (2020, 2021)


def build(freq: str, lh: int, hh: int):
    hpb = FREQ_HOURS[freq]
    l_bars, h_bars = lh // hpb, hh // hpb
    closes = {s: load_close(s, freq) for s in UNIVERSE9}
    gross_w, turn_w, pos_w, mkt_w = {}, {}, {}, {}
    for s, c in closes.items():
        p = symbol_strategy(c, l_bars, h_bars)
        if len(p) == 0:
            continue
        ret = c.pct_change().reindex(p.index)
        pos = (p["gross"] / ret).where(ret != 0)  # 還原 pos_prev（ret=0 時未定義）
        gross_w[s], turn_w[s], pos_w[s], mkt_w[s] = p["gross"], p["turnover"], pos, ret
    G, T = pd.DataFrame(gross_w), pd.DataFrame(turn_w)
    P, M = pd.DataFrame(pos_w), pd.DataFrame(mkt_w)
    strat = (G.mean(axis=1) - T.mean(axis=1) * MAKER_BPS / 1e4).dropna()
    mkt = M.mean(axis=1).reindex(strat.index)
    return strat, mkt, G, P, M


def ann(x: pd.Series, bpy: int) -> tuple[float, float]:
    sd = x.std()
    return float(x.mean() * bpy * 100), float(x.mean() / sd * np.sqrt(bpy)) if sd > 0 else np.nan


def main() -> None:
    for freq, lh, hh in COMBOS:
        bpy = BARS_PER_YEAR[freq]
        strat, mkt, G, P, M = build(freq, lh, hh)
        long_frac = float((P > 0).sum().sum() / P.notna().sum().sum())
        short_frac = float((P < 0).sum().sum() / P.notna().sum().sum())
        # 腿拆解（gross 口徑，cost 不好歸腿）
        long_pnl = G[P > 0].sum().sum()
        short_pnl = G[P < 0].sum().sum()
        sa, ss = ann(strat, bpy)
        ma, ms = ann(mkt.dropna(), bpy)
        corr = float(strat.corr(mkt))
        beta = float(strat.cov(mkt) / mkt.var())
        resid = strat - beta * mkt
        ra, rs = ann(resid.dropna(), bpy)
        nb = ~pd.Index(resid.index.year).isin(BULL_YEARS)
        rnba, rnbs = ann(resid[nb].dropna(), bpy)
        print(f"\n=== {freq} L={lh}h H={hh}h（net@maker）===")
        print(f"time: long={long_frac:.1%} short={short_frac:.1%} | "
              f"leg PnL(gross): long={long_pnl*100:+.1f}% short={short_pnl*100:+.1f}%")
        print(f"strategy: ann={sa:+.1f}% Sharpe={ss:.2f} | B&H pooled: ann={ma:+.1f}% Sharpe={ms:.2f}")
        print(f"corr(strat,mkt)={corr:+.3f} beta={beta:+.3f} | "
              f"beta-adj residual: ann={ra:+.1f}% Sharpe={rs:.2f} | "
              f"residual 去牛市: ann={rnba:+.1f}% Sharpe={rnbs:.2f}")


if __name__ == "__main__":
    main()
