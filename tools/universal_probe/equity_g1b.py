"""cross_asset_equity Phase 1b — G1 對抗驗證：美股 TSMOM edge 是否只是 equity-beta？

複用 g1_decompose 邏輯，改美股 universe + 日線慢速冠軍格。
市場因子 = 25 檔等權報酬（equity 市場 proxy）。
關鍵裁決：beta-adjusted residual（strat − β×market）的 ann/Sharpe
  - 殘存正 → edge 含真 idiosyncratic 成分（非純 beta）；
  - 歸零/翻負 → TSMOM 只是稀釋版 long-equity-beta。

額外報 long/short 時間佔比 + 腿 PnL（short 腿虧 → 偏 B&H）+ 去牛市殘差。

執行：uv run python tools/universal_probe/equity_g1b.py
輸出：autoresearch/cross_asset_equity/cae_001b_g1_decompose.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.equity_fetch import EQUITY_UNIVERSE  # noqa: E402
from tools.universal_probe.tsmom_scan import load_close, symbol_strategy  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_equity"
BARS_PER_YEAR = 252
MAKER_BPS = 2.0
# (L_days, H_days)：fast / mid / slow 冠軍
COMBOS = [(40, 1), (120, 20), (250, 20)]
BULL_YEARS = (2020, 2021)  # 與四檢查口徑一致


def build(l_bars: int, h_bars: int):
    closes = {s: load_close(s, "1day") for s in EQUITY_UNIVERSE}
    gross_w, turn_w, pos_w, mkt_w = {}, {}, {}, {}
    for s, c in closes.items():
        p = symbol_strategy(c, l_bars, h_bars)
        if len(p) == 0:
            continue
        ret = c.pct_change().reindex(p.index)
        pos = (p["gross"] / ret).where(ret != 0)
        gross_w[s], turn_w[s], pos_w[s], mkt_w[s] = p["gross"], p["turnover"], pos, ret
    G, T = pd.DataFrame(gross_w), pd.DataFrame(turn_w)
    P, M = pd.DataFrame(pos_w), pd.DataFrame(mkt_w)
    strat = (G.mean(axis=1) - T.mean(axis=1) * MAKER_BPS / 1e4).dropna()
    mkt = M.mean(axis=1).reindex(strat.index)
    return strat, mkt, G, P, M


def ann(x: pd.Series) -> tuple[float, float]:
    sd = x.std()
    return float(x.mean() * BARS_PER_YEAR * 100), \
        float(x.mean() / sd * np.sqrt(BARS_PER_YEAR)) if sd > 0 else np.nan


def main() -> None:
    rows = []
    for l, h in COMBOS:
        strat, mkt, G, P, M = build(l, h)
        long_frac = float((P > 0).sum().sum() / P.notna().sum().sum())
        short_frac = float((P < 0).sum().sum() / P.notna().sum().sum())
        long_pnl = float(G[P > 0].sum().sum())
        short_pnl = float(G[P < 0].sum().sum())
        sa, ss = ann(strat)
        ma, ms = ann(mkt.dropna())
        corr = float(strat.corr(mkt))
        beta = float(strat.cov(mkt) / mkt.var())
        resid = strat - beta * mkt
        ra, rs = ann(resid.dropna())
        nb = ~pd.Index(resid.index.year).isin(BULL_YEARS)
        rnba, rnbs = ann(resid[nb].dropna())
        rows.append({
            "L_days": l, "H_days": h,
            "long_frac": round(long_frac, 3), "short_frac": round(short_frac, 3),
            "leg_long_pnl_pct": round(long_pnl * 100, 1),
            "leg_short_pnl_pct": round(short_pnl * 100, 1),
            "strat_ann_pct": round(sa, 1), "strat_sharpe": round(ss, 2),
            "bh_ann_pct": round(ma, 1), "bh_sharpe": round(ms, 2),
            "corr_mkt": round(corr, 3), "beta": round(beta, 3),
            "resid_ann_pct": round(ra, 1), "resid_sharpe": round(rs, 2),
            "resid_debull_ann_pct": round(rnba, 1), "resid_debull_sharpe": round(rnbs, 2),
        })
        print(f"\n=== L={l}d H={h}d (net@maker) ===")
        print(f"time: long={long_frac:.1%} short={short_frac:.1%} | "
              f"leg PnL(gross): long={long_pnl*100:+.1f}% short={short_pnl*100:+.1f}%")
        print(f"strategy: ann={sa:+.1f}% Sharpe={ss:.2f} | B&H pooled: ann={ma:+.1f}% Sharpe={ms:.2f}")
        print(f"corr(strat,mkt)={corr:+.3f} beta={beta:+.3f}")
        print(f"beta-adj residual: ann={ra:+.1f}% Sharpe={rs:.2f} | "
              f"去牛市(2020-21): ann={rnba:+.1f}% Sharpe={rnbs:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "cae_001b_g1_decompose.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
