"""Phase 0 weekend quantification → reports/p0_weekend.md
(1) weekend share of BTC realised variance, (2) weekend return stats,
(3) BTC weekend move → Monday US open lead-lag (SPY/QQQ Open_Mon/Close_Fri; daily-Open proxy since Dukascopy 1h unavailable).
Grid-level MI-LB / net-Sharpe comparison is produced by probe_three_arm.py --grid {7d,5d,drop_wkd}."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_panel import SRC, ROOT, DEV_END, CRYPTO
REP = ROOT / "autoresearch" / "xasset_daily_attention" / "reports" / "p0_weekend.md"
L = []
def w(s=""): L.append(s); print(s)

def main():
    w("# Phase 0 — 週末量化（xasset_daily_attention）\n")
    w(f"視窗：2019-09-10 → {DEV_END.date()}（dev 窗，凍結窗不讀）。crypto bar D = [D 00:00, D+1 00:00) UTC。\n")
    w("## 1. 週末佔已實現變異比例與報酬統計\n")
    w("| symbol | 週末日佔比 | 週末佔 RV 比例 | 週末日 σ | 平日 σ | 週末日均報酬(bps) | 平日均報酬(bps) | 週末 |r| 中位 / 平日 |\n|---|---|---|---|---|---|---|---|")
    for s in CRYPTO[:5]:
        d = pd.read_parquet(SRC / f"{s}_1d.parquet").set_index("ts").Close
        d = d[(d.index >= "2019-09-10") & (d.index <= DEV_END)]
        lr = np.log(d).diff().dropna(); wk = lr.index.weekday >= 5
        w(f"| {s} | {wk.mean():.3f} | {(lr[wk]**2).sum()/(lr**2).sum():.3f} | {lr[wk].std():.4f} | {lr[~wk].std():.4f} | {lr[wk].mean()*1e4:.1f} | {lr[~wk].mean()*1e4:.1f} | {lr[wk].abs().median()/lr[~wk].abs().median():.2f} |")
    w("\n判讀：若週末佔 RV 比例 ≈ 週末日佔比（2/7≈0.286）則週末並非低波動；<0.2 才支持「週末漲幅不多」。\n")
    w("## 2. BTC 週末走勢 → 週一美股開盤 lead-lag（日線 Open 近似）\n")
    btc = pd.read_parquet(SRC / "BTCUSDT_1d.parquet").set_index("ts").Close
    btc = btc[(btc.index >= "2019-09-10") & (btc.index <= DEV_END)]
    lb = np.log(btc)
    # weekend move = close of Sun bar (Mon 00:00) / close of Fri bar (Sat 00:00) → bars stamped Sat & Sun
    sat = lb.index[lb.index.weekday == 5]
    wk_move = pd.Series({d + pd.Timedelta(days=2): lb.get(d + pd.Timedelta(days=1), np.nan) - lb.get(d - pd.Timedelta(days=1), np.nan) for d in sat}).dropna()  # keyed by Monday
    w("| ETF | n | corr(BTC 週末, 週五收→週一開 gap) | corr(BTC 週末, 週一開→週一收) | corr(BTC 週末, 週五收→週一收) | 反向: corr(週五 ETF 日報酬, BTC 週末) |\n|---|---|---|---|---|---|")
    for tk in ("SPY", "QQQ", "GLD", "TLT"):
        e = pd.read_parquet(SRC / f"YF_{tk}.parquet").set_index("ts")
        e = e[(e.index >= "2019-09-01") & (e.index <= DEV_END + pd.Timedelta(days=3))]
        rows = []
        for mon, m in wk_move.items():
            fri = mon - pd.Timedelta(days=3)
            if mon in e.index and fri in e.index:
                rows.append(dict(m=m, gap=np.log(e.Open[mon] / e.Close[fri]), intraday=np.log(e.Close[mon] / e.Open[mon]), c2c=np.log(e.Close[mon] / e.Close[fri]), fri_ret=np.log(e.Close[fri] / e.Open[fri])))
        r = pd.DataFrame(rows)
        c = lambda a, b: np.corrcoef(r[a], r[b])[0, 1]
        w(f"| {tk} | {len(r)} | {c('m','gap'):.3f} | {c('m','intraday'):.3f} | {c('m','c2c'):.3f} | {c('fri_ret','m'):.3f} |")
    w("\n判讀：gap 相關為正且 intraday 相關 ≈ 0 → 週末資訊在開盤已定價（不可交易）；gap 與 intraday 皆為正 → 有可交易 lead-lag。反向欄檢查是否只是共同 beta 的延續。")
    w("\n## 3. 三網格 MI-LB / net Sharpe 比較\n\n由 `probe_three_arm.py --grid 7d|5d|drop_wkd`（A+ 臂）產出，見 p1 報告。")
    REP.write_text("\n".join(L) + "\n")

if __name__ == "__main__": main()
