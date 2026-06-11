"""crypto_universal Phase A1 (G1) — cost-regime scan：純規則 TSMOM family。

假設（design.md §2 G1）：gross edge ~ σ·√D 隨 horizon 成長而 cost 固定 →
1H/4H/1D 存在 (freq, lookback, hold) 使 net@maker > 0 且 per-fold robust。

方法（全離線、無擬合；唯一自由度 = grid 選擇，由 per-fold gate + 四檢查制衡）：
  - Signal：每 H bars rebalance，sig = sign(Close_t − Close_{t−L})，持有至下次 rebalance（±1）。
  - Pooled：等權平均 universe9 各標的 per-bar 策略報酬（標的依上市時間動態進出池）。
  - Cost decoupled（L-CA03）：gross 全程零成本計算；成本只經 turnover 收取——
    per-side c bps × |Δpos|（翻倉 |Δpos|=2）。breakeven_bps = 1e4·Σgross/Σturnover。
    net_edge_bps@c = breakeven − c（maker=2 / taker=7）。
  - Per-fold：全歷史切 4 段等長時段，n_pos_folds = net@maker>0 的段數（gate 需 ≥3/4）。
  - 四檢查（FOMC lesson，對過 gate 組合）：per-year net、median per-symbol、
    %pos symbols、去牛市（剔除 2020-2021 全曆年）重算。

執行：uv run python tools/universal_probe/tsmom_scan.py
輸出：autoresearch/crypto_universal/reports/uni_002_g1_grid.tsv + console 摘要
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "Datas" / "universal"
OUT_DIR = REPO_ROOT / "autoresearch" / "crypto_universal" / "reports"

UNIVERSE9 = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "XRPUSDT",
             "TRXUSDT", "DOGEUSDT", "SOLUSDT", "AVAXUSDT"]

FREQ_HOURS = {"1hour": 1, "4hour": 4, "1day": 24}
BARS_PER_YEAR = {"1hour": 8760, "4hour": 2190, "1day": 365}

LOOKBACK_HOURS = [24, 72, 168, 336, 720, 2160]
HOLD_HOURS = [4, 24, 72, 168]

MAKER_BPS, TAKER_BPS = 2.0, 7.0
N_FOLDS = 4
BULL_YEARS = (2020, 2021)


def load_close(symbol: str, freq: str) -> pd.Series:
    arr = np.load(DATA_DIR / f"{symbol}_{freq}.npy")
    idx = pd.to_datetime(arr[:, 0], unit="s")
    return pd.Series(arr[:, 4], index=idx, name=symbol)


def symbol_strategy(close: pd.Series, l_bars: int, h_bars: int) -> pd.DataFrame:
    """回傳 per-bar DataFrame[gross, turnover]（gross = pos_prev × simple return）。"""
    c = close.to_numpy()
    n = len(c)
    if n <= l_bars + h_bars:
        return pd.DataFrame(index=close.index[:0], columns=["gross", "turnover"])
    pos = np.full(n, np.nan)
    reb = np.arange(l_bars, n, h_bars)
    sig = np.sign(c[reb] - c[reb - l_bars])
    for i, t in enumerate(reb):
        pos[t:min(t + h_bars, n)] = sig[i]
    ret = np.empty(n)
    ret[0] = 0.0
    ret[1:] = c[1:] / c[:-1] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    gross = pos_prev * ret
    turnover = np.zeros(n)
    prev_at_reb = np.concatenate([[0.0], sig[:-1]])  # 首次 rebalance 從空手建倉
    turnover[reb] = np.abs(sig - prev_at_reb)
    valid = ~np.isnan(gross)
    return pd.DataFrame({"gross": gross[valid], "turnover": turnover[valid]},
                        index=close.index[valid])


def pooled_frame(closes: dict[str, pd.Series], l_bars: int, h_bars: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """等權池化。回傳 (pooled[gross, turnover], per_symbol_gross_wide)。"""
    parts = {s: symbol_strategy(c, l_bars, h_bars) for s, c in closes.items()}
    gross_w = pd.DataFrame({s: p["gross"] for s, p in parts.items()})
    turn_w = pd.DataFrame({s: p["turnover"] for s, p in parts.items()})
    pooled = pd.DataFrame({
        "gross": gross_w.mean(axis=1, skipna=True),
        "turnover": turn_w.mean(axis=1, skipna=True),
    }).dropna()
    return pooled, gross_w


def stats(pooled: pd.DataFrame, bars_per_year: int) -> dict:
    g, t = pooled["gross"].to_numpy(), pooled["turnover"].to_numpy()
    sum_t = t.sum()
    breakeven = 1e4 * g.sum() / sum_t if sum_t > 0 else np.nan
    out = {"breakeven_bps": breakeven,
           "net_maker_bps": breakeven - MAKER_BPS,
           "net_taker_bps": breakeven - TAKER_BPS,
           "turnover_per_year": sum_t / max(len(g) / bars_per_year, 1e-9)}
    for tag, c in [("gross", 0.0), ("maker", MAKER_BPS / 1e4), ("taker", TAKER_BPS / 1e4)]:
        net = g - t * c
        sd = net.std()
        out[f"sharpe_{tag}"] = net.mean() / sd * np.sqrt(bars_per_year) if sd > 0 else np.nan
        out[f"ann_ret_{tag}_pct"] = net.mean() * bars_per_year * 100
    return out


def fold_signs(pooled: pd.DataFrame) -> tuple[int, list[float]]:
    """4 等長時段，回傳 (n_pos_folds@maker, 各 fold net_maker_bps)。"""
    iv = pooled.index.asi8
    edges = np.linspace(iv[0], iv[-1], N_FOLDS + 1)
    nets = []
    for i in range(N_FOLDS):
        m = (iv >= edges[i]) & (iv <= edges[i + 1])
        sub = pooled[m]
        st = sub["turnover"].sum()
        be = 1e4 * sub["gross"].sum() / st if st > 0 else np.nan
        nets.append(be - MAKER_BPS)
    return int(sum(1 for x in nets if x > 0)), [round(x, 2) for x in nets]


def four_checks(pooled: pd.DataFrame, gross_w: pd.DataFrame, l_bars: int, h_bars: int,
                closes: dict[str, pd.Series], bars_per_year: int) -> dict:
    """FOMC lesson 四檢查（net@maker 口徑）。"""
    maker = MAKER_BPS / 1e4
    net = pooled["gross"] - pooled["turnover"] * maker
    yearly = net.groupby(pooled.index.year).sum() * 100  # % per year
    # per-symbol net（各標的自己的 turnover）
    sym_net = {}
    for s in gross_w.columns:
        p = symbol_strategy(closes[s], l_bars, h_bars)
        if len(p) == 0:
            continue
        sym_net[s] = float((p["gross"] - p["turnover"] * maker).sum() * 100)
    sym_vals = np.array(list(sym_net.values()))
    nobull = net[~pd.Index(net.index.year).isin(BULL_YEARS)]
    sd = nobull.std()
    return {
        "yearly_net_pct": {int(k): round(v, 2) for k, v in yearly.items()},
        "pct_pos_years": round(100 * (yearly > 0).mean(), 1),
        "median_symbol_net_pct": round(float(np.median(sym_vals)), 2),
        "pct_pos_symbols": round(100 * (sym_vals > 0).mean(), 1),
        "per_symbol_net_pct": {k: round(v, 2) for k, v in sym_net.items()},
        "nobull_ann_ret_pct": round(float(nobull.mean() * bars_per_year * 100), 2),
        "nobull_sharpe": round(float(nobull.mean() / sd * np.sqrt(bars_per_year)), 3) if sd > 0 else np.nan,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    details = {}
    for freq, hpb in FREQ_HOURS.items():
        closes = {s: load_close(s, freq) for s in UNIVERSE9}
        bpy = BARS_PER_YEAR[freq]
        for lh in LOOKBACK_HOURS:
            l_bars = lh // hpb
            if l_bars < 1:
                continue
            for hh in HOLD_HOURS:
                h_bars = hh // hpb
                if h_bars < 1:
                    continue
                pooled, gross_w = pooled_frame(closes, l_bars, h_bars)
                if len(pooled) == 0:
                    continue
                st = stats(pooled, bpy)
                npos, fold_nets = fold_signs(pooled)
                gate = (st["net_maker_bps"] > 0) and (npos >= 3)
                row = {"freq": freq, "lookback_h": lh, "hold_h": hh,
                       "l_bars": l_bars, "h_bars": h_bars,
                       **{k: round(v, 3) for k, v in st.items()},
                       "n_pos_folds": npos, "fold_nets_maker": fold_nets,
                       "gate_pass": gate}
                rows.append(row)
                if gate:
                    details[(freq, lh, hh)] = four_checks(
                        pooled, gross_w, l_bars, h_bars, closes, bpy)
        print(f"{freq}: done ({sum(1 for r in rows if r['freq'] == freq)} combos)")

    df = pd.DataFrame(rows)
    grid_path = OUT_DIR / "uni_002_g1_grid.tsv"
    df.to_csv(grid_path, sep="\t", index=False)

    print("\n=== G1 grid summary（net@maker bps，per-side per unit turnover）===")
    for freq in FREQ_HOURS:
        sub = df[df["freq"] == freq]
        print(f"{freq}: median net_maker={sub['net_maker_bps'].median():+.2f} bps | "
              f"max={sub['net_maker_bps'].max():+.2f} | combos net>0: "
              f"{(sub['net_maker_bps'] > 0).sum()}/{len(sub)} | gate_pass: {sub['gate_pass'].sum()}")

    passed = df[df["gate_pass"]].sort_values("net_maker_bps", ascending=False)
    print(f"\n=== gate 通過組合（net@maker>0 且 n_pos_folds≥3/4）: {len(passed)} ===")
    for _, r in passed.iterrows():
        key = (r["freq"], r["lookback_h"], r["hold_h"])
        d = details[key]
        print(f"\n{r['freq']} L={r['lookback_h']}h H={r['hold_h']}h | "
              f"breakeven={r['breakeven_bps']:+.2f} net_maker={r['net_maker_bps']:+.2f} "
              f"net_taker={r['net_taker_bps']:+.2f} bps | folds={r['fold_nets_maker']} | "
              f"Sharpe g/m/t={r['sharpe_gross']:.2f}/{r['sharpe_maker']:.2f}/{r['sharpe_taker']:.2f} | "
              f"turn/yr={r['turnover_per_year']:.0f}")
        print(f"  四檢查: %pos_years={d['pct_pos_years']} | median_sym={d['median_symbol_net_pct']}% "
              f"| %pos_sym={d['pct_pos_symbols']} | nobull_ann={d['nobull_ann_ret_pct']}% "
              f"(Sharpe {d['nobull_sharpe']})")
        print(f"  yearly: {d['yearly_net_pct']}")
        print(f"  per-sym: {d['per_symbol_net_pct']}")

    print(f"\ngrid → {grid_path}")


if __name__ == "__main__":
    main()
