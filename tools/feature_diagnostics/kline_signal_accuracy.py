"""kline_signal_accuracy.py

評估 modules/feedback/kline.py 的 RSI / MACD(RSI_Momentum) 規則式
買賣訊號在 BTCUSDT 不同 timeframe (1/3/5/10/15/30/60 min) 下的正確率。

規則 (對齊 kline.py)：
  RSI signal (RSI_20, 已 /100)：
    RSI < 0.30 → buy
    RSI > 0.70 → sell
  MACD signal (RSI_Momentum_20 = RSI_20.diff())：
    cross above 0 (prev<=0, curr>0) → buy
    cross below 0 (prev>=0, curr<0) → sell

正確率定義：
  - 將連續同方向訊號去重（buy buy buy sell → buy, sell）
  - 每對 (buy → sell) 取對應 bar Close 計 PnL；profit > 0 視為正確
  - 對應「買賣 或 買賣買」結構：取首個 buy 與其後首個 sell 配對；
    sell 後若再有 buy，會作為下一對的起點。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
#: 凍結 test 終點（含）；BTCUSDT 1min raw／v5 家族皆止於此（HH-108）。
TEST_END = "2025-05-02 00:00:00"


def load_1min_ohlcv() -> pd.DataFrame:
    arr = np.load(REPO_ROOT / "Datas/BTCUSDT_1min_OHLCV.npy", allow_pickle=True)
    df = pd.DataFrame(arr, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ("Open", "High", "Low", "Close", "Volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)
    return df


def resample_ohlc(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    if freq == "1min":
        return df.copy()
    g = df.set_index("Date").resample(freq, label="left", closed="left")
    out = pd.DataFrame({
        "Open": g["Open"].first(),
        "High": g["High"].max(),
        "Low":  g["Low"].min(),
        "Close": g["Close"].last(),
    }).dropna().reset_index()
    return out


def calc_rsi(close: pd.Series, window: int = 20) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window).mean()
    rs = gain / loss.replace(0, 1e-9)
    return (100 - 100 / (1 + rs)) / 100.0  # 與 kline.py 對齊：0-1


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    rsi = calc_rsi(df["Close"], 20)
    mom = rsi.diff()
    prev_mom = mom.shift(1)

    rsi_buy = rsi < 0.30
    rsi_sell = rsi > 0.70
    macd_buy = (prev_mom <= 0) & (mom > 0)
    macd_sell = (prev_mom >= 0) & (mom < 0)

    out = df.copy()
    out["RSI_20"] = rsi
    out["RSI_Momentum_20"] = mom
    out["sig_rsi"] = np.where(rsi_buy, "buy", np.where(rsi_sell, "sell", ""))
    out["sig_macd"] = np.where(macd_buy, "buy", np.where(macd_sell, "sell", ""))
    return out


def accuracy_from_signals(
    df: pd.DataFrame, sig_col: str, fee_rate: float = 0.0
) -> Dict[str, float]:
    """連續同方向去重後配對 (buy → sell)，計 PnL 與正確率。

    sell 後若再有 buy，buy 成為下一對的起點。
    """
    sigs = df[sig_col].values
    closes = df["Close"].values

    pairs: List[tuple] = []
    state = None  # None / 'long'
    entry_px = np.nan
    for i, s in enumerate(sigs):
        if s == "":
            continue
        if state is None and s == "buy":
            state = "long"
            entry_px = closes[i]
        elif state == "long" and s == "sell":
            exit_px = closes[i]
            pnl = exit_px - entry_px - fee_rate * (entry_px + exit_px)
            pairs.append((entry_px, exit_px, pnl))
            state = None
        # state == 'long' and s == 'buy': ignore (dedup)
        # state is None and s == 'sell': ignore (no position)

    n_pairs = len(pairs)
    if n_pairs == 0:
        return {"n_pairs": 0, "win_rate": float("nan"),
                "mean_pnl_pct": float("nan"), "total_pnl_pct": float("nan"),
                "n_buy_raw": int((sigs == "buy").sum()),
                "n_sell_raw": int((sigs == "sell").sum())}

    pnl_arr = np.array([p[2] for p in pairs])
    entry_arr = np.array([p[0] for p in pairs])
    wins = int((pnl_arr > 0).sum())
    return {
        "n_pairs": n_pairs,
        "win_rate": wins / n_pairs,
        "mean_pnl_pct": float(np.mean(pnl_arr / entry_arr) * 100),
        "total_pnl_pct": float(np.sum(pnl_arr / entry_arr) * 100),
        "n_buy_raw": int((sigs == "buy").sum()),
        "n_sell_raw": int((sigs == "sell").sum()),
    }


def split_train_valid_test(
    df: pd.DataFrame,
    train_end: str = "2022-01-01",
    test_start: str = "2022-01-01",
    test_end: str = TEST_END,
    rate: float = 0.7,
) -> Dict[str, pd.DataFrame]:
    """test 段上下界皆封死：`test_start <= Date <= test_end`（test_end 含）。

    沒有上界時，來源 OHLCV 換成延伸版就會把凍結 test 之後的資料一起算進 test 讀數。
    """
    train_end_ts = pd.to_datetime(train_end)
    test_start_ts = pd.to_datetime(test_start)
    test_end_ts = pd.to_datetime(test_end)
    train_full = df[df["Date"] < train_end_ts].reset_index(drop=True)
    test = df[(df["Date"] >= test_start_ts) & (df["Date"] <= test_end_ts)].reset_index(drop=True)
    n = int(len(train_full) * rate)
    return {"train": train_full.iloc[:n].reset_index(drop=True),
            "valid": train_full.iloc[n:].reset_index(drop=True),
            "test":  test}


FREQS = [
    ("1min", "1min"),
    ("3min", "3min"),
    ("5min", "5min"),
    ("10min", "10min"),
    ("15min", "15min"),
    ("30min", "30min"),
    ("60min", "60min"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fee", type=float, default=0.0,
                        help="round-trip fee rate per side (e.g. 0.0005)")
    parser.add_argument("--out", type=str,
                        default="autoresearch/feature_diag/btcusdt_1min/kline_signal_accuracy.md")
    args = parser.parse_args()

    print("Loading BTCUSDT 1min OHLCV ...")
    base = load_1min_ohlcv()
    print(f"  rows={len(base):,}  range={base['Date'].iloc[0]} → {base['Date'].iloc[-1]}")

    rows = []
    for label, freq in FREQS:
        print(f"\n=== {label} ===")
        res = resample_ohlc(base, freq)
        sig = generate_signals(res)
        splits = split_train_valid_test(sig)

        for split_name, sdf in splits.items():
            if len(sdf) < 50:
                continue
            for rule in ("sig_rsi", "sig_macd"):
                m = accuracy_from_signals(sdf, rule, fee_rate=args.fee)
                rows.append({
                    "freq": label,
                    "split": split_name,
                    "rule": rule.replace("sig_", ""),
                    "n_bars": len(sdf),
                    "n_buy_raw": m["n_buy_raw"],
                    "n_sell_raw": m["n_sell_raw"],
                    "n_pairs": m["n_pairs"],
                    "win_rate": m["win_rate"],
                    "mean_pnl_pct": m["mean_pnl_pct"],
                    "total_pnl_pct": m["total_pnl_pct"],
                })
                print(f"  {split_name:<5} {rule:<9} pairs={m['n_pairs']:>5} "
                      f"win={m['win_rate']*100 if m['n_pairs'] else float('nan'):5.1f}%  "
                      f"mean_pnl%={m['mean_pnl_pct']:+.3f}  total%={m['total_pnl_pct']:+.2f}")

    df_out = pd.DataFrame(rows)
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# Kline.py RSI/MACD 訊號正確率（BTCUSDT 1min）\n")
    lines.append(f"資料：BTCUSDT_1min_OHLCV.npy，{base['Date'].iloc[0]} → {base['Date'].iloc[-1]}，"
                 f"n={len(base):,}\n")
    lines.append(f"切分：train_end=2022-01-01 / test_start=2022-01-01 / test_end={TEST_END}（含）"
                 f" / split_rate=0.7 / fee_per_side={args.fee}\n")
    lines.append("規則（對齊 modules/feedback/kline.py）：\n")
    lines.append("- **RSI**: `RSI_20 < 0.30` → buy；`RSI_20 > 0.70` → sell\n")
    lines.append("- **MACD**: `RSI_Momentum_20` 上穿 0 → buy；下穿 0 → sell\n")
    lines.append("正確率定義：連續同方向訊號去重後，buy→sell 配對；PnL>0 視為正確。\n\n")

    for split_name in ("train", "valid", "test"):
        sub = df_out[df_out["split"] == split_name]
        if sub.empty:
            continue
        lines.append(f"## Split = {split_name}\n")
        for rule in ("rsi", "macd"):
            s2 = sub[sub["rule"] == rule]
            lines.append(f"### Rule = {rule.upper()}\n")
            lines.append("| freq | n_bars | buy_raw | sell_raw | pairs | win_rate | mean_pnl% | total_pnl% |\n")
            lines.append("|------|-------:|--------:|---------:|------:|---------:|----------:|-----------:|\n")
            for _, r in s2.iterrows():
                wr = f"{r['win_rate']*100:.1f}%" if r["n_pairs"] else "n/a"
                lines.append(f"| {r['freq']} | {r['n_bars']:,} | {r['n_buy_raw']:,} | "
                             f"{r['n_sell_raw']:,} | {r['n_pairs']:,} | {wr} | "
                             f"{r['mean_pnl_pct']:+.3f} | {r['total_pnl_pct']:+.2f} |\n")
            lines.append("\n")

    out_path.write_text("".join(lines))
    print(f"\nReport → {out_path}")

    csv_path = out_path.with_suffix(".csv")
    df_out.to_csv(csv_path, index=False)
    print(f"CSV    → {csv_path}")


if __name__ == "__main__":
    main()
