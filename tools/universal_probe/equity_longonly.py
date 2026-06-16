"""cross_asset_equity 補充探針 2 — long-only vs long_short（dev/OOS 分割，驗多頭 artifact）。

問題（用戶 Q5）：本次用 long_short（pos=±1）。改 long-only（pos∈{0,+1}）在美股上
是否複現 crypto_universal_expand uxp_006 的「long-only dev 更好但 OOS 崩=多頭 artifact」？

方法：慢速載體 L=250/H=20，equity20 basket（等權 net@10bps）。
  - long_short：pos = sign(動量)
  - long_only ：pos = max(sign(動量), 0)（動量負時空手，不放空）
  - dev/OOS 分割：dev < 2020-01-01、OOS ≥ 2020-01-01（OOS 含 2022 熊市，能照妖多頭 artifact）。
  - 報 dev/OOS 各自 Sharpe + ann + 逐年。

執行：uv run python tools/universal_probe/equity_longonly.py
輸出：autoresearch/cross_asset_equity/cae_006_longonly.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import load_close  # noqa: E402
from tools.universal_probe.equity_g3 import EQUITY_POS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_equity"
L, H, COST = 250, 20, 10.0
SPLIT = pd.Timestamp("2020-01-01")
BPY = 252


def strat(close: pd.Series, long_only: bool) -> pd.Series:
    arr = close.to_numpy()
    n = len(arr)
    pos = np.full(n, np.nan)
    reb = np.arange(L, n, H)
    sig = np.sign(arr[reb] - arr[reb - L])
    if long_only:
        sig = np.maximum(sig, 0.0)
    for i, t in enumerate(reb):
        pos[t:min(t + H, n)] = sig[i]
    ret = np.empty(n); ret[0] = 0.0; ret[1:] = arr[1:] / arr[:-1] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    turn = np.zeros(n); prev = np.concatenate([[0.0], sig[:-1]])
    turn[reb] = np.abs(sig - prev)
    return pd.Series(pos_prev * ret - turn * COST / 1e4, index=close.index).dropna()


def basket(long_only: bool) -> pd.Series:
    d = pd.DataFrame({s: strat(load_close(s, "1day"), long_only) for s in EQUITY_POS})
    return d.mean(axis=1, skipna=True).dropna()


def sh(x):
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(BPY)) if sd > 0 else np.nan


def ann(x):
    return float(x.mean() * BPY * 100)


def main():
    rows = []
    for lo in (False, True):
        b = basket(lo)
        dev, oos = b[b.index < SPLIT], b[b.index >= SPLIT]
        name = "long_only" if lo else "long_short"
        rows.append({"mode": name,
                     "dev_sharpe": round(sh(dev), 3), "dev_ann_pct": round(ann(dev), 1),
                     "oos_sharpe": round(sh(oos), 3), "oos_ann_pct": round(ann(oos), 1),
                     "oos_dev_ratio": round(sh(oos) / sh(dev), 2) if sh(dev) else np.nan})
        yr = b.groupby(b.index.year).apply(lambda x: round(sh(x), 2) if len(x) > 30 else None)
        print(f"=== {name} (L={L} H={H} cost={COST}bps) ===")
        print(f"  dev(<2020): Sharpe={sh(dev):.3f} ann={ann(dev):+.1f}% | "
              f"OOS(>=2020): Sharpe={sh(oos):.3f} ann={ann(oos):+.1f}% | oos/dev={rows[-1]['oos_dev_ratio']}")
        print(f"  逐年 Sharpe: {{{', '.join(f'{int(k)}:{v}' for k, v in yr.items())}}}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "cae_006_longonly.tsv", sep="\t", index=False)
    print("\n判讀：long_only dev 勝但 OOS 崩 / oos_dev_ratio 遠低於 long_short → 複現多頭 artifact（uxp_006）。")


if __name__ == "__main__":
    main()
