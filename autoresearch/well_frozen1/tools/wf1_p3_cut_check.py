"""well_frozen1 補格 P3 — 覆核 HH-460 的 M 切點（HH-740）。

HH-460 卡 v1 §2 把 M 切點寫死成 `|r_btc| > 0.026976`（dev 655 個 pooled 事件段的中位數），
它是用 `<sym>_1hour.npy` 重採樣成 4h 算的。本檔改用正本 `universal/<sym>_4hour.npy`
（與 `wf1_p1_killrule.build_carrier` 同一條載入路徑）重算一次。

**只讀收盤價、只算閘門與 `|r_btc|`，不算任何 alt 報酬、`u`、Sharpe 或 Δ**——
dev 上回放歸因切法是 HH-460 §6 明文禁止的。有差異只回報、不改卡上的值。

執行：uv run python autoresearch/well_frozen1/tools/wf1_p3_cut_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

DEV_END = pd.Timestamp("2024-12-11")
L168, H = 42, 6
CARD_CUT = 0.026976      # HH-460 卡 v1 §2（1hour 重採樣）
CARD_N_POOLED, CARD_N_EV = 6820, 655


def main() -> None:
    btc = load_close("BTCUSDT", "4hour")
    rb = np.log(btc).diff()
    sig_b = rb.ewm(span=180, min_periods=60).std()
    ts_all = []
    for a in [s for s in UNIVERSE9 if s != "BTCUSDT"]:
        c = load_close(a, "4hour")
        c = c[c.index < DEV_END]
        ts_all.append(c.index[np.arange(L168, len(c) - H, H)])
    pts = pd.DatetimeIndex(np.unique(np.concatenate([t.to_numpy() for t in ts_all])))
    gate = (rb.abs().reindex(pts) > 1.5 * sig_b.reindex(pts)).fillna(False).to_numpy()
    ev = pts[gate]
    absr = rb.abs().reindex(ev).to_numpy()
    sgn = np.sign(rb.reindex(ev).to_numpy())
    med = float(np.median(absr))
    print(f"pooled {len(pts)}（卡 {CARD_N_POOLED}）  events {len(ev)}（卡 {CARD_N_EV}）"
          f"  span {pts[0]} → {pts[-1]}")
    print(f"median|r_btc| = {med:.8f}（卡 {CARD_CUT}）  差 {med - CARD_CUT:+.2e}"
          f"（{(med / CARD_CUT - 1) * 100:+.3f}%）")
    print(f"卡切點下 big／small = {(absr > CARD_CUT).sum()}／{(absr <= CARD_CUT).sum()}"
          f"   up／down = {(sgn > 0).sum()}／{(sgn < 0).sum()}")
    h = np.isin(ev.hour, [4, 16, 20])
    print(f"04/16/20 相位子集 n {h.sum()}  median {np.median(absr[h]):.6f}（卡 0.025860）")


if __name__ == "__main__":
    main()
