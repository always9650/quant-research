"""HH-755 開工前的結構查驗：錨點網格 vs 研究端索引網格（只看網格位置，不算任何報酬）。

錨點時刻照抄 ForwardLedger `recipes/w1v2/recipe.py:REBALANCE_ANCHOR`。
執行：uv run python autoresearch/well_frozen1/tools/wf1_p2_anchor_grid_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

L720, H = 180, 6
META_START = pd.Timestamp("2021-01-01")
ANCHOR_HOUR = {"AVAXUSDT": 4, "SOLUSDT": 4, "ADAUSDT": 16, "BNBUSDT": 16,
               "BTCUSDT": 20, "DOGEUSDT": 20, "ETHUSDT": 20, "TRXUSDT": 20, "XRPUSDT": 20}

for s in UNIVERSE9:
    c = load_close(s, "4hour")
    ts, n = c.index, len(c)
    reb = np.arange(L720, n - H, H)
    on = np.flatnonzero(ts.hour == ANCHOR_HOUR[s])
    on = on[(on >= L720) & (on + H < n)]
    gaps = np.flatnonzero(np.diff(ts.to_numpy()).astype("timedelta64[h]").astype(int) != 4)
    reb_m, on_m = reb[ts[reb] >= META_START], on[ts[on] >= META_START]
    print(f"{s:9s} anchor {ANCHOR_HOUR[s]:02d}:00 | all-history same={set(reb) == set(on)} "
          f"| meta same={np.array_equal(reb_m, on_m)} n={len(reb_m)} "
          f"| last_gap={ts[gaps[-1]] if len(gaps) else None}")
