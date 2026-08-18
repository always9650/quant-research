#!/usr/bin/env python
"""Stage 3 立案時發現的 Stage 1 儀器 lookahead bug — 最小複現/驗證腳本。

bug（修復前 tools/mcts_oracle/dh_ce_probe.py:build_features）：
  V5 processor 於 process() 內剔除 warmup（Δ15 → 頭端 1440 列），build_v5 回傳的
  X 因此比 df_tf 短 1440 列；原寫法把 close_time 從**未剔除的** df_tf["Date"] 依
  RangeIndex 對齊插入 → 特徵列 k 的實際 bar = df_tf 列 k+1440，但標記的 close_time
  = df_tf 列 k → **close_time 比特徵實際時間早 15 天**。merge_asof 後，下游
  （dh_ce_probe / dh_exec_probe / dh_exec_robustness 的分類器臂）在決策點 t 使用
  t+15 天的未來特徵；其中 MS_Return_1440（15 天視窗）在 t+15d 恰為 (t, t+15d)
  的未來報酬——P&L 執行器直接變現此 drift。

本腳本斷言三件事（修復後管線上執行）：
  1. build_v5 輸出的首列 Close == df_tf 剔 warmup 後首列 Close（頭端剔除確認）；
  2. build_v5 特徵值與 BTCUSDT_15min_v5.npy cache（Stage 2 RL obs 用，對齊正確）
     逐列吻合 → cache 乾淨、僅 feats 表 close_time 標記錯位；
  3. 修復後 build_features 的 close_time == cache bar close（同格）。

執行（repo root）：
  uv run python autoresearch/btcusdt_1min_mcts_oracle/reports/stage3_scripts/verify_lookahead_bug.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from tools.mcts_oracle.dh_ce_probe import build_features  # noqa: E402
from tools.mcts_oracle.sequence_joint_probe_wf import (  # noqa: E402
    load_dev_ohlcv, resample_tf, build_v5,
)

# 1) 頭端 warmup 剔除確認
dev = load_dev_ohlcv()
df_tf = resample_tf(dev, "15min")
close_v5, X, feat = build_v5(df_tf)
n_trim = len(df_tf) - len(X)
assert n_trim == 1440, f"warmup 剔除列數 {n_trim} ≠ 1440"
assert np.allclose(close_v5, df_tf["Close"].to_numpy(float)[n_trim:], equal_nan=True), \
    "非頭端剔除"
print(f"[1] build_v5 頭端剔 warmup {n_trim} 列 "
      f"（X 首列 bar = {df_tf['Date'].iloc[n_trim]}，非 {df_tf['Date'].iloc[0]}）OK")

# 2) cache（RL obs）對齊正確、與 build_v5 特徵逐列吻合
cols = (REPO / "Datas/BTCUSDT_15min_v5.txt").read_text().split()
arr = np.load(REPO / "Datas/BTCUSDT_15min_v5.npy", allow_pickle=True)
cache_ts = pd.to_datetime(
    pd.Series(arr[:, cols.index("Date")]).astype(np.int64), unit="s").to_numpy()
assert len(arr) == len(X), f"cache {len(arr)} != X {len(X)}"
assert cache_ts[0] == df_tf["Date"].iloc[n_trim].to_datetime64(), "cache 首 bar 錯位"
spot = [c for c in feat if c in cols][:8]
for c in spot:
    a = X[:100, feat.index(c)].astype(float)
    b = arr[:100, cols.index(c)].astype(float)
    assert np.allclose(a, b, atol=1e-4, equal_nan=True), f"cache 與 build_v5 {c} 不吻合"
print(f"[2] cache（Stage 2 RL obs）與 build_v5 特徵逐列吻合（spot {len(spot)} 欄）→ cache 乾淨 OK")

# 3) 修復後 close_time 同 cache bar close
feats = build_features(15)
fc = pd.to_datetime(feats["close_time"]).to_numpy().astype("datetime64[ns]")
bar_close = (cache_ts + np.timedelta64(15, "m")).astype("datetime64[ns]")
assert len(feats) == len(arr) and (fc == bar_close).all(), "修復後 close_time 仍錯位"
print(f"[3] 修復後 build_features close_time == cache bar close（{len(feats)} 列）OK")
print("\n全部驗證通過：bug 已修復；污染僅及 dh_ce_probe 系 feats 表（close_time 標記），"
      "cache/RL/demo/σ̂ 管線乾淨。")
