#!/usr/bin/env python
"""Stage 2 §9-2 — 物化 BTCUSDT 15min v5 cache（B2 嚴格對等）+ 15min fold 切分 rate。

與 B2（dh_ce_probe / dh_exec_probe 的分類器輸入）走**同一條代碼路徑**：
`load_dev_ohlcv()`（dev < 2022-01-01，test 物理隔離）→ 15min resample（first/max/min/last/sum）
→ `RealTimeDataProcessorV5.process`（volume on、hour/minute off、mtf off——`build_v5` 同設定）。

輸出：
  Datas/BTCUSDT_15min_v5.npy / .txt   — process2npy 相容格式（Date 轉 Unix 秒）
  autoresearch/btcusdt_1min_mcts_oracle/wf_folds_15min.json
      — 各 fold 以 15min cache bar 數重算的 train_valid_split_rate
        （DataLoader 語義：train_full = Date < train_end_date；train = 前 rate 段；
        valid = 尾段 → rate = n(Date < valid_start)/n(Date < train_end_date)）

內建 asserts（產出時即驗證，報告免重測）：
  - 特徵欄位集合 == `build_v5` 輸出（B2 對等的字面檢查）
  - max(Date) < 2022-01-01（test 凍結）
  - 各 fold valid 首 bar 正落 fold 邊界

執行（repo root）：
  uv run python tools/mcts_oracle/s2_make_15min_cache.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from modules.params import Hyperparameters  # noqa: E402
from modules.processors.realtime_dataprocessor_v5 import RealTimeDataProcessorV5  # noqa: E402
from tools.mcts_oracle.sequence_joint_probe_wf import (  # noqa: E402
    load_dev_ohlcv, build_v5, NON_FEAT, DEV_END,
)

OUT_NPY = REPO_ROOT / "Datas" / "BTCUSDT_15min_v5.npy"
FOLDS_JSON = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "wf_folds.json"
OUT_FOLDS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "wf_folds_15min.json"


def resample_15min(dev: pd.DataFrame) -> pd.DataFrame:
    g = dev.set_index("Date").resample("15min").agg(
        {"Open": "first", "High": "max", "Low": "min",
         "Close": "last", "Volume": "sum"})
    return g.dropna().reset_index()


def main():
    t0 = time.time()
    dev = load_dev_ohlcv()
    df_tf = resample_15min(dev)
    print(f"[dev] {len(dev)} 1min bars → {len(df_tf)} 15min bars "
          f"({df_tf['Date'].min()} ~ {df_tf['Date'].max()})", flush=True)

    # ── v5 特徵（build_v5 同設定；此處要完整 df 而非僅 X）─────────────────────
    hp = Hyperparameters()
    hp.data.processor_version = "v5"
    hp.data.enable_data_volume = True
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    hp.data.enable_mtf_broadcast = False
    proc = RealTimeDataProcessorV5(hp=hp)
    out = proc.process(df_tf.copy())
    feat_cols = [c for c in out.columns if c not in NON_FEAT]
    print(f"[v5] {len(out)} bars × {len(feat_cols)} features "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ── assert 1：B2 對等（欄位集合 == build_v5 輸出）────────────────────────
    _, _, feat_ref = build_v5(df_tf)
    assert feat_cols == feat_ref, (
        f"cache 特徵與 build_v5 不一致：only_cache={set(feat_cols) - set(feat_ref)} "
        f"only_ref={set(feat_ref) - set(feat_cols)}")

    # ── assert 2：test 凍結 ──────────────────────────────────────────────────
    assert pd.to_datetime(out["Date"]).max() < DEV_END, "cache 含 test 期資料"

    # ── 寫檔（process2npy 相容格式）─────────────────────────────────────────
    out_df = out.copy()
    out_df["Date"] = pd.to_datetime(out_df["Date"]).astype(np.int64) // 10 ** 9
    OUT_NPY.with_suffix(".txt").write_text("\n".join(out_df.columns) + "\n")
    np.save(OUT_NPY, out_df.to_numpy())
    print(f"[write] {OUT_NPY}  shape={out_df.shape}", flush=True)

    # ── fold rates（15min 版）────────────────────────────────────────────────
    dates = pd.to_datetime(out["Date"])
    spec_1min = json.loads(FOLDS_JSON.read_text())["folds"]
    folds_out = {"_comment": (
        "Stage 2 §9-2：以 BTCUSDT_15min_v5.npy bar 數重算的 fold 切分。"
        "DataLoader 語義同 wf_folds.json；rate = n(Date<valid_start)/n(Date<train_end_date)。"
        "由 s2_make_15min_cache.py 產生，valid 首 bar 已 assert 正落邊界。"),
        "folds": {}}
    for fold, sp in spec_1min.items():
        n_full = int((dates < sp["train_end_date"]).sum())
        n_train = int((dates < sp["valid_start"]).sum())
        rate = n_train / n_full
        # 邊界驗證：train_full[int(n_full*rate)] 必須是 valid 段首 bar（≥ valid_start）
        full = dates[dates < sp["train_end_date"]].reset_index(drop=True)
        cut = int(n_full * rate)
        assert full.iloc[cut] >= pd.Timestamp(sp["valid_start"]) > full.iloc[cut - 1], \
            f"{fold} 邊界未對齊：cut bar {full.iloc[cut]}"
        folds_out["folds"][fold] = {
            "train_end_date": sp["train_end_date"],
            "train_valid_split_rate": round(rate, 10),
            "valid_start": sp["valid_start"],
            "valid_end_excl": sp["valid_end_excl"],
            "n_train_bars_15m": n_train,
            "n_valid_bars_15m": n_full - n_train,
        }
        print(f"  {fold}: rate={rate:.10f} train={n_train} valid={n_full - n_train}",
              flush=True)

    OUT_FOLDS.write_text(json.dumps(folds_out, indent=2, ensure_ascii=False) + "\n")
    print(f"[write] {OUT_FOLDS}", flush=True)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
