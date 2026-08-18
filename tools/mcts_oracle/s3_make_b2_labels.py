#!/usr/bin/env python
"""Stage 3 Phase 1 — B2 行為標籤生成（PROMPT_stage3 §C；cache-grid 原生重執行版）。

⚠ DISPOSITION（2026-08-18）：本工具的驗證 1（凍結 B2 重現）在首輪執行時揪出
  dh_ce_probe.build_features 的 close_time 錯位 lookahead bug（詳見
  reports/stage3_distill_finetune.md §1 與 stage3_scripts/verify_lookahead_bug.py）。
  修正後 B2 四 folds 全負（dh_exec_probe_fixed.tsv）→ teacher 不存在，
  Phase 1 蒸餾依結案條款中止。本工具保留為揪出該 bug 的儀器；EXEC_TSV 已指向
  修正後 TSV，重跑會生成「負 teacher」標籤（僅診斷用途）。

**設計裁決（2026-08-18，首輪實測後修訂）**：Stage 1 B2 的 block 網格 = universe
1min array index 每 15 根一塊，與 env 的 wall-clock 15min cache 網格**不對齊**——把
block 軌跡快照到 cache 網格會引入平均 ~7.5min 的系統性進出場延遲（F3 train 實測
net +62.5 → +43.0，−31%）。故 teacher 不採「block 軌跡快照」，改為 **B2 狀態機在
cache 網格上原生重執行**：

  同 fold-train-only GBDT（dh_exec_probe 同訓練路徑）+ 同 executed_targets τ0.6
  狀態機（H=1），決策點 = 每根 wall-clock 15min cache bar，特徵 = 該 bar 完成
  時點（close_t）的 v5 特徵列（與 env obs 同資訊時點；bar 完成後才用，零洩漏）。
  label[bar t] = 狀態機輸出 ∈ {0:SHORT, 1:FLAT, 2:LONG}，
  env 語義：step t 的 action 決定 (close_t, close_{t+1}] 的持倉。

內建驗證（依序，任一失敗即 raise）：
  1. **凍結 B2 重現**（管線完整性）：同分類器於 fold valid 段跑 Stage 1 原版
     block-grid 執行 → net 必須吻合 dh_exec_probe.tsv 凍結值（|Δ|<0.5 bps/day）。
  2. 覆蓋率：train 段 cache bar 標籤覆蓋 > 99%。

量測（記錄至 stdout + summary，供報告校準 0.8×B2 驗收門）：
  - B2@cache-grid train net（= teacher 行為，1min judge 座標重放）
  - B2@cache-grid valid net（= 蒸餾天花板）vs 凍結 block-grid B2 net

輸出：Datas/s3_b2_labels_{fold}.parquet — 欄位
  ts / target（int8，-1=無標籤）/ p_short / p_flat / p_long（該 bar GBDT proba，
  供 MSP 對照診斷；不入訓練 obs）；另 append 一列 summary 至
  Datas/s3_b2_labels_summary.tsv。

執行（repo root）：
  uv run python tools/mcts_oracle/s3_make_b2_labels.py --folds F3 F4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from tools.mcts_oracle.dh_constrained_dp import replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import (  # noqa: E402
    SIGNALS_DIR, COST_PER_SIDE_TAKER, BARS_PER_DAY,
)
from tools.mcts_oracle.dh_ce_probe import (  # noqa: E402
    load_universe_ts, decision_table, build_features, attach_features,
    GBDT_KW, TRAIN_CAP, MIN_CLASS_N,
)
from tools.mcts_oracle.dh_exec_probe import executed_targets  # noqa: E402

DELTA, H_MIN = 15, 15
TAU = 0.6
CACHE_NPY = REPO_ROOT / "Datas" / "BTCUSDT_15min_v5.npy"
EXEC_TSV = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports" / "dh_exec_probe_fixed.tsv"
B2_REPRO_TOL = 0.5      # bps/day；凍結 B2 valid 重現容差
REMAP_REL_TOL = 0.02    # cache-bar 標籤重展開重放的相對容差


def load_cache_ts() -> np.ndarray:
    """cache Date 欄（s2_make_demo.load_cache 同語義；epoch 秒 → datetime64[ns]）。"""
    cols = CACHE_NPY.with_suffix(".txt").read_text().split()
    i = cols.index("Date")
    arr = np.load(CACHE_NPY, allow_pickle=True)
    return pd.to_datetime(pd.Series(arr[:, i]).astype(np.int64), unit="s") \
        .to_numpy().astype("datetime64[ns]")


def cache_grid_execution(clf, proba_all: np.ndarray, seg_mask: np.ndarray):
    """B2 狀態機在 cache 網格上重執行（同 executed_targets，Δ=1 bar、H=1）。

    seg_mask 選出段內 cache bars（時間連續段）；回傳段內逐 bar target（-1/0/1）。
    """
    proba = proba_all[seg_mask]
    pred = proba.argmax(1).astype(int) - 1
    pmax = proba.max(1)
    K = len(pred)
    # executed_targets(pred, pmax, tau, K, H, delta, n)：delta=1、n=K → 逐 bar
    return executed_targets(pred, pmax, TAU, K, 1, 1, K)


def judge_replay(bar_ts_seg: np.ndarray, t_seg: np.ndarray,
                 ts_1min: np.ndarray, r_1min: np.ndarray) -> dict:
    """s2_arm_replay.judge 同座標：cache-bar 目標 → 1min in-force 展開 → replay_1x。"""
    eff_from = (bar_ts_seg + np.timedelta64(15, "m")).astype(np.int64)
    ts_ns = pd.to_datetime(ts_1min).to_numpy().astype("datetime64[ns]").astype(np.int64)
    idx = np.searchsorted(eff_from, ts_ns, side="right") - 1
    t = np.where(idx >= 0, t_seg[np.clip(idx, 0, None)].astype(np.float64), 0.0)
    rep = replay_1x(t, r_1min, COST_PER_SIDE_TAKER)
    n_days = len(r_1min) / BARS_PER_DAY
    prev = np.concatenate([[0.0], t[:-1]])
    return {
        "net_bps_day": rep["net"] * 1e4 / n_days,
        "n_trades": int((np.abs(t - prev) > 0).sum()),
        "long_share": float((t > 0).mean()),
        "flat_share": float((t == 0).mean()),
    }


def b2_block_execution(clf, feats, mkt_cols, ts: np.ndarray, r: np.ndarray):
    """dh_exec_probe.probe_cell 的 valid 端執行邏輯（同代碼路徑複製；狀態機呼叫
    executed_targets 原函式）。回傳 (t_1min, pred, pmax, proba, K)。"""
    n = len(r)
    K = (n + DELTA - 1) // DELTA
    H = -(-H_MIN // DELTA)
    bar = np.arange(K) * DELTA
    blk = pd.DataFrame({"ts": ts[np.minimum(bar, n - 1)]}).sort_values("ts")
    m = pd.merge_asof(blk, feats, left_on="ts", right_on="close_time",
                      direction="backward", allow_exact_matches=True)
    proba = np.zeros((K, 3))
    valid_rows = m[mkt_cols].notna().all(axis=1).to_numpy()
    pr = clf.predict_proba(m.loc[valid_rows, mkt_cols])
    full = np.zeros((pr.shape[0], 3))
    for j, c in enumerate(clf.classes_):
        full[:, c] = pr[:, j]
    proba[valid_rows] = full
    proba[~valid_rows, 1] = 1.0
    pred = proba.argmax(1).astype(int) - 1
    pmax = proba.max(1)
    t = executed_targets(pred, pmax, TAU, K, H, DELTA, n)
    return t, pred, pmax, proba, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["F3", "F4"])
    args = ap.parse_args()

    import json
    bar_ts = load_cache_ts()
    bar_close_ns = (bar_ts + np.timedelta64(15, "m")).astype(np.int64)
    feats = build_features(DELTA)
    mkt_cols = [c for c in feats.columns if c != "close_time"]
    # cache bar ↔ feats row 對齊（同 build_v5 管線；cache 頭端剔了 warmup 1440 根
    # → feats 多出頭段，以 offset 對齊後逐 bar 同格）
    feats_close = pd.to_datetime(feats["close_time"]).to_numpy() \
        .astype("datetime64[ns]").astype(np.int64)
    off = int(np.searchsorted(feats_close, bar_close_ns[0]))
    assert off + len(bar_ts) == len(feats) \
        and (feats_close[off:] == bar_close_ns).all(), "feats 與 cache bar 網格不一致"
    feats = feats.iloc[off:].reset_index(drop=True)

    frozen = pd.read_csv(EXEC_TSV, sep="\t") if EXEC_TSV.exists() else None
    fold_specs = json.loads((REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle"
                             / "wf_folds.json").read_text())["folds"]
    summary_rows = []

    for fold in args.folds:
        t0 = time.time()
        sp = fold_specs[fold]
        ts_tr, r_tr = load_universe_ts(fold, SIGNALS_DIR, "train")
        ts_va, r_va = load_universe_ts(fold, SIGNALS_DIR, "valid")

        # ── 分類器：dh_exec_probe.probe_cell 同訓練路徑 ─────────────────────
        dec_tr = decision_table(r_tr, ts_tr, DELTA, H_MIN)
        tr = attach_features(dec_tr, feats)
        y_tr = (tr["new_pos"] + 1).to_numpy().astype(int)
        if len(tr) > TRAIN_CAP:
            tr = tr.iloc[-TRAIN_CAP:]
            y_tr = y_tr[-TRAIN_CAP:]
        counts = np.bincount(y_tr, minlength=3)
        keep = np.isin(y_tr, np.flatnonzero(counts >= MIN_CLASS_N))
        assert len(np.unique(y_tr[keep])) >= 2, f"{fold} 訓練標籤類別不足"
        clf = HistGradientBoostingClassifier(**GBDT_KW)
        clf.fit(tr[mkt_cols].iloc[keep], y_tr[keep])

        # ── 驗證 1：凍結 B2 valid 重現（Stage 1 block-grid 原版路徑）────────
        t_va_blk, _, _, _, _ = b2_block_execution(clf, feats, mkt_cols, ts_va, r_va)
        rep_va = replay_1x(t_va_blk, r_va, COST_PER_SIDE_TAKER)
        net_va_day = rep_va["net"] * 1e4 / (len(r_va) / BARS_PER_DAY)
        b2_frozen = float("nan")
        if frozen is not None:
            row = frozen[(frozen["fold"] == fold) & (frozen["delta"] == DELTA)
                         & (frozen["h"] == H_MIN) & (frozen["tau"] == TAU)
                         & (frozen["status"] == "ok")]
            assert len(row), f"{fold} 凍結 TSV 無對應列"
            b2_frozen = float(row["net_bps_day"].iloc[0])
            assert abs(net_va_day - b2_frozen) < B2_REPRO_TOL, \
                f"{fold} B2 valid 重現失敗：{net_va_day:+.2f} vs 凍結 {b2_frozen:+.2f}"
            print(f"  {fold} [驗1] B2 valid 重現 net {net_va_day:+.2f} "
                  f"(凍結 {b2_frozen:+.2f}) OK", flush=True)

        # ── cache-grid 全表 proba（NaN 特徵列 → FLAT，probe 同慣例）─────────
        proba_all = np.zeros((len(bar_ts), 3))
        valid_rows = feats[mkt_cols].notna().all(axis=1).to_numpy()
        pr = clf.predict_proba(feats.loc[valid_rows, mkt_cols])
        full = np.zeros((pr.shape[0], 3))
        for j, c in enumerate(clf.classes_):
            full[:, c] = pr[:, j]
        proba_all[valid_rows] = full
        proba_all[~valid_rows, 1] = 1.0

        # ── B2@cache-grid：train 段（teacher 標籤）與 valid 段（蒸餾天花板）──
        ts_tr_dt = pd.to_datetime(ts_tr).to_numpy().astype("datetime64[ns]")
        seg_tr = (bar_ts >= ts_tr_dt.min()) & (bar_ts < np.datetime64(sp["valid_start"]))
        seg_va = (bar_ts >= np.datetime64(sp["valid_start"])) \
            & (bar_ts < np.datetime64(sp["valid_end_excl"]))
        t_seg_tr = cache_grid_execution(clf, proba_all, seg_tr)
        t_seg_va = cache_grid_execution(clf, proba_all, seg_va)
        rep_tr = judge_replay(bar_ts[seg_tr], t_seg_tr, ts_tr, r_tr)
        rep_va_cg = judge_replay(bar_ts[seg_va], t_seg_va, ts_va, r_va)
        ceiling_ratio = rep_va_cg["net_bps_day"] / b2_frozen if np.isfinite(b2_frozen) else float("nan")

        # ── 標籤與覆蓋率 ────────────────────────────────────────────────────
        target = np.full(len(bar_ts), -1, dtype=np.int8)
        target[seg_tr] = (t_seg_tr + 1).astype(np.int8)
        cover = float((target[seg_tr] >= 0).mean())   # cache-grid 原生 → 100%
        assert cover > 0.99, f"{fold} 標籤覆蓋率過低：{cover:.4f}"

        pcols = np.zeros((len(bar_ts), 3), dtype=np.float32)
        pcols[seg_tr] = proba_all[seg_tr].astype(np.float32)

        out = pd.DataFrame({
            "ts": bar_ts,
            "target": target,
            "p_short": pcols[:, 0],
            "p_flat": pcols[:, 1],
            "p_long": pcols[:, 2],
        })
        path = REPO_ROOT / "Datas" / f"s3_b2_labels_{fold}.parquet"
        out.to_parquet(path, index=False)
        lab = target[seg_tr]
        row = {
            "fold": fold,
            "b2_frozen_valid_net": b2_frozen,
            "b2_blockgrid_valid_net_repro": net_va_day,
            "b2_cachegrid_valid_net": rep_va_cg["net_bps_day"],
            "cachegrid_ceiling_ratio": ceiling_ratio,
            "b2_cachegrid_valid_trades": rep_va_cg["n_trades"],
            "teacher_train_net": rep_tr["net_bps_day"],
            "teacher_train_trades": rep_tr["n_trades"],
            "label_share_S": float((lab == 0).mean()),
            "label_share_F": float((lab == 1).mean()),
            "label_share_L": float((lab == 2).mean()),
            "n_label_bars": int(seg_tr.sum()),
        }
        summary_rows.append(row)
        print(f"  {fold}: teacher(train) net {rep_tr['net_bps_day']:+.2f} bps/day "
              f"trades {rep_tr['n_trades']}"
              f" | ceiling(valid cache-grid) {rep_va_cg['net_bps_day']:+.2f} "
              f"({ceiling_ratio:.3f}×凍結 B2)"
              f" | share S/F/L {(lab == 0).mean():.3f}/{(lab == 1).mean():.3f}/"
              f"{(lab == 2).mean():.3f}"
              f" | → {path.name} ({time.time() - t0:.0f}s)", flush=True)

    sm_path = REPO_ROOT / "Datas" / "s3_b2_labels_summary.tsv"
    pd.DataFrame(summary_rows).to_csv(sm_path, sep="\t", index=False,
                                      float_format="%.6g")
    print(f"wrote {sm_path}")


if __name__ == "__main__":
    main()
