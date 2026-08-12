#!/usr/bin/env python
"""Stage 1.5b — 可學性的**經濟裁決**儀：受限執行重放（P&L 直測）。

動機（儀器迭代紀錄，報告 §3 必引）：dh_ce_probe 的 AUC 讀數被兩個結構性
機制汙染，不能作 gate 裁決：
  任務 D：FLAT≈0 + L/S 嚴格交替 → 「方向」≡ 後視鏡推斷前一倉位再翻轉
     （mid-segment 自由點的持倉被它已騎過的 trailing 趨勢暴露）——回望非預見。
  任務 T：oracle 轉換點 = 局部極值，其「過去半邊」條件（高於過去視窗）
     可直接從 trailing 特徵讀出 → 零未來資訊 AUC 仍 ≫0.5（L-XT01 nowcast 同族）。

本儀器改用 saga 標準的 P&L 直測（feedback_ic_mi_not_dominant；儀器盲點備忘
「薄訊號需配 P&L 直測」）：**market-only** 3-class 分類器（S/F/L，訓練標籤 =
train 段受限 oracle 的自由決策點目標），在 valid 段以 (Δ, h) 合法性狀態機執行
（自由 → 依預測變更；鎖定 → 續持），統一 1× 單利重放含成本。

  - market-only：排除倉位特徵 → 持續性/交替平凡解無通道；proba 可整段
    batch 預測（執行狀態機不回饋特徵）。
  - 臂：argmax；confidence-gated τ=0.6（maxp≤τ → 維持現狀，「高把握才動」）。
  - 對照：always-long、circular-shift null（200 shifts）、月度歸因集中度
    （L-RD-V3：單月 ≥50% 即棄）。
  - nowcast 汙染的預期指紋：aucT/aucD 高而執行 net ≈0 或負
    （trailing 極值翻倉 = 均值回歸操作，成本支配）。

執行（repo root）：
  uv run python tools/mcts_oracle/dh_exec_probe.py --folds F1 F2 F3 F4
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

from tools.mcts_oracle.dh_constrained_dp import solve_dh, replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import (  # noqa: E402
    SIGNALS_DIR, OUT_DIR, COST_PER_SIDE_TAKER, DELTAS, HS,
    MIN_TRADES, GATE_P, GATE_BPS_DAY, GATE_CONC, BARS_PER_DAY,
    N_SHIFT, SHIFT_SEED,
)
from tools.mcts_oracle.dh_ce_probe import (  # noqa: E402
    load_universe_ts, decision_table, build_features, attach_features,
    GBDT_KW, TRAIN_CAP, MIN_CLASS_N,
)

TAUS = [0.0, 0.6]  # 0.0 = argmax


def executed_targets(pred: np.ndarray, proba_max: np.ndarray, tau: float,
                     K: int, H: int, delta: int, n: int) -> np.ndarray:
    """狀態機：每 block 若自由（距自身上次變更 ≥H blocks）依預測變更目標。"""
    pos = 0          # -1/0/1
    since = K        # 初始自由
    out = np.empty(K, dtype=np.int8)
    for k in range(K):
        if since >= H:
            want = pred[k] if proba_max[k] > tau else pos
            if want != pos:
                pos = want
                since = 0
        out[k] = pos
        since += 1
    return np.repeat(out, delta)[:n].astype(np.float64)


def shift_null_p_exec(t: np.ndarray, r: np.ndarray, obs_net: float) -> float:
    rng = np.random.default_rng(SHIFT_SEED)
    prev = np.concatenate([[0.0], t[:-1]])
    cost_total = (np.abs(t - prev).sum() + abs(t[-1])) * COST_PER_SIDE_TAKER
    ge = 0
    for _ in range(N_SHIFT):
        k = int(rng.integers(1, len(t)))
        net = float((np.roll(t, k) * r).sum()) - cost_total
        if net >= obs_net:
            ge += 1
    return ge / N_SHIFT


def probe_cell(fold, delta, h, seg_tr, seg_va, feats, months_va):
    ts_tr, r_tr = seg_tr
    ts_va, r_va = seg_va
    dec_tr = decision_table(r_tr, ts_tr, delta, h)
    tr = attach_features(dec_tr, feats)
    mkt_cols = [c for c in feats.columns if c != "close_time"]
    y_tr = (tr["new_pos"] + 1).to_numpy().astype(int)  # 0/1/2
    if len(tr) > TRAIN_CAP:
        tr = tr.iloc[-TRAIN_CAP:]
        y_tr = y_tr[-TRAIN_CAP:]
    rows = []
    base = {"fold": fold, "delta": delta, "h": h, "n_tr": len(tr)}
    # 濾除稀有類（FLAT≈0 常態；<30 筆的類會使分層 early-stopping 崩，
    # 且無統計意義）；缺類由 classes_ 對齊補 0 proba
    counts = np.bincount(y_tr, minlength=3)
    keep = np.isin(y_tr, np.flatnonzero(counts >= MIN_CLASS_N))
    if len(np.unique(y_tr[keep])) < 2:
        base["status"] = "insufficient_train"
        return [base]

    clf = HistGradientBoostingClassifier(**GBDT_KW)
    clf.fit(tr[mkt_cols].iloc[keep], y_tr[keep])

    # valid 段每個 block 的 market 特徵（狀態機不回饋特徵 → 可 batch）
    n = len(r_va)
    K = (n + delta - 1) // delta
    H = -(-h // delta)
    bar = np.arange(K) * delta
    blk = pd.DataFrame({"ts": ts_va[np.minimum(bar, n - 1)]}).sort_values("ts")
    m = pd.merge_asof(blk, feats, left_on="ts", right_on="close_time",
                      direction="backward", allow_exact_matches=True)
    proba = np.zeros((K, 3))
    valid_rows = m[mkt_cols].notna().all(axis=1).to_numpy()
    pr = clf.predict_proba(m.loc[valid_rows, mkt_cols])
    full = np.zeros((pr.shape[0], 3))
    for j, c in enumerate(clf.classes_):
        full[:, c] = pr[:, j]
    proba[valid_rows] = full
    proba[~valid_rows, 1] = 1.0                     # 無特徵 → FLAT
    pred = proba.argmax(1).astype(int) - 1          # -1/0/1
    pmax = proba.max(1)

    n_days = n / BARS_PER_DAY
    al_net = replay_1x(np.ones(n), r_va, COST_PER_SIDE_TAKER)["net"]
    for tau in TAUS:
        t = executed_targets(pred, pmax, tau, K, H, delta, n)
        rep = replay_1x(t, r_va, COST_PER_SIDE_TAKER)
        prev = np.concatenate([[0.0], t[:-1]])
        n_trades = int((np.abs(t - prev) > 0).sum())
        step = rep["step"].copy()
        step[-1] -= abs(t[-1]) * COST_PER_SIDE_TAKER
        msum = pd.Series(step).groupby(pd.Series(months_va)).sum()
        total = float(msum.sum())
        conc = float(msum.max() / total) if total > 0 else float("nan")
        p = shift_null_p_exec(t, r_va, rep["net"]) \
            if rep["net"] > 0 and n_trades >= MIN_TRADES else float("nan")
        net_day = rep["net"] * 1e4 / n_days
        row = dict(base, tau=tau, status="ok",
                   net_bps_day=net_day,
                   gross_bps_day=rep["gross"] * 1e4 / n_days,
                   always_long_bps_day=al_net * 1e4 / n_days,
                   n_trades=n_trades,
                   long_share=float((t > 0).mean()),
                   flat_share=float((t == 0).mean()),
                   max_month_share=conc, shiftnull_p=p)
        row["econ_gate"] = bool(
            rep["net"] > 0 and n_trades >= MIN_TRADES and not np.isnan(p)
            and p < GATE_P and net_day >= GATE_BPS_DAY
            and not np.isnan(conc) and conc < GATE_CONC)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["F1", "F2", "F3", "F4"])
    ap.add_argument("--deltas", type=int, nargs="+", default=DELTAS)
    ap.add_argument("--hs", type=int, nargs="+", default=HS)
    ap.add_argument("--h-max", type=int, default=1440)
    ap.add_argument("--signals-dir", default=str(SIGNALS_DIR))
    ap.add_argument("--out", default=str(OUT_DIR / "dh_exec_probe.tsv"))
    args = ap.parse_args()
    sd = Path(args.signals_dir)

    import tools.mcts_oracle.dh_grid_scan as gs
    all_rows = []
    for delta in args.deltas:
        feats = build_features(delta)
        hs = sorted({x for x in ([delta] + args.hs) if delta <= x <= args.h_max})
        for fold in args.folds:
            seg_tr = load_universe_ts(fold, sd, "train")
            seg_va = load_universe_ts(fold, sd, "valid")
            _, months_va = gs.load_universe(fold, sd)
            for h in hs:
                t0 = time.time()
                rows = probe_cell(fold, delta, h, seg_tr, seg_va, feats,
                                  months_va)
                for row in rows:
                    row["probe_s"] = round(time.time() - t0, 1)
                    all_rows.append(row)
                    if row.get("status") == "ok":
                        print(f"  {fold} Δ{delta:>3} h{h:>5} τ{row['tau']}: "
                              f"net {row['net_bps_day']:+8.2f} "
                              f"(AL {row['always_long_bps_day']:+7.2f}) "
                              f"trades {row['n_trades']:>6} "
                              f"p {row['shiftnull_p']} conc {row['max_month_share']:.2f} "
                              f"gate {'PASS' if row['econ_gate'] else '-'}",
                              flush=True)
                    else:
                        print(f"  {fold} Δ{delta:>3} h{h:>5}: {row['status']}",
                              flush=True)
                pd.DataFrame(all_rows).to_csv(args.out, sep="\t", index=False,
                                              float_format="%.6g")
    print(f"\nwrote {args.out} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
