#!/usr/bin/env python
"""交叉區候選 cells 的否證器：placebo 重訓 + 執行延遲重放。

對候選 (Δ, h, τ=0.6) cells × folds：
  placebo   train label 循環平移（3 draws，破壞特徵-標籤連結、保留兩者
            自相關與類分佈）→ 重訓 → 同管線執行重放。若 placebo net 與
            真 label 同量級 → 管線洩漏，候選作廢。
  delay_j   真 label 模型的執行序列整體延後 j∈{5,15} bars 重放。
            hours 級持有的真訊號應高保留；1-bar 邊界洩漏會崩塌。

輸出：reports/dh_exec_robustness.tsv

執行：uv run python tools/mcts_oracle/dh_exec_robustness.py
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

from tools.mcts_oracle.dh_constrained_dp import replay_1x, jitter_replay  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import (  # noqa: E402
    SIGNALS_DIR, OUT_DIR, COST_PER_SIDE_TAKER, BARS_PER_DAY,
)
from tools.mcts_oracle.dh_ce_probe import (  # noqa: E402
    load_universe_ts, decision_table, build_features, attach_features,
    GBDT_KW, TRAIN_CAP,
)
from tools.mcts_oracle.dh_exec_probe import executed_targets  # noqa: E402

CELLS = [(5, 5), (5, 15), (15, 15)]
TAU = 0.6
N_PLACEBO = 3
PLACEBO_SEED = 20260812
DELAYS = [5, 15]


def run_exec(clf, feats, mkt_cols, seg_va, delta, h):
    ts_va, r_va = seg_va
    n = len(r_va)
    K = (n + delta - 1) // delta
    H = -(-h // delta)
    bar = np.arange(K) * delta
    blk = pd.DataFrame({"ts": ts_va[np.minimum(bar, n - 1)]}).sort_values("ts")
    m = pd.merge_asof(blk, feats, left_on="ts", right_on="close_time",
                      direction="backward", allow_exact_matches=True)
    proba = np.zeros((K, 3))
    vr = m[mkt_cols].notna().all(axis=1).to_numpy()
    pr = clf.predict_proba(m.loc[vr, mkt_cols])
    full = np.zeros((pr.shape[0], 3))
    for j, c in enumerate(clf.classes_):
        full[:, c] = pr[:, j]
    proba[vr] = full
    proba[~vr, 1] = 1.0
    pred = proba.argmax(1).astype(int) - 1
    t = executed_targets(pred, proba.max(1), TAU, K, H, delta, n)
    return t, r_va, n / BARS_PER_DAY


def main():
    feats_cache = {}
    rng = np.random.default_rng(PLACEBO_SEED)
    rows = []
    for delta, h in CELLS:
        if delta not in feats_cache:
            feats_cache[delta] = build_features(delta)
        feats = feats_cache[delta]
        mkt_cols = [c for c in feats.columns if c != "close_time"]
        for fold in ("F1", "F2", "F3", "F4"):
            seg_tr = load_universe_ts(fold, Path(str(SIGNALS_DIR)), "train")
            seg_va = load_universe_ts(fold, Path(str(SIGNALS_DIR)), "valid")
            dec_tr = decision_table(seg_tr[1], seg_tr[0], delta, h)
            tr = attach_features(dec_tr, feats)
            y = (tr["new_pos"] + 1).to_numpy().astype(int)
            if len(tr) > TRAIN_CAP:
                tr = tr.iloc[-TRAIN_CAP:]
                y = y[-TRAIN_CAP:]
            X = tr[mkt_cols]
            arms = {"real": y}
            for i in range(N_PLACEBO):
                arms[f"placebo{i}"] = np.roll(y, int(rng.integers(
                    len(y) // 10, len(y) - len(y) // 10)))
            for name, ya in arms.items():
                counts = np.bincount(ya, minlength=3)
                keep = np.isin(ya, np.flatnonzero(counts >= 30))
                clf = HistGradientBoostingClassifier(**GBDT_KW)
                clf.fit(X.iloc[keep], ya[keep])
                t, r_va, n_days = run_exec(clf, feats, mkt_cols, seg_va,
                                           delta, h)
                rep = replay_1x(t, r_va, COST_PER_SIDE_TAKER)
                prev = np.concatenate([[0.0], t[:-1]])
                row = {"delta": delta, "h": h, "fold": fold, "arm": name,
                       "net_bps_day": rep["net"] * 1e4 / n_days,
                       "n_trades": int((np.abs(t - prev) > 0).sum())}
                if name == "real":
                    for j in DELAYS:
                        row[f"delay{j}_bps_day"] = \
                            jitter_replay(t, r_va, j, COST_PER_SIDE_TAKER) \
                            * 1e4 / n_days
                rows.append(row)
                print(f"  Δ{delta} h{h} {fold} {name}: "
                      f"net {row['net_bps_day']:+8.2f} "
                      f"trades {row['n_trades']}"
                      + (f"  delay5 {row.get('delay5_bps_day', 0):+7.2f} "
                         f"delay15 {row.get('delay15_bps_day', 0):+7.2f}"
                         if name == "real" else ""), flush=True)
                pd.DataFrame(rows).to_csv(OUT_DIR / "dh_exec_robustness.tsv",
                                          sep="\t", index=False,
                                          float_format="%.6g")
    print("done")


if __name__ == "__main__":
    main()
