"""Stage-2 validation of the 1D prefilter MI lift (exp/btc-prefilter_ic).

Stage-1 found several causal denoisers push 1D standard-feature oracle-MI above
the 0.05 Go gate (zlema_10=0.104, wavelet_4=0.101 vs none=0.047) — but on only
n_valid=478 (the small-sample regime L-MO13 flagged). This script stress-tests
whether the lift is real or a small-sample artifact:

  1. MI on the VALID split AND the independent TEST split (a real effect should
     show on both; a small-sample artifact should not transfer).
  2. A focused parameter sweep on the Stage-1 winners (zlema span / wavelet
     level / butter cutoff / kama er-window) — a real effect should have a
     coherent sweet spot, noise should be erratic.

Reuses prefilter_oracle_mi_tf (raw oracle/IC red lines preserved). 1D is tiny so
this runs in seconds.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd

from tools.mcts_oracle.dp_solver import FLAT
from tools.mcts_oracle.prefilter_oracle_mi_tf import (
    load_resampled, build_features_prefilter, oracle_best_target_raw,
    mi_per_feature, ic_per_feature_raw_target, date_masks, slab_split_dates,
    D_MI, CAMPAIGN,
)

OUT_TSV = CAMPAIGN / "prefilter_stage2_1d_results.tsv"

# Stage-1 winners + focused param sweeps around them.
STAGE2_GRID = [
    ("none", 0, 0.0),
    ("zlema", 5, 0.0), ("zlema", 10, 0.0), ("zlema", 20, 0.0), ("zlema", 40, 0.0),
    ("wavelet", 2, 0.0), ("wavelet", 3, 0.0), ("wavelet", 4, 0.0), ("wavelet", 5, 0.0),
    ("butter", 0, 0.03), ("butter", 0, 0.05), ("butter", 0, 0.10),
    ("kama", 5, 0.0), ("kama", 10, 0.0), ("kama", 20, 0.0),
    ("hp", 0, 14400.0), ("hp", 0, 129600.0), ("hp", 0, 500000.0),
    ("ema", 10, 0.0), ("ema", 30, 0.0),
]


def main():
    tf = "1D"
    df_tf = load_resampled(tf)
    raw_close = df_tf["Close"].copy()
    train_end, test_start = slab_split_dates(df_tf.index, rate_split=False)
    masks = date_masks(df_tf.index, train_end, test_start)
    oracle = oracle_best_target_raw(df_tf, D_MI, masks)
    ov = oracle[oracle["split"] == "valid"].reset_index(drop=True)
    ot = oracle[oracle["split"] == "test"].reset_index(drop=True)
    print(f"1D: {len(df_tf):,} bars, n_valid={len(ov)}, n_test={len(ot)}, "
          f"split @ {pd.Timestamp(train_end).date()}/{pd.Timestamp(test_start).date()}\n",
          flush=True)
    print(f"{'filter':<18} {'MI_valid':>9} {'MI_test':>9} {'maxIC_test':>11}  verdict", flush=True)
    print("-" * 64, flush=True)

    rows = []
    base_v = base_t = None
    for (method, window, param) in STAGE2_GRID:
        feats = build_features_prefilter(df_tf, tf, method, window, param, "close", "v2")
        mi_v = mi_per_feature(feats, ov)
        mi_t = mi_per_feature(feats, ot)
        best_v = float(mi_v["mi"].max(skipna=True)) if not mi_v.empty else float("nan")
        best_t = float(mi_t["mi"].max(skipna=True)) if not mi_t.empty else float("nan")
        ic = ic_per_feature_raw_target(feats, raw_close, test_start)
        h30 = ic[ic["horizon"] == 30]
        max_ic = float(h30["ic_test"].abs().max()) if not h30.empty else float("nan")
        if method == "none":
            base_v, base_t = best_v, best_t
        label = f"{method}" + (f"_w{window}" if window else "") + (f"_p{param:g}" if param else "")
        # real effect = lift on BOTH valid and test
        dv = best_v - (base_v or 0)
        dt = best_t - (base_t or 0)
        verdict = ("ROBUST" if best_v >= 0.05 and best_t >= 0.05 and dt > 0.01
                   else "valid-only" if best_v >= 0.05 and dt <= 0.01
                   else "flat/neg")
        print(f"{label:<18} {best_v:>9.4f} {best_t:>9.4f} {max_ic:>11.4f}  {verdict}", flush=True)
        rows.append({"method": method, "window": window, "param": param,
                     "mi_valid": best_v, "mi_test": best_t, "max_ic_test_h30": max_ic,
                     "mi_valid_lift": dv, "mi_test_lift": dt, "verdict": verdict,
                     "best_feat_valid": mi_v.iloc[0]["feature"] if not mi_v.empty else "-",
                     "best_feat_test": mi_t.iloc[0]["feature"] if not mi_t.empty else "-"})

    pd.DataFrame(rows).to_csv(OUT_TSV, sep="\t", index=False, float_format="%.5f")
    print(f"\nBaseline none: MI_valid={base_v:.4f} MI_test={base_t:.4f}")
    print(f"Saved: {OUT_TSV}")
    print("\nINTERPRETATION: a denoiser whose MI lift appears on BOTH valid (n=478) "
          "and the independent test split is a real 1D effect; valid-only lift is a "
          "small-sample artifact. Note 1D RL is independently non-viable (L-MO14 "
          "always-hold; n_train~1100), so even a robust feature-MI lift is not "
          "directly tradeable under leverage-50.")


if __name__ == "__main__":
    main()
