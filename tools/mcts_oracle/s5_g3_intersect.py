#!/usr/bin/env python
"""Stage 5 §8 — G3 交集統計儀：checkpoint → 1min 路徑 vs demo 段交集全套。

spec：PROMPT_stage5_costmult_demo.md §3 交集統計（用戶裁決版）＋ §8。

判準（逐字沿 spec）：模型活躍區間 ⊆ demo 段（±2 kline 容差）**且**該區間
單獨重放（gross − c_rt）> 0 才計命中；circular-shift null（20 offsets）必配；
另報 bar 覆蓋率、進場延遲分佈、capture ratio、多空分開；對照 = always-long
與 crypto_universal TSMOM（4H 決策格、lookback 168h，同 fold valid 重放）。

路徑重建與 1min 映射逐字沿 s4_arm_replay.judge_s4（截斷覆蓋段會計同）。

輸出：append 至 reports/stage5_g3_intersect.tsv

執行（repo root）：
  uv run python tools/mcts_oracle/s5_g3_intersect.py --config configs/btcusdt_1min_s5.yaml \
    --fold F3 --arm he_W300_n3 --delta 1 --label he_d1W300_n3_best \
    --model-path saved_models/.../Best_....zip
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_constrained_dp import replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import (  # noqa: E402
    SIGNALS_DIR, COST_PER_SIDE_TAKER, BARS_PER_DAY)
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s2_arm_replay import build_hp  # noqa: E402
from tools.mcts_oracle.s4_arm_replay import rollout_seg  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import intersect_stats, null_offsets  # noqa: E402

OUT_TSV = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports" / "stage5_g3_intersect.tsv"
TSMOM_BLOCK = 240        # 4H（1min bars）
TSMOM_LOOKBACK = 10080   # 168h（1min bars）


def tsmom_path(r: np.ndarray) -> np.ndarray:
    """crypto_universal TSMOM 佔位：4H 決策格、sign(過去 168h 累積 r)。"""
    S = np.concatenate([[0.0], np.cumsum(r)])
    t = np.zeros(len(r))
    for k in range(0, len(r), TSMOM_BLOCK):
        if k < TSMOM_LOOKBACK:
            continue
        sig = np.sign(S[k] - S[k - TSMOM_LOOKBACK])
        t[k:k + TSMOM_BLOCK] = sig
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_1min_s5.yaml")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--arm", required=True, help="標籤欄名（he_W300_n3）")
    ap.add_argument("--delta", type=int, default=1, choices=[1, 15])
    ap.add_argument("--label", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--segment", default="valid", choices=["valid", "train"])
    ap.add_argument("--folds-json", default=str(
        REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/wf_folds.json"))
    ap.add_argument("--out", default=str(OUT_TSV))
    args = ap.parse_args()

    hp, _ = build_hp(args.config, args.fold, args.folds_json)
    from sb3_contrib import MaskablePPO
    model = MaskablePPO.load(args.model_path, device="cpu")
    dates, poss = rollout_seg(hp, args.segment, args.label, model)

    # ── 1min 映射（judge_s4 逐字：bar close 起生效、截斷覆蓋段）──────────────
    ts_seg, r_seg = load_universe_ts(args.fold, SIGNALS_DIR, args.segment)
    ts_ns_all = pd.to_datetime(ts_seg).to_numpy().astype("datetime64[ns]").astype(np.int64)
    eff_from = (dates + np.timedelta64(args.delta, "m")).astype(np.int64)
    cov = (ts_ns_all >= eff_from[0]) & \
          (ts_ns_all < eff_from[-1] + args.delta * 60 * 10 ** 9)
    ts_ns, r = ts_ns_all[cov], np.asarray(r_seg)[cov]
    idx = np.searchsorted(eff_from, ts_ns, side="right") - 1
    t = np.where(idx >= 0, np.sign(poss)[np.clip(idx, 0, None)], 0.0)

    # ── demo 段（同 segment 的 s5 標籤；universe grid → cov 子集）────────────
    lab = pd.read_parquet(
        REPO_ROOT / "Datas" /
        f"s5_labels_{args.fold}_{args.segment}_d{args.delta}.parquet")
    ts_g, _r_g = block_reduce(np.asarray(r_seg), ts_seg, args.delta)
    assert (pd.to_datetime(lab["ts"]).to_numpy() == ts_g).all()
    demo_full = lab[args.arm].to_numpy(np.float64)
    assert args.delta == 1, "d15 臂交集需 block 映射（本輪僅 d1）"
    demo = demo_full[cov]

    S = np.concatenate([[0.0], np.cumsum(r)])
    ist = intersect_stats(t, demo, S)
    hit_nulls = [intersect_stats(np.roll(t, o), demo, S)["seg_hit_rate"]
                 for o in null_offsets(len(t))]

    rep_m = replay_1x(t, r, COST_PER_SIDE_TAKER)
    rep_d = replay_1x(demo, r, COST_PER_SIDE_TAKER)
    rep_al = replay_1x(np.ones(len(r)), r, COST_PER_SIDE_TAKER)
    rep_ts = replay_1x(tsmom_path(r), r, COST_PER_SIDE_TAKER)
    n_days = len(r) / BARS_PER_DAY

    row = dict(
        label=args.label, fold=args.fold, segment=args.segment,
        n_bars=len(r), cover_days=round(n_days, 1),
        model_net_bpd=round(rep_m["net"] * 1e4 / n_days, 1),
        demo_net_bpd=round(rep_d["net"] * 1e4 / n_days, 1),
        al_net_bpd=round(rep_al["net"] * 1e4 / n_days, 1),
        tsmom_net_bpd=round(rep_ts["net"] * 1e4 / n_days, 1),
        capture=round(rep_m["net"] / rep_d["net"], 4) if rep_d["net"] else float("nan"),
        seg_hit_null_p95=round(float(np.percentile(hit_nulls, 95)), 4),
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in ist.items()},
    )
    out = Path(args.out)
    pd.DataFrame([row]).to_csv(out, sep="\t", index=False,
                               mode="a", header=not out.exists())
    print("  " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
