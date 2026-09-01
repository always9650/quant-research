#!/usr/bin/env python
"""Stage 6c-C — mfe 家族 top-5 全 battery（spec PROMPT_stage6c.md §7；offline-only）。

**紅線聲明**：mfe 出場由未來路徑定義（future_gate）——永不入執行路徑；
純認識論量測，不構成可執行報酬宣稱。先驗：L-XO01＋L-XT01。零訓練；
F3 only；frozen test 不讀。

臂集（§7.1 凍結，不得增減）：
  donch_mfe_d15W300_n2_c50 / zz_mfe_d15W300_n2_c40 / engulf_mfe_d1W60_n5_c30 /
  demo_mfe_d15W300_n5_c30（demo 源首次狀態條件化審計）/ donch_mfe_d15W300_n3_c50

每臂 battery（§7.2，配方沿 §3/§6 逐字，harness 沿 stage6c_b_cells）：
  run 長度審計（w_cap 依窗 60/20；觸頂分層 L≥w_cap——合併 run 可超 cap）
  → B1a entry 3-way ＋ B3 direction-blind（沿 stage6c_cells）
  → ctrl good/bad（mfe 實現淨損益口徑 c_rt=14bp，沿 stage6c_b_cells）
  → B1b exit（persistence hazard、超額、99-offset shift-null、分解列）
  → B4 引用 g0g1.tsv 該臂列（報告層，本工具不重跑）。

demo 源注意：背景 0 極稀（valid 僅 ~141 bars）——B1a/ctrl 樣本不足時
如實標註 note 欄，不套規則源假設硬跑結論。

輸出：reports/stage6c_c_cells.tsv / stage6c_c_runlen.tsv

執行（repo root）：
  uv run python tools/mcts_oracle/stage6c_c_cells.py [--smoke]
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

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import (  # noqa: E402
    align_features, load_cache)
from tools.mcts_oracle.stage6c_cells import (  # noqa: E402
    FOLD, REPORTS, cell_b1a, cell_b3, entry_targets, hgb_proba,
    null_offsets, p_value, recode7)
from tools.mcts_oracle.s5_g2_mi_probe import ovr_auc  # noqa: E402
from tools.mcts_oracle.stage6c_b_cells import (  # noqa: E402
    COORDS, VOL_PAT, ctrl_mfe, exit_cell_rows, runlen_row)

# (label col, delta)；§7.1 凍結順序
ARMS = (
    ("donch_mfe_n2_c50", 15),
    ("zz_mfe_n2_c40", 15),
    ("engulf_mfe_n5_c30", 1),
    ("demo_mfe_n5_c30", 15),
    ("donch_mfe_n3_c50", 15),
)
MIN_FLAT_VA = 200      # B1a/B3/ctrl 樣本樓層（valid flat bars）
MIN_CLASS_VA = 10      # B1a 每方向類樓層


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    stride = 20 if args.smoke else 1
    tag = "_smoke" if args.smoke else ""
    t_all = time.time()

    ctx = {}                     # delta → (cache, vol_idx, seg, S, trigs)
    for delta in sorted({d for _, d in ARMS}):
        cache = load_cache(delta)
        vol_idx = [i for i, c in enumerate(cache[2])
                   if any(pat in c.lower() for pat in VOL_PAT)]
        print(f"[cache d{delta}] {len(cache[0])} bars × {len(cache[2])} "
              f"feats; vol-proxy {len(vol_idx)} cols", flush=True)
        seg, S = {}, {}
        for split in ("train", "valid"):
            ts, r = load_universe_ts(FOLD, SIGNALS_DIR, split)
            ts_g, r_g = block_reduce(r, ts, delta)
            lab = pd.read_parquet(
                REPO_ROOT / "Datas" /
                f"s6b_labels_{FOLD}_{split}_d{delta}.parquet")
            assert (pd.to_datetime(lab["ts"]).to_numpy() == ts_g).all()
            pos, ok = align_features(delta, ts_g, cache)
            assert ok.mean() > 0.98, f"{FOLD}/{split} join {ok.mean():.3f}"
            seg[split] = dict(lab=lab, pos=pos, ok=ok)
            S[split] = np.concatenate([[0.0], np.cumsum(r_g)])
        trigs = {split: pd.read_parquet(
            REPO_ROOT / "Datas" /
            f"s6b_trigs_{FOLD}_{split}_d{delta}.parquet")
            for split in ("train", "valid")}
        ctx[delta] = (cache, vol_idx, seg, S, trigs)

    rl_rows, rows = [], []
    out_cells = REPORTS / f"stage6c_c_cells{tag}.tsv"
    out_rl = REPORTS / f"stage6c_c_runlen{tag}.tsv"

    def flush():
        pd.DataFrame(rows).to_csv(out_cells, sep="\t", index=False)
        pd.DataFrame(rl_rows).to_csv(out_rl, sep="\t", index=False)

    for col, delta in ARMS:
        w_cap, dw = COORDS[delta]
        cache, vol_idx, seg, S, trigs = ctx[delta]
        arm = f"s6b_{col.replace('_n', f'_{dw}_n')}"
        print(f"── {arm} ──", flush=True)
        enc = {}
        for split in ("train", "valid"):
            lab4 = seg[split]["lab"][col].to_numpy(np.int8)
            s7, runs = recode7(lab4)
            enc[split] = dict(s7=s7, runs=runs)
            rl_rows.append(runlen_row(arm, split, runs, w_cap))

        # B1a / B3：flat 子集（demo 源 flat 極稀 → note 標註）
        Xf, y3 = {}, {}
        for split in ("train", "valid"):
            m = (enc[split]["s7"] == 0) & seg[split]["ok"]
            Xf[split] = cache[1][seg[split]["pos"][m]]
            y3[split] = (entry_targets(len(m), enc[split]["runs"])[m]
                         + 1).astype(np.int8)
        cnt_va = np.bincount(y3["valid"], minlength=3)
        insuff = (len(y3["valid"]) < MIN_FLAT_VA
                  or cnt_va[0] < MIN_CLASS_VA or cnt_va[2] < MIN_CLASS_VA)
        b1a = cell_b1a(arm, Xf, y3, stride)
        if insuff:
            b1a["note"] = "insufficient_flat"
        rows.append(b1a)
        flush()
        b3 = cell_b3(arm, Xf, y3, b1a, stride)
        if insuff:
            b3["note"] = "insufficient_flat"
        rows.append(b3)
        flush()
        # B3 補充：derived-blind（3-way proba 之 OR score p₊+p₋）。
        # blind 目標＝3-way 目標的確定性 OR 函數 → 資訊上 derived ≥ 二元
        # blind fit；二元 fit 對「雙峰 entry 類」欠擬合時兩者出現 gap
        # ＝估計器 artifact 而非 sign 資訊。此列供 B3 塌縮判準的歸因。
        proba3 = hgb_proba(Xf["train"][::stride], y3["train"][::stride],
                           Xf["valid"], 3)
        yb = (y3["valid"] != 1).astype(np.int8)
        sc_d = proba3[:, 0] + proba3[:, 2]
        auc_d = ovr_auc(yb, sc_d, 1)
        nulls_d = np.array([ovr_auc(yb, np.roll(sc_d, o), 1)
                            for o in null_offsets(len(yb))])
        dir_mean = float(np.nanmean([b1a["auc_p1"], b1a["auc_m1"]]))
        row_d = dict(arm=arm, cell="B3_blind_derived",
                     n_tr=len(y3["train"][::stride]), n_va=len(yb),
                     auc=round(auc_d, 4),
                     null_p95=round(float(np.percentile(nulls_d, 95)), 4),
                     p=round(p_value(auc_d, nulls_d), 4),
                     d_blind_vs_dir=round(auc_d - dir_mean, 4),
                     d_vs_binary_blind=round(auc_d - b3["auc"], 4))
        if insuff:
            row_d["note"] = "insufficient_flat"
        rows.append(row_d)
        print(f"  [B3d] {arm}: derived-blind {auc_d:.4f} "
              f"(Δ vs dir-mean {row_d['d_blind_vs_dir']:+.4f}, "
              f"Δ vs binary-blind {row_d['d_vs_binary_blind']:+.4f})",
              flush=True)
        flush()

        # ctrl good/bad（mfe 淨損益口徑）
        c = ctrl_mfe(arm, col, cache, seg, enc, trigs, stride, S, vol_idx,
                     w_cap)
        if c["n_va"] < MIN_FLAT_VA or min(c["n_va_pos"],
                                          c["n_va_neg"]) < MIN_CLASS_VA:
            c["note"] = "insufficient_pretrig"
        rows.append(c)
        flush()

        # B1b exit（主讀數＋分層＋分解）
        rows += exit_cell_rows(arm, cache, seg, enc, vol_idx, stride, w_cap)
        flush()

    print(f"[write] {out_cells} / {out_rl} "
          f"({len(rows)} rows, {time.time() - t_all:.0f}s)")


if __name__ == "__main__":
    main()
