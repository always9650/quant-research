#!/usr/bin/env python
"""Stage 6b §1–§2 — 混合臂教材標籤生成器（144 臂）＋可執行參考變體（18）。

spec：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_stage6b.md（預註冊 27c660b）。

進場源 4：donch / zz / engulf（s6_ta_scanner canonical entries，次 1min bar 執行；
d15 座標 snap 至 exec bar 之後首個 block 邊界）＋ demo（S5 base 標籤貪婪段，
future-defined；壞觸發 span = 原 S5 段 span，保持 S5 claim 結構）。

出場族：he（e = s+W，R = v·(S[e]−S[s])）／mfe（e = 窗內 v·D 極值首現，
R = 極值幅度，future_exit=true）。(Δ,W) 凍結：d1W60（60 bars）、
d15W300（20 blocks）。三條解耦條件：
  ① R ≥ B = n×c_rt（未來驗證，future_gate）
  ② MAE = max(0, −min v·D) ≤ κ×R（自進場錨潔淨度）
  ③ e − s ≥ L_min = 2×j_max+1 = 9 決策格
全過 → span 標 v；任一違反 → span 標 3（active-0 壞觸發積極教 0；
規則源壞觸發 span = [s, s+W)）。貪婪無重疊；尾端 s+W > n 觸發丟棄。

可執行參考變體（成本閘 (a)，報告層）：規則源觸發過可觀測 ATR 閘
（ATR15[k]/C15[k] × √(W_min/15) ≥ n×c_rt，backward-only）→ 持 W 決策格；
d15 路徑展開回 1min grid（additive 會計等價）。

輸出：
  Datas/s6b_labels_{fold}_{split}_d{Δ}.parquet — ts + 72 臂欄
    int8 ∈ {−1, 0, +1, 3=active-0}；欄名 {src}_{exit}_n{n}_c{tag}
  Datas/s6b_trigs_{fold}_{split}_d{Δ}.parquet — 觸發表
    (col, s, e, v, good, vio)；vio ∈ {0, 1=cost, 2=mae, 3=short}
  Datas/s6b_exec_{fold}_{split}.parquet — ts + 18 可執行變體欄（1min grid）
  reports/stage6b_label_stats.tsv — 構造統計

**ext 模式（well_cap1 I0-b 預註冊，flag-gated）**：給 `--n-list` 即進 ext 模式——
base 改讀 `Datas/s5_labels_ext_*`，輸出改寫 `s6b_labels_ext_* / s6b_trigs_ext_* /
s6b_exec_ext_*` 與 `reports/stage6b_label_stats_ext.tsv`；預設值不動、
**既有 cache 與凍結 stats TSV 永不覆蓋**。`--deltas` 限定決策格（預設仍 1 15）。

執行（repo root）：
  uv run python tools/mcts_oracle/s6b_labels.py --folds F1 F2 F3 F4
  （κ 擴充波：--kappas 30 40 50 60 70 全量重物化）
  uv run python tools/mcts_oracle/s6b_labels.py --n-list 2 3 5 8 --deltas 1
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
from tools.mcts_oracle.s5_costmult_labels import block_reduce, COST_RT  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import runs_of  # noqa: E402
from tools.mcts_oracle.s6_ta_scanner import (  # noqa: E402
    BASE_PARAMS, TF_MIN, card_scan, load_ohlc_aligned, tf_resample, wilder_atr)

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
FOLDS = ("F1", "F2", "F3", "F4")
SPLITS = ("train", "valid")

RULE_SOURCES = {          # src → (card, variant)；全部 15min TF（S6 普查定案）
    "donch": ("donch", "N20"),
    "zz": ("zz", "kz3"),
    "engulf": ("kline", "engulf"),
}
RULE_TF = "15min"
N_LIST = (2, 3, 5)
KAPPA_MAIN = (30, 40, 50)           # 整數 tag；κ = tag/100
L_MIN = 9                           # = 2×j_max+1，j_max=4（決策格）
# (Δ → (W grids, wall-clock 名, S5 base 欄 W tag))
DW = {1: (60, "d1W60", "W60"), 15: (20, "d15W300", "W20")}
EXITS = ("he", "mfe")
ACT0 = np.int8(3)


# ── 構造核心 ─────────────────────────────────────────────────────────────────

def eval_trigger(S, s, v, W, mfe: bool):
    """回傳 (R, e, mae)。vD_u = v·(S[u]−S[s])，u ∈ (s, s+W]。"""
    vD = v * (S[s + 1:s + W + 1] - S[s])
    if mfe:
        j = int(np.argmax(vD))                 # 首現極值
        R, e = float(vD[j]), s + 1 + j
    else:
        R, e = float(vD[-1]), s + W
    mae = max(0.0, -float(vD[:e - s].min()))
    return R, e, mae


def classify(R, e, s, mae, B, kappa, mae_ref: str = "R"):
    """三條解耦條件依序：①成本 ②潔淨度 ③持單下限。0=good。

    `mae_ref`（label_hygiene1 P2 預註冊，flag-gated，**預設 "R" ＝ 凍結行為**）：
      "R" → ② MAE ≤ κ·R（比例容忍；分母隨段幅度 R 變動 ⇒ n↑ 使容錯帶變寬）
      "B" → ② MAE ≤ κ'·B（絕對容忍；分母 = 成本障礙 B，與段幅度解耦）
    """
    if R < B - 1e-12:
        return 1
    ref = R if mae_ref == "R" else B
    if mae > kappa * ref + 1e-12:
        return 2
    if e - s < L_MIN:
        return 3
    return 0


def build_rule_arm(trigs, S, n_grid, W, B, kappa, mfe: bool):
    """規則源：貪婪無重疊；壞觸發 span=[s,s+W)。回傳 (labels, recs)。"""
    out = np.zeros(n_grid, dtype=np.int8)
    recs = []
    claim = 0
    for s, v in trigs:
        if s < claim:
            continue                            # 已 claim span 內 → 跳過
        if s + W > n_grid:
            continue                            # 尾端丟棄
        R, e, mae = eval_trigger(S, s, v, W, mfe)
        vio = classify(R, e, s, mae, B, kappa)
        if vio == 0:
            out[s:e] = v
            claim = e
            recs.append((s, e, v, True, 0))
        else:
            out[s:s + W] = ACT0
            claim = s + W
            recs.append((s, s + W, v, False, vio))
    return out, recs


def build_demo_arm(base, S, B, kappa):
    """demo 錨：S5 base 段重分類（span 沿原段，保持 S5 claim 結構）。"""
    out = np.zeros(len(base), dtype=np.int8)
    recs = []
    for s, e, v in runs_of(base.astype(float)):
        vD = v * (S[s + 1:e + 1] - S[s])
        R = float(vD[-1])                       # he: D_W；mfe: 極值（S5 出場即極值）
        mae = max(0.0, -float(vD.min()))
        vio = classify(R, e, s, mae, B, kappa)
        if vio == 0:
            out[s:e] = np.int8(v)
            recs.append((s, e, int(v), True, 0))
        else:
            out[s:e] = ACT0
            recs.append((s, e, int(v), False, vio))
    return out, recs


def build_exec(trigs, gate_ok, n_grid, W):
    """可執行參考變體：ATR 閘 → 持 W 決策格，貪婪無重疊。"""
    out = np.zeros(n_grid, dtype=np.int8)
    claim = 0
    for (s, v), g in zip(trigs, gate_ok):
        if s < claim or not g or s + W > n_grid:
            continue
        out[s:s + W] = v
        claim = s + W
    return out


# ── 進場源抽取 ───────────────────────────────────────────────────────────────

def rule_entries(ts, r):
    """回傳 {src: (exec_1min_idx, dir, atr_rel)}（canonical entries，
    次 1min bar 執行；atr_rel = 觸發 TF bar 之 ATR15/C15，backward-only）。"""
    o, h, l, c = load_ohlc_aligned(ts, np.full(len(ts), np.nan))
    O, H, L, C, cidx = tf_resample(ts, o, h, l, c, TF_MIN[RULE_TF])
    atr = wilder_atr(H, L, C)
    n = len(ts)
    out = {}
    for src, (card, variant) in RULE_SOURCES.items():
        _, entries = card_scan(card, variant, O, H, L, C, atr, BASE_PARAMS)
        e0s, dirs, atr_rel = [], [], []
        for k, d in entries:
            e0 = cidx[k] + 1
            if e0 >= n or not np.isfinite(atr[k]):
                continue
            e0s.append(e0)
            dirs.append(int(d))
            atr_rel.append(float(atr[k] / C[k]))
        out[src] = (np.asarray(e0s, dtype=np.int64), np.asarray(dirs, np.int8),
                    np.asarray(atr_rel))
    return out


def snap_grid(e0s, delta: int):
    """1min exec bar → 決策格索引（d1 恆等；d15 ceil 至下一 block 邊界）。"""
    if delta == 1:
        return e0s
    return -(-e0s // delta)


# ── 主流程 ───────────────────────────────────────────────────────────────────

def build(fold, split, kappas, stats, n_list=N_LIST, deltas=(1, 15), ext=False):
    tag = "_ext" if ext else ""
    ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
    n1 = len(ts)
    entries = rule_entries(ts, r)
    exec_cols = {}

    for delta, (W, dw_name, w5) in DW.items():
        if delta not in deltas:
            continue
        t0 = time.time()
        ts_g, r_g = block_reduce(r, ts, delta)
        n_grid = len(ts_g)
        S = np.concatenate([[0.0], np.cumsum(r_g)])
        base = pd.read_parquet(
            REPO_ROOT / "Datas"
            / f"s5_labels{tag}_{fold}_{split}_d{delta}.parquet")
        assert len(base) == len(ts_g) and \
            (pd.to_datetime(base["ts"]).to_numpy() == ts_g).all(), \
            f"s5_labels d{delta} ts 不對齊"

        cols, trig_rows = {"ts": ts_g}, []
        for src in list(RULE_SOURCES) + ["demo"]:
            if src != "demo":
                e0s, dirs, atr_rel = entries[src]
                sg = snap_grid(e0s, delta)
                keep = sg < n_grid
                trigs = list(zip(sg[keep].tolist(), dirs[keep].tolist()))
                # 同格去重（d15 snap 可撞格）：保留首個
                seen, trigs_u = set(), []
                for s, v in trigs:
                    if s not in seen:
                        seen.add(s)
                        trigs_u.append((s, v))
                trigs = trigs_u
            for exit_name in EXITS:
                mfe = exit_name == "mfe"
                for n_mult in n_list:
                    B = n_mult * COST_RT
                    if src != "demo":
                        # 可執行參考變體（僅 he 型持 W；per src×ΔW×n，κ 無關）
                        if not mfe:
                            gate = (entries[src][2][keep]
                                    * np.sqrt(W * delta / 15.0)
                                    >= B - 1e-15)
                            # gate 與去重後 trigs 對齊：以格索引 map（保留首個）
                            g_map = {}
                            for s_i, g_i in zip(sg[keep].tolist(),
                                                gate.tolist()):
                                g_map.setdefault(s_i, g_i)
                            g_ok = [g_map[s] for s, _ in trigs]
                            ex = build_exec(trigs, g_ok, n_grid, W)
                            if delta > 1:
                                ex = np.repeat(ex, delta)[:n1]
                            exec_cols[f"x_{src}_{dw_name}_n{n_mult}"] = ex
                    for ktag in kappas:
                        kappa = ktag / 100.0
                        col = f"{src}_{exit_name}_n{n_mult}_c{ktag}"
                        if src == "demo":
                            b = base[f"{exit_name}_{w5}_n{n_mult}"].to_numpy(
                                np.int8)
                            lab, recs = build_demo_arm(b, S, B, kappa)
                        else:
                            lab, recs = build_rule_arm(
                                trigs, S, n_grid, W, B, kappa, mfe)
                        cols[col] = lab
                        for s, e, v, good, vio in recs:
                            trig_rows.append((col, s, e, v, good, vio))
                        n_good = sum(1 for x in recs if x[3])
                        stats.append(dict(
                            fold=fold, split=split, delta=delta,
                            arm=f"s6b_{src}_{exit_name}_{dw_name}"
                                f"_n{n_mult}_c{ktag}",
                            n_trig=len(recs), n_good=n_good,
                            n_bad_cost=sum(1 for x in recs if x[4] == 1),
                            n_bad_mae=sum(1 for x in recs if x[4] == 2),
                            n_bad_short=sum(1 for x in recs if x[4] == 3),
                        ))
        df = pd.DataFrame(cols)
        df.to_parquet(REPO_ROOT / "Datas"
                      / f"s6b_labels{tag}_{fold}_{split}_d{delta}.parquet",
                      index=False)
        pd.DataFrame(trig_rows,
                     columns=["col", "s", "e", "v", "good", "vio"]).to_parquet(
            REPO_ROOT / "Datas"
            / f"s6b_trigs{tag}_{fold}_{split}_d{delta}.parquet", index=False)
        print(f"  {fold}/{split} d{delta}: {n_grid} grids × "
              f"{len(cols) - 1} arms ({time.time() - t0:.0f}s)", flush=True)

    dfx = pd.DataFrame({"ts": ts, **exec_cols})
    dfx.to_parquet(REPO_ROOT / "Datas"
                   / f"s6b_exec{tag}_{fold}_{split}.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=list(FOLDS))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--kappas", nargs="+", type=int, default=list(KAPPA_MAIN))
    ap.add_argument("--n-list", nargs="+", type=int, default=None,
                    help="覆寫 n 網格；一旦給定即進 ext 模式（讀 s5_labels_ext_*、"
                         "輸出 s6b_*_ext_*，既有 cache 與凍結 stats 不覆蓋）")
    ap.add_argument("--deltas", nargs="+", type=int, default=[1, 15],
                    choices=[1, 15])
    args = ap.parse_args()
    ext = args.n_list is not None
    n_list = tuple(args.n_list) if ext else N_LIST
    stats = []
    for fold in args.folds:
        for split in args.splits:
            build(fold, split, args.kappas, stats, n_list,
                  tuple(args.deltas), ext)
    REPORTS.mkdir(parents=True, exist_ok=True)
    name = "stage6b_label_stats_ext.tsv" if ext else "stage6b_label_stats.tsv"
    pd.DataFrame(stats).to_csv(REPORTS / name, sep="\t", index=False)
    print(f"done: stats {len(stats)} rows → {name}")


if __name__ == "__main__":
    main()
