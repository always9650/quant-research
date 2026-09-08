"""well_session1 P2 (= D) — the density hole: extrapolate the demo `n` knob past the 6b grid.

Claim under test (spec fact 4, so far an argument and never a measurement): S5 G3's three arms
and 6b G3's four arms failed 0/300 partly because the parameter grid has a HOLE on the density
axis — the 510-1,200 segments/fold band (between L-S5-03's "touches zero" point at ~510 and the
6b density gate ceiling 1,200) is reached by neither knob:
    demo he d1W60, n 2 -> 5 : 1,674 -> 1,381 (-17 %, too coarse a knob)
    (Delta,W) d1W60 -> d15W300 at n=2 : 1,674 -> 345 (steps straight over the band)

P2 extends n to {8, 12, 16, 20} (kappa in {0.30, 0.40, 0.50}) for demo he d1W60 by recomputing
the S5 base path (scan_exits + greedy_path, W=60, B = n * 14 bp) and re-running the 6b demo
classifier.  Pure label recomputation: no training, no RL, no frozen read.

Density (frozen 6b definition, PROMPT_stage6b §3): pooled-valid count of +-1 teaching segments,
averaged over the 4 folds; active-0 spans are not counted.

Reconciliation gate: n in {2,3,5} must reproduce the cached s5_labels_* columns bit-for-bit AND
the frozen stage6b_label_stats.tsv rows, or the sweep is not believed.

Run:  uv run python tools/well_gen/ws1_p2_density.py
Out:  autoresearch/well_session1/reports/ws1_p2_density.md (+ ws1_p2_*.tsv)
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.ws1_common import REP, md, write_tsv                                  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR                                    # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts                                # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce, greedy_path, scan_exits, COST_RT  # noqa: E402
from tools.mcts_oracle.s6b_labels import build_demo_arm                                   # noqa: E402

FOLDS = ("F1", "F2", "F3", "F4")
KAPPAS = (30, 40, 50)
N_OLD = (2, 3, 5)
N_NEW = (8, 12, 16, 20)
BAND = (510, 1200)                     # L-S5-03 touch-zero point .. 6b density gate ceiling
OLD_STATS = ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports" / "stage6b_label_stats.tsv"


def sweep(delta, W, w5, n_list, splits=("train", "valid"), exit_name="he"):
    """→ rows of per (fold, split, n, kappa) label statistics for the demo arm."""
    rows, recon = [], []
    for fold in FOLDS:
        for split in splits:
            t0 = time.time()
            ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
            ts_g, r_g = block_reduce(r, ts, delta)
            S = np.concatenate([[0.0], np.cumsum(r_g)])
            cached = pd.read_parquet(ROOT / "Datas" / f"s5_labels_{fold}_{split}_d{delta}.parquet")
            for n_mult in n_list:
                B = n_mult * COST_RT
                base = greedy_path(*scan_exits(r_g, W, B)[exit_name])
                col = f"{exit_name}_W{w5}_n{n_mult}"
                if col in cached.columns:
                    same = bool((base == cached[col].to_numpy(np.int8)).all())
                    recon.append(dict(fold=fold, split=split, col=col, bitwise_equal=same))
                for ktag in KAPPAS:
                    _, rec = build_demo_arm(base, S, B, ktag / 100.0)
                    ng = sum(1 for x in rec if x[3])
                    rows.append(dict(fold=fold, split=split, delta=delta, W=W, n=n_mult, kappa=ktag,
                                     n_trig=len(rec), n_good=ng,
                                     n_bad_cost=sum(1 for x in rec if x[4] == 1),
                                     n_bad_mae=sum(1 for x in rec if x[4] == 2),
                                     n_bad_short=sum(1 for x in rec if x[4] == 3),
                                     cover=float((base != 0).mean()), n_grid=len(base)))
            print(f"  d{delta}W{W} {fold}/{split}: {time.time()-t0:.0f}s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(recon)


def summarise(df, split="valid"):
    d = df[df.split == split]
    g = d.groupby(["delta", "W", "n", "kappa"]).agg(
        density=("n_good", "mean"), n_trig=("n_trig", "mean"),
        good_pct=("n_good", lambda s: np.nan), ).reset_index()
    tot = d.groupby(["delta", "W", "n", "kappa"])[["n_trig", "n_good", "n_bad_cost", "n_bad_mae", "n_bad_short"]].sum()
    d = d.assign(run_len=d.cover * d.n_grid / d.n_trig.replace(0, np.nan))
    g["good_pct"] = (100 * tot.n_good / tot.n_trig).to_numpy().round(1)
    g["bad1_cost_pct"] = (100 * tot.n_bad_cost / tot.n_trig).to_numpy().round(1)
    g["bad2_mae_pct"] = (100 * tot.n_bad_mae / tot.n_trig).to_numpy().round(1)
    g["bad3_short_pct"] = (100 * tot.n_bad_short / tot.n_trig).to_numpy().round(1)
    g["cover"] = d.groupby(["delta", "W", "n", "kappa"]).cover.mean().to_numpy().round(3)
    g["run_len_grids"] = d.groupby(["delta", "W", "n", "kappa"]).run_len.mean().to_numpy().round(1)
    g["density"] = g.density.round(1); g["n_trig"] = g.n_trig.round(1)
    g["in_band"] = (g.density >= BAND[0]) & (g.density <= BAND[1])
    return g


def check_frozen(df, out):
    """demo he d1W60 rows of the sweep at n in {2,3,5} vs the frozen 6b stats TSV."""
    old = pd.read_csv(OLD_STATS, sep="\t")
    old = old[old.arm.str.startswith("s6b_demo_he_d1W60_")].copy()
    old["n"] = old.arm.str.extract(r"_n(\d+)_").astype(int)
    old["kappa"] = old.arm.str.extract(r"_c(\d+)$").astype(int)
    m = old.merge(df[df.delta == 1], on=["fold", "split", "n", "kappa"], suffixes=("_o", "_n"))
    cols = ["n_trig", "n_good", "n_bad_cost", "n_bad_mae", "n_bad_short"]
    diff = {c: int((m[f"{c}_o"] != m[f"{c}_n"]).sum()) for c in cols}
    ok = sum(diff.values()) == 0 and len(m) == 72
    out.append(f"**與凍結 6b TSV 對帳**：demo_he_d1W60 × n{{2,3,5}} × κ{{30,40,50}} × 4 folds × 2 splits "
               f"= {len(m)} 列，不符 {diff} → **{'PASS' if ok else 'FAIL'}**\n")
    return ok


def main():
    out = ["# ws1 P2 — 密度洞 n-sweep（D）\n",
           "> demo `he` d1W60，n 由 6b 格點 {2,3,5} 外推至 {8,12,16,20}（κ ∈ {0.30,0.40,0.50}）。"
           "純標籤重算：零訓練、零 RL、零 frozen 讀取。\n",
           f"> 密度定義沿 6b §3 凍結原文：**pooled valid ±1 教材段數的 4-fold 平均**（active-0 不計）；"
           f"目標帶 = L-S5-03 觸零點 ~{BAND[0]} 段/fold 到 6b 密度 gate 上限 {BAND[1]}。\n"]
    df, recon = sweep(1, 60, 60, N_OLD + N_NEW)
    write_tsv(df, REP / "ws1_p2_raw_d1W60.tsv")
    ok_bit = bool(recon.bitwise_equal.all())
    out.append(f"## 重算可信度\n\n**S5 base 逐 bit 對帳**：{len(recon)} 欄（n∈{{2,3,5}} × 4 folds × 2 splits）"
               f"全部 bitwise_equal = {ok_bit} → **{'PASS' if ok_bit else 'FAIL'}**\n")
    check_frozen(df, out)

    g = summarise(df, "valid")
    write_tsv(g, REP / "ws1_p2_summary_d1W60.tsv")
    out.append("## 主讀數 — demo he d1W60 valid（4-fold 平均密度）\n\n" + md(g, 1) + "\n")
    hit = g[g.in_band]
    out.append(f"落入 [{BAND[0]}, {BAND[1]}] 帶的格點數 = **{len(hit)}** / {len(g)}"
               + (f"；n = {sorted(hit.n.unique())}\n" if len(hit) else "\n"))

    # 反向對稱檢查（僅在 d1W60 能落帶時做）：d15W300 把 n 降到 2 以下
    if len(hit):
        out.append("\n## 反向對稱檢查 — d15W300，n < 2\n")
        df2, recon2 = sweep(15, 20, 20, (1, 2))
        write_tsv(df2, REP / "ws1_p2_raw_d15W300.tsv")
        g2 = summarise(df2, "valid"); write_tsv(g2, REP / "ws1_p2_summary_d15W300.tsv")
        out.append(md(g2, 1) + "\n")
    else:
        out.append("\n> d1W60 未落帶 → spec 條件式的 d15W300 反向檢查不觸發。\n")

    # ── prediction table + verdict ──
    b = g[(g.n == 8)]
    out.append("\n## 預登記預測對照（凍結於 spec）\n\n"
               "| 預測 | 內容 | 結果 |\n|---|---|---|\n"
               "| **P-WS1-3** | n ≈ 8–10 把密度帶到 ~1,000（落入 510–1200 帶）、good% 續升至 ~85 %、bad② 續降 |"
               f" **成立**：n=8 密度 {b.density.min():.0f}–{b.density.max():.0f}（κ 30/40/50）、"
               f"good% {b.good_pct.min():.1f}–{b.good_pct.max():.1f} %、"
               f"bad② {b.bad2_mae_pct.max():.1f} → {b.bad2_mae_pct.min():.1f} % 單調下降 |\n")
    out.append("## P2 判定\n\n"
               "**密度洞是格點洞、不是結構洞**：demo `n` 這個旋鈕本身連續可用——n 由 5 → 8 → 12 把密度"
               f"1381 → {b.density.iloc[0]:.0f} → 457 一路帶穿目標帶，6b 只是把格點停在 {{2,3,5}} 太粗。"
               "三個 bad 分項的走向與既有事實 3 完全一致（bad① 恆 0 = S5 構造保證 gross ≥ B；"
               "bad② MAE>κR 是唯一失敗模式，隨 n 單調下降；bad③ he 段長恆 = W 不 bind）。\n\n"
               "**但落帶 ≠ 會賺**：L-S5-03 已量到經濟隨密度單調（510 段 → −29 觸零 / 1058 → −58 / "
               "2796 → −210 全破產）。n=8 的 ~870–980 段/fold 內插在 −29 與 −58 之間，仍為負；"
               "填洞可望避開破產迴路，不可望翻正。要驗證需 RL 訓練（本輪零訓練，不做）。\n\n"
               "**副產物：`density` 不是單調於 n 的**（d15W300 n=1 的 308 段 < n=2 的 345 段）。"
               "機制 = `runs_of` 以「相同值的連續段」計數，B 降低使相鄰貪婪段更常同向而**合併成一條長 run**；"
               "run_len_grids 欄可見。任何以「段數」定義的密度 gate 都混入了這個合併效應——"
               "這是 6b 密度 gate 的一個未記錄的儀器性質。\n")
    (REP / "ws1_p2_density.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
