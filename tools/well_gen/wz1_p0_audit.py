"""well_cap1 P0 — Track I label reconciliation gate + construction asserts (+ Track R check).

spec: autoresearch/well_cap1/PROMPT_well_cap1.md, I0-b.  **Hard gate: if any check FAILs,
training must not start.**  Zero training, zero frozen read (F3 valid ends 2021-07-01).

Checks
  A  s5_labels_ext_* vs the frozen s5_labels_* cache: every overlapping column
     ({ft,mfe,he} x W{60,300} x n{2,3,5}) bit-for-bit, 4 folds x 2 splits.
  B  s6b_labels_ext_* vs s6b_labels_*: every overlapping arm column
     ({donch,zz,engulf,demo} x {he,mfe} x n{2,3,5} x kappa{30,40,50}) bit-for-bit, d1.
  C  reports/stage6b_label_stats_ext.tsv vs the frozen stage6b_label_stats.tsv:
     the d1 x n{2,3,5} x kappa{30,40,50} rows, all five count columns bit-for-bit.
  D  construction asserts on the NEW arm demo_he_n8_c40 (PROMPT_stage6b §2, frozen):
     every good segment has R >= B - 1e-9, MAE <= kappa*R + 1e-12, len >= L_MIN = 9.
  E  density readout of demo_he_n8_c40 (6b §3 definition: pooled-valid count of +-1 teaching
     segments, 4-fold mean) vs the ws1 P2 number 940.0.
  F  Track R: the 2026-09-09 user decision text is present in all three places.

Run:  uv run python tools/well_gen/wz1_p0_audit.py
Out:  autoresearch/well_cap1/reports/wc1x_p0_audit.md (+ wc1x_p0_*.tsv)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.wz1_common import REP, md, write_tsv                                  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR                                    # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts                                # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce, COST_RT                    # noqa: E402
from tools.mcts_oracle.s6b_labels import L_MIN                                            # noqa: E402

DATAS = ROOT / "Datas"
MO = ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle"
FOLDS = ("F1", "F2", "F3", "F4")
SPLITS = ("train", "valid")
ARM = "demo_he_n8_c40"
N_NEW, KAPPA_NEW = 8, 0.40
WS1_P2_DENSITY = 940.0            # ws1 P2 4-fold mean valid density at n=8, kappa=0.40


def check_a(out):
    rows = []
    for fold in FOLDS:
        for split in SPLITS:
            old = pd.read_parquet(DATAS / f"s5_labels_{fold}_{split}_d1.parquet")
            new = pd.read_parquet(DATAS / f"s5_labels_ext_{fold}_{split}_d1.parquet")
            shared = [c for c in old.columns if c in new.columns and c != "ts"]
            ts_ok = bool((old.ts.to_numpy() == new.ts.to_numpy()).all())
            bad = [c for c in shared
                   if not (old[c].to_numpy() == new[c].to_numpy()).all()]
            rows.append(dict(fold=fold, split=split, n_shared_cols=len(shared),
                             ts_equal=ts_ok, n_mismatch=len(bad)))
    df = pd.DataFrame(rows); write_tsv(df, REP / "wc1x_p0_recon_s5.tsv")
    ok = bool(df.ts_equal.all() and (df.n_mismatch == 0).all())
    out.append(f"## A — s5_labels_ext vs 凍結 s5_labels（逐 bit）\n\n"
               f"{len(df)} 個 (fold, split)、每個 {int(df.n_shared_cols.iloc[0])} 個重疊欄"
               f"（{{ft,mfe,he}} × W{{60,300}} × n{{2,3,5}}）；ts 全對齊 = {bool(df.ts_equal.all())}、"
               f"不符欄位數合計 = {int(df.n_mismatch.sum())} → **{'PASS' if ok else 'FAIL'}**\n")
    return ok


def check_b(out):
    rows = []
    for fold in FOLDS:
        for split in SPLITS:
            old = pd.read_parquet(DATAS / f"s6b_labels_{fold}_{split}_d1.parquet")
            new = pd.read_parquet(DATAS / f"s6b_labels_ext_{fold}_{split}_d1.parquet")
            shared = [c for c in old.columns if c in new.columns and c != "ts"]
            ts_ok = bool((old.ts.to_numpy() == new.ts.to_numpy()).all())
            bad = [c for c in shared
                   if not (old[c].to_numpy() == new[c].to_numpy()).all()]
            rows.append(dict(fold=fold, split=split, n_shared_cols=len(shared),
                             ts_equal=ts_ok, n_mismatch=len(bad),
                             mismatch=",".join(bad[:5])))
    df = pd.DataFrame(rows); write_tsv(df, REP / "wc1x_p0_recon_s6b.tsv")
    ok = bool(df.ts_equal.all() and (df.n_mismatch == 0).all())
    out.append(f"## B — s6b_labels_ext vs 凍結 s6b_labels（逐 bit）\n\n"
               f"{len(df)} 個 (fold, split)、每個 {int(df.n_shared_cols.iloc[0])} 個重疊臂欄"
               f"（4 src × 2 exit × n{{2,3,5}} × κ{{30,40,50}}）；ts 全對齊 = "
               f"{bool(df.ts_equal.all())}、不符欄位數合計 = {int(df.n_mismatch.sum())} → "
               f"**{'PASS' if ok else 'FAIL'}**\n")
    return ok


def check_c(out):
    cols = ["n_trig", "n_good", "n_bad_cost", "n_bad_mae", "n_bad_short"]
    old = pd.read_csv(MO / "reports" / "stage6b_label_stats.tsv", sep="\t")
    new = pd.read_csv(MO / "reports" / "stage6b_label_stats_ext.tsv", sep="\t")
    old = old[old.delta == 1]
    key = ["fold", "split", "delta", "arm"]
    m = old.merge(new, on=key, suffixes=("_o", "_n"))
    diff = {c: int((m[f"{c}_o"] != m[f"{c}_n"]).sum()) for c in cols}
    ok = sum(diff.values()) == 0 and len(m) == len(old)
    write_tsv(m, REP / "wc1x_p0_recon_stats.tsv")
    out.append(f"## C — stage6b_label_stats_ext vs 凍結 TSV（d1 重疊列，逐 bit）\n\n"
               f"凍結 TSV d1 列數 {len(old)}、成功配對 {len(m)} 列（4 src × 2 exit × "
               f"n{{2,3,5}} × κ{{30,40,50}} × 4 folds × 2 splits）；五個計數欄不符 {diff} → "
               f"**{'PASS' if ok else 'FAIL'}**\n")
    return ok


def check_d(out):
    """§2 凍結構造條件：每個 good 段 R >= B-1e-9、MAE <= kappa*R+1e-12、len >= L_MIN。"""
    B = N_NEW * COST_RT
    rows = []
    for fold in FOLDS:
        for split in SPLITS:
            ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
            _, r_g = block_reduce(r, ts, 1)
            S = np.concatenate([[0.0], np.cumsum(r_g)])
            tg = pd.read_parquet(DATAS / f"s6b_trigs_ext_{fold}_{split}_d1.parquet")
            g = tg[(tg.col == ARM) & tg.good]
            v_r, v_m, v_l = 0, 0, 0
            r_min, slack_max = np.inf, -np.inf
            for s, e, v in zip(g.s.to_numpy(), g.e.to_numpy(), g.v.to_numpy()):
                vD = v * (S[s + 1:e + 1] - S[s])
                R = float(vD[-1]); mae = max(0.0, -float(vD.min()))
                v_r += R < B - 1e-9
                v_m += mae > KAPPA_NEW * R + 1e-12
                v_l += (e - s) < L_MIN
                r_min = min(r_min, R); slack_max = max(slack_max, mae - KAPPA_NEW * R)
            rows.append(dict(fold=fold, split=split, n_good=len(g), viol_R=int(v_r),
                             viol_MAE=int(v_m), viol_len=int(v_l),
                             R_min=float(r_min), B=float(B),
                             mae_minus_kR_max=float(slack_max),
                             len_min=int(g.e.sub(g.s).min()) if len(g) else -1))
    df = pd.DataFrame(rows); write_tsv(df, REP / "wc1x_p0_construct.tsv")
    ok = bool((df[["viol_R", "viol_MAE", "viol_len"]].to_numpy() == 0).all())
    out.append(f"## D — 新臂 `{ARM}` 構造 assert（§2 凍結，逐段）\n\n" + md(df, 6) + "\n\n"
               f"B = {B:.6f}（n=8 × 14 bp RT）；三條件違反段數合計 = "
               f"{int(df[['viol_R', 'viol_MAE', 'viol_len']].to_numpy().sum())} → "
               f"**{'PASS' if ok else 'FAIL'}**\n")
    return ok


def check_e(out):
    st = pd.read_csv(MO / "reports" / "stage6b_label_stats_ext.tsv", sep="\t")
    d = st[(st.arm == f"s6b_{ARM.replace('_n', '_d1W60_n')}") & (st.split == "valid")]
    if not len(d):
        d = st[st.arm.str.contains("demo_he_d1W60_n8_c40") & (st.split == "valid")]
    dens = float(d.n_good.mean())
    ok = abs(dens - WS1_P2_DENSITY) < 0.05
    out.append(f"## E — 密度讀數複現（6b §3 定義）\n\n"
               f"`{ARM}` pooled valid ±1 教材段數的 4-fold 平均 = **{dens:.1f}**，"
               f"ws1 P2 讀數 = {WS1_P2_DENSITY} → **{'PASS' if ok else 'FAIL'}**"
               f"（落入 [510, 1200] 帶 = {510 <= dens <= 1200}）\n")
    return ok


def check_f(out):
    key = "2026-09-09"
    targets = {
        "baseline.md §C L-WS1-01": (ROOT / "autoresearch" / "baseline.md", "R-WS1-01"),
        "well_session1/closure.md P5": (ROOT / "autoresearch" / "well_session1" / "closure.md", "R-WS1-01"),
        "MEMORY project_well_session1": (
            Path.home() / ".claude" / "projects" / "-Users-user-Documents-RLHF-Quant"
            / "memory" / "project_well_session1_exec_density.md", "R-WS1-01"),
    }
    rows = []
    for name, (p, tok) in targets.items():
        txt = p.read_text() if p.exists() else ""
        line = next((l for l in txt.splitlines() if tok in l and key in l), "")
        rows.append(dict(place=name, has_token=tok in txt, has_decision=bool(line),
                         says_not_entering=("不進入 live 監測" in line)))
    df = pd.DataFrame(rows); write_tsv(df, REP / "wc1x_p0_trackR.tsv")
    ok = bool(df.has_decision.all() and df.says_not_entering.all())
    out.append("## F — Track R 三處文字確認（已於 cc61fac 完成，本輪只確認不重做）\n\n"
               + md(df) + f"\n\n→ **{'PASS' if ok else 'FAIL'}**\n")
    return ok


def main():
    out = ["# wc1x P0 — Track I 標籤對帳 gate ＋構造 assert（＋Track R 確認）\n",
           "> spec `autoresearch/well_cap1/PROMPT_well_cap1.md` I0-b。**硬性 gate：任一 FAIL → "
           "停工修復，不得訓練。** 零訓練、零 frozen 讀取（F3 valid 止於 2021-07-01）。\n"]
    res = {"A": check_a(out), "B": check_b(out), "C": check_c(out),
           "D": check_d(out), "E": check_e(out), "F": check_f(out)}
    ok = all(res.values())
    out.append("## P0 判定\n\n"
               + " / ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in res.items())
               + f"\n\n→ **{'GATE PASS — Track I 可進訓練' if ok else 'GATE FAIL — 停工修復'}**\n")
    (REP / "wc1x_p0_audit.md").write_text("\n".join(out))
    print("\n".join(out))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
