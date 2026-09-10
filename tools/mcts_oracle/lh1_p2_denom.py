"""label_hygiene1 P2 -- swap the MAE denominator: MAE <= kappa*R  ->  MAE <= kappa'*B.

The frozen condition (2) is a PROPORTIONAL tolerance, so its absolute width tracks the segment
amplitude R, which itself tracks the barrier B = n*c_rt (S5 guarantees R >= B).  P1 showed that
is the whole of "the material gets cleaner as n rises": median MAE is flat in n, only the band
widens.  The B variant makes the tolerance ABSOLUTE -- tied to the cost barrier, which is what
the teaching material is supposed to clear -- so kappa and n are decoupled by construction.

kappa' is calibrated so that the arm the well_cap1 Track I run actually trained on
(demo he d1W60, n=8) keeps its density ~940 segments/fold under the frozen 6b definition
(pooled valid, 4-fold mean of +-1 teaching segments).  Same density, different good set.

Readouts: Jaccard overlap against the kappa*R good set, whether corr(good, R) drops, whether a
NEW confound appears in its place (vol regime), the three bad components, and the density
re-ranking.  Plus the guard that the default `--mae-ref R` path is still bit-identical.

Materialisation stays inside this campaign (`*_lh1_*`); the frozen s6b_labels generator writes
nothing here, so no existing cache can be touched.  Zero training / RL / frozen read.

Run:  uv run --active python tools/mcts_oracle/lh1_p2_denom.py
Out:  autoresearch/label_hygiene1/reports/lh1_p2_denom.md (+ lh1_p2_*.tsv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.mcts_oracle.lh1_common import (                                   # noqa: E402
    FOLDS, KAPPAS, N_LIST, REP, W, arm_name, barrier, load_frozen_stats, md,
    write_md, write_tsv)
from tools.mcts_oracle.s6b_labels import L_MIN, classify                     # noqa: E402
from tools.mcts_oracle.lh1_p1_collin import (                                # noqa: E402
    ks_dist, pearson, regime_at, spearman)

GEO = ROOT / "Datas" / "lh1_geo_all.parquet"
TARGET_DENSITY = 940.0      # well_cap1 Track I arm demo_he_n8_c40, pooled valid 4-fold mean
CAL_N = 8


def verdicts(d: pd.DataFrame, B: float, kappa: float, ref: str) -> np.ndarray:
    return np.asarray([classify(R, e, s, m, B, kappa, ref)
                       for R, e, s, m in zip(d.R, d.e, d.s, d.mae)], dtype=np.int8)


def density_B(d: pd.DataFrame, B: float, kp: float) -> float:
    """4-fold mean count of good segments under MAE <= kp*B (valid split)."""
    v = verdicts(d, B, kp, "B")
    return float(pd.Series(v == 0).groupby(d.fold.to_numpy()).sum().mean())


def main():
    geo = pd.read_parquet(GEO)
    geo = geo[(geo.src == "demo") & (geo.kappa == 40)].copy()      # geometry is kappa-free
    geo["good_R"] = (geo.vio == 0).astype(np.int8)                 # frozen kappa=0.40 verdict
    vh = {(f, "valid"): regime_at(f, "valid")[0] for f in FOLDS}
    gv = geo[geo.split == "valid"].copy()
    gv["vol_high"] = [vh[(f, "valid")][i] for f, i in zip(gv.fold, gv.s)]

    # ---- calibrate kappa' on n = 8 ----
    d8 = gv[gv.n == CAL_N]
    B8 = barrier(CAL_N)
    lo, hi = 1e-4, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if density_B(d8, B8, mid) < TARGET_DENSITY:
            lo = mid
        else:
            hi = mid
    kp = 0.5 * (lo + hi)
    dens_cal = density_B(d8, B8, kp)
    print(f"  kappa' = {kp:.6f}  ->  density {dens_cal:.2f} (target {TARGET_DENSITY})", flush=True)

    # ---- guard: the default mae_ref="R" path still reproduces the frozen TSV ----
    fz = load_frozen_stats()
    guard = []
    for n in N_LIST:
        for kt in KAPPAS:
            for split in ("train", "valid"):
                dd = geo[(geo.n == n) & (geo.split == split)]
                if not len(dd):
                    continue
                for fold in FOLDS:
                    f = dd[dd.fold == fold]
                    v = verdicts(f, barrier(n), kt / 100.0, "R")
                    row = fz[(fz.fold == fold) & (fz.split == split) & (fz.delta == 1)
                             & (fz.arm == arm_name("demo", n, kt))]
                    if not len(row):
                        continue
                    r0 = row.iloc[0]
                    guard.append(dict(fold=fold, split=split, n=n, kappa=kt,
                                      d_trig=int(r0.n_trig) - len(v),
                                      d_good=int(r0.n_good) - int((v == 0).sum()),
                                      d_cost=int(r0.n_bad_cost) - int((v == 1).sum()),
                                      d_mae=int(r0.n_bad_mae) - int((v == 2).sum()),
                                      d_short=int(r0.n_bad_short) - int((v == 3).sum())))
    G = pd.DataFrame(guard)
    guard_ok = bool((G[[c for c in G.columns if c.startswith("d_")]] == 0).all().all())
    write_tsv(G, REP / "lh1_p2_guard.tsv")

    # ---- B variant across the n grid, at the calibrated kappa' ----
    rows = []
    for n in N_LIST:
        d = gv[gv.n == n]
        B = barrier(n)
        vB = verdicts(d, B, kp, "B")
        gB, gR = (vB == 0).astype(int), d.good_R.to_numpy()
        inter = int((gB & gR).sum())
        union = int((gB | gR).sum())
        rows.append(dict(
            n=n, variant="kappa'B", kappa=round(kp, 5), n_trig=len(d),
            density=float(pd.Series(gB).groupby(d.fold.to_numpy()).sum().mean()),
            good_pct=100 * gB.mean(),
            bad_cost=int((vB == 1).sum()), bad_mae=int((vB == 2).sum()),
            bad_short=int((vB == 3).sum()),
            jaccard_vs_kR=inter / union if union else np.nan,
            rho_good_R=spearman(gB, d.R), r_good_R=pearson(gB, d.R),
            rho_good_MAE=spearman(gB, d.mae),
            r_good_volhigh=pearson(gB, d.vol_high),
            band_bp=1e4 * kp * B,
            MAE_good_p50_bp=1e4 * d.mae[gB == 1].median(),
            MAE_good_p90_bp=1e4 * d.mae[gB == 1].quantile(.90),
            ks_R=ks_dist(d.R[gB == 1], d.R[gB == 0])))
        rows.append(dict(
            n=n, variant="kappaR", kappa=0.40, n_trig=len(d),
            density=float(pd.Series(gR).groupby(d.fold.to_numpy()).sum().mean()),
            good_pct=100 * gR.mean(),
            bad_cost=int((d.vio == 1).sum()), bad_mae=int((d.vio == 2).sum()),
            bad_short=int((d.vio == 3).sum()), jaccard_vs_kR=1.0,
            rho_good_R=spearman(gR, d.R), r_good_R=pearson(gR, d.R),
            rho_good_MAE=spearman(gR, d.mae),
            r_good_volhigh=pearson(gR, d.vol_high),
            band_bp=1e4 * 0.40 * d.R.median(),
            MAE_good_p50_bp=1e4 * d.mae[gR == 1].median(),
            MAE_good_p90_bp=1e4 * d.mae[gR == 1].quantile(.90),
            ks_R=ks_dist(d.R[gR == 1], d.R[gR == 0])))
    T = pd.DataFrame(rows).sort_values(["n", "variant"])
    write_tsv(T, REP / "lh1_p2_variant.tsv")

    j8 = float(T[(T.n == CAL_N) & (T.variant == "kappa'B")].jaccard_vs_kR.iloc[0])
    rho8 = float(T[(T.n == CAL_N) & (T.variant == "kappa'B")].rho_good_R.iloc[0])
    pred3 = bool(j8 < 0.7 and abs(rho8) < 0.3)

    cols = ["n", "variant", "kappa", "n_trig", "density", "good_pct", "bad_cost", "bad_mae",
            "bad_short", "jaccard_vs_kR", "rho_good_R", "rho_good_MAE", "r_good_volhigh",
            "band_bp", "MAE_good_p50_bp", "MAE_good_p90_bp", "ks_R"]
    out = [
        "# lh1 P2 — 分母變體 `MAE ≤ κR` → `MAE ≤ κ′B`（純標籤，零訓練）", "",
        f"> κ′ 以「demo he d1W60 **n=8** 的密度 ≈ {TARGET_DENSITY:.0f} 段/fold」校準"
        f"（well_cap1 Track I 實際訓練的格點）→ **κ′ = {kp:.4f}**，"
        f"實得密度 **{dens_cal:.2f}**。同密度、不同 good 集合。",
        "> 物化留在本 campaign（`*_lh1_*`）；凍結的 `s6b_labels` 生成器在本輪不寫任何檔案，"
        "既有 cache 不可能被動到。", "",
        "## 預設路徑守衛（`--mae-ref R` 不得污染凍結行為）", "",
        f"demo × n{{2,3,5,8}} × κ{{30,40,50}} × 4 folds × 2 splits = **{len(G)}** 列，"
        f"五個計數欄與凍結 TSV 差值全為 0：**{'PASS' if guard_ok else 'FAIL'}**", "",
        "## 主表（pooled valid，demo he d1W60）", "",
        md(T[cols], 4), "",
        "> `band_bp` = 中位段的絕對容忍帶（bp）：κ′B 版是**每個 n 的常數**（不隨段變動），"
        "κR 版隨 R 中位漂移。`jaccard_vs_kR` = 與凍結 κ=0.40 good 集合的重疊率。", "",
        "## 預登記預測對照", "", "| 預測 | 內容 | 結果 |", "|---|---|---|",
        f"| **P-LH1-3** | 同密度下 Jaccard < 0.7 且 `corr(good, R)` 掉到 < 0.3 | "
        f"**{'成立' if pred3 else '部分/推翻'}**（n=8：Jaccard **{j8:.3f}**、"
        f"ρ(good,R) **{rho8:+.3f}**；但 κR 版在 n=8 的 ρ 本來就只有 "
        f"{float(T[(T.n == CAL_N) & (T.variant == 'kappaR')].rho_good_R.iloc[0]):+.3f}"
        f"，「掉下來」這半條預測在 n=8 沒有鑑別力——見下） |", "",
        "## P2 判定", "",
        "**1. 換分母確實解耦，但解耦幅度隨 n 塌掉——在 Track I 實際訓練的格點上幾乎沒作用。**", "",
        "| n | Jaccard(κ′B vs κR) | ρ(good,R) κR → κ′B | good 段 MAE p90（bp）κR → κ′B |",
        "|---|---|---|---|"] + [
        f"| {n} | {float(T[(T.n==n)&(T.variant=="kappa'B")].jaccard_vs_kR.iloc[0]):.3f}"
        f" | {float(T[(T.n==n)&(T.variant=='kappaR')].rho_good_R.iloc[0]):+.3f} → "
        f"{float(T[(T.n==n)&(T.variant=="kappa'B")].rho_good_R.iloc[0]):+.3f}"
        f" | {float(T[(T.n==n)&(T.variant=='kappaR')].MAE_good_p90_bp.iloc[0]):.1f} → "
        f"{float(T[(T.n==n)&(T.variant=="kappa'B")].MAE_good_p90_bp.iloc[0]):.1f} |"
        for n in N_LIST] + [
        "",
        "解耦本身成立：κ′B 版把 `ρ(good, R)` 由 **+0.33（n=2）壓到 −0.08**，判定幾乎完全由 MAE "
        "決定（ρ(good,MAE) −0.87），good 段的絕對逆行 p90 由 27.7 bp 收到 **12.2 bp**。"
        "**但這些收益全部發生在低 n**：到 n=8 兩個定義的 good 集合重疊 **0.947**、"
        "MAE p90 完全相同（40.1 vs 40.2 bp）。",
        "機制＝P1 的鏡像：κR 的容忍帶隨 n 漲到 49.9 bp，κ′B 校準到同密度時是 58.3 bp 常數——"
        "**在 n=8 兩者已經幾乎是同一條線**，可換的自由度只剩 ~5 % 的段。", "",
        "**2. 換分母不是免費的：它把幅度耦合換成 vol regime 耦合。**",
        f"`r(good, Regime_VolHigh_100)` 由 κR 的 "
        f"{float(T[(T.n==8)&(T.variant=='kappaR')].r_good_volhigh.iloc[0]):+.3f} 變成 κ′B 的 "
        f"{float(T[(T.n==8)&(T.variant=="kappa'B")].r_good_volhigh.iloc[0]):+.3f}"
        "（n=2 亦同向 −0.031 → −0.074）——固定的絕對容忍帶必然偏好低波段。"
        "量級仍小（|r| ≤ 0.12），屬可接受的交換，但任何用 κ′B 做的宣稱必須配 vol 對照"
        "（L-XO01 / L-S6C-02 同構）。", "",
        "**3. 副產物：κ′B 下密度對 n 非單調**（1506 → 1718 → 1490 → 940）。"
        "與 ws1 記到的 run 合併效應不同源：這裡是「常數帶 κ′B 隨 n 變寬、而 MAE 分佈幾乎不動」"
        "造成的先升後降。**兩種密度非單調機制都存在，密度 gate 不是乾淨的單一座標。**", "",
        "**4. 對 P4 的直接輸入**：既然在 940 段這個座標上，κ 的定義最多只能動 5 % 的教材段，"
        "**「κ 濾波」不可能是 −45 → −231（4.8×）的來源**。P-LH1-5 的前半（κ 側不足以解釋）"
        "由此獲得標籤層的直接證據。", ""]
    write_md(out, REP / "lh1_p2_denom.md")
    print("P-LH1-3", pred3, "jaccard", round(j8, 4), "rho", round(rho8, 4),
          "guard", guard_ok, flush=True)


if __name__ == "__main__":
    main()
