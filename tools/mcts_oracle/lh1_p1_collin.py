"""label_hygiene1 P1 -- (a) what the `good` label is collinear with, (d) how much of the tape
the active-0 span actually covers.  Main axis of the campaign.

(a) The kappa condition is MAE <= kappa*R, a PROPORTIONAL tolerance, so its band widens with
    the segment amplitude R.  ws1 P2 showed good% climbing 60 -> 90 % as n rises purely through
    that denominator.  If `good` is largely a restatement of "large R", then the 6b teaching set
    is not a cleanliness filter but an amplitude filter -- and "cleaner teaching material at
    high n" is a denominator artefact.  Measured per (src, n, kappa): point-biserial and rank
    correlations of good against R, MAE, MAE/R and the vol regime, plus the good/bad R quantiles
    and their KS distance.

(d) well_cap1 found the Track I loss channel to be EXPOSURE TIME, not turnover
    (corr(net, flat_share) +0.615 and corr(net, n_trades) +0.655 both positive).  Its label-layer
    counterpart is how the teaching tape splits into +-1 (teach a position), active-0 (teach
    an explicit flat at a bad trigger) and background 0.  Spans are greedy and non-overlapping,
    so the shares are exact sums of segment lengths.

Zero training / zero RL / zero frozen read.  Consumes Datas/lh1_geo_all.parquet (P0).

Run:  uv run --active python tools/mcts_oracle/lh1_p1_collin.py
Out:  autoresearch/label_hygiene1/reports/lh1_p1_collin.md (+ lh1_p1_*.tsv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.mcts_oracle.lh1_common import (                                   # noqa: E402
    FOLDS, KAPPAS, N_LIST, REP, SPLITS, SRCS, load_fold, md, write_md, write_tsv)
from tools.mcts_oracle.s6_ta_scanner import load_ohlc_aligned                # noqa: E402
from modules.processors.core.regime_features import compute_regime_metadata  # noqa: E402

GEO = ROOT / "Datas" / "lh1_geo_all.parquet"
REG_W = 100          # max(window_sizes) = the convention of regime_stratified_probe


# ─────────────────────────── helpers ───────────────────────────
def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    return pearson(pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy())


def ks_dist(x, y):
    """two-sample Kolmogorov-Smirnov statistic (no scipy dependency)."""
    x, y = np.sort(np.asarray(x, float)), np.sort(np.asarray(y, float))
    if len(x) == 0 or len(y) == 0:
        return np.nan
    allv = np.concatenate([x, y])
    cx = np.searchsorted(x, allv, "right") / len(x)
    cy = np.searchsorted(y, allv, "right") / len(y)
    return float(np.abs(cx - cy).max())


def regime_at(fold, split):
    """Regime metadata evaluated on the fold's decision grid (core/regime_features.py)."""
    ts, r, _ = load_fold(fold, split)
    o, h, l, c = load_ohlc_aligned(ts, np.full(len(ts), np.nan))
    reg = compute_regime_metadata(pd.DataFrame({"High": h, "Low": l, "Close": c}), [REG_W])
    return (reg[f"Regime_VolHigh_{REG_W}"].to_numpy(),
            reg[f"Regime_VolPct_{REG_W}"].to_numpy(), len(ts))


# ─────────────────────────── main ───────────────────────────
def main():
    geo = pd.read_parquet(GEO)
    geo["good"] = (geo.vio == 0).astype(np.int8)
    geo["span"] = geo.e - geo.s
    geo["mae_over_r"] = geo.mae / geo.R.where(geo.R.abs() > 1e-15)

    vh, vp, ngrid = {}, {}, {}
    for fold in FOLDS:
        for split in SPLITS:
            a, b, n = regime_at(fold, split)
            vh[(fold, split)], vp[(fold, split)], ngrid[(fold, split)] = a, b, n
            print(f"  regime {fold}/{split}: {n}", flush=True)
    geo["vol_high"] = [vh[(f, s)][i] for f, s, i in zip(geo.fold, geo.split, geo.s)]
    geo["vol_pct"] = [vp[(f, s)][i] for f, s, i in zip(geo.fold, geo.split, geo.s)]

    rows_a, rows_d = [], []
    for split in SPLITS:
        d0 = geo[geo.split == split]
        tot_bars = sum(ngrid[(f, split)] for f in FOLDS)
        for src in SRCS:
            for n in N_LIST:
                for k in KAPPAS:
                    d = d0[(d0.src == src) & (d0.n == n) & (d0.kappa == k)]
                    if not len(d):
                        continue
                    g, bad = d[d.good == 1], d[d.good == 0]
                    rows_a.append(dict(
                        split=split, src=src, n=n, kappa=k, n_trig=len(d),
                        good_pct=round(100 * d.good.mean(), 2),
                        r_R=pearson(d.good, d.R), rho_R=spearman(d.good, d.R),
                        r_MAE=pearson(d.good, d.mae), rho_MAE=spearman(d.good, d.mae),
                        r_MAEoverR=pearson(d.good, d.mae_over_r),
                        rho_MAEoverR=spearman(d.good, d.mae_over_r),
                        r_volhigh=pearson(d.good, d.vol_high),
                        rho_volpct=spearman(d.good, d.vol_pct),
                        R_good_p10=g.R.quantile(.10), R_good_p50=g.R.quantile(.50),
                        R_good_p90=g.R.quantile(.90),
                        R_bad_p10=bad.R.quantile(.10), R_bad_p50=bad.R.quantile(.50),
                        R_bad_p90=bad.R.quantile(.90),
                        ks_R=ks_dist(g.R, bad.R), ks_MAE=ks_dist(g.mae, bad.mae),
                        R_ratio_med=(g.R.median() / bad.R.median()
                                     if len(bad) and bad.R.median() > 0 else np.nan)))
                    teach = int(d.loc[d.good == 1, "span"].sum())
                    act0 = int(d.loc[d.good == 0, "span"].sum())
                    rows_d.append(dict(
                        split=split, src=src, n=n, kappa=k, tot_bars=tot_bars,
                        span_teach=teach / tot_bars, span_act0=act0 / tot_bars,
                        span_flat=1 - (teach + act0) / tot_bars,
                        act0_over_teach=act0 / teach if teach else np.nan,
                        good_pct_count=100 * d.good.mean(),
                        good_pct_span=100 * teach / (teach + act0) if teach + act0 else np.nan,
                        density_seg=len(d[d.good == 1]) / len(FOLDS)))
    A = pd.DataFrame(rows_a)
    D = pd.DataFrame(rows_d)
    write_tsv(A, REP / "lh1_p1_collin.tsv")
    write_tsv(D, REP / "lh1_p1_span.tsv")

    # cross-check (d) against the P0 construct table (independent span accounting)
    p0 = pd.read_csv(REP / "lh1_p0_construct.tsv", sep="\t")
    p0["src"] = p0.arm.str.split("_").str[1]
    p0["n"] = p0.arm.str.extract(r"_n(\d+)_").astype(int)
    p0["kappa"] = p0.arm.str.extract(r"_c(\d+)$").astype(int)
    p0w = p0.assign(bars=[ngrid[(f, s)] for f, s in zip(p0.fold, p0.split)])
    chk = (p0w.assign(a=p0w.span_act0 * p0w.bars, t=p0w.span_teach * p0w.bars)
           .groupby(["split", "src", "n", "kappa"])[["a", "t", "bars"]].sum().reset_index())
    chk["span_act0_p0"] = chk.a / chk.bars
    chk["span_teach_p0"] = chk.t / chk.bars
    mg = D.merge(chk[["split", "src", "n", "kappa", "span_act0_p0", "span_teach_p0"]],
                 on=["split", "src", "n", "kappa"])
    max_dev = float(np.abs(np.r_[mg.span_act0 - mg.span_act0_p0,
                                 mg.span_teach - mg.span_teach_p0]).max())

    # ---- denominator anatomy: is "cleaner at high n" the kappa*R band widening? ----
    rows_b = []
    for split in SPLITS:
        for src in SRCS:
            for n in N_LIST:
                d = geo[(geo.split == split) & (geo.src == src) & (geo.n == n)
                        & (geo.kappa == 40)]
                if not len(d):
                    continue
                ratio = d.mae_over_r.to_numpy()
                rows_b.append(dict(
                    split=split, src=src, n=n, B_bp=1e4 * n * 0.0014,
                    R_p50_bp=1e4 * d.R.median(), MAE_p50_bp=1e4 * d.mae.median(),
                    band_k40_p50_bp=1e4 * 0.40 * d.R.median(),
                    ratio_p25=np.nanquantile(ratio, .25), ratio_p50=np.nanquantile(ratio, .50),
                    ratio_p75=np.nanquantile(ratio, .75), ratio_p90=np.nanquantile(ratio, .90),
                    pct_le_040=100 * np.nanmean(ratio <= 0.40),
                    pct_mae_le_fixed26bp=100 * np.nanmean(d.mae.to_numpy() <= 0.00259)))
    Bn = pd.DataFrame(rows_b)
    write_tsv(Bn, REP / "lh1_p1_denominator.tsv")

    dv, av = A[A.split == "valid"], D[D.split == "valid"]
    dem = dv[dv.src == "demo"]
    dema = av[av.src == "demo"]
    cols_a = ["n", "kappa", "n_trig", "good_pct", "r_R", "rho_R", "r_MAE", "rho_MAE",
              "r_MAEoverR", "rho_MAEoverR", "r_volhigh", "rho_volpct"]
    cols_q = ["n", "kappa", "R_good_p10", "R_good_p50", "R_good_p90",
              "R_bad_p10", "R_bad_p50", "R_bad_p90", "R_ratio_med", "ks_R", "ks_MAE"]
    cols_d = ["n", "kappa", "span_teach", "span_act0", "span_flat", "act0_over_teach",
              "good_pct_count", "good_pct_span", "density_seg"]

    mono = dem[dem.kappa == 40].sort_values("n")
    pred1 = bool((mono.rho_R > 0.5).all() and mono.rho_R.is_monotonic_increasing)
    pred1_p = bool((mono.r_R > 0.5).all() and mono.r_R.is_monotonic_increasing)
    md40 = dema[dema.kappa == 40].sort_values("n")
    pred2 = bool((md40.act0_over_teach > 1).all()
                 and md40.act0_over_teach.is_monotonic_increasing)

    out = [
        "# lh1 P1 — (a) `good` 的共線結構 ＋ (d) active-0 span 佔比", "",
        "> 資料 = P0 逐 bit 對帳過的 `Datas/lh1_geo_all.parquet`；pooled **valid** 4 folds "
        "（6b 密度定義的座標）。零訓練、零 RL、零 frozen 讀取。",
        f"> (d) 的 span 會計與 P0 獨立重算的 `lh1_p0_construct.tsv` 最大偏差 **{max_dev:.2e}**。", "",
        "## (a) demo `he` d1W60 — `good` 與段幾何的相關（valid pooled）", "",
        md(dem[cols_a].sort_values(["n", "kappa"]), 4), "",
        "> `r_*` = Pearson（點二列），`rho_*` = Spearman。R 重尾，故以 **Spearman 為主報**。",
        "> `r_volhigh` 對 `Regime_VolHigh_100`、`rho_volpct` 對 `Regime_VolPct_100`"
        "（`core/regime_features.py`，w = max(window_sizes) = 100）。", "",
        "## (a) good / bad 的 R 分佈與 KS 距離（demo，valid pooled）", "",
        md(dem[cols_q].sort_values(["n", "kappa"]), 5), "",
        "## (d) 教材帶的三分割（demo，valid pooled；佔總 bar 比例）", "",
        md(dema[cols_d].sort_values(["n", "kappa"]), 4), "",
        "> `span_teach` = 標 ±1 的 bar 佔比；`span_act0` = 標 3（積極教 0）；"
        "`span_flat` = 標 0 的背景。三者和 = 1。`good_pct_span` = 以 bar 計的 good 比例"
        "（對照以段計的 `good_pct_count`）。`density_seg` = 6b 凍結密度定義（±1 段/fold）。", "",
        "## (a-supp) 分母解剖 — 「n 越高教材越乾淨」是分母效應嗎？（demo，valid，κ=0.40）", "",
        md(Bn[(Bn.split == "valid") & (Bn.src == "demo")]
           .drop(columns=["split", "src"]), 3), "",
        "> `band_k40_p50_bp` = κ×R 於中位段的**絕對**容忍帶（bp）——n=2→8 之間widen 的倍數"
        "即 ws1 所指的分母效應。`ratio_*` = MAE/R 的分位數（好壞判定的真實隨機變數）；"
        "`pct_le_040` = good%。`pct_mae_le_fixed26bp` = 若把容忍帶**凍結**在 n=2 的水位"
        "（26 bp）會剩多少 good（P2 的先行讀數）。", "",
        "## 規則源對照（valid pooled，κ=0.40）", "",
        md(av[(av.kappa == 40) & (av.src != "demo")][["src"] + cols_d]
           .sort_values(["src", "n"]), 4), "",
        md(dv[(dv.kappa == 40) & (dv.src != "demo")][["src", "n", "good_pct", "rho_R",
                                                      "rho_MAE", "r_volhigh"]]
           .sort_values(["src", "n"]), 4), "",
        "## 預登記預測對照", "",
        "| 預測 | 內容 | 結果 |", "|---|---|---|",
        f"| **P-LH1-1** | κR 定義下 `corr(good, R) > 0.5` 且隨 n 單調上升 | "
        f"**{'成立' if pred1 else '推翻'}**（Spearman，demo κ=0.40，n=2→8："
        f"{', '.join(f'{v:+.3f}' for v in mono.rho_R)}；Pearson "
        f"{', '.join(f'{v:+.3f}' for v in mono.r_R)} → {'成立' if pred1_p else '推翻'}） |",
        f"| **P-LH1-2** | active-0 span 佔比 ≫ ±1 教材 span 佔比，且隨 n 單調上升 | "
        f"**{'成立' if pred2 else '推翻'}**（demo κ=0.40，act0/teach n=2→8："
        f"{', '.join(f'{v:.3f}' for v in md40.act0_over_teach)}） |", "",
        "## P1 判定", "",
        "**(a) 兩件事必須分開講。**", "",
        "1. **在固定 n 之內，`good` 不是「大段」的改寫——而且共線性隨 n 塌掉**："
        f"Spearman ρ(good, R) 由 n=2 的 {mono.rho_R.iloc[0]:+.3f} 降到 n=8 的 "
        f"{mono.rho_R.iloc[-1]:+.3f}，good/bad 的 R 中位數比由 "
        f"{dem[(dem.n == 2) & (dem.kappa == 40)].R_ratio_med.iloc[0]:.2f} 收斂到 "
        f"{dem[(dem.n == 8) & (dem.kappa == 40)].R_ratio_med.iloc[0]:.3f}"
        f"（KS(R) {dem[(dem.n == 2) & (dem.kappa == 40)].ks_R.iloc[0]:.3f} → "
        f"{dem[(dem.n == 8) & (dem.kappa == 40)].ks_R.iloc[0]:.3f}）。"
        "機制＝S5 base 的構造保證 R ≥ B 把 R 由下截斷，n 越大截得越高，"
        "**同一 n 之內好壞段的幅度幾乎同分佈**。同時 MAE 側的分離幾乎完全"
        f"（KS(MAE) {dem[(dem.n == 8) & (dem.kappa == 40)].ks_MAE.iloc[0]:.3f}）→ "
        "**高 n 的 κ 是近乎純粹的路徑（逆行）濾網，不是幅度濾網**。P-LH1-1 推翻。",
        "2. **但跨 n 比較時，「教材變乾淨」確實 100 % 是分母效應**（a-supp 表）："
        f"教材段的絕對逆行**幾乎不隨 n 改善**（MAE 中位 "
        f"{Bn[(Bn.split=='valid')&(Bn.src=='demo')].MAE_p50_bp.iloc[0]:.1f} → "
        f"{Bn[(Bn.split=='valid')&(Bn.src=='demo')].MAE_p50_bp.iloc[-1]:.1f} bp，"
        "反而略升)，變的只有容忍帶（κ×R 中位 "
        f"{Bn[(Bn.split=='valid')&(Bn.src=='demo')].band_k40_p50_bp.iloc[0]:.1f} → "
        f"{Bn[(Bn.split=='valid')&(Bn.src=='demo')].band_k40_p50_bp.iloc[-1]:.1f} bp）。"
        "**把容忍帶凍結在 n=2 的絕對水位（26 bp），good% 由 "
        f"{Bn[(Bn.split=='valid')&(Bn.src=='demo')].pct_mae_le_fixed26bp.iloc[0]:.1f} % "
        f"變成 {Bn[(Bn.split=='valid')&(Bn.src=='demo')].pct_mae_le_fixed26bp.iloc[-1]:.1f} %"
        "——不升反降。** ws1 既有事實 2 由此獲得直接量測支持，"
        "但機制不是「good 與大幅度共線」而是「good 的門檻本身隨 R 的水位漂移」。",
        "3. `good` 與 vol regime **近乎正交**（|r| ≤ 0.10，`Regime_VolHigh_100`）→ "
        "標籤層本身沒有 L-S6B-01 所指的 vol-regime 捷徑；那個捷徑在讀出器側，不在標籤側。", "",
        "**(d) active-0 在 demo 家族是小量且隨 n 收縮，P-LH1-2 方向相反。**", "",
        "| 臂 | span ±1 | span active-0 | span flat | act0/teach | 密度(段/fold) |",
        "|---|---|---|---|---|---|",
        f"| demo n=3 κ=0.40（6b/well_cap1 **錨臂**） | {md40[md40.n==3].span_teach.iloc[0]:.4f}"
        f" | {md40[md40.n==3].span_act0.iloc[0]:.4f} | {md40[md40.n==3].span_flat.iloc[0]:.4f}"
        f" | {md40[md40.n==3].act0_over_teach.iloc[0]:.3f}"
        f" | {md40[md40.n==3].density_seg.iloc[0]:.1f} |",
        f"| demo n=8 κ=0.40（**Track I 實測臂**） | {md40[md40.n==8].span_teach.iloc[0]:.4f}"
        f" | {md40[md40.n==8].span_act0.iloc[0]:.4f} | {md40[md40.n==8].span_flat.iloc[0]:.4f}"
        f" | {md40[md40.n==8].act0_over_teach.iloc[0]:.3f}"
        f" | {md40[md40.n==8].density_seg.iloc[0]:.1f} |",
        "",
        "active-0 只佔教材帶的 12 %（n=8）／28 %（n=3），佔總 bar 3.0 %／16.4 %，"
        "且**隨 n 單調下降**。真正隨 n 暴增的是 **flat 背景**"
        f"（{md40[md40.n==3].span_flat.iloc[0]:.3f} → {md40[md40.n==8].span_flat.iloc[0]:.3f}）"
        "，而 ±1 曝險由 "
        f"{md40[md40.n==3].span_teach.iloc[0]:.3f} 掉到 {md40[md40.n==8].span_teach.iloc[0]:.3f}"
        "（2.4×）。→ **Track I 的 n:3→8 在標籤層是一次「曝險時間砍半」的干預，"
        "不是一次「active-0 加量」的干預**；P4 的歸因必須以此為準。",
        "規則源（donch/zz/engulf）才是 P-LH1-2 描述的形狀（act0/teach 4.4–26.9×），"
        "但那不是 4.8× 落差所在的家族。", "",
        "**方法學**：good% 有兩種算法——以段計（6b 凍結口徑）與以 bar 計（`good_pct_span`），"
        "兩者在 demo 家族差 1–7 pp（bad 段較短），任何拿 good% 做跨臂比較的宣稱須指明口徑。", ""]
    write_md(out, REP / "lh1_p1_collin.md")
    print("P-LH1-1", pred1, "P-LH1-2", pred2, "span_check_dev", max_dev, flush=True)


if __name__ == "__main__":
    main()
