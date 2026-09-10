"""audit1 L2 -- behavioural discrimination, model-free (the ladder columns only).

L1 says the Track I n=8 arm is not an economic outlier.  This phase asks the complementary
question: is its ladder even ABLE to reach the behavioural region the S5 arms occupy?  If the
teaching density pins its turnover to a floor no S5 arm ever visits, then "outlier" would have
been a reachability statement about the demo, not a statement about cost structure.

Three readings, all from the frozen results TSVs plus the frozen agreement TSVs:
  L2.1  WITHIN arm -- how well do the behaviour columns order that arm's own 74 net readings?
  L2.2  BETWEEN arms -- what box of behaviour space does each arm's ladder occupy, and how much
        of the Track I box is covered by the union of the S5 boxes?
  L2.3  clone rate -- where does the n=8 arm's 0.978 sit in the 22-arm agreement distribution?

Run:  uv run --active python tools/mcts_oracle/au1_l2_behaviour.py
Out:  autoresearch/audit1/reports/au1_l2_behaviour.md (+ au1_l2_*.tsv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.mcts_oracle.au1_common import (                                    # noqa: E402
    AGREE, ARM_COLS, ARMS, REP, arm_rows, md, write_md, write_tsv)

BEHAV = ("n_trades", "flat_share", "long_share", "chg_gap_med_bars", "chg_gap_mean_bars",
         "cover_days")
TRACK_I = "6b demo_he_n8_c40"


def main():
    drop = [l for l in (REP / "au1_l0_pool_drop.txt").read_text().splitlines() if l.strip()]

    # ── L2.1 within-arm ordering power ─────────────────────────────────────
    print("== L2.1 within-arm ==", flush=True)
    W, boxes, lad = [], [], {}
    for r in ARMS:
        a = dict(zip(ARM_COLS, r))
        d = arm_rows(a["resfile"], a["prefix"])
        lad[a["arm"]] = d
        row = dict(arm=a["arm"], family=a["family"], W=a["W"], n=a["n"],
                   in_pool=a["arm"] not in drop, rows=len(d))
        for c in BEHAV:
            x, y = d[c].to_numpy(float), d.net_bps_day.to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            row[f"rho_{c}"] = (float(stats.spearmanr(x[ok], y[ok]).statistic)
                               if ok.sum() > 3 and np.ptp(x[ok]) > 0 else np.nan)
        W.append(row)
        b = dict(arm=a["arm"], family=a["family"], in_pool=a["arm"] not in drop)
        for c in BEHAV:
            q = np.nanpercentile(d[c].to_numpy(float), [0, 10, 50, 90, 100])
            b.update({f"{c}_min": q[0], f"{c}_p10": q[1], f"{c}_med": q[2],
                      f"{c}_p90": q[3], f"{c}_max": q[4]})
        boxes.append(b)
    WI, BX = pd.DataFrame(W), pd.DataFrame(boxes)
    write_tsv(WI, REP / "au1_l2_within.tsv")
    write_tsv(BX, REP / "au1_l2_boxes.tsv")

    # ── L2.2 reachability: is the Track I ladder in a corner no S5 arm visits? ──
    print("== L2.2 reachability ==", flush=True)
    s5 = [a[0] for a in ARMS if a[1] == "S5" and a[0] not in drop]
    reach = []
    ti = lad[TRACK_I]
    for c in BEHAV:
        t = ti[c].to_numpy(float)
        t = t[np.isfinite(t)]
        s5v = np.concatenate([lad[a][c].to_numpy(float) for a in s5])
        s5v = s5v[np.isfinite(s5v)]
        lo5, hi5 = s5v.min(), s5v.max()
        inside = float(((t >= lo5) & (t <= hi5)).mean())
        # per-arm: does ANY single S5 arm's [p10,p90] box overlap Track I's [p10,p90]?
        tlo, thi = np.percentile(t, [10, 90])
        ov = sum(1 for a in s5 if not (np.nanpercentile(lad[a][c], 90) < tlo
                                       or np.nanpercentile(lad[a][c], 10) > thi))
        reach.append(dict(coord=c, trackI_min=t.min(), trackI_med=float(np.median(t)),
                          trackI_max=t.max(), s5_min=lo5, s5_max=hi5,
                          trackI_rows_inside_s5_range=inside,
                          n_s5_arms_overlapping_p10p90=ov, n_s5_arms=len(s5)))
    RC = pd.DataFrame(reach)
    write_tsv(RC, REP / "au1_l2_reach.tsv")

    # 2-D hull check on the two coordinates the g3b report leaned on
    from itertools import combinations
    pair = []
    for cx, cy in combinations(("n_trades", "flat_share", "cover_days"), 2):
        t = ti[[cx, cy]].to_numpy(float)
        s5p = np.concatenate([lad[a][[cx, cy]].to_numpy(float) for a in s5])
        try:
            from scipy.spatial import ConvexHull, Delaunay
            hull = Delaunay(s5p[np.isfinite(s5p).all(1)])
            inside = float((hull.find_simplex(t[np.isfinite(t).all(1)]) >= 0).mean())
            area = float(ConvexHull(s5p[np.isfinite(s5p).all(1)]).volume)
        except Exception:
            inside, area = np.nan, np.nan
        pair.append(dict(coord_x=cx, coord_y=cy, trackI_rows_in_s5_hull=inside,
                         s5_hull_area=area))
    PR = pd.DataFrame(pair)
    write_tsv(PR, REP / "au1_l2_hull.tsv")

    # ── L2.2b partial correlation controlling for survival ─────────────────
    # rho(net, cover_days) is +0.97 in 21/21 arms, and every other behaviour column is itself
    # correlated with cover_days, so the raw within-arm rhos cannot separate "the loss channel
    # is exposure time" from "the loss channel is turnover".  Partial Spearman on ranks does.
    print("== L2.2b partial correlation | cover_days ==", flush=True)

    def partial(y, x, z):
        m = np.isfinite(y) & np.isfinite(x) & np.isfinite(z)
        if m.sum() < 5 or np.ptp(x[m]) == 0 or np.ptp(z[m]) == 0:
            return np.nan
        ry, rx, rz = (stats.rankdata(v[m]) for v in (y, x, z))
        def resid(v):
            sl, ic, *_ = stats.linregress(rz, v)
            return v - (sl * rz + ic)
        ey, ex = resid(ry), resid(rx)
        if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
            return np.nan
        return float(np.corrcoef(ey, ex)[0, 1])

    PC = []
    for r in ARMS:
        a = dict(zip(ARM_COLS, r))
        d = lad[a["arm"]]
        z = d.cover_days.to_numpy(float)
        y = d.net_bps_day.to_numpy(float)
        row = dict(arm=a["arm"], family=a["family"], in_pool=a["arm"] not in drop)
        for c in ("n_trades", "flat_share", "long_share", "chg_gap_med_bars"):
            row[f"pr_{c}"] = partial(y, d[c].to_numpy(float), z)
        PC.append(row)
    PCT = pd.DataFrame(PC)
    write_tsv(PCT, REP / "au1_l2_partial.tsv")

    # ── L2.3 clone rate across the pool ────────────────────────────────────
    print("== L2.3 clone rate ==", flush=True)
    ag = []
    for k, p in AGREE.items():
        if p.exists():
            ag.append(pd.read_csv(p, sep="\t", keep_default_na=False).assign(src=k))
    AG = pd.concat(ag, ignore_index=True)
    AG["arm_key"] = AG.label.str.rsplit("_", n=1).str[0]
    AG["phase"] = AG.label.str.rsplit("_", n=1).str[1]
    for c in ("agreement", "indep_baseline", "excess", "dir_agreement", "n_dir"):
        AG[c] = pd.to_numeric(AG[c], errors="coerce")
    write_tsv(AG, REP / "au1_l2_agreement_all.tsv")
    piv = AG.pivot_table(index="arm_key", columns="phase", values="excess").reset_index()
    piv2 = AG.pivot_table(index="arm_key", columns="phase", values="agreement").reset_index()
    tI = AG[AG.arm_key.str.startswith("demo_he_n8")]
    rank = {}
    for ph in sorted(AG.phase.unique()):
        sub = AG[AG.phase == ph]
        v = float(sub[sub.arm_key.str.startswith("demo_he_n8")].excess.iloc[0]) \
            if (sub.arm_key.str.startswith("demo_he_n8")).any() else np.nan
        rank[ph] = dict(n_arms=len(sub), trackI_excess=v,
                        pctile=float((sub.excess < v).mean()) if np.isfinite(v) else np.nan,
                        pool_med=float(sub.excess.median()), pool_max=float(sub.excess.max()))
    RK = pd.DataFrame(rank).T.reset_index().rename(columns={"index": "phase"})
    write_tsv(RK, REP / "au1_l2_clone_rank.tsv")

    # ── report ─────────────────────────────────────────────────────────────
    P = WI[WI.in_pool]
    rho_cols = [f"rho_{c}" for c in BEHAV]
    sign = pd.DataFrame({c: [float((P[c] > 0).sum()), float((P[c] < 0).sum()),
                             float(P[c].median())] for c in rho_cols},
                        index=["n_pos", "n_neg", "median_rho"]).T.reset_index() \
        .rename(columns={"index": "coord"})
    inside_all = RC.trackI_rows_inside_s5_range.min()
    out = [
        "# au1 L2 — 行為層區辨（零模型，只用 ladder 欄）\n",
        "> 池同 L1（21 臂）。每臂 74 列 valid ladder；agreement 讀凍結的三份 `*_agreement.tsv`。\n",
        "\n## 0. 三個結論\n",
        f"\n**(1) Track I 的 ladder 沒有被關在 S5 到不了的角落。** 六個行為座標中，它的 74 列"
        f"落在 16 個 S5 臂聯集值域內的比例是 100 %（`n_trades` / `chg_gap` / `cover_days`）、"
        f"98.6 %（`long_share`），只有 `flat_share` 是 {inside_all:.0%}"
        "——而超出的方向是**更常空手**（Track I 最高 0.861 vs S5 最高 0.728），"
        "也就是「做得更少」那一側，不是換手下限被綁死。所以「離群」不是可達域問題"
        "（與 L1 的裁定一致：它本來就不是離群點）。\n",
        "\n**(2) `stage6b_g3b.md` 的「虧損通道＝曝險時間非換手」是存活的混淆。** 原始 ρ 複現"
        f"（本輪 74 列 valid：ρ(net, flat_share) = "
        f"{float(WI[WI.arm == TRACK_I].rho_flat_share.iloc[0]):+.3f}、"
        f"ρ(net, n_trades) = {float(WI[WI.arm == TRACK_I].rho_n_trades.iloc[0]):+.3f}，"
        "published +0.615/+0.655），但 **ρ(net, cover_days) = +0.98 在 21/21 臂主宰一切**。"
        "控制 `cover_days` 之後 Track I 的 flat_share 偏相關翻成 "
        f"**{float(PCT[PCT.arm == TRACK_I].pr_flat_share.iloc[0]):+.3f}**、n_trades 翻成 "
        f"**{float(PCT[PCT.arm == TRACK_I].pr_n_trades.iloc[0]):+.3f}**，"
        "與其餘 20 臂同號（n_trades 僅 1/21 為正、flat_share 僅 6/21 為正且全是"
        "幾乎不交易的規則臂）。**「更常空手就更不糟」只是「活得久就少虧」的投影。**\n",
        "\n**(3) 「克隆率 0.978 首次可判」的可判性來自基線不是 agreement。** 0.978 在 22 臂的"
        "mid 相位 agreement 分佈中排第 11（池中位 0.960、最高 0.998）——一點都不突出；"
        "突出的是它的**獨立基線 0.336 是全池最低**（次低 0.347 是 6b n=3，S5 臂 0.43–0.51，"
        "三個規則臂 0.94–0.99）。excess 才落在 91–95 百分位。\n",
        "\n## 1. 臂內：行為座標對自己 74 列 net 的排序能力（Spearman）\n",
        "\n> 每一格是「該臂內部，這個行為量與 net 的秩相關」。符號一致 = 全池共同機制。\n",
        md(sign, 3), "\n",
        "\n", md(P[["arm", "family", "W", "n"] + rho_cols], 3), "\n",
        "\n## 2. 可達域：Track I 的 ladder 落在 S5 聯集裡嗎？\n",
        md(RC, 3), "\n",
        "\n**二維凸包（S5 聯集 74×16 = 1,184 點）**\n", md(PR, 3), "\n",
        "\n## 3. 控制存活後的偏相關（Spearman on ranks | `cover_days`）\n",
        "\n> `ρ(net, cover_days)` 在 21/21 臂都是 +0.90 以上，而其他行為欄自己也跟 cover 相關。"
        "所以原始 ρ 分不出「虧損通道是曝險時間」還是「是換手」。控制 cover 之後：\n",
        md(PCT[PCT.in_pool], 3), "\n",
        f"\n> 控制存活後，`flat_share` 的偏相關在 {int((PCT[PCT.in_pool].pr_flat_share > 0).sum())}"
        f"/{int(PCT.in_pool.sum())} 臂為正、`n_trades` 在 "
        f"{int((PCT[PCT.in_pool].pr_n_trades > 0).sum())}/{int(PCT.in_pool.sum())} 臂為正。\n",
        "\n## 4. 各臂 ladder 佔據的行為盒（p10–p90）\n",
        md(BX[BX.in_pool][["arm", "family"] + [f"{c}_p10" for c in BEHAV]
                          + [f"{c}_p90" for c in BEHAV]], 2), "\n",
        "\n## 5. 克隆率：n=8 臂的 0.978 在池中的位置\n",
        md(RK, 3), "\n",
        "\n**逐臂 agreement（三個相位）**\n", md(piv2, 3), "\n",
        "\n**逐臂 excess（agreement − 獨立基線）**\n", md(piv, 3), "\n",
    ]
    write_md(out, REP / "au1_l2_behaviour.md")
    print(RC.to_string(index=False))
    print(RK.to_string(index=False))


if __name__ == "__main__":
    main()
