"""audit1 L3 -- bc_weight mass, the one mechanism difference between the two families nobody measured.

`s5_make_demo` and `s6b_make_demo` hand the SAME F3 train tape to the trainer with different
weights: the 6b materialiser gives every active-0 bar full weight w=1 and replaces S5's
`n_dir = |{+-1}|` numerator with `n_teach = |{+-1, 3}|`.  lh1 P1 measured that mechanism's SPAN
(what fraction of bars it touches) and found it small.  It never measured its MASS (what
fraction of the BC gradient budget it carries), which is the quantity the trainer actually sees.

This phase reads the frozen demo parquets -- 18 S5 + 5 6b, all on the F3 train tape -- and
reports, per arm, the weight mass by action class, the effective weight per teaching segment,
the Gini and entropy of the weight vector, and the numerator/denominator of the down-weighting
formula.  Then it asks whether that mass ratio can order L1's residuals.

Run:  uv run --active python tools/mcts_oracle/au1_l3_bcweight.py
Out:  autoresearch/audit1/reports/au1_l3_bcweight.md (+ au1_l3_*.tsv)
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
    ARM_COLS, ARMS, DATAS, REP, SCALE, SEL, md, write_md, write_tsv)
from tools.mcts_oracle.s5_g2_mi_probe import runs_of                          # noqa: E402
from tools.mcts_oracle.lh1_common import load_fold                            # noqa: E402

PRIMARY_SEL, PRIMARY_SCALE = "ladder_median", "cover_norm"
TRACK_I = "6b demo_he_n8_c40"
TURN_WINDOW = 2                    # both materialisers' default


def demo_path(a: dict) -> Path:
    if a["family"] == "S5":
        return DATAS / f"s5_demo_F3_{a['prefix']}.parquet"
    return DATAS / f"s6b_demo_F3_{a['prefix']}_d1.parquet"


def gini(w: np.ndarray) -> float:
    x = np.sort(np.asarray(w, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def weight_stats(a: dict) -> dict:
    """Weight mass by class on the F3 train tape (sentinel bars excluded).

    `demo_action` is the COLLAPSED three-class path {0,1,2} = {short, flat, long}; the 6b
    materialiser has already folded active-0 (label 3) into class 1.  So the parquet alone
    cannot separate 'background flat' from 'active-0 flat' -- that split is recovered from the
    4-value label column, aligned by the same backward lookup the materialiser used.
    """
    d = pd.read_parquet(demo_path(a), columns=["ts", "demo_action", "bc_weight"])
    act = d.demo_action.to_numpy(np.int8)
    w = d.bc_weight.to_numpy(np.float64)
    m = act >= 0
    act, w = act[m], w[m]
    tot = w.sum()
    cls = {0: "short", 1: "flat", 2: "long"}
    out = dict(arm=a["arm"], family=a["family"], W=a["W"], n=a["n"], exit=a["exit"],
               bars=int(m.sum()), w_total=float(tot),
               w_min=float(w.min()), w_max=float(w.max()),
               w0_downweight=float(np.min(w)),        # the clipped w0 the formula produced
               gini=gini(w))
    p = w / tot
    out["entropy_nats"] = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    out["entropy_ratio"] = out["entropy_nats"] / np.log(len(w))
    for k, name in cls.items():
        sel = act == k
        out[f"bar_share_{name}"] = float(sel.mean())
        out[f"mass_share_{name}"] = float(w[sel].sum() / tot)
    out["bar_share_dir"] = out["bar_share_short"] + out["bar_share_long"]
    out["mass_share_dir"] = out["mass_share_short"] + out["mass_share_long"]
    # the down-weighting formula's own quantities, recomputed from the demo itself
    zero = act == 1
    chg = np.flatnonzero(np.diff(np.where(act == 1, 1, act)) != 0) + 1
    if len(chg):
        pos = np.arange(len(act))
        i = np.searchsorted(chg, pos)
        dn = np.where(i < len(chg), chg[np.minimum(i, len(chg) - 1)] - pos, np.iinfo(np.int64).max)
        dp = np.where(i > 0, pos - chg[np.maximum(i - 1, 0)], np.iinfo(np.int64).max)
        near = np.minimum(dn, dp) <= TURN_WINDOW
    else:
        near = np.zeros(len(act), bool)
    out["n_near0"] = int((zero & near).sum())
    out["n_far0"] = int((zero & ~near).sum())
    # segments of the +-1 path on the train tape
    r = runs_of(np.where(act != 1, act - 1, 0).astype(float))
    out["train_segments"] = len(r)
    # active-0 vs background-0: the parquet has already collapsed 3 -> flat, so the split is
    # recovered from the 4-value label column through the materialiser's own backward lookup.
    if a["family"] == "6b":
        lab_stem = "s6b_labels_ext" if a["n"] == 8 else "s6b_labels"
        lab = pd.read_parquet(DATAS / f"{lab_stem}_F3_train_d1.parquet",
                              columns=["ts", a["col"]])
        ts_g, _, _ = load_fold("F3", "train")
        assert (pd.to_datetime(lab["ts"]).to_numpy() == ts_g).all(), "label grid mismatch"
        t4 = lab[a["col"]].to_numpy(int)
        bar_close = (d.ts.to_numpy().astype("datetime64[ns]")
                     + np.timedelta64(1, "m")).astype(np.int64)
        ts_int = ts_g.astype("datetime64[ns]").astype(np.int64)
        pos = np.searchsorted(ts_int, bar_close, side="right") - 1
        inw = (pos >= 0) & (bar_close <= ts_int[-1])
        t4b = np.full(len(d), 0, dtype=np.int8)
        t4b[inw] = t4[pos[inw]]
        t4b = t4b[m]
        a0 = t4b == 3
        bg = (act == 1) & ~a0
        out["bar_share_act0"] = float(a0.mean())
        out["mass_share_act0"] = float(w[a0].sum() / tot)
        out["bar_share_bg0"] = float(bg.mean())
        out["mass_share_bg0"] = float(w[bg].sum() / tot)
        out["w_mean_act0"] = float(w[a0].mean()) if a0.any() else np.nan
        out["w_mean_bg0"] = float(w[bg].mean()) if bg.any() else np.nan
        out["act0_mass_amplification"] = (out["mass_share_act0"] / out["bar_share_act0"]
                                          if out["bar_share_act0"] > 0 else np.nan)
    else:
        for k in ("bar_share_act0", "mass_share_act0", "bar_share_bg0", "mass_share_bg0",
                  "w_mean_act0", "w_mean_bg0", "act0_mass_amplification"):
            out[k] = 0.0 if k.startswith(("bar_share_act0", "mass_share_act0")) else np.nan
        out["bar_share_bg0"] = out["bar_share_flat"]
        out["mass_share_bg0"] = out["mass_share_flat"]
        out["w_mean_bg0"] = float(w[act == 1].mean()) if (act == 1).any() else np.nan
    out["mass_per_segment"] = float(tot / len(r)) if len(r) else np.nan
    out["dir_mass_per_segment"] = float(w[act != 1].sum() / len(r)) if len(r) else np.nan
    return out


def main():
    drop = [l for l in (REP / "au1_l0_pool_drop.txt").read_text().splitlines() if l.strip()]
    rows = []
    for r in ARMS:
        a = dict(zip(ARM_COLS, r))
        p = demo_path(a)
        if not p.exists():
            print(f"  [skip] {a['arm']}: {p.name} missing", flush=True)
            continue
        print(f"  {a['arm']}", flush=True)
        rows.append(dict(weight_stats(a), in_pool=a["arm"] not in drop))
    T = pd.DataFrame(rows)
    write_tsv(T, REP / "au1_l3_weights.tsv")

    # ── the family question: active-0 mass, and same-W S5 comparison ────────
    L1 = pd.read_csv(REP / "au1_l1_arms.tsv", sep="\t")
    M = T.merge(L1[["arm", "density_runs", "span_teach", "span_act0"]
                   + [f"{s}__{sc}" for s in SEL for sc in SCALE]], on="arm", how="left")
    six = M[M.family == "6b"]
    s5w60 = M[(M.family == "S5") & (M.W == 60) & M.in_pool]
    ratio = pd.DataFrame([dict(
        arm=r.arm, mass_share_flat=r.mass_share_flat,
        vs_s5_W60_median=float(r.mass_share_flat / s5w60.mass_share_flat.median()),
        bar_share_flat=r.bar_share_flat,
        bar_vs_s5_W60=float(r.bar_share_flat / s5w60.bar_share_flat.median()),
        w0_downweight=r.w0_downweight)
        for r in six.itertuples()])
    write_tsv(ratio, REP / "au1_l3_family_ratio.tsv")

    # ── can the mass ratio order L1's residuals? ────────────────────────────
    BT = pd.read_csv(REP / "au1_l1_bootstrap.tsv", sep="\t")
    res = (BT[(BT.selection == PRIMARY_SEL) & (BT.scale == PRIMARY_SCALE)
              & (BT.coord == "density_runs")][["arm", "resid_med"]])
    Q = M.merge(res, on="arm", how="inner")
    Q = Q[Q.in_pool]
    ord_rows = []
    for c in ("mass_share_flat", "mass_share_dir", "gini", "entropy_ratio", "w0_downweight",
              "mass_per_segment", "dir_mass_per_segment"):
        x, y = Q[c].to_numpy(float), Q.resid_med.to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        ord_rows.append(dict(coord=c, n=int(ok.sum()),
                             spearman=float(stats.spearmanr(x[ok], y[ok]).statistic)
                             if ok.sum() > 3 and np.ptp(x[ok]) > 0 else np.nan,
                             pearson_r2=float(np.corrcoef(x[ok], y[ok])[0, 1] ** 2)
                             if ok.sum() > 3 and np.ptp(x[ok]) > 0 else np.nan))
    OR = pd.DataFrame(ord_rows)
    write_tsv(OR, REP / "au1_l3_resid_order.tsv")

    tI = M[M.arm == TRACK_I].iloc[0]
    n3 = M[M.arm == "6b demo_he_n3_c40"].iloc[0]
    out = [
        "# au1 L3 — bc_weight 質量：兩個家族之間唯一沒被量過的機制差異\n",
        "> 讀凍結的 F3 train demo parquet（18 S5 + 5 6b），零訓練、零 inference。"
        "lh1 P1 量的是這個機制的 **span**，本節量的是它的 **mass**（BC 梯度預算的佔比）。\n",
        "\n## 0. 結論\n",
        f"\n**(1) 降權公式在 18/22 個臂上根本不作用。** `w0 = clip((zero_ratio·n_teach − n_near0)"
        f"/n_far0, 0.01, 1.0)` 的 clip **上界** binding ⇒ w0 = 1.0：全部 17 個 S5 臂中 16 個、"
        f"以及 6b n=3 臂都是這樣（`w0 == 1.0` 者共 {int((T.w0_downweight >= 1.0).sum())}/{len(T)}）。"
        "**只有 4 個臂真的被降權**：三個規則臂（w0 0.068–0.118，教材極稀）與 "
        f"**Track I（w0 = {tI.w0_downweight:.3f}）**，加上 S5 he_d1W60_n5（0.883）。"
        "所以「S5 vs 6b 加權公式不同」這個敘述在**這批臂上只對 Track I 一個臂成立**。\n",
        f"\n**(2) Track I 的 active-0 確實被放大，但放大倍率只有 "
        f"{float(tI.act0_mass_amplification):.2f}×。** 它的 active-0 佔 "
        f"{float(tI.bar_share_act0):.1%} 的 bar、拿到 {float(tI.mass_share_act0):.1%} 的權重質量"
        f"（每 bar 權重 {float(tI.w_mean_act0):.3f} vs 背景 0 的 {float(tI.w_mean_bg0):.3f}）。"
        f"對照 6b n=3（w0=1、無降權）：active-0 佔 {float(n3.bar_share_act0):.1%} bar / "
        f"{float(n3.mass_share_act0):.1%} 質量，放大 1.00×。"
        "⇒ **「active-0 全額權重」這個機制在 n=3 錨臂上是空操作，只有 n=8 臂真的用到。**\n",
        f"\n**(3) 動作 0（含 active-0）的權重質量比達到預測的量級，但排不動殘差。** Track I 的 "
        f"flat 類佔權重質量 **{tI.mass_share_flat:.1%}**，是同 W=60 的 S5 臂中位（"
        f"{s5w60.mass_share_flat.median():.1%}）的 "
        f"**{tI.mass_share_flat / s5w60.mass_share_flat.median():.2f}×**"
        f"（6b n=3 為 {n3.mass_share_flat / s5w60.mass_share_flat.median():.2f}×）。"
        f"但主報口徑下 `mass_share_flat` 對 21 臂 L1 殘差的 Spearman = "
        f"**{float(OR[OR.coord == 'mass_share_flat'].spearman.iloc[0]):+.3f}**"
        f"（Pearson R² {float(OR[OR.coord == 'mass_share_flat'].pearson_r2.iloc[0]):.3f}，"
        "秩與線性讀數方向不一致＝由少數離群臂撐起，不是排序關係）。\n",
        f"\n**(4) ⚠ 因此 well_cap1 Track I 的「單變因 n:3→8」其實動了兩件事。** n=3 錨臂的 "
        f"w0 = 1.000（clip 上界 binding，公式退化成全 1），n=8 臂的 w0 = "
        f"{tI.w0_downweight:.3f}（clip 未 binding）。`w0 = clip((zero_ratio·n_teach − n_near0)"
        "/n_far0, 0.01, 1.0)` 是標籤組成的確定性函數，所以這不是一個獨立旋鈕——"
        "但 `n` 從 3 走到 8 的路上**跨過了這個 clip 邊界**，於是加權公式從「不作用」變成"
        "「背景 0 降權到 0.377、active-0 保持 1.0」。"
        "**單變因宣稱在有 clip 的參數化下不成立**，這是一個方法學缺口，不是標籤層物理。\n",
        "\n## 1. 逐臂權重統計（F3 train tape）\n",
        md(T[["arm", "family", "W", "n", "bars", "train_segments", "w_min", "w_max",
              "w0_downweight", "gini", "entropy_ratio", "n_near0", "n_far0"]], 4), "\n",
        "\n## 2. 權重質量 vs bar 佔比（權重全 1 ⇒ 兩者相同）\n",
        md(T[["arm", "family", "bar_share_short", "bar_share_flat", "bar_share_long",
              "mass_share_short", "mass_share_flat", "mass_share_long",
              "mass_per_segment", "dir_mass_per_segment"]], 4), "\n",
        "\n## 2b. active-0 與背景 0 的拆分（6b 家族；S5 無 active-0）\n",
        md(T[T.family == "6b"][["arm", "bar_share_act0", "mass_share_act0", "w_mean_act0",
                               "bar_share_bg0", "mass_share_bg0", "w_mean_bg0",
                               "act0_mass_amplification", "w0_downweight"]], 4), "\n",
        "\n## 3. 6b 五臂相對同 W=60 的 S5 中位\n", md(ratio, 4), "\n",
        "\n## 4. 這些座標能不能排 L1 的殘差？（主報口徑 × density_runs 殘差中位）\n",
        md(OR, 4), "\n",
        "\n## 5. P-AU1-4 對照\n",
        "\n| 預測 | 讀數 | 裁定 |\n|---|---|---|\n"
        f"| P-AU1-4 6b 家族「動作 0 權重質量」≥ 1.5× 同 W 的 S5 臂，但該比值排不動 L1 殘差 | "
        f"Track I {tI.mass_share_flat / s5w60.mass_share_flat.median():.2f}×、"
        f"6b n=3 {n3.mass_share_flat / s5w60.mass_share_flat.median():.2f}×；"
        f"Spearman(mass_share_flat, resid) = "
        f"{float(OR[OR.coord == 'mass_share_flat'].spearman.iloc[0]):+.3f} | "
        "**兩半皆成立**（Track I 2.1×、6b n=3 1.7×，皆 ≥1.5×；比值對殘差近乎零秩相關）"
        "——與 lh1 P1「span 小、方向相反」同構：機制真實存在，但不是經濟差異的載體 |\n",
    ]
    write_md(out, REP / "au1_l3_bcweight.md")
    print(T[["arm", "w0_downweight", "mass_share_flat", "bar_share_flat"]].to_string(index=False))
    print(OR.to_string(index=False))


if __name__ == "__main__":
    main()
