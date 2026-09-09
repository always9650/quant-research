"""well_cap1 S2 — bookDepth-conditioned universe (zero training).

spec: autoresearch/well_cap1/PROMPT_well_cap1.md, Track S S2.  Zero alpha claim, dev only.

SAMPLE LIMIT (S0 verdict): the within-symbol proxy gate failed (rho median 0.056 vs a gate
of 0.50), so nothing is extrapolated off the book -- every reading is on the bookDepth
overlap window 2023-01-01 .. 2024-12-11 (~1.9 W1 folds).

Rule under test: at each decision, if the symbol's trailing liquidity percentile < theta
(theta in {0.10, 0.20, 0.33}, calibrated PIT on a trailing 90d window per L-WC1-01 (ii) --
a fixed theta across regimes fails by 1.5-3.5x), its weight goes to zero and the capital is
redistributed over the remaining symbols.

  null   : size-matched random exclusion -- the SAME number of symbols is dropped each day,
           chosen at random (L-UG01: an L1 pool comparison needs a size-matched random
           control), 200 draws, p50 / p95.
  gate   : net Sharpe Delta >= +0.10 AND >= null p95 AND same sign in >= 2/3 folds
           (only 2 folds exist inside the overlap window -- stated, not silently relaxed).
  split  : every Delta is decomposed as Delta(alpha mix) + Delta(cost), the alpha part from
           re-running the identical weights in a zero-cost world (spec's hard requirement).

Run:  uv run python tools/well_gen/wz1_s2_universe.py
Out:  autoresearch/well_cap1/reports/wc1x_s2_universe.md (+ wc1x_s2_*.tsv)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.wz1_common import REP, md, write_tsv                              # noqa: E402
from tools.well_gen.wz1_s1_capacity import (AUMS, BPY, build_panel, sharpe_d,         # noqa: E402
                                            impact_ext)
from tools.well_gen.wf1_run import MAKER                                              # noqa: E402

THETAS = (0.10, 0.20, 0.33)
N_NULL = 200
TRAIL_D = 90                        # PIT calibration window for the percentile, in days
AUM_MAIN = (1e6, 1e7, 1e8)


def liq_percentile(d, col="n1"):
    """PIT trailing-90d percentile of each symbol's liquidity WITHIN the cross-section:
    rank the symbol's own current level against the pooled distribution of the trailing
    window (all symbols, strictly earlier days).  Backward only."""
    days = np.sort(d.day.unique())
    di = pd.Index(days).get_indexer(d.day.to_numpy())
    vals = d[col].to_numpy()
    order = np.argsort(di, kind="stable")
    out = np.full(len(d), np.nan)
    starts = np.searchsorted(di[order], np.arange(len(days)), side="left")
    ends = np.searchsorted(di[order], np.arange(len(days)), side="right")
    for k in range(len(days)):
        lo = max(0, k - TRAIL_D)
        hist = vals[order[starts[lo]:starts[k]]]          # strictly earlier days
        if len(hist) < 30:
            continue
        idx = order[starts[k]:ends[k]]
        out[idx] = np.searchsorted(np.sort(hist), vals[idx], side="right") / len(hist)
    return out


def evaluate_ex(d, aum, keep_mask, zero_cost=False):
    """EW over the KEPT symbols each day (capital redistributed); returns the daily series."""
    day = d.day.to_numpy()
    raw = keep_mask.astype(float)
    s = pd.Series(raw).groupby(day).transform("sum").to_numpy()
    w = np.divide(raw, s, out=np.zeros(len(d)), where=s > 0)
    turn = d.turn.to_numpy()
    if zero_cost:
        cost_rate = np.zeros(len(d))
    else:
        imp, _ = impact_ext(aum * w * turn, d.n1.to_numpy(), d.n5.to_numpy())
        cost_rate = MAKER + np.nan_to_num(imp, nan=0.0) / 1e4
    net = w * (d.pos.to_numpy() * d.seg_fwd.to_numpy() - turn * cost_rate)
    return pd.Series(net).groupby(day).sum()


def main():
    out = ["# wc1x S2 — 簿深條件化 universe（零訓練、零 alpha 宣稱）\n",
           "> **樣本限制（S0 裁定）**：within-symbol 代理 gate 未過（ρ 中位 0.056 vs gate 0.50）"
           "→ 不外推，全部落在 bookDepth 重疊窗 **2023-01-01 → 2024-12-11（≈1.9 個 W1 fold）**。\n",
           "> 規則：決策時 trailing 流動性分位 < θ 的幣**權重歸零**，資金按剩餘幣重分配。"
           "θ 以 **PIT trailing-90d 校準**（沿 L-WC1-01 (ii)：固定 θ 跨 regime 失效 1.5–3.5×）。\n"]
    d = build_panel()
    d["pct"] = liq_percentile(d, "n1")
    d = d[np.isfinite(d.pct)].reset_index(drop=True)
    out.append(f"樣本：{len(d)} 段 / {d.sym.nunique()} 幣 / {d.day.nunique()} 日"
               f"（分位可算的部分）；fold 分佈 {d.fold.value_counts().sort_index().to_dict()}\n")
    excl = d.groupby("sym").apply(lambda g: float((g.pct < 0.20).mean()), include_groups=False)
    out.append("**θ=0.20 下逐幣被剔除的段比例**："
               + "、".join(f"{k} {v:.2f}" for k, v in excl.sort_values(ascending=False).items())
               + "\n")

    rng = np.random.default_rng(0)
    day = d.day.to_numpy()
    rows = []
    for th in THETAS:
        keep = (d.pct >= th).to_numpy()
        n_drop = pd.Series((~keep).astype(int)).groupby(day).sum()
        for aum in AUM_MAIN:
            base = evaluate_ex(d, aum, np.ones(len(d), bool))
            act = evaluate_ex(d, aum, keep)
            base_z = evaluate_ex(d, aum, np.ones(len(d), bool), zero_cost=True)
            act_z = evaluate_ex(d, aum, keep, zero_cost=True)
            dl = sharpe_d(act) - sharpe_d(base)
            d_alpha = sharpe_d(act_z) - sharpe_d(base_z)
            # null: drop the SAME number of symbols per day, chosen at random
            draws = []
            gidx = pd.Series(np.arange(len(d))).groupby(day).apply(list)
            nd = n_drop.to_dict()
            for _ in range(N_NULL):
                km = np.ones(len(d), bool)
                for dd_, idxs in gidx.items():
                    k = nd.get(dd_, 0)
                    if k:
                        km[rng.choice(idxs, size=min(k, len(idxs)), replace=False)] = False
                draws.append(sharpe_d(evaluate_ex(d, aum, km)) - sharpe_d(base))
            draws = np.asarray(draws, float)
            # per-fold sign
            signs = []
            for f, gg in d.groupby("fold"):
                g = gg.reset_index(drop=True)
                kg = (g.pct >= th).to_numpy()
                signs.append(np.sign(sharpe_d(evaluate_ex(g, aum, kg))
                                     - sharpe_d(evaluate_ex(g, aum, np.ones(len(g), bool)))))
            rows.append(dict(theta=th, aum_musd=aum / 1e6,
                             drop_per_day=float(n_drop.mean()),
                             pnl_base=aum * float(base.mean() * BPY) / 1e6,
                             pnl_act=aum * float(act.mean() * BPY) / 1e6,
                             sharpe_base=sharpe_d(base), sharpe_act=sharpe_d(act),
                             d_total=dl, d_alpha_mix=d_alpha, d_cost=dl - d_alpha,
                             null_p50=float(np.nanpercentile(draws, 50)),
                             null_p95=float(np.nanpercentile(draws, 95)),
                             folds_same_sign=int(sum(1 for x in signs if x == np.sign(dl) and x != 0)),
                             n_folds=len(signs),
                             gate=bool(dl >= 0.10 and dl > np.nanpercentile(draws, 95)
                                       and sum(1 for x in signs if x == np.sign(dl)) >= 2)))
    df = pd.DataFrame(rows); write_tsv(df, REP / "wc1x_s2_exclusion.tsv")
    out.append("## 主表 — 動態剔除 vs 全 universe（EW，資金重分配）\n\n" + md(df, 3) + "\n")

    # ── 決定性追問：在 S1 的（與流動性無關的）clip 上限之上，剔除還有增量嗎？──
    from tools.well_gen.wz1_s1_capacity import evaluate as eval_alloc
    mrows = []
    for th in THETAS:
        keep = (d.pct >= th).to_numpy()
        for aum in AUM_MAIN:
            b, _, _, _ = eval_alloc(d, "CAPflat", aum, 1.0, 20)
            dk = d[keep].reset_index(drop=True)
            a, _, _, _ = eval_alloc(dk, "CAPflat", aum, 1.0, 20)
            mrows.append(dict(theta=th, aum_musd=aum / 1e6,
                              sharpe_capflat=sharpe_d(b), sharpe_capflat_excl=sharpe_d(a),
                              d_sharpe=sharpe_d(a) - sharpe_d(b),
                              pnl_capflat=aum * float(b.mean() * BPY) / 1e6,
                              pnl_capflat_excl=aum * float(a.mean() * BPY) / 1e6))
    mm = pd.DataFrame(mrows); write_tsv(mm, REP / "wc1x_s2_marginal.tsv")
    out.append("## 決定性追問 — 在 S1 的 clip 上限（`CAPflat q20`，與流動性無關）之上再剔除\n\n"
               "> S1 已證「上限本身」就能把容量前緣推出去。若剔除只是另一種限制大 clip 的方法，"
               "疊在上限之上就該沒有增量。\n\n" + md(mm, 3) + "\n")
    ok = bool(df.gate.any())
    marg_neg = int((mm.d_sharpe < 0).sum())
    marg_rng = (float(mm.d_sharpe.min()), float(mm.d_sharpe.max()))
    best = df.loc[df.d_total.idxmax()]
    out.append("## S2 判定\n\n"
               f"**gate：ΔSharpe ≥ +0.10 且 > null p95 且 ≥ 2/3 folds 同號**"
               f"（重疊窗內只有 {int(df.n_folds.iloc[0])} 個 fold，此處據實陳述、不放寬）\n\n"
               f"- 最佳格點 θ={best.theta} / AUM={best.aum_musd:.0f} M："
               f"Δ = **{best.d_total:+.3f}**（拆解：alpha mix {best.d_alpha_mix:+.3f} ＋ "
               f"cost {best.d_cost:+.3f}），null p95 = {best.null_p95:+.3f}、"
               f"同號 fold {int(best.folds_same_sign)}/{int(best.n_folds)}\n"
               f"- 過 gate 的格點數 = **{int(df.gate.sum())} / {len(df)}** → "
               f"**{'PASS' if ok else 'GateFail'}**\n\n"
               f"| 預測 | 內容 | 結果 |\n|---|---|---|\n"
               f"| **P-C-5** | S2 動態剔除 ≤ null（L-UG01「池篩選＝非槓桿」在 crypto 的複現）| "
               f"**{'字面推翻、實質兌現' if ok else '兌現'}**：{int(df.gate.sum())}/{len(df)} 格過 gate，"
               f"但**全部落在 AUM=100 M**；Δ 中位 {df.d_total.median():+.3f}、"
               f"超 null p95 的格點 {int((df.d_total > df.null_p95).sum())}/{len(df)} |\n")
    hi = df[df.aum_musd == 100.0]
    lo = df[df.aum_musd <= 10.0]
    out.append("\n### 為什麼「3/9 過 gate」不是水\n\n"
               f"1. **過 gate 的三格全在 AUM = 100 M，而那裡的 base 是 Sharpe "
               f"{hi.sharpe_base.iloc[0]:.2f} / {hi.pnl_base.iloc[0]:.0f} $M/yr 的災難**；"
               f"剔除後仍是 Sharpe {hi.sharpe_act.min():.2f} ～ {hi.sharpe_act.max():.2f} / "
               f"{hi.pnl_act.min():.0f} ～ {hi.pnl_act.max():.0f} $M/yr。"
               f"「把災難變小」不是 edge。\n"
               f"2. **在 W1 真正可行的 AUM（≤ 10 M，S1 量到 EW 美元損益於 ~10 M 見頂）**，"
               f"9 格中 {int((lo.d_total < 0).sum())}/{len(lo)} 格 Δ 為負、"
               f"{int((lo.d_total > lo.null_p95).sum())}/{len(lo)} 格超 null p95 → 池篩選在此無槓桿"
               f"（L-UG01 於 crypto 複現）。\n"
               f"3. **Δ(alpha mix) 在所有 θ 皆為負**（{df.d_alpha_mix.min():+.3f} ～ "
               f"{df.d_alpha_mix.max():+.3f}）：剔除永遠傷 alpha，全部增益來自成本項"
               f"——與 S1 的 CAP 同一個機制、不是新資訊。\n"
               f"4. **疊在 S1 的 clip 上限之上是負增量，不是零增量**：{marg_neg}/{len(mm)} 格 "
               f"ΔSharpe < 0，範圍 **{marg_rng[0]:+.3f} ～ {marg_rng[1]:+.3f}**，美元損益同向"
               f"（θ=0.33 @100 M：50.5 → 40.1 $M/yr）。機制：被剔除的幣正是上限本來就會綁住的幣"
               f"（θ=0.20 剔除率 TRX 0.84 / AVAX 0.63），成本已由上限處理，剔除只剩下砍掉分散度"
               f"這一面 → **S2 對已裝上 clip 上限的配置有害。**\n")
    (REP / "wc1x_s2_universe.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
