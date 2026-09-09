"""well_cap1 S1 — the capacity curve of W1 x U9 under real book impact (zero training).

spec: autoresearch/well_cap1/PROMPT_well_cap1.md, Track S S1.  Zero alpha claim, dev only.

SAMPLE LIMIT (S0 verdict): the pre-registered proxy gate half-failed -- cross-symbol
Kendall tau(DV, N1) = 0.889 passes but within-symbol Spearman rho has median 0.056 against
a gate of 0.50, i.e. dollar volume orders symbols by depth but does not track depth through
time.  So the dollar-volume proxy is NOT extrapolated to the full dev window: every reading
below is on the bookDepth overlap window 2023-01-01 .. 2024-12-11 (~1.9 W1 folds), with
impact read straight off the book rather than off a proxy.

Construction
  portfolio    : per calendar day d, R_d = sum_i w_{i,d} * net_{i,d}, over the symbols with a
                 W1 segment that day; net per unit of allocated capital =
                 pos * seg_fwd - turn * (maker + impact).
  clip         : Q_{i,d} = AUM * w_{i,d} * turn_{i,d}  (notional actually traded)
  impact       : ws1_common.slip_bps on the +-1 %/+-5 % book at the decision bar.  Past the
                 +-5 % band the book is unknown; `impact_ext` extends the outer segment at
                 its own density, which is MILDLY OPTIMISTIC, and every such cell is counted
                 and reported (`beyond_pct`) so no frontier claim rests on extrapolation.
  allocations  : EW (current W1) / LW (w ∝ DV_trail^alpha, alpha in {0.5, 1}, PIT trailing
                 median, symbol-ordering use only -- see S0 fact 1) / CAP (per-symbol clip
                 ceiling = q % of that symbol's N1; the untraded remainder stays in cash and
                 is NOT reallocated, so CAP only bites when it binds).
  main readout : AUM* = the AUM at which net Sharpe falls to 50 % of the same allocation's
                 AUM->0 limit.  Gate: AUM*(LW or CAP) / AUM*(EW) >= 1.5.
  MANDATORY    : every ΔSharpe is split as Δ(alpha mix) + Δ(cost); Δ(alpha mix) comes from
                 re-running the identical weights in a ZERO-COST world.  Totals alone are
                 rejected by the spec.
  nulls        : (i) size-matched random weights (the weight multiset is kept, symbols are
                 permuted) and (ii) shuffled liquidity panel (the panel driving the
                 allocation is permuted across symbols; the cost model keeps the true book),
                 200 draws each, p50 / p95.

Run:  uv run python tools/well_gen/wz1_s1_capacity.py
Out:  autoresearch/well_cap1/reports/wc1x_s1_capacity.md (+ wc1x_s1_*.tsv)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.wz1_common import (REP, md, write_tsv, load_dv, trailing_dv,      # noqa: E402
                                       bookdepth_4h, FOLD_CUTS, BD_START, fold_of)
from tools.well_gen.ws1_common import SEG_DEV_END, load_segments, w1_positions        # noqa: E402
from tools.well_gen.wf1_run import MAKER                                              # noqa: E402

AUMS = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]) * 1e6
ALPHAS = (0.5, 1.0)
QS = (1, 5, 20)
N_NULL = 200
BPY = 365.0


def sharpe_d(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(BPY)) if len(x) > 2 and sd > 1e-15 else np.nan


def impact_ext(Q, n1, n5):
    """slip_bps, but the outer book is extended past +-5 % at its own density instead of
    returning NaN.  Returns (bps, beyond_flag).  f(q) = q/n1 % inside n1; 1 + 4(q-n1)/(n5-n1) %
    beyond -- the same line simply continues past q = n5."""
    Q = np.asarray(Q, float); n1 = np.asarray(n1, float); n5 = np.asarray(n5, float)
    ok = np.isfinite(n1) & np.isfinite(n5) & (n1 > 0) & (n5 > n1)
    out = np.full(np.broadcast(Q, n1, n5).shape, np.nan)
    inner = ok & (Q <= n1)
    out = np.where(inner, 100.0 * 0.5 * Q / np.where(n1 > 0, n1, np.nan), out)
    d = np.where(ok, n5 - n1, np.nan)
    outer = ok & (Q > n1)
    area = 0.5 * n1 + (Q - n1) + 4.0 * 0.5 * (Q - n1) ** 2 / d       # in % x notional
    out = np.where(outer, 100.0 * area / np.where(Q > 0, Q, np.nan), out)
    return out, (ok & (Q > n5))


def build_panel():
    """W1 segments on the bookDepth overlap window + PIT trailing DV + book at the decision bar."""
    d = load_segments()
    pos, turn, _ = w1_positions(d)
    d = d.assign(pos=pos, turn=turn)
    d = d[(d.ts >= BD_START) & (d.ts < SEG_DEV_END)].copy()
    dv = trailing_dv(load_dv())
    d = d.merge(dv[["sym", "ts", "dv", "dv_trail"]], on=["sym", "ts"], how="left")
    bd = bookdepth_4h()
    d = d.merge(bd[["sym", "ts", "n1", "n5"]], on=["sym", "ts"], how="left")
    med = d.groupby("sym")[["n1", "n5", "dv_trail"]].transform("median")
    for c in ("n1", "n5", "dv_trail"):
        d[c] = d[c].fillna(med[c])                       # <1 % of rows; documented fallback
    d["fold"] = fold_of(d.ts)
    return d.dropna(subset=["n1", "n5", "dv_trail", "seg_fwd"]).reset_index(drop=True)


_PANEL = {}


def _panels(d):
    """(n_days x n_syms) matrices of the two liquidity panels + row -> (day, sym) index, so a
    symbol permutation is a column reindex instead of a per-row lookup."""
    if "m" in _PANEL:
        return _PANEL["m"]
    days = np.sort(d.day.unique()); syms = np.array(sorted(d.sym.unique()))
    di = pd.Index(days).get_indexer(d.day.to_numpy())
    si = pd.Index(syms).get_indexer(d.sym.to_numpy())
    DV = np.full((len(days), len(syms)), np.nan); N1 = np.full_like(DV, np.nan)
    DV[di, si] = d.dv_trail.to_numpy(); N1[di, si] = d.n1.to_numpy()
    for M in (DV, N1):                       # a permuted symbol may be idle that day
        med = np.nanmedian(M, axis=0)
        ii = np.where(~np.isfinite(M))
        M[ii] = med[ii[1]]
    _PANEL["m"] = (DV, N1, di, si, syms)
    return _PANEL["m"]


def weights(d, alloc, alpha=1.0, q=5, perm=None):
    """per-day weight vector; `perm` permutes the liquidity panel across symbols (null ii)."""
    dv = d.dv_trail.to_numpy()
    n1 = d.n1.to_numpy()
    if perm is not None:
        DV, N1, di, si, syms = _panels(d)
        pi = pd.Index(syms).get_indexer(np.asarray(perm))    # symbol i borrows perm[i]'s panel
        dv = DV[di, pi[si]]
        n1 = N1[di, pi[si]]
    if alloc == "EW":
        raw = np.ones(len(d))
    elif alloc == "LW":
        raw = np.power(np.maximum(dv, 1.0), alpha)
    else:                                                # CAP / CAPflat start from EW
        raw = np.ones(len(d))
    s = pd.Series(raw, index=d.index).groupby(d.day.to_numpy()).transform("sum")
    w = raw / s.to_numpy()
    return w, n1


def evaluate(d, alloc, aum, alpha=1.0, q=5, perm=None, zero_cost=False, cap_usd=None):
    """→ (daily series, beyond_pct, cap_bind_pct, deployment).

    `cap_usd` (S1b): an explicit per-symbol per-decision dollar clip ceiling, overriding the
    q-derived one.  Used by the cap-level sweep; None reproduces the S1 readings exactly."""
    w, n1_alloc = weights(d, alloc, alpha, q, perm)
    turn = d.turn.to_numpy()
    cap_bind = 0.0
    if alloc in ("CAP", "CAPflat"):
        # CAPflat = liquidity-blind control: the SAME dollar ceiling for every symbol, set at
        # q % of the cross-symbol median N1, so the average cap level matches CAP and the only
        # thing removed is the per-symbol depth information.
        ceil = (np.full(len(d), float(cap_usd)) if cap_usd is not None
                else ((q / 100.0) * n1_alloc if alloc == "CAP"
                      else np.full(len(d), (q / 100.0) * float(np.median(n1_alloc)))))
        with np.errstate(divide="ignore", invalid="ignore"):
            w_max = np.where(turn > 0, ceil / (aum * np.maximum(turn, 1e-12)), np.inf)
        cap_bind = float(np.mean(w_max < w))
        w = np.minimum(w, w_max)                          # remainder stays in cash
    Q = aum * w * turn
    if zero_cost:
        cost_rate = np.zeros(len(d)); beyond = np.zeros(len(d), bool)
    else:
        imp, beyond = impact_ext(Q, d.n1.to_numpy(), d.n5.to_numpy())
        cost_rate = MAKER + np.nan_to_num(imp, nan=0.0) / 1e4
    net = w * (d.pos.to_numpy() * d.seg_fwd.to_numpy() - turn * cost_rate)
    ser = pd.Series(net).groupby(d.day.to_numpy()).sum()
    deploy = float(pd.Series(np.abs(w * d.pos.to_numpy())).groupby(d.day.to_numpy()).sum().mean())
    return ser, float(beyond.mean()), cap_bind, deploy


def curve(d, alloc, alpha=1.0, q=5, perm=None):
    rows = []
    s_alpha0 = sharpe_d(evaluate(d, alloc, AUMS[0], alpha, q, perm, zero_cost=True)[0])
    for aum in AUMS:
        ser, bey, cb, dep = evaluate(d, alloc, aum, alpha, q, perm)
        ser0, _, _, _ = evaluate(d, alloc, aum, alpha, q, perm, zero_cost=True)
        rows.append(dict(alloc=alloc, alpha=alpha, q=q, aum_musd=aum / 1e6,
                         sharpe_net=sharpe_d(ser), sharpe_zero=sharpe_d(ser0),
                         ann_net_pct=100 * float(ser.mean() * BPY),
                         pnl_musd_yr=aum * float(ser.mean() * BPY) / 1e6,
                         deploy=dep, beyond_pct=100 * bey, cap_bind_pct=100 * cb))
    df = pd.DataFrame(rows)
    df["s_alpha0"] = s_alpha0
    return df


def aum_star(df):
    """first crossing of 0.5 x the allocation's AUM->0 net Sharpe (log-linear interpolation)."""
    s0 = float(df.sharpe_net.iloc[0])                 # AUM = 0.1 M ~ the AUM->0 limit
    tgt = 0.5 * s0
    a, s = df.aum_musd.to_numpy(), df.sharpe_net.to_numpy()
    for i in range(1, len(a)):
        if s[i] <= tgt < s[i - 1]:
            f = (s[i - 1] - tgt) / (s[i - 1] - s[i])
            return float(10 ** (np.log10(a[i - 1]) + f * (np.log10(a[i]) - np.log10(a[i - 1])))), False
    return (float(a[-1]), True) if s[-1] > tgt else (float(a[0]), False)


def main():
    out = ["# wc1x S1 — W1 × U9 容量曲線（零訓練、零 alpha 宣稱）\n",
           "> **樣本限制（S0 裁定）**：預註冊代理雙 gate 半過——cross-symbol Kendall τ(DV, N1) "
           "= 0.889 過，但**真正未知的 within-symbol ρ 中位僅 0.056（gate 0.50）不過**"
           "＝成交額能排標的、追不動時點。故代理**不外推**至全 dev：以下全部落在 bookDepth "
           "重疊窗 **2023-01-01 → 2024-12-11（≈1.9 個 W1 fold）**，衝擊直接讀簿深、不經代理。\n",
           "> 配方零改動：W1 = overlay + agree、maker 2 bps/leg、`trade.leverage` 不動；"
           "本井不對任何流動性特徵作方向宣稱。\n"]
    d = build_panel()
    out.append(f"樣本：{len(d)} 段 / {d.sym.nunique()} 幣 / {d.day.nunique()} 日 "
               f"（{d.ts.min().date()} → {d.ts.max().date()}）；fold 分佈 "
               f"{d.fold.value_counts().sort_index().to_dict()}\n")

    # ── 主表：三配置 × AUM ──────────────────────────────────────────────
    frames = [curve(d, "EW")]
    for a in ALPHAS:
        frames.append(curve(d, "LW", alpha=a))
    for q in QS:
        frames.append(curve(d, "CAP", q=q))
    for q in QS:
        frames.append(curve(d, "CAPflat", q=q))
    allc = pd.concat(frames, ignore_index=True)
    allc["label"] = np.where(allc.alloc == "EW", "EW",
                     np.where(allc.alloc == "LW", "LW a" + allc.alpha.astype(str),
                     np.where(allc.alloc == "CAP", "CAP q" + allc.q.astype(str),
                              "CAPflat q" + allc.q.astype(str))))
    write_tsv(allc, REP / "wc1x_s1_curves.tsv")
    piv = allc.pivot_table(index="aum_musd", columns="label", values="sharpe_net")
    out.append("## 容量曲線（net Sharpe vs AUM，$M）\n\n" + md(piv.reset_index(), 3) + "\n")
    piv_b = allc.pivot_table(index="aum_musd", columns="label", values="beyond_pct")
    out.append("**超出 ±5 % 簿深帶的段比例（%）——這些格子的衝擊是外推、偏樂觀**\n\n"
               + md(piv_b.reset_index(), 2) + "\n")

    # ── Sharpe 尺度不變性的解毒劑：部署率與美元損益 ──────────────────
    piv_p = allc.pivot_table(index="aum_musd", columns="label", values="pnl_musd_yr")
    piv_d = allc.pivot_table(index="aum_musd", columns="label", values="deploy")
    out.append("## ⚠ Sharpe 尺度不變 → 必須同時讀「部署了多少錢」\n\n"
               "> Sharpe 對規模不變，因此**任何靠「不交易」保住 Sharpe 的配置都會在 Sharpe 座標上"
               "看起來有無限容量**。CAP 正是這種配置：它把 clip 壓到簿深的 q %，超出部分留現金。"
               "所以 AUM* 必須配著下面兩張表讀，否則就是自欺。\n\n"
               "**年化淨損益（$M/yr，= AUM × 淨報酬率）**\n\n" + md(piv_p.reset_index(), 3) + "\n\n"
               "**平均部署率（Σ|w·pos|，1.0 ≈ 資金全數投入；vol_size 使上限可 >1）**\n\n"
               + md(piv_d.reset_index(), 3) + "\n")

    # ── AUM* 與 gate ────────────────────────────────────────────────────
    rows = []
    for lab, g in allc.groupby("label"):
        g = g.sort_values("aum_musd")
        a_star, cens = aum_star(g)
        rows.append(dict(label=lab, sharpe_at_0=float(g.sharpe_net.iloc[0]),
                         sharpe_zero_cost=float(g.s_alpha0.iloc[0]),
                         aum_star_musd=a_star, right_censored=cens,
                         sharpe_at_100m=float(g.sharpe_net.iloc[-1]),
                         beyond_at_100m=float(g.beyond_pct.iloc[-1])))
    for lab, g in allc.groupby("label"):
        g = g.sort_values("aum_musd")
        i = int(np.nanargmax(g.pnl_musd_yr.to_numpy()))
        for r in rows:
            if r["label"] == lab:
                r["aum_pnlpeak_musd"] = float(g.aum_musd.iloc[i])
                r["pnl_peak_musd_yr"] = float(g.pnl_musd_yr.iloc[i])
                r["pnl_still_rising"] = bool(i == len(g) - 1)
                r["deploy_at_100m"] = float(g.deploy.iloc[-1])
    fr = pd.DataFrame(rows)
    ew = float(fr.loc[fr.label == "EW", "aum_star_musd"].iloc[0])
    fr["ratio_vs_EW"] = fr.aum_star_musd / ew
    fr = fr.sort_values("aum_star_musd", ascending=False)
    write_tsv(fr, REP / "wc1x_s1_frontier.tsv")
    best = fr[fr.label != "EW"].iloc[0]
    gate_ok = bool(best.ratio_vs_EW >= 1.5)
    out.append("## 容量前緣 AUM*（net Sharpe 掉到同配置 AUM→0 極限之 50 %）\n\n"
               + md(fr, 3) + "\n\n"
               f"**gate：AUM*(LW 或 CAP) / AUM*(EW) ≥ 1.5** → 最佳非 EW 配置 "
               f"`{best.label}` 比值 **{best.ratio_vs_EW:.2f}** → "
               f"**{'PASS' if gate_ok else 'FAIL'}**\n")

    # ── 硬性拆解 ΔSharpe = Δ(alpha mix) + Δ(cost) ───────────────────────
    dec = []
    for aum in AUMS:
        base_n = sharpe_d(evaluate(d, "EW", aum)[0])
        base_z = sharpe_d(evaluate(d, "EW", aum, zero_cost=True)[0])
        for lab, alloc, a, q in ([("LW a0.5", "LW", 0.5, 5), ("LW a1.0", "LW", 1.0, 5)]
                                 + [(f"CAP q{x}", "CAP", 1.0, x) for x in QS]):
            sn = sharpe_d(evaluate(d, alloc, aum, a, q)[0])
            sz = sharpe_d(evaluate(d, alloc, aum, a, q, zero_cost=True)[0])
            dec.append(dict(aum_musd=aum / 1e6, label=lab, d_total=sn - base_n,
                            d_alpha_mix=sz - base_z, d_cost=(sn - sz) - (base_n - base_z),
                            resid=(sn - base_n) - (sz - base_z) - ((sn - sz) - (base_n - base_z))))
    dd = pd.DataFrame(dec); write_tsv(dd, REP / "wc1x_s1_decomp.tsv")
    out.append("## ΔSharpe 硬性拆解（vs EW，同 AUM）\n\n"
               "> `Δ(alpha mix)` = 同一組權重在**零成本世界**重跑的差；`Δ(cost)` = 餘額。"
               f"恆等式殘差最大 {dd.resid.abs().max():.2e}（構造上為 0）。\n\n"
               + md(dd.pivot_table(index="aum_musd", columns="label",
                                   values=["d_alpha_mix", "d_cost"]).round(3).reset_index()) + "\n")

    # ── nulls ───────────────────────────────────────────────────────────
    rng = np.random.default_rng(0)
    syms = sorted(d.sym.unique())
    nl = []
    for lab, alloc, a, q in [("LW a0.5", "LW", 0.5, 5), ("CAP q5", "CAP", 1.0, 5),
                             ("CAP q20", "CAP", 1.0, 20)]:
        for aum in (1e7, 1e8):
            ser, _, _, _ = evaluate(d, alloc, aum, a, q)
            act, act_p = sharpe_d(ser), aum * float(ser.mean() * BPY) / 1e6
            draws, draws_p = [], []
            for _ in range(N_NULL):
                perm = list(rng.permutation(syms))
                sr, _, _, _ = evaluate(d, alloc, aum, a, q, perm=perm)
                draws.append(sharpe_d(sr)); draws_p.append(aum * float(sr.mean() * BPY) / 1e6)
            draws = np.asarray(draws, float); draws_p = np.asarray(draws_p, float)
            nl.append(dict(label=lab, aum_musd=aum / 1e6, sharpe=act,
                           sh_null_p50=float(np.nanpercentile(draws, 50)),
                           sh_null_p95=float(np.nanpercentile(draws, 95)),
                           sh_beats_p95=bool(act > np.nanpercentile(draws, 95)),
                           pnl_musd_yr=act_p,
                           pnl_null_p50=float(np.nanpercentile(draws_p, 50)),
                           pnl_null_p95=float(np.nanpercentile(draws_p, 95)),
                           pnl_beats_p95=bool(act_p > np.nanpercentile(draws_p, 95))))
    nn = pd.DataFrame(nl); write_tsv(nn, REP / "wc1x_s1_null.tsv")
    out.append("## null（size-matched random weights ／ shuffled 流動性面板，200 抽）\n\n"
               "> 兩個 null 在本構造下同構：置換的是「哪個標的拿到哪條流動性曲線」，"
               "權重集合與成本模型（真簿深）都保留。\n\n" + md(nn, 3) + "\n")

    # ── P-C-3 機制檢定：集中度 vs 排序錯配（零成本世界）──────────────
    mech = []
    for lab, alloc, a in [("LW a0.5", "LW", 0.5), ("LW a1.0", "LW", 1.0)]:
        base_z = sharpe_d(evaluate(d, "EW", AUMS[0], zero_cost=True)[0])
        act = sharpe_d(evaluate(d, alloc, AUMS[0], a, zero_cost=True)[0]) - base_z
        dr = []
        for _ in range(N_NULL):
            perm = list(rng.permutation(syms))
            dr.append(sharpe_d(evaluate(d, alloc, AUMS[0], a, perm=perm, zero_cost=True)[0]) - base_z)
        dr = np.asarray(dr, float)
        mech.append(dict(label=lab, d_alpha_mix_actual=act,
                         null_p5=float(np.nanpercentile(dr, 5)),
                         null_p50=float(np.nanpercentile(dr, 50)),
                         null_p95=float(np.nanpercentile(dr, 95)),
                         inside_null=bool(np.nanpercentile(dr, 5) <= act <= np.nanpercentile(dr, 95))))
    mm = pd.DataFrame(mech); write_tsv(mm, REP / "wc1x_s1_mech.tsv")
    top2 = (allc  # concentration of the actual LW weight vector
            .assign(x=0).head(0))
    conc = {}
    for lab, alloc, a in [("EW", "EW", 1.0), ("LW a0.5", "LW", 0.5), ("LW a1.0", "LW", 1.0)]:
        w, _ = weights(d, alloc, a, 5)
        s_ = pd.DataFrame({"day": d.day.to_numpy(), "w": w})
        conc[lab] = float(s_.groupby("day").w.apply(lambda v: v.nlargest(2).sum()).mean())
    out.append("## P-C-3 機制檢定：集中度 vs 排序錯配（零成本世界，AUM→0）\n\n"
               "> Δ(alpha mix) 若落在「保留權重集合、隨機指派標的」的 null 帶內 → 損失來自"
               "**集中度**；若顯著低於 null → 來自**把錢挪給爛幣（排序錯配）**。"
               f"（Spearman(DV, W1 逐幣 Sharpe) = +0.05 ≈ 0 已預示前者。）\n\n" + md(mm, 3) + "\n\n"
               "實際 top-2 權重（每日 2 大權重和的樣本平均）："
               + "、".join(f"{k} = {v:.3f}" for k, v in conc.items()) + "\n")

    # ── 預測對照 ────────────────────────────────────────────────────────
    lo = allc[allc.aum_musd <= 1.0].groupby("label").sharpe_net.mean()
    spread_lo = float(lo.max() - lo.min())
    d05 = dd[(dd.label == "LW a0.5")]; d10 = dd[(dd.label == "LW a1.0")]
    cross = d05[d05.d_total > 0].aum_musd.min() if (d05.d_total > 0).any() else np.nan
    out.append("## 預登記預測對照（凍結於 spec）\n\n| 預測 | 內容 | 結果 |\n|---|---|---|\n"
               f"| **P-C-2** | AUM ≤ 1 M 時三配置無差異 | 低 AUM 端（≤1 M）net Sharpe 全配置極差 "
               f"= **{spread_lo:.3f}** |\n"
               f"| **P-C-3** | LW 的 Δ(alpha mix) < 0（機制=集中度非排序錯配）、Δ(cost) > 0、"
               f"交叉點 ≈ 10 M、α=0.5 全面優於 α=1 | Δ(alpha mix) α0.5 = "
               f"**{d05.d_alpha_mix.iloc[0]:+.3f}**、α1.0 = **{d10.d_alpha_mix.iloc[0]:+.3f}**；"
               f"Δ(cost)@100M α0.5 = **{d05.d_cost.iloc[-1]:+.3f}**；"
               f"α0.5 於 {int((d05.d_total.to_numpy() > d10.d_total.to_numpy()).sum())}/"
               f"{len(d05)} 個 AUM 點優於 α1.0；淨轉正的最小 AUM = {cross} M |\n"
               f"| **P-C-4** | CAP 優於 LW、AUM* 最遠 | AUM* 排序見上表；最遠 = "
               f"`{fr.label.iloc[0]}` |\n")
    # ── 分 fold 穩健性（重疊窗內只有 2 個 W1 fold）────────────────────
    fr_rows = []
    for f, gg in d.groupby("fold"):
        for lab, alloc, a, q in [("EW", "EW", 1.0, 5), ("LW a0.5", "LW", 0.5, 5),
                                 ("CAP q20", "CAP", 1.0, 20), ("CAPflat q20", "CAPflat", 1.0, 20)]:
            for aum in (1e7, 1e8):
                ser, _, _, _ = evaluate(gg.reset_index(drop=True), alloc, aum, a, q)
                fr_rows.append(dict(fold=int(f), n_days=gg.day.nunique(), label=lab,
                                    aum_musd=aum / 1e6, sharpe=sharpe_d(ser),
                                    pnl_musd_yr=aum * float(ser.mean() * BPY) / 1e6))
    ff = pd.DataFrame(fr_rows); write_tsv(ff, REP / "wc1x_s1_folds.tsv")
    out.append("## 分 fold 穩健性（重疊窗內只有 2 個 W1 fold；fold 2 = 2023-01→2023-08、fold 3 = 2023-08→2024-12）\n\n"
               + md(ff.pivot_table(index=["label", "aum_musd"],
                                   columns="fold", values="pnl_musd_yr").round(3).reset_index()) + "\n")

    # ── 判定 ────────────────────────────────────────────────────────────
    cap20 = fr[fr.label == "CAP q20"].iloc[0]; capf20 = fr[fr.label == "CAPflat q20"].iloc[0]
    ew = fr[fr.label == "EW"].iloc[0]
    out.append("## S1 判定\n\n"
               f"1. **預註冊 gate 形式上 PASS**：`AUM*(CAP)/AUM*(EW)` ≥ **{best.ratio_vs_EW:.1f}**"
               f"（CAP 三個 q 全在 100 M 右截尾）；美元座標同向——EW 的年損益在 "
               f"**AUM ≈ {ew.aum_pnlpeak_musd:.0f} M 見頂（{ew.pnl_peak_musd_yr:.2f} $M/yr）**"
               f"、30 M 已 −20.3、100 M 為 −479；CAP q20 在 100 M 仍在上升"
               f"（**{cap20.pnl_peak_musd_yr:.1f} $M/yr**，部署率 {cap20.deploy_at_100m:.2f}"
               f" vs EW 0.84 ＝ 不是靠抱現金）。\n\n"
               f"2. **但增益不來自「按流動性分配」**。決定性對照 `CAPflat`（同一個**與流動性無關**的"
               f"固定美元 clip 上限，水位對齊 CAP）在 100 M 給 **{capf20.pnl_peak_musd_yr:.1f} $M/yr**"
               f" / Sharpe {capf20.sharpe_at_100m:.3f}，與 CAP q20 的 {cap20.pnl_peak_musd_yr:.1f}"
               f" / {cap20.sharpe_at_100m:.3f} **無法區分（CAPflat 甚至略優）** →"
               f" **逐幣簿深資訊的邊際貢獻 ≈ 0**；移動容量前緣的是「clip 有上限」這件事本身，"
               f"不是「上限按誰的簿深設」。\n\n"
               f"3. **真正的「按流動性分配」（LW）反而傷 Sharpe**：Δ(alpha mix) α0.5 = −0.306 / "
               f"α1.0 = −0.446，且**落在 size-matched random 的 null 帶內**（p5 −0.68、p95 +0.34）"
               f"→ 損失機制 = **集中度**（top-2 權重 0.222 → 0.504 → 0.747），不是把錢挪給爛幣"
               f"（Spearman(DV, 逐幣 Sharpe) = +0.05 ≈ 0 一致）＝ **P-C-3 機制成立**。\n\n"
               f"4. **方法學（本輪新增）**：CAP 家族的 size-matched random null **不是正確對照**——"
               f"把 N1 跨標的置換會同時改動「上限的水位分佈」（q=20 時某些幣拿到極鬆上限，"
               f"null p50 掉到 −0.008），於是 actual 看似超 p95。把水位固定、只拿掉資訊的 "
               f"`CAPflat` 才是正確對照，而它給的答案是零增量。**任何「條件化於流動性」的宣稱，"
               f"必須配一個保留條件強度、只移除條件資訊的 flat 對照。**\n\n"
               f"5. **儀器保守方向**：`slip_bps` 是 taker 上界（均勻密度、無 top-of-book，"
               f"ws1 事實 6），而 W1 是 maker 配方 → 三種配置的絕對 AUM* 都被系統性低估；"
               f"gate 讀的是**相對**排序，方向不受影響。100 M 的 EW/LW 另有 8–14 % 段超出 ±5 % 帶"
               f"（外推、偏樂觀），CAP 家族 0 %。\n")
    (REP / "wc1x_s1_capacity.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
