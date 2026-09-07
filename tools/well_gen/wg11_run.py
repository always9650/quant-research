"""well_gen11 — multi-scale sign-consistency on W1 (spec: autoresearch/well_gen11/design.md, frozen 315b4b1). Zero model, zero RL, dev only.

  signs     : sig_h = sign(C_i − C_{i−k_h}) on the W1-source 4h close at the segment bar i, H = {72,168,336,720,1440}h (k = 18/42/84/180/360)
  direction : always sig168 (= segment sig1);  n_agree = #{h : sig_h == sig168} (1..5, includes itself)
  carriers  : w1v2 = sig × vol_size ; nokeep = w1v2 × agree720 ; full = nokeep × keep_wg2      (mult replaces agree720 on 'full-base' = sig × vol_size × keep)
  arms      : A0 agree720 (reference = carrier itself) | A3 vote = n_agree/5 (primary) | A2 = 1[n_agree>=4] | A1 = 1[n_agree==5]
              A4 band = 1[sig336=sig720=sig168] | A5 slow = 1[sig720=sig1440=sig168] | A6 vote_ex72 = n_agree(ex 72h)/4 | A7 stacked = agree720 × n_agree/5
  nulls     : shuffled-multiplier (within symbol, 300) ; shifted-sign (each extra horizon's sign series rolled within symbol by 30–90 days, 300) ; ex-2021 versions
  gate(A3@full) : Δ > both null p95 ∧ ex-2021 Δ > both ex-2021 null p95 ∧ years majority ∧ exposure ≥ 0.35 ∧ per-symbol Δ ≥ 6/9
Phases: --phase p0 (sign audit) | p1 (vote monotonicity + per-horizon agree vs shifted-sign null) | p2 (8 arms × 3 carriers econ gate).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg8_common import (ROOT, load_daily, load_segments, seg_folds, basket, stats_block, wg2_keep, MAKER, TAKER, sharpe)   # noqa
from wg9_common import load_ohlc

OUTD = ROOT / "autoresearch" / "well_gen11"; H = {72: 18, 168: 42, 336: 84, 720: 180, 1440: 360}

def add_signs(seg):
    seg = seg.copy(); cols = {h: np.full(len(seg), np.nan) for h in H}
    for s, g in seg.groupby("sym"):
        px = load_ohlc(s); C = px.C.to_numpy(); pos = {t: i for i, t in enumerate(px.index)}; idx = np.array([pos.get(t, -1) for t in g.ts])
        for h, k in H.items():
            ok = idx >= k; v = np.full(len(g), np.nan); v[ok] = np.sign(C[idx[ok]] - C[idx[ok] - k]); cols[h][g.index] = v
    for h in H: seg[f"s{h}"] = cols[h]
    S = np.stack([seg[f"s{h}"].to_numpy() for h in H], 1); d = seg.s168.to_numpy()[:, None]
    seg["n_agree"] = np.where(np.isfinite(S).all(1), (S == d).sum(1), np.nan)
    seg["n_agree_ex72"] = np.where(np.isfinite(S).all(1), (S[:, 1:] == d).sum(1), np.nan)
    return seg

def prepare():
    P = load_daily(); seg = add_signs(load_segments()); folds = seg_folds(P, seg); va = np.concatenate([f[1] for f in folds])
    ok = np.zeros(len(seg), bool); ok[va] = True; ok &= (seg.sig1 != 0).to_numpy() & np.isfinite(seg.n_agree).to_numpy()
    kw = np.nan_to_num(wg2_keep(seg), nan=1.0); S = seg[ok].reset_index(drop=True); S["keep_wg2"] = kw[ok]
    return seg, S

def multipliers(S):
    a = {h: (S[f"s{h}"] == S.s168).to_numpy().astype(float) for h in H}; n = S.n_agree.to_numpy(); n4 = S.n_agree_ex72.to_numpy()
    return {"A0_agree720": a[720], "A3_vote": n / 5.0, "A2_ge4": (n >= 4).astype(float), "A1_unanimity": (n == 5).astype(float),
            "A4_band336_720": a[336] * a[720], "A5_slow720_1440": a[720] * a[1440], "A6_vote_ex72": n4 / 4.0, "A7_stacked": a[720] * n / 5.0}

def delta_stats(S, base_pos, mult, n_null, rng, shifted_fn=None, ref_pos=None, cond=None):
    """Δ = Sharpe_mf(base × mult) − Sharpe_mf(ref) (ref defaults to base). Nulls are Δ vs the SAME ref:
    shuffled = mult permuted within symbol (and within `cond` groups, e.g. agree720 value, so the reference structure is kept);
    shifted  = shifted_fn(rng) multiplier (extra horizons' sign series rolled within symbol)."""
    ref_pos = base_pos if ref_pos is None else ref_pos
    o, _ = basket(S, base_pos * mult, MAKER); b, _ = basket(S, ref_pos, MAKER); m21 = b.index.year != 2021
    d = sharpe(o) - sharpe(b); d21 = sharpe(o[m21]) - sharpe(b[m21]); yd = {int(y): round(sharpe(o[o.index.year == y]) - sharpe(b[b.index.year == y]), 3) for y in sorted(set(b.index.year))}
    sym = S.sym.to_numpy(); key = sym if cond is None else np.char.add(sym.astype(str), np.asarray(cond).astype(int).astype(str))
    groups = {s: np.where(key == s)[0] for s in np.unique(key)}; nb, nb21 = [], []
    for _ in range(n_null):
        m2 = mult.copy()
        for s, ix in groups.items(): m2[ix] = mult[ix][rng.permutation(len(ix))]
        oo, _ = basket(S, base_pos * m2, MAKER); nb.append(sharpe(oo) - sharpe(b)); nb21.append(sharpe(oo[m21]) - sharpe(b[m21]))
    r = dict(dSharpe=d, null_p95=float(np.percentile(nb, 95)), null_mean=float(np.mean(nb)), ex2021_d=d21, null21_p95=float(np.percentile(nb21, 95)), yearly_d=yd, years_improved=int(sum(v > 0 for v in yd.values())))
    if shifted_fn is not None:
        ns, ns21 = [], []
        for _ in range(n_null):
            m2 = shifted_fn(rng); oo, _ = basket(S, base_pos * m2, MAKER); ns.append(sharpe(oo) - sharpe(b)); ns21.append(sharpe(oo[m21]) - sharpe(b[m21]))
        r["shift_p95"] = float(np.percentile(ns, 95)); r["shift_mean"] = float(np.mean(ns)); r["shift21_p95"] = float(np.percentile(ns21, 95))
    per = {}; sg = {s: np.where(sym == s)[0] for s in np.unique(sym)}
    for s, ix in sg.items():
        Ss = S.iloc[ix]; oo, _ = basket(Ss, (base_pos * mult)[ix], MAKER); bb, _ = basket(Ss, ref_pos[ix], MAKER); per[s] = round(sharpe(oo) - sharpe(bb), 3)
    r["per_sym_d"] = per; r["sym_pos"] = int(sum(v > 0 for v in per.values()))
    r["expo"] = float(((base_pos * mult) != 0).mean()); r["keep_rate"] = float(mult.mean()); r["sharpe_mf"] = sharpe(o); r["ann_pct"] = float(o.mean() * 365 * 100)
    return r

def shifted_maker(S, arm, rng_days=(30, 90), keep=(168,)):
    """Return fn(rng) → multiplier with every horizon not in `keep` circularly rolled within symbol (sig168 always kept)."""
    sym = S.sym.to_numpy(); groups = {s: np.where(sym == s)[0] for s in np.unique(sym)}
    def fn(rng):
        S2 = S.copy()
        for h in H:
            if h in keep or h == 168: continue
            v = S2[f"s{h}"].to_numpy().copy()
            for s, ix in groups.items(): v[ix] = np.roll(v[ix], int(rng.integers(rng_days[0], rng_days[1] + 1)))
            S2[f"s{h}"] = v
        Sm = np.stack([S2[f"s{h}"].to_numpy() for h in H], 1); d = S2.s168.to_numpy()[:, None]
        S2["n_agree"] = (Sm == d).sum(1); S2["n_agree_ex72"] = (Sm[:, 1:] == d).sum(1)
        return multipliers(S2)[arm]
    return fn

# ─────────────────────────── phases ───────────────────────────
def p0(seg, S, w):
    w("# P0 — 多尺度符號對齊審計（well_gen11）\n")
    w(f"W1 dev 段表 {len(seg)} 段；比較窗（wg8 valid 聯集 ∧ sig1≠0 ∧ 五 horizon 全定義）{len(S)} 段（{S.ts.min().date()} → {S.ts.max().date()}）。")
    w("\n| 檢查 | 值 | 判定 |"); w("|---|---|---|")
    e1 = float((seg.s168[np.isfinite(seg.s168)] == seg.sig1[np.isfinite(seg.s168)]).mean()); w(f"| sig168（4h Close 重算）= 段表 sig1 逐段一致率 | {e1:.4f} | {'PASS' if e1 > 0.999 else 'FAIL'} |")
    e2 = float((seg.s720[np.isfinite(seg.s720)] == seg.sig7[np.isfinite(seg.s720)]).mean()); w(f"| sig720 = 段表 sig7 逐段一致率 | {e2:.4f} | {'PASS' if e2 > 0.999 else 'FAIL'} |")
    for h in H: w(f"| s{h} 定義比例（全表 / 比較窗） | {np.isfinite(seg[f's{h}']).mean():.3f} / {np.isfinite(S[f's{h}']).mean():.3f} | 1440h 需 360 根歷史 |")
    w(f"| 比較窗 n_agree 分佈 | {S.n_agree.value_counts().sort_index().to_dict()} | — |")
    w(f"| agree720 比例（= W1v2_full 曝險基礎） | {(S.s720 == S.s168).mean():.3f} | wg2 曝險 66% 同量 |")
    cm = pd.DataFrame({h: (S[f"s{h}"] == S.s168).astype(float) for h in H}).corr().round(2); w("\n各 horizon 與 sig168 同號指標的相關矩陣：\n"); w("| h | " + " | ".join(str(c) for c in cm.columns) + " |"); w("|---|" + "---|" * len(cm.columns)); [w(f"| {i} | " + " | ".join(f"{v:.2f}" for v in cm.loc[i]) + " |") for i in cm.index]
    w("\nshifted-sign null：每個額外 horizon 的符號序列於各幣內循環平移 30–90 個段（≈ 30–90 日，段頻率 24h），不跨 dev 界（循環於比較窗內）。\n\n## 紀律\n零 RL、零 frozen 讀取；所有符號用 bar i 及之前的 Close；方向永遠 = sig168；keep_wg2 沿用 wg2 年度 WF。")

def p1(seg, S, w, rng, n_null):
    w("# P1 — 投票單調性與各 horizon 單獨 agree（well_gen11）\n")
    sig, vs, kw = S.sig1.to_numpy().astype(float), S.vol_size.to_numpy(), S.keep_wg2.to_numpy(); prev = pd.Series(sig * vs, index=S.index).groupby(S.sym).shift(1).fillna(0.0).to_numpy()
    seg_mf = (sig * vs * S.seg_fwd.to_numpy() - np.abs(sig * vs - prev) * MAKER - sig * vs * S.fund_sum.to_numpy()) * 1e4
    w("## 1. n_agree 分組（w1v2 倉位、段 mf bps；比較窗）\n"); w("| n_agree | n 段 | 比例 | mean bps | median bps | 日籃 Sharpe（只持該組） |"); w("|---|---|---|---|---|---|")
    means = []
    for n in range(1, 6):
        m = S.n_agree.to_numpy() == n; d, _ = basket(S, sig * vs * m, MAKER); means.append(seg_mf[m].mean())
        w(f"| {n} | {int(m.sum())} | {m.mean():.3f} | {seg_mf[m].mean():+.1f} | {np.median(seg_mf[m]):+.1f} | {sharpe(d):+.3f} |")
    mono = int(sum(np.diff(means) > 0)); rho = spearmanr(S.n_agree, seg_mf).correlation
    w(f"\n相鄰組遞增 {mono}/4；Spearman(n_agree, 段 mf) = {rho:+.4f}。**P1 Go** = rho > 0 ∧ 相鄰遞增 ≥ 3/4 → {'Go' if rho > 0 and mono >= 3 else 'NoGo'}。")
    w("\n排除 72h 的 n_agree（1..4）：\n"); w("| n_agree_ex72 | n | mean bps | Sharpe |"); w("|---|---|---|---|")
    for n in range(1, 5):
        m = S.n_agree_ex72.to_numpy() == n; d, _ = basket(S, sig * vs * m, MAKER); w(f"| {n} | {int(m.sum())} | {seg_mf[m].mean():+.1f} | {sharpe(d):+.3f} |")
    w("\n## 2. 各 horizon 單獨 agree 濾網（sig168 ∧ sig_h）於 w1v2 載體：Δ vs w1v2、shuffled 與 shifted-sign null（300）\n")
    w("| horizon | keep rate | ΔSharpe_mf | shuffled p95 | shifted p95 | ex-2021 Δ（shifted p95） | 逐年 Δ | 年數 | 逐幣正 |"); w("|---|---|---|---|---|---|---|---|---|")
    rows = []
    for h in H:
        if h == 168: continue
        mult = (S[f"s{h}"] == S.s168).to_numpy().astype(float); sym = S.sym.to_numpy(); groups = {s: np.where(sym == s)[0] for s in np.unique(sym)}
        def fn(rng, h=h):
            v = S[f"s{h}"].to_numpy().copy()
            for s, ix in groups.items(): v[ix] = np.roll(v[ix], int(rng.integers(30, 91)))
            return (v == S.s168.to_numpy()).astype(float)
        r = delta_stats(S, sig * vs, mult, n_null, rng, shifted_fn=fn); r["horizon"] = h; rows.append(r)
        w(f"| {h}h | {r['keep_rate']:.3f} | **{r['dSharpe']:+.3f}** | {r['null_p95']:+.3f} | {r['shift_p95']:+.3f} | {r['ex2021_d']:+.3f}（{r['shift21_p95']:+.3f}） | {r['yearly_d']} | {r['years_improved']}/4 | {r['sym_pos']}/9 |")
    pd.DataFrame(rows).to_csv(OUTD / "reports" / "p1_horizons.tsv", sep="\t", index=False)
    return rho > 0 and mono >= 3

def p2(seg, S, w, rng, n_null, extra_bands=True):
    w("# P2 — 八臂 × 三載體經濟 gate（well_gen11；mf 主讀數；Δ 與兩種 null 皆對同名載體參照計）\n")
    w("null 構造：shuffled = 乘數於各幣內、且於 agree720 同值分組內置換（nokeep / full 保留參照的 agree720 結構）；shifted = 720h 以外的額外 horizon 符號序列於各幣內循環平移 30–90 段後重算乘數（w1v2 載體則含 720h 一併平移）。ex-2021 專屬 null 各一。")
    sig, vs, kw = S.sig1.to_numpy().astype(float), S.vol_size.to_numpy(), S.keep_wg2.to_numpy(); M = multipliers(S); a720 = M["A0_agree720"]
    bases = {"w1v2": sig * vs, "nokeep": sig * vs, "full": sig * vs * kw}; refs = {"w1v2": sig * vs, "nokeep": sig * vs * a720, "full": sig * vs * kw * a720}
    rows = []
    w("\n## 1. 載體參照\n"); w("| carrier | gross | maker | taker | mf | ann% | expo |"); w("|---|---|---|---|---|---|---|")
    for c, pos in refs.items():
        r, _ = stats_block(S, pos, c); w(f"| {c} | {r['sharpe_gross']:+.3f} | {r['sharpe_maker']:+.3f} | {r['sharpe_taker']:+.3f} | **{r['sharpe_mf']:+.3f}** | {r['ann_mf_pct']:.1f} | {r['expo']:.3f} |")
    arms = dict(M)
    if extra_bands:
        a = {h: (S[f"s{h}"] == S.s168).to_numpy().astype(float) for h in H}
        arms["A8_band336_720_1440"] = a[336] * a[720] * a[1440]; arms["A9_band72_336_720"] = a[72] * a[336] * a[720]
    w("\n## 2. 各臂（乘數取代 agree720；Δ 對同名載體參照）\n")
    w("| carrier | arm | mult mean | expo | Sharpe_mf | ann% | ΔSharpe | shuffled p95 | shifted p95 | ex-2021 Δ（shuf / shift p95） | 逐年 Δ | 年數 | 逐幣正 | gate |"); w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for cname in ("w1v2", "nokeep", "full"):
        base, ref = bases[cname], refs[cname]; cond = None if cname == "w1v2" else a720; keep = (168,) if cname == "w1v2" else (168, 720)
        for arm, mult in arms.items():
            if arm == "A0_agree720" and cname != "w1v2": continue
            fn = shifted_maker(S, arm, keep=keep) if arm in M and arm != "A0_agree720" else None
            r = delta_stats(S, base, mult, n_null, rng, shifted_fn=fn, ref_pos=ref, cond=cond); r["carrier"] = cname; r["arm"] = arm
            sp, sp21 = r.get("shift_p95", -9.0), r.get("shift21_p95", -9.0)
            r["gate"] = bool(r["dSharpe"] > max(r["null_p95"], sp) and r["ex2021_d"] > max(r["null21_p95"], sp21) and r["years_improved"] * 2 > len(r["yearly_d"]) and r["expo"] >= 0.35 and r["sym_pos"] >= 6); rows.append(r)
            w(f"| {cname} | {arm} | {r['keep_rate']:.3f} | {r['expo']:.3f} | {r['sharpe_mf']:+.3f} | {r['ann_pct']:.1f} | **{r['dSharpe']:+.3f}** | {r['null_p95']:+.3f} | {sp if fn else float('nan'):+.3f} | {r['ex2021_d']:+.3f}（{r['null21_p95']:+.3f} / {sp21 if fn else float('nan'):+.3f}） | {r['yearly_d']} | {r['years_improved']}/4 | {r['sym_pos']}/9 | {'**True**' if r['gate'] else 'False'} |")
    pd.DataFrame(rows).to_csv(OUTD / "reports" / "p2_arms.tsv", sep="\t", index=False)
    # supp: neighbourhood of the band arm — mid horizon ∈ {240, 336, 480} ∧ 720 on full, Δ vs full with conditional shuffled null
    w("\n## 3. 補充：band 臂的鄰近 horizon 穩健性（h_mid ∧ 720h 取代 agree720，full 載體；shuffled null 於 agree720 分組內）\n")
    w("| h_mid | mult mean | expo | Sharpe_mf | ΔSharpe vs full | shuffled p95 | ex-2021 Δ（p95） | 逐年 Δ | 年數 | 逐幣正 |"); w("|---|---|---|---|---|---|---|---|---|---|")
    srows = []
    for hm, k in ((240, 60), (336, 84), (480, 120), (960, 240)):
        v = np.full(len(S), np.nan)
        for s_, g in S.groupby("sym"):
            px = load_ohlc(s_); C = px.C.to_numpy(); pos = {t: i for i, t in enumerate(px.index)}; idx = np.array([pos.get(t, -1) for t in g.ts]); ok = idx >= k
            vv = np.full(len(g), np.nan); vv[ok] = np.sign(C[idx[ok]] - C[idx[ok] - k]); v[g.index] = vv
        mult = np.where(np.isfinite(v), (v == S.s168.to_numpy()).astype(float), 1.0) * a720
        r = delta_stats(S, bases["full"], mult, n_null, rng, ref_pos=refs["full"], cond=a720); r["h_mid"] = hm; srows.append(r)
        w(f"| {hm}h | {r['keep_rate']:.3f} | {r['expo']:.3f} | {r['sharpe_mf']:+.3f} | **{r['dSharpe']:+.3f}** | {r['null_p95']:+.3f} | {r['ex2021_d']:+.3f}（{r['null21_p95']:+.3f}） | {r['yearly_d']} | {r['years_improved']}/4 | {r['sym_pos']}/9 |")
    pd.DataFrame(srows).to_csv(OUTD / "reports" / "p2_band_neighbourhood.tsv", sep="\t", index=False)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["p0", "p1", "p2"], required=True); ap.add_argument("--null", type=int, default=300); a = ap.parse_args()
    t0 = time.time(); rng = np.random.default_rng(0); seg, S = prepare(); L = []
    def w(s=""): L.append(s); print(s, flush=True)
    {"p0": lambda: p0(seg, S, w), "p1": lambda: p1(seg, S, w, rng, a.null), "p2": lambda: p2(seg, S, w, rng, a.null)}[a.phase]()
    w(f"\n耗時 {(time.time()-t0)/60:.1f} 分。"); (OUTD / "reports").mkdir(parents=True, exist_ok=True); (OUTD / "reports" / f"wg11_{a.phase}.md").write_text("\n".join(L) + "\n")

if __name__ == "__main__": main()
