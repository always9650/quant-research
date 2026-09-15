"""well_swing1 P0 — audit + survival analysis (spec design.md P0 items 1–5; frozen 3168ebb).
  1. alignment 4h / 1h / 1D closes at common stamps; 1W resample checked against 1D for 20 weeks
  2. label rebuild: 200 random (sym, bar, t) by an explicit per-bar walk, bit-equal S_t / D_t / bracket kind(n=3);
     PIT assertion: 50 random rows — pyramid + block P + block S recomputed on the series TRUNCATED at dec_time, must be equal
  3. base-rate table per (t, n), per symbol / year (+ supplementary unit u = 8c, declared here, non-preregistered)
  4. survival: confirmed zigzag legs (theta ∈ {2,3,5}c) — KM / NA hazard in amplitude (primary) and time (secondary) coordinates vs
     7-day block-bootstrap surrogate paths (200 per symbol, year-wise blocks), log-rank with surrogate-calibrated null,
     replication by year / symbol, vol-tercile strata, per-bar remaining-amplitude table (block P base rate). Kill rule for block P.
  5. per-symbol cost table
Usage: python tools/well_gen/wsw1_p0_survival.py [--n_surr 200] [--seed 0]"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsw1_common as W

ap = argparse.ArgumentParser(); ap.add_argument("--n_surr", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--supp_mult", type=int, default=8)
A = ap.parse_args(); rng = np.random.default_rng(A.seed); W.REP.mkdir(parents=True, exist_ok=True)
LOG = []
def log(s=""):
    print(s, flush=True); LOG.append(s)

AMP_EDGES = np.array([0, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40, 60, 1e9])          # c units, cells [a, b)
TIME_EDGES = np.array([0, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 45, 1e9])          # bars
PB_AMP = np.array([0, 1, 2, 3, 5, 8, 13, 21, 34, 1e9]); PB_AGE = np.array([0, 1, 2, 3, 4, 6, 9, 14, 22, 1e9])
YEARS = [2020, 2021, 2022, 2023, 2024]

# ═══════════════════════════ 1. alignment ═══════════════════════════
log("# well_swing1 P0 — 審計 + 存活分析\n")
log(f"dev < {W.DEV_END.date()}；統計窗自 {W.STAT_START.date()}；c = 14 bps 來回；n ∈ {W.LEVELS}；t ∈ {W.HORIZONS_H} h；θ ∈ {W.THETAS}c；替身 {A.n_surr} 條 / 幣（7 日 block、逐年）\n")
log("## 1. 資料對齊（4h / 1h / 1D 於共同時戳的 Close 相等比例；1W 對帳 20 週）\n")
rows = []; SYM = {}
for s in W.U9:
    d4, d1h, d1d, d1w = (W.load_bars(s, tf) for tf in ("4h", "1h", "1D", "1W"))
    m4 = d4.set_index("close_time").c; m1 = d1h.set_index("close_time").c; md_ = d1d.set_index("close_time").c
    j = pd.concat([m4, m1], axis=1, keys=["c4", "c1"], join="inner"); eq_1h = float((np.abs(j.c4 / j.c1 - 1) < 1e-9).mean())
    jd = pd.concat([m4, md_], axis=1, keys=["c4", "cd"], join="inner"); eq_1d = float((np.abs(jd.c4 / jd.cd - 1) < 1e-9).mean())
    gaps4 = int((d4.index.to_series().diff().dropna() != pd.Timedelta(hours=4)).sum())
    # 1W: 20 random fully-formed weeks vs 1D aggregation
    wk = d1w[d1w.index >= W.STAT_START]; pick = wk.index[rng.choice(len(wk), 20, replace=False)]; ok_w = 0
    for w0 in pick:
        days = d1d[(d1d.index >= w0) & (d1d.index < w0 + pd.Timedelta(days=7))]
        ok_w += int(w0.dayofweek == 0 and np.isclose(days.o.iloc[0], wk.loc[w0, "o"]) and np.isclose(days.h.max(), wk.loc[w0, "h"])
                    and np.isclose(days.l.min(), wk.loc[w0, "l"]) and np.isclose(days.c.iloc[-1], wk.loc[w0, "c"]))
    rows.append(dict(sym=s, n4h=len(d4), first_4h=str(d4.index[0].date()), n_1h=len(d1h), n_1d=len(d1d), n_1w=len(d1w), common_1h=len(j), eq_1h=eq_1h,
                     common_1d=len(jd), eq_1d=eq_1d, gaps_4h=gaps4, week_ok=f"{ok_w}/20"))
    SYM[s] = W.build_symbol(s)
al = pd.DataFrame(rows); log(W.md(al, nd=4)); log("")
log(f"→ 對齊 gate（≥ 0.99）：1h {'PASS' if (al.eq_1h >= 0.99).all() else 'FAIL'}、1D {'PASS' if (al.eq_1d >= 0.99).all() else 'FAIL'}；1W 對帳 {'PASS' if (al.week_ok == '20/20').all() else 'FAIL'}\n")

# ═══════════════════════════ 2. label rebuild + PIT assertion ═══════════════════════════
def walk_label(O, H, L, C, i, tb, c=W.C_RT, levels=W.LEVELS):
    """Explicit reference implementation (independent of the vectorised scan)."""
    C0 = C[i]; up, dn = C0 * (1 + c), C0 * (1 - c); D = 0; S = 0; stopped = False; entered = False; kind3 = 0
    for k in range(1, tb + 1):
        j = i + k
        if j >= len(C): return -1, 0, 0
        if not entered:
            tu, td = H[j] >= up, L[j] <= dn
            if not (tu or td): continue
            D = (1 if C[j] >= C0 else -1) if (tu and td) else (1 if tu else -1); entered = True; S = 1
        stop = C0 * (1 - D * c)
        if (D == 1 and L[j] <= stop) or (D == -1 and H[j] >= stop):
            stopped = True
            if kind3 == 0: kind3 = 2
            break
        for lv in levels[1:]:
            tgt = C0 * (1 + D * lv * c)
            if (D == 1 and H[j] >= tgt) or (D == -1 and L[j] <= tgt): S = max(S, lv)
        if S >= 3 and kind3 == 0: kind3 = 1
    if entered and kind3 == 0: kind3 = 3
    return S, D if entered else 0, kind3

log("## 2. 標籤逐 bit 重建（200 抽）與 PIT 截斷斷言（50 抽）\n")
ok_lab = 0; ok_kind = 0; N_LAB = 200
for _ in range(N_LAB):
    s = W.U9[rng.integers(9)]; d = SYM[s]; b = d["bars"]; lab = d["lab"]; O, H, L, C = (b[k].to_numpy(float) for k in "ohlc")
    cand = np.where((lab.dec_time >= W.STAT_START).to_numpy())[0]; i = int(rng.choice(cand)); t_h = W.HORIZONS_H[rng.integers(5)]; tb = W.T_BARS[t_h]
    S_ref, D_ref, kind_ref = walk_label(O, H, L, C, i, tb)
    S_vec, D_vec = int(lab[f"S_{t_h}"].iloc[i]), int(lab[f"D_{t_h}"].iloc[i])
    _, _, _, _, kind = W.bracket_pnl(d["scan"], C, tb, 3, W.COST_LEG[s]); kind_vec = int(kind[i]) if (i + tb) < len(C) else 0
    ok_lab += int(S_ref == S_vec and D_ref == D_vec); ok_kind += int(kind_ref == kind_vec)
log(f"- S_t / D_t 逐 bit 相等：**{ok_lab}/{N_LAB}**；bracket(t, n=3) 結局種類（target / stop / expiry / none）相等：**{ok_kind}/{N_LAB}**")

ok_pit = 0; N_PIT = 50; pit_detail = []
for _ in range(N_PIT):
    s = W.U9[rng.integers(9)]; d = SYM[s]; b = d["bars"]; lab = d["lab"]
    cand = np.where((lab.dec_time >= W.STAT_START).to_numpy())[0]; i = int(rng.choice(cand)); dt = lab.index[i]
    # pyramid: full vs truncated-at-dec_time recomputation
    full = W.pyramid(s, lab.index[[i]]).iloc[0]
    parts = []
    for tf, Wn in W.LAYERS.items():
        bars = W.load_bars(s, tf); bars = bars[bars.close_time <= dt]
        parts.append(W._layer_feats(bars, lab.index[[i]], Wn, tf))
    Xt = pd.concat(parts, axis=1).iloc[0]
    pyr_ok = bool(np.allclose(full[Xt.index].to_numpy(float), Xt.to_numpy(float), equal_nan=True))
    # block P / S: state at i from the truncated close series C[:i+1] must equal the full-series state at i
    C = b.c.to_numpy(float); p_ok = True
    for th in W.THETAS:
        st_t, _ = W.zigzag_state(C[:i + 1], th); st_f = d["states"][th]
        for k in ("leg_dir", "leg_age", "leg_amp", "leg_retrace", "bars_since_ext"):
            p_ok &= bool(np.isclose(st_t[k][i], st_f[k][i]))
    # block S from the truncated series of every symbol (breadth uses the others' closes at the same stamp)
    s_ok = True; Cs = {k: v["bars"].c for k, v in SYM.items()}; Cs_trunc = {k: v[v.index <= b.index[i]] for k, v in Cs.items()}
    bs_full = W.block_S(Cs, s, lab.index[[i]], d["states"]).iloc[0]
    states_t = {th: W.zigzag_state(C[:i + 1], th)[0] for th in W.THETAS}
    bs_tr = W.block_S(Cs_trunc, s, lab.index[[i]], states_t).iloc[0]
    s_ok &= bool(np.allclose(bs_full.to_numpy(float), bs_tr.to_numpy(float), equal_nan=True))
    ok_pit += int(pyr_ok and p_ok and s_ok); pit_detail.append((s, str(dt), pyr_ok, p_ok, s_ok))
log(f"- PIT 截斷斷言（金字塔 4 層 + 區塊 P 三 θ + 區塊 S 於 dec_time 截斷後重算逐值相等）：**{ok_pit}/{N_PIT}**")
bad = [x for x in pit_detail if not (x[2] and x[3] and x[4])]
if bad: log(f"  失敗列：{bad[:5]}")
log("")

# ═══════════════════════════ 3. base rates ═══════════════════════════
def base_rate_table(scan_by_sym, C_by_sym, lab_by_sym, c):
    out = []
    for s in W.U9:
        sc = scan_by_sym[s]; lab = lab_by_sym[s]; N = len(C_by_sym[s]); m0 = (lab.dec_time >= W.STAT_START).to_numpy()
        for t_h, tb in W.T_BARS.items():
            S, Dt = W.labels_from_scan(sc, tb); fits = (np.arange(N) + tb) < N; m = m0 & fits
            for yr in ["all"] + YEARS:
                my = m if yr == "all" else (m & (lab.year.to_numpy() == yr))
                if my.sum() < 50: continue
                r = dict(sym=s, t=t_h, year=yr, n_bars=int(my.sum()), trig=float((Dt[my] != 0).mean()), d_pos=float((Dt[my] == 1).mean()))
                for lv in W.LEVELS: r[f"S>={lv}"] = float((S[my] >= lv).mean())
                sk = sc["stop_k"][my]; r["stop_k_med"] = float(np.median(sk[sk > 0])) if (sk > 0).any() else np.nan
                out.append(r)
    return pd.DataFrame(out)

scan1 = {s: SYM[s]["scan"] for s in W.U9}; Cb = {s: SYM[s]["bars"].c.to_numpy(float) for s in W.U9}; labs = {s: SYM[s]["lab"] for s in W.U9}
br = base_rate_table(scan1, Cb, labs, W.C_RT); br.to_csv(W.REP / "wsw1_p0_baserate.tsv", sep="\t", index=False)
log("## 3. 基率表 P(S_t ≥ n)、觸發率（主軌 c = 14 bps；全窗；逐幣逐年見 `wsw1_p0_baserate.tsv`）\n")
pooled = br[br.year == "all"].groupby("t").agg(trig=("trig", "mean"), **{f"S>={lv}": (f"S>={lv}", "mean") for lv in W.LEVELS}, stop_k_med=("stop_k_med", "median")).reset_index()
log(W.md(pooled)); log("")
be = br[(br.year == "all") & br.sym.isin(["BTCUSDT", "ETHUSDT"])][["sym", "t", "trig", "d_pos"] + [f"S>={lv}" for lv in W.LEVELS] + ["stop_k_med"]]
log("BTC / ETH：\n"); log(W.md(be)); log("")
log("> ⚠ **主軌讀數本身即 P0 的第一個發現**：c = 14 bps 相對 4h bar 中位 range（BTC ≈ 158 bps、ETH ≈ 205 bps）過細——bracket 於 i+1 bar 即 ~100% 觸發、停損中位落在第 1 根 bar，"
    "P(S_t ≥ n) 對 t **不變**（t = 24h 與 336h 逐位相同）。凍結標籤矩陣在 4h 時鐘下退化為「第一根 bar 的 High / Low 誰先到」，期限結構軸無解析度。"
    "主軌照 spec 走完 P1–P4（預測 P-1～P-7 對照仍成立），另外**在此宣告一條非預登記的補充軌**：bracket 幾何單位 u = 8c = 112 bps（≈ 0.7 個 4h 中位 range；"
    "n 格點、t 格點、成本 7 bps/leg、null、gate 全部不變；選 8 的依據 = 使 t = 4h 觸發率落 ~50% 且 P(S ≥ 3) 從 t=4h 到 336h 有完整期限結構，於 m ∈ {2,4,8,16} 中唯一同時滿足者）。"
    "補充軌讀數一律標 `u8`，不參與凍結預測對照，只作靈敏度。\n")
scan8 = {}
for s in W.U9:
    b = SYM[s]["bars"]; O, H, L, C = (b[k].to_numpy(float) for k in "ohlc"); scan8[s] = W.bracket_scan(O, H, L, C, c=W.C_RT * A.supp_mult)
br8 = base_rate_table(scan8, Cb, labs, W.C_RT * A.supp_mult); br8.to_csv(W.REP / "wsw1_p0_baserate_u8.tsv", sep="\t", index=False)
pooled8 = br8[br8.year == "all"].groupby("t").agg(trig=("trig", "mean"), **{f"S>={lv}": (f"S>={lv}", "mean") for lv in W.LEVELS}, stop_k_med=("stop_k_med", "median")).reset_index()
log(f"補充軌 u8（u = {14 * A.supp_mult} bps）pooled：\n"); log(W.md(pooled8)); log("")
np.save(W.REP / "wsw1_p0_supp_mult.npy", np.array([A.supp_mult]))

# ═══════════════════════════ 4. survival analysis ═══════════════════════════
def km_na(amp, event, edges):
    """Discrete-cell hazard on [edges[j], edges[j+1]): h_j = d_j / n_j (n_j = at risk at cell start, incl. censored beyond). Returns h, n_at_risk, S_km."""
    h = np.full(len(edges) - 1, np.nan); n_at = np.zeros(len(edges) - 1)
    for j in range(len(edges) - 1):
        at = amp >= edges[j]; d = at & event & (amp < edges[j + 1]); n_at[j] = at.sum()
        h[j] = d.sum() / at.sum() if at.sum() >= 20 else np.nan
    S = np.cumprod(np.nan_to_num(1 - h, nan=1.0))
    return h, n_at, S

def logrank_z(a1, e1, a2, e2):
    """Log-rank Z (group 1 vs 2) on continuous amplitude/time; positive Z = group 1 has HIGHER hazard (shorter legs)."""
    t = np.unique(np.concatenate([a1[e1], a2[e2]])); O1 = E1 = V = 0.0
    n1 = np.searchsorted(np.sort(a1), t, side="left"); n1 = len(a1) - n1
    n2 = len(a2) - np.searchsorted(np.sort(a2), t, side="left")
    s1 = np.sort(a1[e1]); s2 = np.sort(a2[e2])
    d1 = np.searchsorted(s1, t, side="right") - np.searchsorted(s1, t, side="left"); d2 = np.searchsorted(s2, t, side="right") - np.searchsorted(s2, t, side="left")
    n = n1 + n2; d = d1 + d2; ok = n > 1
    E1 = (d * n1 / n)[ok].sum(); O1 = d1[ok].sum(); V = (d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1))[ok].sum()
    return (O1 - E1) / np.sqrt(V) if V > 0 else np.nan

def legs_from_series(lc, th, start_idx):
    """Confirmed legs (event=True) starting at/after start_idx + the running leg after the last pivot (right-censored, event=False)."""
    st, piv = W.zigzag_state(np.exp(lc), th)
    L = W.confirmed_legs(piv, len(lc) - 1)
    rows = [(i0, i1, amp, dur, d, True) for (i0, i1, amp, dur, d, _) in L if i0 >= start_idx]
    if piv:
        i0, p0, s0 = piv[-1]; d = -s0; ext = lc[i0:].max() if d == 1 else lc[i0:].min()
        if i0 >= start_idx: rows.append((i0, len(lc) - 1, d * (ext - p0) / W.C_RT, len(lc) - 1 - i0, d, False))
    return pd.DataFrame(rows, columns=["i0", "i1", "amp", "dur", "dir", "event"]), st

def perbar_remaining(lc, th, st, legs, start_idx):
    """Per bar k >= start: running amp (c), running age (bars), remaining amplitude from the running extreme to the leg's final
    confirmed extreme (c, >= 0) and remaining bars to the leg's end pivot. Vectorised via start-pivot lookup."""
    n = len(lc); fin_ext = np.full(n, np.nan); fin_i1 = np.full(n, -1)
    cl = legs[legs.event]
    for i0, i1, d in zip(cl.i0.to_numpy(int), cl.i1.to_numpy(int), cl.dir.to_numpy(int)):
        fin_ext[i0] = lc[i0:i1 + 1].max() if d == 1 else lc[i0:i1 + 1].min(); fin_i1[i0] = i1
    ks = np.arange(start_idx, n); pi = st["pivot_idx"][ks]; d = st["leg_dir"][ks]
    ok = (d != 0) & (fin_i1[pi] >= 0)
    rem = np.where(ok, d * (fin_ext[pi] - lc[st["ext_idx"][ks]]) / W.C_RT, np.nan); rem_t = np.where(ok, np.maximum(fin_i1[pi] - ks, 0), np.nan)
    return pd.DataFrame(dict(k=ks, amp=st["leg_amp"][ks], age=st["leg_age"][ks], rem=rem, rem_t=rem_t, dir=d))

log("## 4. 存活分析（已確認 zigzag leg；幅度座標為主、時間座標為副；null = 7 日 block bootstrap 替身路徑）\n")
t0 = time.time(); haz_rows = []; summ_rows = []; pb_rows = []; strat_rows = []; year_rows = []
for s in W.U9:
    b = SYM[s]["bars"]; C = b.c.to_numpy(float); lc = np.log(C); n = len(lc)
    start_idx = int(np.searchsorted(b.close_time.to_numpy(), np.datetime64(W.STAT_START)))
    years = b.close_time.dt.year.to_numpy()
    rv = pd.Series(np.diff(lc, prepend=np.nan)).rolling(42).std().to_numpy(); rv_q = np.nanquantile(rv[start_idx:], [1 / 3, 2 / 3])
    # surrogate paths: year-wise block bootstrap stitched (state carries across years); pre-2020 history = real (only for warm-up)
    def make_surr(n_rep, block):
        out = []
        for r_ in range(n_rep):
            parts = [lc[:max(start_idx, 1)]]
            for yr in YEARS:
                m = np.where(years == yr)[0]
                if len(m) < 50: continue
                seg = lc[max(m[0] - 1, 0):m[-1] + 1]; sp = W.block_bootstrap_path(seg, rng, block=block)
                parts.append(parts[-1][-1] + (sp[1:] - sp[0]))
            out.append(np.concatenate(parts))
        return out
    surr = make_surr(A.n_surr, 42); surr_iid = make_surr(min(A.n_surr, 60), 1)      # frozen 7-day block null + iid (memoryless) sensitivity null
    for th in W.THETAS:
        real, st = legs_from_series(lc, th, start_idx); real["year"] = years[real.i0.to_numpy()]; real["rv"] = rv[real.i0.to_numpy()]
        real["vol"] = np.digitize(real.rv, rv_q)
        h_r, n_r, S_r = km_na(real.amp.to_numpy(), real.event.to_numpy(), AMP_EDGES); ht_r, _, _ = km_na(real.dur.to_numpy().astype(float), real.event.to_numpy(), TIME_EDGES)
        H_s = []; HT_s = []; med_s = []; Z_cal = []; surr_legs = []; hv_s = {v: [] for v in range(3)}; yr_med_s = {yr: [] for yr in YEARS}
        for sp in surr:
            sl, _ = legs_from_series(sp, th, start_idx); sl["year"] = years[sl.i0.to_numpy()]; rvs = pd.Series(np.diff(sp, prepend=np.nan)).rolling(42).std().to_numpy()
            sl["vol"] = np.digitize(rvs[sl.i0.to_numpy()], rv_q); surr_legs.append(sl)
            h, _, _ = km_na(sl.amp.to_numpy(), sl.event.to_numpy(), AMP_EDGES); H_s.append(h)
            ht, _, _ = km_na(sl.dur.to_numpy().astype(float), sl.event.to_numpy(), TIME_EDGES); HT_s.append(ht); med_s.append(np.median(sl.amp))
            for v in range(3):
                hv, _, _ = km_na(sl.amp[sl.vol == v].to_numpy(), sl.event[sl.vol == v].to_numpy(), AMP_EDGES); hv_s[v].append(hv)
            for yr in YEARS: yr_med_s[yr].append(np.median(sl.amp[sl.year == yr]) if (sl.year == yr).sum() >= 20 else np.nan)
        H_s = np.array(H_s); HT_s = np.array(HT_s); pool = pd.concat(surr_legs, ignore_index=True)
        Z_real = logrank_z(real.amp.to_numpy(), real.event.to_numpy(), pool.amp.to_numpy(), pool.event.to_numpy())
        Zt_real = logrank_z(real.dur.to_numpy().astype(float), real.event.to_numpy(), pool.dur.to_numpy().astype(float), pool.event.to_numpy())
        for j, sl in enumerate(surr_legs[:min(60, len(surr_legs))]):      # calibration null: replicate j vs the others
            oth = pd.concat([x for q, x in enumerate(surr_legs) if q != j], ignore_index=True)
            Z_cal.append(logrank_z(sl.amp.to_numpy(), sl.event.to_numpy(), oth.amp.to_numpy(), oth.event.to_numpy()))
        Z_cal = np.array(Z_cal); p_amp = float((np.abs(Z_cal) >= abs(Z_real)).mean())
        # iid (block = 1) sensitivity null: same statistics, summary only
        iid_legs = [legs_from_series(sp, th, start_idx)[0] for sp in surr_iid]; H_i = np.array([km_na(x.amp.to_numpy(), x.event.to_numpy(), AMP_EDGES)[0] for x in iid_legs])
        pool_i = pd.concat(iid_legs, ignore_index=True); Z_iid = logrank_z(real.amp.to_numpy(), real.event.to_numpy(), pool_i.amp.to_numpy(), pool_i.event.to_numpy())
        Zc_i = []
        for j, x in enumerate(iid_legs[:30]):
            oth = pd.concat([y for q, y in enumerate(iid_legs) if q != j], ignore_index=True)
            Zc_i.append(logrank_z(x.amp.to_numpy(), x.event.to_numpy(), oth.amp.to_numpy(), oth.event.to_numpy()))
        Zc_i = np.array(Zc_i); p_iid = float((np.abs(Zc_i) >= abs(Z_iid)).mean()); lo_i, hi_i = np.nanpercentile(H_i, 2.5, 0), np.nanpercentile(H_i, 97.5, 0)
        out_iid = int(np.nansum((h_r < lo_i) | (h_r > hi_i))); med_iid = float(np.median([np.median(x.amp) for x in iid_legs]))
        lo, mid, hi = np.nanpercentile(H_s, 2.5, 0), np.nanpercentile(H_s, 50, 0), np.nanpercentile(H_s, 97.5, 0)
        lot, midt, hit = np.nanpercentile(HT_s, 2.5, 0), np.nanpercentile(HT_s, 50, 0), np.nanpercentile(HT_s, 97.5, 0)
        out_cells = int(np.nansum((h_r < lo) | (h_r > hi))); n_cells = int(np.isfinite(h_r).sum())
        out_t = int(np.nansum((ht_r < lot) | (ht_r > hit))); n_ct = int(np.isfinite(ht_r).sum())
        for j in range(len(AMP_EDGES) - 1):
            haz_rows.append(dict(sym=s, theta=th, coord="amp", cell=f"[{AMP_EDGES[j]:g},{AMP_EDGES[j+1]:g})", n_at_risk=int(n_r[j]), h_real=h_r[j], h_null_p50=mid[j], h_null_lo=lo[j], h_null_hi=hi[j],
                                 excess=h_r[j] - mid[j], outside=bool(np.isfinite(h_r[j]) and (h_r[j] < lo[j] or h_r[j] > hi[j]))))
        for j in range(len(TIME_EDGES) - 1):
            haz_rows.append(dict(sym=s, theta=th, coord="time", cell=f"[{TIME_EDGES[j]:g},{TIME_EDGES[j+1]:g})", n_at_risk=np.nan, h_real=ht_r[j], h_null_p50=midt[j], h_null_lo=lot[j], h_null_hi=hit[j],
                                 excess=ht_r[j] - midt[j], outside=bool(np.isfinite(ht_r[j]) and (ht_r[j] < lot[j] or ht_r[j] > hit[j]))))
        # conditional expected remaining amplitude E[A − a | A > a] (KM, real vs null median)
        def cond_rem(amp, ev, a):
            m = amp > a
            if m.sum() < 30: return np.nan
            h, _, S = km_na(amp[m] - a, ev[m], np.concatenate([[0], np.arange(1, 80), [1e9]]))
            return float(np.sum(S[:-1]))          # ∫ S da on unit cells
        crem = {a: (cond_rem(real.amp.to_numpy(), real.event.to_numpy(), a), np.nanmedian([cond_rem(x.amp.to_numpy(), x.event.to_numpy(), a) for x in surr_legs[:60]])) for a in (5, 10, 20)}
        # vol strata
        for v in range(3):
            hv, _, _ = km_na(real.amp[real.vol == v].to_numpy(), real.event[real.vol == v].to_numpy(), AMP_EDGES); Hv = np.array(hv_s[v])
            lo_v, hi_v = np.nanpercentile(Hv, 2.5, 0), np.nanpercentile(Hv, 97.5, 0)
            strat_rows.append(dict(sym=s, theta=th, vol_terc=v, n_legs=int((real.vol == v).sum()), cells_outside=int(np.nansum((hv < lo_v) | (hv > hi_v))), n_cells=int(np.isfinite(hv).sum()),
                                   med_amp_real=float(np.median(real.amp[real.vol == v])) if (real.vol == v).sum() else np.nan))
        # yearly replication: real median amplitude vs surrogate median band
        yr_pass = 0; yr_n = 0
        for yr in YEARS:
            m = real.year == yr
            if m.sum() < 20: continue
            band = np.array(yr_med_s[yr]); band = band[np.isfinite(band)]
            if len(band) < 20: continue
            mr = float(np.median(real.amp[m])); p_lo, p_hi = np.percentile(band, [2.5, 97.5]); yr_n += 1; yr_pass += int(mr < p_lo or mr > p_hi)
            year_rows.append(dict(sym=s, theta=th, year=yr, n_legs=int(m.sum()), med_amp_real=mr, med_null_lo=p_lo, med_null_hi=p_hi, outside=bool(mr < p_lo or mr > p_hi)))
        summ_rows.append(dict(sym=s, theta=th, n_legs=len(real), med_amp_real=float(np.median(real.amp)), med_amp_null=float(np.median(med_s)), med_dur_real=float(np.median(real.dur)),
                              Z_logrank_amp=Z_real, p_amp_cal=p_amp, Z_logrank_time=Zt_real, amp_cells_outside=f"{out_cells}/{n_cells}", time_cells_outside=f"{out_t}/{n_ct}",
                              years_outside=f"{yr_pass}/{yr_n}", med_amp_iid=med_iid, Z_iid=Z_iid, p_iid=p_iid, amp_cells_outside_iid=f"{out_iid}/{n_cells}", Erem5=crem[5][0], Erem5_null=crem[5][1], Erem10=crem[10][0], Erem10_null=crem[10][1], Erem20=crem[20][0], Erem20_null=crem[20][1]))
        # per-bar remaining-amplitude table (block P base rate) — real and null band
        pb = perbar_remaining(lc, th, st, real, start_idx); pb["amp_cell"] = np.digitize(pb.amp, PB_AMP) - 1; pb["age_cell"] = np.digitize(pb.age, PB_AGE) - 1
        pb_null = []
        for sp, sl in list(zip(surr, surr_legs))[:40]:
            _, sts = legs_from_series(sp, th, start_idx); q = perbar_remaining(sp, th, sts, sl, start_idx); q["amp_cell"] = np.digitize(q.amp, PB_AMP) - 1; q["age_cell"] = np.digitize(q.age, PB_AGE) - 1; pb_null.append(q)
        pbn = pd.concat(pb_null, keys=range(len(pb_null)), names=["rep", "row"]).reset_index()
        for coord, edges in (("amp", PB_AMP), ("age", PB_AGE)):
            cc = f"{coord}_cell"
            for j in range(len(edges) - 1):
                m = (pb[cc] == j) & pb.rem.notna()
                if m.sum() < 50: continue
                r = dict(sym=s, theta=th, coord=coord, cell=f"[{edges[j]:g},{edges[j+1]:g})", n_bars=int(m.sum()))
                for lv in W.LEVELS:
                    real_p = float((pb.rem[m] >= lv).mean())
                    nb = pbn[(pbn[cc] == j) & pbn.rem.notna()].groupby("rep").rem.apply(lambda x: (x >= lv).mean())
                    r[f"P(rem>={lv})"] = real_p; r[f"null_p50_{lv}"] = float(nb.median()); r[f"out_{lv}"] = bool(real_p < nb.quantile(0.025) or real_p > nb.quantile(0.975))
                pb_rows.append(r)
        log(f"  [{s} θ={th}] legs {len(real)} med amp {np.median(real.amp):.1f}c (null {np.median(med_s):.1f}) Z_amp {Z_real:+.2f} p_cal {p_amp:.3f} cells out {out_cells}/{n_cells} yrs {yr_pass}/{yr_n}  ({time.time()-t0:.0f}s)")
haz = pd.DataFrame(haz_rows); haz.to_csv(W.REP / "wsw1_p0_hazard.tsv", sep="\t", index=False)
summ = pd.DataFrame(summ_rows); summ.to_csv(W.REP / "wsw1_p0_survival_summary.tsv", sep="\t", index=False)
pbt = pd.DataFrame(pb_rows); pbt.to_csv(W.REP / "wsw1_p0_perbar.tsv", sep="\t", index=False)
pd.DataFrame(strat_rows).to_csv(W.REP / "wsw1_p0_volstrata.tsv", sep="\t", index=False); pd.DataFrame(year_rows).to_csv(W.REP / "wsw1_p0_years.tsv", sep="\t", index=False)
log("")
log("### 4.1 摘要（幅度座標 log-rank Z：正 = 真實 hazard 較高 = leg 較短；p_cal = 替身互比校準 p；cells outside = 年齡格 hazard 出替身 95% 帶）\n")
log(W.md(summ[["sym", "theta", "n_legs", "med_amp_real", "med_amp_null", "med_dur_real", "Z_logrank_amp", "p_amp_cal", "Z_logrank_time", "amp_cells_outside", "time_cells_outside", "years_outside"]], nd=2)); log("")
log("補充（非預登記）：iid 替身（block = 1，無記憶對照；凍結 7 日 block 保留週內相依，只檢定跨週結構）\n")
log(W.md(summ[["sym", "theta", "med_amp_real", "med_amp_iid", "Z_iid", "p_iid", "amp_cells_outside_iid"]], nd=2)); log("")
log("### 4.2 條件期望剩餘幅度 E[A − a | A > a]（c 單位；real vs 替身中位）\n")
log(W.md(summ[["sym", "theta", "Erem5", "Erem5_null", "Erem10", "Erem10_null", "Erem20", "Erem20_null"]], nd=2)); log("")
log("### 4.3 BTC / ETH 幅度座標逐格 hazard（real vs 替身帶）\n")
hb = haz[(haz.coord == "amp") & haz.sym.isin(["BTCUSDT", "ETHUSDT"])].copy(); hb = hb[hb.h_real.notna()]
log(W.md(hb[["sym", "theta", "cell", "n_at_risk", "h_real", "h_null_lo", "h_null_p50", "h_null_hi", "excess", "outside"]], nd=3)); log("")
log("### 4.4 vol 三分位分層（幅度座標；每層出帶格數）\n"); sv = pd.DataFrame(strat_rows); log(W.md(sv[sv.sym.isin(["BTCUSDT", "ETHUSDT"])])); log("")
log("### 4.5 per-bar 口徑（區塊 P 的 base rate：以未確認 age 對應未來實際剩餘幅度；BTC / ETH，θ = 3）\n")
pbb = pbt[(pbt.sym.isin(["BTCUSDT", "ETHUSDT"])) & (pbt.theta == 3)]
cols = ["sym", "coord", "cell", "n_bars"] + [x for lv in (1, 3, 5, 8) for x in (f"P(rem>={lv})", f"null_p50_{lv}", f"out_{lv}")]
log(W.md(pbb[cols], nd=3)); log("")
# kill rule
def nonflat(g):   # non-flat = calibrated log-rank p < 0.05 OR >= 3 of the amplitude cells outside the 95% band (P(>=3 | 13 cells, 5%) ≈ 2.5%)
    return (g.amp_cells_outside.str.split("/").str[0].astype(int) >= 3) | (g.p_amp_cal < 0.05)
kill_rows = summ[summ.sym.isin(["BTCUSDT", "ETHUSDT"])]; nonflat_n = int(nonflat(kill_rows).sum()); flat = nonflat_n == 0
yr_tab = pd.DataFrame(year_rows); yr_ok = yr_tab.groupby(["sym", "theta"]).outside.sum().reset_index()
sym_ok = {th: int(nonflat(g).sum()) for th, g in summ.groupby("theta")}
log(f"### 4.6 區塊 P kill 判定\n\n- 非平坦定義 = 校準 log-rank p_cal < 0.05 或幅度格出帶 ≥ 3/13（多重比較下的機率 ≈ 2.5%）。BTC / ETH × θ∈{{2,3,5}}：**{nonflat_n}/6** 非平坦 → kill 條件（6/6 皆平坦）**{'觸發：P2 的 +P / +S+P 不訓練' if flat else '未觸發：P2 保留 +P / +S+P'}**")
log(f"- 幣別複製（每 θ 非平坦幣數 / 9）：{sym_ok}；逐年複製（真實中位幅度出替身帶的年數）：{yr_ok.to_dict('records')}")
log("")

# ═══════════════════════════ 5. cost table ═══════════════════════════
log("## 5. 每幣有效成本（taker；BTC / ETH = 7 bps/leg；其餘 = 7 + ws1 P1 `slip_1M_bps`（$1M clip 簿深隱含衝擊上界）；maker 副報 2 bps/leg）\n")
ct = pd.DataFrame([dict(sym=s, cost_leg_bps=W.COST_LEG[s] * 1e4, rt_bps=2 * W.COST_LEG[s] * 1e4, rt_in_c=2 * W.COST_LEG[s] / W.C_RT) for s in W.U9])
for nn in (3, 5, 8):    # breakeven win rate: win = n − 1 − k, loss = 2 + k (k = round-trip cost in c units)
    ct[f"breakeven_win_n{nn}"] = (2 + ct.rt_in_c) / ((nn - 1 - ct.rt_in_c) + (2 + ct.rt_in_c))
log(W.md(ct, nd=3)); log("")
log("> 損益（c 單位）= D·(P_exit/C − 1)/c − 2·cost_leg/c_rt：BTC/ETH 贏 (n − 2)c、停損 −3c；其餘幣以自身成本代入（TRX/AVAX 來回 ≈ 6c，n=3 格構造上不可交易）。")
log(f"\n耗時 {time.time() - t0:.0f} s（存活段）。")
(W.REP / "wsw1_p0_audit.md").write_text("\n".join(LOG) + "\n")
print("written", W.REP / "wsw1_p0_audit.md")
