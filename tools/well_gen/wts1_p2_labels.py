"""well_trendsess1 P2 — does the trend gate reduce Stage 6b bad triggers? (label layer; spec design.md §P2, frozen 67946b3)

6b label construction verbatim (s6b_labels: eval_trigger / classify / greedy claim): three ordered conditions
  (1) R >= B = n x c_rt (c_rt = 14 bp; n in {2,3,5})   (2) MAE <= kappa x R (kappa in {0.3,0.4,0.5})   (3) e - s >= L_MIN = 9 grid steps
on two grids: d1W60 (1-min grid, W = 60) and d15W300 (15-min grid, exec bar snapped to the next block boundary, W = 20), exits he / mfe.
Sources donch / zz / engulf (15min canonical entries). Greedy claim on the unfiltered stream; trend gate = subset of the claimed stream.
Trends (closed 4h bars): T168 / T336 / T720 / Tagree(168 & 720) / Tmacd168 (EMA-difference kernel scaled to 168h).
Stat = dbad = bad%_with - bad%_all (pp); N1 = per-symbol circular shift of the trend series (re-selects the subset), 400 draws.
Zero RL / training / frozen read. Writes reports/wts1_p2_labels.md / wts1_p2_arms.tsv."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wts1_common import *                              # noqa: F401,F403,E402
from tools.mcts_oracle.s6b_labels import L_MIN, N_LIST, KAPPA_MAIN     # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import COST_RT               # noqa: E402  (14 bp round trip)

N_NULL = int(__import__("os").environ.get("WTS1_NNULL", 400))
SRC3 = ("donch", "zz", "engulf")
CARD = {"donch": ("donch", "N20"), "zz": ("zz", "kz3"), "engulf": ("kline", "engulf")}
GRIDS = {"d1W60": (1, 60), "d15W300": (15, 20)}          # (grid minutes, W in grid steps)
TREND5 = ("T168", "T336", "T720", "Tagree", "Tmacd168")
ARMS = [(n, k) for n in N_LIST for k in KAPPA_MAIN]       # 9 (n, kappa) per (src, exit, grid)
ALPHA = 0.05 / len(ARMS)
VIO = {0: "good", 1: "cost", 2: "mae", 3: "short"}


# ─────────────────────────── trends (5) ───────────────────────────
def macd_dif(C: np.ndarray, f: int, s: int) -> np.ndarray:
    c = pd.Series(C); return (c.ewm(span=f, adjust=False).mean() - c.ewm(span=s, adjust=False).mean()).to_numpy()


def trends5(sym: str, m: np.ndarray) -> dict:
    a = np.load(ROOT / "Datas" / "universal" / f"{sym}_4hour.npy")
    open_min = a[:, 0].astype(np.int64) // 60; C = a[:, 4].astype(float)
    o = np.argsort(open_min, kind="stable"); open_min, C = open_min[o], C[o]; close_min = open_min + 240; n = len(C)
    T = {}
    for name, Lb in (("T168", 42), ("T336", 84), ("T720", 180)):
        t = np.zeros(n); t[Lb:] = np.sign(C[Lb:] - C[:-Lb]); T[name] = t
    T["Tagree"] = np.where(T["T168"] == T["T720"], T["T168"], 0.0)
    k = 168 / (28.6 * 4.0); f, s = max(2, round(12 * k)), max(3, round(26 * k))
    dif = macd_dif(C, f, s); tm = np.sign(np.nan_to_num(dif)); tm[:3 * s] = 0.0; T["Tmacd168"] = tm
    idx = np.searchsorted(close_min, m, side="right") - 1; ok = idx >= 0; idx = np.maximum(idx, 0)
    return {k_: np.where(ok, v[idx], 0.0).astype(np.int8) for k_, v in T.items()}


# ─────────────────────────── triggers + 6b geometry ───────────────────────────
def triggers(sym: str, p: dict, T: dict, cmap, day0) -> dict:
    """Per source: exec 1-min index e0, direction, session / clock columns, trend columns, and for each grid the 6b geometry
    (R_he, mae_he, R_mfe, len_mfe, mae_mfe) evaluated on ln C. Returns {src: DataFrame}."""
    ts = (p["m"] * 60).astype("datetime64[s]"); fr = minute_frame(p)
    O, H, L, C15, cidx = tf_resample(ts, p["o"], p["h"], p["l"], p["c"], TF_MIN); atr = wilder_atr(H, L, C15)
    S1 = np.log(p["c"]); S15 = np.log(C15); n1 = len(S1); n15 = len(S15)
    lo = STAT_START.value // 60_000_000_000
    out = {}
    for src in SRC3:
        card, var = CARD[src]; _, entries = card_scan(card, var, O, H, L, C15, atr, BASE_PARAMS)
        e0 = np.array([cidx[k] + 1 for k, _ in entries], dtype=np.int64); d = np.array([dd for _, dd in entries], dtype=np.int8)
        keep = (e0 + 61 < n1) & (p["m"][np.minimum(e0, n1 - 1)] >= lo); e0, d = e0[keep], d[keep]
        df = pd.DataFrame(dict(sym=sym, src=src, e0=e0, d=d, m=p["m"][e0], day=fr["day"][e0], hour=fr["hour"][e0],
                               cls=cmap[fr["day"][e0] - day0, fr["hour"][e0]]))
        df["year"] = pd.to_datetime(df.m * 60, unit="s").dt.year
        df["sess_utc"] = sess_utc_label(df.hour + (df.m % 60) / 60.0)
        for tn in TREND5: df[tn] = T[tn][e0]
        for gname, (gmin, W) in GRIDS.items():
            if gmin == 1:
                s = e0; S = S1; nS = n1
            else:
                s = np.searchsorted(cidx, e0, side="left"); S = S15; nS = n15       # next block boundary (>= exec bar)
            ok = s + W < nS
            sfull = np.where(ok, s, 0)
            M = S[sfull[:, None] + np.arange(1, W + 1)[None, :]] - S[sfull][:, None]      # (n_trig, W)
            vD = d[:, None] * M
            R_he = vD[:, -1]; mae_he = np.maximum(0.0, -vD.min(1))
            j = vD.argmax(1); R_mfe = vD[np.arange(len(vD)), j]; len_mfe = j + 1
            mae_mfe = np.maximum(0.0, -np.array([vD[i, :len_mfe[i]].min() for i in range(len(vD))]))
            df[f"{gname}_s"] = s; df[f"{gname}_ok"] = ok
            df[f"{gname}_he_R"] = R_he; df[f"{gname}_he_mae"] = mae_he; df[f"{gname}_he_len"] = W
            df[f"{gname}_mfe_R"] = R_mfe; df[f"{gname}_mfe_mae"] = mae_mfe; df[f"{gname}_mfe_len"] = len_mfe
        out[src] = df
    return out


def classify_vec(R, mae, ln, n, kappa):
    B = n * COST_RT
    vio = np.zeros(len(R), np.int8)
    vio[R < B - 1e-12] = 1
    m2 = (vio == 0) & (mae > kappa * R + 1e-12); vio[m2] = 2
    m3 = (vio == 0) & (ln < L_MIN); vio[m3] = 3
    return vio


def greedy_claim(s: np.ndarray, vio: np.ndarray, ln: np.ndarray, W: int, sel: np.ndarray | None = None) -> np.ndarray:
    """6b claim: good -> claim to e = s + len; bad -> claim to s + W. `sel` restricts the stream (trend-filtered variant)."""
    kept = np.zeros(len(s), bool); claim = -1
    idx = np.flatnonzero(sel) if sel is not None else np.arange(len(s))
    for i in idx:
        si = int(s[i])
        if si < claim: continue
        kept[i] = True; claim = si + (int(ln[i]) if vio[i] == 0 else W)
    return kept


# ─────────────────────────── main ───────────────────────────
def main():
    t0 = time.time(); tabs = {src: [] for src in SRC3}; nmin = {}
    for sym in UNIVERSE9:
        p = load_1min(sym); T = trends5(sym, p["m"]); cmap, day0 = session_class_map(p)
        for src, df in triggers(sym, p, T, cmap, day0).items(): tabs[src].append(df)
        nmin[sym] = len(p["m"]); print(f"  {sym} triggers {[len(tabs[s][-1]) for s in SRC3]} {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(20260917)
    K1 = {s: rng.integers(30 * 1440, nmin[s] - 30 * 1440, size=N_NULL) for s in UNIVERSE9}
    rows = []
    for src in SRC3:
        t = pd.concat(tabs[src], ignore_index=True)
        # trend placebo draws at trigger exec index (per trend): (N_NULL, n_trig) int8
        TD = {}
        for tn in TREND5:
            M = np.zeros((N_NULL, len(t)), np.int8)
            for sym in UNIVERSE9:
                k = (t.sym == sym).to_numpy()
                if not k.any(): continue
                p = load_1min(sym); Tm = trends5(sym, p["m"])[tn]; e0 = t.e0.to_numpy()[k]; n = nmin[sym]
                M[:, k] = Tm[(e0[None, :] - K1[sym][:, None]) % n]
            TD[tn] = M
        d = t.d.to_numpy(); cls = t.cls.to_numpy(); yr = t.year.to_numpy(); symv = t.sym.to_numpy()
        sym_off = t.sym.map({sm: i for i, sm in enumerate(UNIVERSE9)}).to_numpy().astype(np.int64) * 10**9   # greedy claim must not cross symbols
        for gname, (gmin, W) in GRIDS.items():
            okg = t[f"{gname}_ok"].to_numpy(); s = t[f"{gname}_s"].to_numpy().astype(np.int64) + sym_off
            for ex in ("he", "mfe"):
                R = t[f"{gname}_{ex}_R"].to_numpy(); mae = t[f"{gname}_{ex}_mae"].to_numpy(); ln = np.broadcast_to(t[f"{gname}_{ex}_len"].to_numpy(), R.shape)
                for n, kt in ARMS:
                    kappa = kt / 100.0; vio = classify_vec(R, mae, ln, n, kappa); vio[~okg] = 1
                    kept = greedy_claim(s, vio, ln, W, sel=okg)
                    bad = (vio != 0).astype(float)
                    arm = f"{src}_{ex}_{gname}_n{n}_c{kt}"
                    for tn in TREND5:
                        Tv = t[tn].to_numpy(); Mn = TD[tn]
                        for cname, cm in (("all", np.ones(len(t), bool)), ("hot", cls == 0), ("cold", cls == 1)):
                            base = kept & cm
                            if base.sum() < 50: continue
                            with_ = base & (d == Tv) & (Tv != 0); ag = base & (d == -Tv) & (Tv != 0)
                            b_all = bad[base].mean(); b_w = bad[with_].mean() if with_.sum() >= 20 else np.nan; b_a = bad[ag].mean() if ag.sum() >= 20 else np.nan
                            dbad = (b_w - b_all) * 100
                            # decomposition of the delta by violation type
                            dec = {VIO[v]: ((vio[with_] == v).mean() - (vio[base] == v).mean()) * 100 for v in (1, 2, 3)}
                            # N1: placebo trend re-selects the subset
                            Mb = Mn[:, base]; db = d[base]; bb = bad[base]
                            wm = (Mb == db[None, :]) & (Mb != 0)
                            cnt = wm.sum(1); nullb = (wm * bb[None, :]).sum(1) / np.where(cnt > 0, cnt, np.nan)
                            null_d = (nullb - b_all) * 100
                            p = float(np.nanmean(null_d <= dbad))
                            # consistency
                            yrs = [(bad[with_ & (yr == y)].mean() - bad[base & (yr == y)].mean()) for y in range(2020, 2025) if (with_ & (yr == y)).sum() >= 20]
                            sy = [(bad[with_ & (symv == sm)].mean() - bad[base & (symv == sm)].mean()) for sm in UNIVERSE9 if (with_ & (symv == sm)).sum() >= 20]
                            good_all = int((bad[base] == 0).sum()); good_w = int((bad[with_] == 0).sum())
                            # AUC of the single flag (with-trend) as a good-vs-bad classifier
                            g = bad[base] == 0; f = (d == Tv)[base] & (Tv != 0)[base]
                            auc = 0.5 + (f[g].mean() - f[~g].mean()) / 2 if g.sum() and (~g).sum() else np.nan
                            rec = dict(arm=arm, src=src, exit=ex, grid=gname, n=n, kappa=kappa, trend=tn, cls=cname, n_all=int(base.sum()), n_with=int(with_.sum()),
                                       bad_all=b_all * 100, bad_with=b_w * 100, bad_against=b_a * 100, dbad=dbad, p_N1=p, N1_p05=float(np.nanpercentile(null_d, 5)),
                                       d_cost=dec["cost"], d_mae=dec["mae"], d_short=dec["short"], yrs_neg=int(sum(v < 0 for v in yrs)), yrs_n=len(yrs), syms_neg=int(sum(v < 0 for v in sy)), syms_n=len(sy),
                                       good_all=good_all, good_with=good_w, retention=good_w / good_all if good_all else np.nan, auc_flag=auc,
                                       cost_share_all=(vio[base] == 1).mean() * 100, mae_share_all=(vio[base] == 2).mean() * 100, short_share_all=(vio[base] == 3).mean() * 100)
                            if cname == "all":   # density of the trend-filtered stream (greedy re-run on the with-trend triggers)
                                sel = okg & (d == Tv) & (Tv != 0); kf = greedy_claim(s, vio, ln, W, sel=sel)
                                gy = pd.Series((bad == 0) & kf).groupby([symv, yr]).sum(); rec["good_per_sym_year_med"] = float(gy[gy.index.get_level_values(1) >= 2020].median())
                            rows.append(rec)
            print(f"  {src} {gname} done {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows); res.to_csv(REP / "wts1_p2_arms.tsv", sep="\t", index=False)
    write_report(res, time.time() - t0)


def write_report(res: pd.DataFrame, secs: float):
    a = res[res.cls == "all"].copy(); a["pass"] = (a.dbad < 0) & (a.p_N1 < ALPHA) & (a.yrs_neg >= 4) & (a.syms_neg >= 6); a["thin"] = a.retention < 0.4
    L = [f"# P2 — 趨勢 gate 能否減少 6b 壞觸發（well_trendsess1）", "",
         f"spec design.md §P2（凍結 67946b3）。U9 1-min 2020–24；6b 標籤逐字（c_rt 14 bp、n∈{{2,3,5}}、κ∈{{0.3,0.4,0.5}}、d1W60 / d15W300、L_min 9、貪婪 claim）；趨勢 5 條 × 108 arms；N1 {N_NULL} 抽；α = 0.05/9。執行 {secs / 60:.1f} min。", ""]
    # headline by (src, exit, grid) x trend: median dbad over 9 (n,kappa), pass count, median retention, decomposition medians
    g = a.groupby(["src", "exit", "grid", "trend"]).agg(n_arms=("arm", "count"), bad_all_med=("bad_all", "median"), bad_with_med=("bad_with", "median"), bad_against_med=("bad_against", "median"),
                                                          dbad_med=("dbad", "median"), dbad_min=("dbad", "min"), dbad_max=("dbad", "max"), n_pass=("pass", "sum"), n_thin=("thin", "sum"),
                                                          retention_med=("retention", "median"), d_cost_med=("d_cost", "median"), d_mae_med=("d_mae", "median"), d_short_med=("d_short", "median"), auc_med=("auc_flag", "median")).reset_index()
    L += [f"## 結論一行：**Δbad 減少宣稱成立 {int(a['pass'].sum())}/{len(a)} arm×trend**（108 arms × 5 trends；`thin` = 保留率 < 0.4 者 {int(a.thin.sum())}）", "",
          "## 家族層（每列 = 9 個 (n, κ) 格的中位數；Δbad = bad%_with − bad%_all，pp，負 = 減少）", md(g, 2), ""]
    # by trend summary
    tsum = a.groupby("trend").agg(dbad_med=("dbad", "median"), n_pass=("pass", "sum"), retention_med=("retention", "median"), auc_med=("auc_flag", "median")).reset_index()
    L += ["## 趨勢集合比較（全 108 arms）", md(tsum, 3), ""]
    # by source
    ssum = a[a.trend == "T168"].groupby(["src", "exit"]).agg(bad_all_med=("bad_all", "median"), dbad_med=("dbad", "median"), n_pass=("pass", "sum"), cost_share=("cost_share_all", "median"), mae_share=("mae_share_all", "median"), short_share=("short_share_all", "median")).reset_index()
    L += ["## 進場源比較（T168；bad% 構成 = ①cost / ②mae / ③short 佔全部觸發的 %）", md(ssum, 2), ""]
    # sessions
    hc = res[res.cls.isin(["hot", "cold"]) & (res.trend == "T168")].pivot_table(index=["src", "exit", "grid"], columns="cls", values="dbad", aggfunc="median").reset_index()
    hc["cold_minus_hot"] = hc["cold"] - hc["hot"]
    L += ["## 時段（T168；9 格中位數 Δbad；hot / cold 各自對自身 bad%_all）", md(hc, 2), ""]
    # best arms
    L += ["## Δbad 最負的 15 個 arm×trend（all）", md(a.sort_values("dbad").head(15)[["arm", "trend", "n_all", "n_with", "bad_all", "bad_with", "bad_against", "dbad", "p_N1", "d_cost", "d_mae", "d_short", "yrs_neg", "syms_neg", "retention", "good_per_sym_year_med", "pass"]], 2), ""]
    # predictions
    he = a[(a.exit == "he") & (a.trend == "T168")]; mf = a[(a.exit == "mfe") & (a.trend == "T168")]
    he_pass = a[(a.exit == "he")]
    tdiff = a.pivot_table(index="arm", columns="trend", values="dbad")
    eng = a[(a.trend == "T168")].groupby("src").dbad.median(); engb = a[(a.trend == "T168")].groupby("src").bad_all.median(); engw = a[(a.trend == "T168")].groupby("src").bad_with.median()
    L += ["## 預測對照",
          f"- **P2-1** he@T168 Δbad 中位 {he.dbad.median():+.2f} pp（範圍 {he.dbad.min():+.2f}～{he.dbad.max():+.2f}；預測 −1～−4）；分解中位 ①cost {he.d_cost.median():+.2f} / ②mae {he.d_mae.median():+.2f} / ③short {he.d_short.median():+.2f}；d15W300 vs d1W60 |Δ| 中位 {abs(he[he.grid == 'd15W300'].dbad).median():.2f} vs {abs(he[he.grid == 'd1W60'].dbad).median():.2f}。",
          f"- **P2-2** mfe@T168 Δbad 中位 {mf.dbad.median():+.2f} pp（|Δ| < 2 預測）；mfe 壞觸發構成 ①{mf.cost_share_all.median():.1f} / ②{mf.mae_share_all.median():.1f} / ③{mf.short_share_all.median():.1f} %。",
          f"- **P2-3** he 家族過 α：{int(he_pass['pass'].sum())}/{len(he_pass)}（d15W300 {int(he_pass[he_pass.grid == 'd15W300']['pass'].sum())} / d1W60 {int(he_pass[he_pass.grid == 'd1W60']['pass'].sum())}）；|T336 − T168| 中位 {abs(tdiff['T336'] - tdiff['T168']).median():.2f} pp、|T720 − T168| {abs(tdiff['T720'] - tdiff['T168']).median():.2f}、|Tmacd168 − T168| {abs(tdiff['Tmacd168'] - tdiff['T168']).median():.2f}；Tagree Δbad 中位 {tsum.set_index('trend').dbad_med['Tagree']:+.2f}、保留率 {tsum.set_index('trend').retention_med['Tagree']:.2f}。",
          f"- **P2-4** cold − hot Δbad 中位 {hc.cold_minus_hot.median():+.2f} pp（cold 減少 ≥ hot 預測 → cold_minus_hot ≤ 0）；cold ≤ hot 的家族 {int((hc.cold_minus_hot <= 0).sum())}/{len(hc)}。",
          f"- **P2-5** bad%_all 中位：{', '.join(f'{k} {v:.1f}' for k, v in engb.items())}；Δbad 中位：{', '.join(f'{k} {v:+.2f}' for k, v in eng.items())}；順勢子集 bad%：{', '.join(f'{k} {v:.1f}' for k, v in engw.items())}。",
          f"- **P2-6** |Δbad| 最大 {abs(a.dbad).max():.2f} pp；順勢子集 good% 最高 {100 - a.bad_with.min():.1f}%（{a.loc[a.bad_with.idxmin(), 'arm']} @ {a.loc[a.bad_with.idxmin(), 'trend']}）。",
          f"- **P2-7** 立案 0（標籤層、未來驵驗）。", ""]
    (REP / "wts1_p2_labels.md").write_text("\n".join(L).replace("驵驗", "驗證"))
    print(f"pass {int(a['pass'].sum())}/{len(a)}; report -> {REP / 'wts1_p2_labels.md'}")


if __name__ == "__main__":
    main()
