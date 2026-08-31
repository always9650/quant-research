"""well_gen3 — (b) 真獨立新井輪：E1/E2 美股軸移植 + C4 vol-forecast sizing + C5 path-signature
（spec: autoresearch/well_gen3/PROMPT_well_gen3.md，P-WG3-1..5 凍結，commit 9008605）。

窗口紀律：dev < 2024-12-11、零 frozen 接觸（equity 軸 2024-12-11+ 保留為未來驗證窗）。
E1/E2 會計 = equity_g4.strat_net 同口徑（日線日報酬、net@5bps、√252）；
C4 會計 = wg2 段口徑（4H 段=6 bars、maker 2bps、√365）；C5 = IC probe（非重疊 stride 6）。

執行：uv run python tools/well_gen/wg3_run.py
輸出：autoresearch/well_gen3/reports/wg3_{e1,e2,c4,c5}.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.equity_g3 import EQUITY_POS  # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

REP = ROOT / "autoresearch" / "well_gen3" / "reports"
DEV_END = pd.Timestamp("2024-12-11")
LE, LE2, HE, EC = 250, 120, 20, 5.0 / 1e4      # equity：載體/第二尺度/持有/成本
LC, HC = 42, 6                                  # crypto：W1 網格
MAKER = 2.0 / 1e4
RNG = np.random.default_rng(20260831)
N_NULL = 20
E_FOLDS = list(range(2018, 2025))
C_FOLDS = [2021, 2022, 2023, 2024]


def sharpe(x, bpy=252.0) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(bpy)) if sd > 1e-12 else np.nan


# ───────────────────────── E1 / E2 共用：equity 載體 ─────────────────────────
def equity_daily_net(c: pd.Series, seg_pos: np.ndarray, reb: np.ndarray) -> pd.Series:
    """由 per-seg 持倉重建日報酬（equity_g4.strat_net 同口徑，cost=EC）。"""
    arr = c.to_numpy()
    n = len(arr)
    pos = np.full(n, np.nan)
    for i, t in enumerate(reb):
        pos[t:min(t + HE, n)] = seg_pos[i]
    ret = np.empty(n); ret[0] = 0.0; ret[1:] = arr[1:] / arr[:-1] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    turn = np.zeros(n)
    prev = np.concatenate([[0.0], seg_pos[:-1]])
    turn[reb] = np.abs(seg_pos - prev)
    return pd.Series(pos_prev * ret - turn * EC, index=c.index).dropna()


def build_equity():
    """回傳 {sym: (close, reb, sig250, sig120)} 與段特徵表。"""
    data, rows, sig_series = {}, [], {}
    for s in EQUITY_POS:
        c = load_close(s, "1day")
        c = c[c.index < DEV_END]
        arr = c.to_numpy()
        n = len(arr)
        if n <= LE + HE:
            continue
        reb = np.arange(LE, n - HE, HE)
        sig250 = np.sign(arr[reb] - arr[reb - LE])
        sig120 = np.sign(arr[reb] - arr[reb - LE2])
        data[s] = (c, reb, sig250, sig120)
        r1 = pd.Series(np.log(arr)).diff()
        sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
        mom = np.abs(np.log(arr[reb] / arr[reb - LE])) / (sigma[reb] * np.sqrt(LE))
        r20 = np.log(arr[reb] / arr[reb - HE]) / (sigma[reb] * np.sqrt(HE))
        flip = np.zeros(len(reb)); age = 0
        for i in range(len(reb)):
            age = 0 if (i > 0 and sig250[i] != sig250[i - 1]) else age + 1
            flip[i] = age
        prev = np.concatenate([[0.0], sig250[:-1]])
        seg_net = sig250 * (arr[reb + HE] / arr[reb] - 1.0) - np.abs(sig250 - prev) * EC
        ts = c.index[reb]
        sig_series[s] = pd.Series(sig250, index=ts)
        rows.append(pd.DataFrame({
            "sym": s, "ts": ts, "reb_i": np.arange(len(reb)), "sig": sig250,
            "sigma_t": sigma[reb], "mom_strength": mom, "trend_r20": sig250 * r20,
            "flip_age": np.log1p(flip), "seg_net": seg_net,
        }))
    df = pd.concat(rows, ignore_index=True)
    panel = pd.DataFrame(sig_series).sort_index().ffill()
    aligned = panel.reindex(df.ts.unique()).ffill()
    breadth = []
    for _, r in df.iterrows():
        row = aligned.loc[r.ts]
        others = row.drop(labels=[r.sym]).dropna()
        breadth.append(float((others == r.sig).mean()) if len(others) else np.nan)
    df["breadth"] = breadth
    return data, df.dropna(subset=["sigma_t", "mom_strength", "trend_r20", "breadth"])


def run_e1(data):
    base_p, agree_p = [], []
    for s, (c, reb, s250, s120) in data.items():
        base_p.append(equity_daily_net(c, s250, reb))
        agree_p.append(equity_daily_net(c, np.where(s250 == s120, s250, 0.0), reb))
    b = pd.DataFrame({i: p for i, p in enumerate(base_p)}).mean(axis=1, skipna=True).dropna()
    a = pd.DataFrame({i: p for i, p in enumerate(agree_p)}).mean(axis=1, skipna=True).dropna()
    nulls = []
    for _ in range(N_NULL):
        ps = []
        for s, (c, reb, s250, s120) in data.items():
            off = int(RNG.integers(10, len(reb) - 10))
            s120n = np.roll(s120, off)
            ps.append(equity_daily_net(c, np.where(s250 == s120n, s250, 0.0), reb))
        nulls.append(sharpe(pd.DataFrame({i: p for i, p in enumerate(ps)})
                            .mean(axis=1, skipna=True).dropna()))
    p95 = float(np.quantile(nulls, 0.95))
    sb, sa = sharpe(b), sharpe(a)
    expo = float(np.mean([float((np.where(s250 == s120, s250, 0.0) != 0).mean())
                          for _, (_, _, s250, s120) in data.items()]))
    verdict = (sa > sb) and (sa > p95)
    rows = [
        {"metric": "sharpe_base(=cae_004 載體@5bps)", "value": round(sb, 3)},
        {"metric": "sharpe_agree(120/250 同號)", "value": round(sa, 3)},
        {"metric": "ann_base_pct / ann_agree_pct",
         "value": f"{float(b.mean() * 252 * 100):+.1f} / {float(a.mean() * 252 * 100):+.1f}"},
        {"metric": "exposure_frac_agree", "value": round(expo, 3)},
        {"metric": "null_p95(shifted_sig120)", "value": round(p95, 3)},
        {"metric": "GATE_E1", "value": "PASS" if verdict else "FAIL"},
        {"metric": "window", "value": f"{b.index[0].date()}→{b.index[-1].date()}"},
    ]
    pd.DataFrame(rows).to_csv(REP / "wg3_e1.tsv", sep="\t", index=False)
    print("[E1 equity ms-agree]"); print(pd.DataFrame(rows).to_string(index=False))
    return verdict


def run_e2(data, df):
    from sklearn.ensemble import HistGradientBoostingClassifier
    feats = ["sigma_ratio", "mom_strength", "trend_r20", "breadth", "flip_age"]
    d = df[df.sig != 0].copy()
    d["y"] = (d.seg_net > 0).astype(int)
    d["keep"] = np.nan
    for yr in E_FOLDS:
        tr_m = d.ts < pd.Timestamp(f"{yr}-01-01")
        te_m = (d.ts >= pd.Timestamp(f"{yr}-01-01")) & (d.ts < pd.Timestamp(f"{yr + 1}-01-01"))
        if te_m.sum() == 0 or tr_m.sum() < 500:
            continue
        sstar = d[tr_m].groupby("sym").sigma_t.median()
        for part in (tr_m, te_m):
            d.loc[part, "sigma_ratio"] = d.loc[part, "sigma_t"] / d.loc[part, "sym"].map(sstar)
        m = HistGradientBoostingClassifier(random_state=0, max_iter=200)
        m.fit(d.loc[tr_m, feats], d.loc[tr_m, "y"])
        tau = float(np.quantile(m.predict_proba(d.loc[tr_m, feats])[:, 1], 0.2))
        d.loc[te_m, "keep"] = (m.predict_proba(d.loc[te_m, feats])[:, 1] >= tau).astype(float)

    def daily_basket(keep_map):
        ps = []
        for s, (c, reb, s250, _) in data.items():
            g = d[d.sym == s]
            keep = np.ones(len(reb))
            for _, r in g.iterrows():
                if not np.isnan(r.keep):
                    keep[int(r.reb_i)] = keep_map(r)
            ps.append(equity_daily_net(c, s250 * keep, reb))
        return pd.DataFrame({i: p for i, p in enumerate(ps)}).mean(axis=1, skipna=True).dropna()

    test_lo = pd.Timestamp("2018-01-01")
    b_all = daily_basket(lambda r: 1.0)
    a_all = daily_basket(lambda r: r.keep)
    b, a = b_all[b_all.index >= test_lo], a_all[a_all.index >= test_lo]
    sb, sa = sharpe(b), sharpe(a)
    wins, fold_rows = 0, []
    for yr in E_FOLDS:
        m = (b.index >= pd.Timestamp(f"{yr}-01-01")) & (b.index < pd.Timestamp(f"{yr + 1}-01-01"))
        dy = sharpe(a[m]) - sharpe(b[m])
        wins += int(dy > 0)
        fold_rows.append({"fold": yr, "sharpe_base": round(sharpe(b[m]), 3),
                          "sharpe_abstain": round(sharpe(a[m]), 3), "delta": round(dy, 3)})
    null_d = []
    for _ in range(N_NULL):
        dk = d.copy()
        for yr in E_FOLDS:
            m = (dk.ts >= pd.Timestamp(f"{yr}-01-01")) & (dk.ts < pd.Timestamp(f"{yr + 1}-01-01"))
            if m.sum():
                dk.loc[m, "keep"] = RNG.permutation(dk.loc[m, "keep"].to_numpy())
        keeps = dict(zip(zip(dk.sym, dk.reb_i), dk.keep))
        ps = []
        for s, (c, reb, s250, _) in data.items():
            keep = np.ones(len(reb))
            for i in range(len(reb)):
                v = keeps.get((s, i), np.nan)
                if not np.isnan(v):
                    keep[i] = v
            ps.append(equity_daily_net(c, s250 * keep, reb))
        an = pd.DataFrame({i: p for i, p in enumerate(ps)}).mean(axis=1, skipna=True).dropna()
        an = an[an.index >= test_lo]
        null_d.append(sharpe(an) - sb)
    p95 = float(np.quantile(null_d, 0.95))
    d_pool = sa - sb
    verdict = (d_pool > p95) and (wins >= 5)
    rows = fold_rows + [
        {"fold": "POOLED", "sharpe_base": round(sb, 3), "sharpe_abstain": round(sa, 3),
         "delta": round(d_pool, 3)},
        {"fold": f"GATE_E2(wins{wins}/7 & Δ>{p95:+.3f})", "sharpe_base": np.nan,
         "sharpe_abstain": np.nan, "delta": "PASS" if verdict else "FAIL"},
    ]
    pd.DataFrame(rows).to_csv(REP / "wg3_e2.tsv", sep="\t", index=False)
    print("\n[E2 equity meta-abstain]"); print(pd.DataFrame(rows).to_string(index=False))
    return verdict


# ───────────────────────── C4 vol-forecast sizing ─────────────────────────
def run_c4():
    from sklearn.ensemble import HistGradientBoostingRegressor
    segs = []
    for s in UNIVERSE9:
        c = load_close(s, "4hour")
        c = c[c.index < DEV_END]
        arr = c.to_numpy()
        n = len(arr)
        r1 = pd.Series(np.log(arr)).diff()
        sig_ewma = r1.ewm(span=180, min_periods=60).std()
        reb = np.arange(180, n - HC, HC)
        sig = np.sign(arr[reb] - arr[reb - LC])
        rv = lambda w: r1.rolling(w).std().to_numpy()[reb]
        y_vol = np.array([r1.iloc[t + 1:t + 1 + HC].std() for t in reb])
        segs.append(pd.DataFrame({
            "sym": s, "ts": c.index[reb], "sig": sig,
            "seg_fwd": arr[reb + HC] / arr[reb] - 1.0,
            "ewma": sig_ewma.to_numpy()[reb], "rv6": rv(6), "rv42": rv(42), "rv180": rv(180),
            "absr6": np.abs(np.log(arr[reb] / arr[reb - HC])),
            "absr42": np.abs(np.log(arr[reb] / arr[reb - LC])),
            "y_vol": y_vol,
        }))
    d = pd.concat(segs, ignore_index=True).dropna()
    feats = ["ewma", "rv6", "rv42", "rv180", "absr6", "absr42"]
    d["pred"] = np.nan
    for yr in C_FOLDS:
        tr_m = d.ts < pd.Timestamp(f"{yr}-01-01")
        te_m = (d.ts >= pd.Timestamp(f"{yr}-01-01")) & (d.ts < pd.Timestamp(f"{yr + 1}-01-01"))
        m = HistGradientBoostingRegressor(random_state=0, max_iter=200)
        m.fit(d.loc[tr_m, feats], d.loc[tr_m, "y_vol"])
        d.loc[te_m, "pred"] = m.predict(d.loc[te_m, feats])

    def arm(d_, col):
        sstar = {}
        for yr in C_FOLDS:
            tr = d[d.ts < pd.Timestamp(f"{yr}-01-01")]   # σ* 取自完整段表（含 pred 未定義的 train 段）
            sstar[yr] = tr.groupby("sym").ewma.median()
        rows = []
        for yr in C_FOLDS:
            m = (d_.ts >= pd.Timestamp(f"{yr}-01-01")) & (d_.ts < pd.Timestamp(f"{yr + 1}-01-01"))
            g = d_[m].copy()
            g["size"] = np.clip(g["sym"].map(sstar[yr]) / g[col], 0.25, 1.5)
            pos = g.sig * g["size"]
            prev = g.assign(pos=pos).groupby("sym").pos.shift(1).fillna(0.0)
            g["net"] = pos * g.seg_fwd - (pos - prev).abs() * MAKER
            rows.append(g)
        return pd.concat(rows)
    dn = arm(d.dropna(subset=["pred"]), "ewma")
    dp = arm(d.dropna(subset=["pred"]), "pred")
    fold_rows, wins = [], 0
    for yr in C_FOLDS:
        mN = (dn.ts >= pd.Timestamp(f"{yr}-01-01")) & (dn.ts < pd.Timestamp(f"{yr + 1}-01-01"))
        sN = sharpe(dn[mN].groupby("ts").net.mean(), 365.0)
        sP = sharpe(dp[mN].groupby("ts").net.mean(), 365.0)
        wins += int(sP > sN)
        fold_rows.append({"fold": yr, "sharpe_nowcast": round(sN, 3),
                          "sharpe_forecast": round(sP, 3), "delta": round(sP - sN, 3)})
    sN_all = sharpe(dn.groupby("ts").net.mean(), 365.0)
    sP_all = sharpe(dp.groupby("ts").net.mean(), 365.0)
    verdict = (sP_all > sN_all) and (wins >= 3)
    fold_rows += [
        {"fold": "POOLED", "sharpe_nowcast": round(sN_all, 3),
         "sharpe_forecast": round(sP_all, 3), "delta": round(sP_all - sN_all, 3)},
        {"fold": f"GATE_C4(wins{wins}/4, 超越型弱null)", "sharpe_nowcast": np.nan,
         "sharpe_forecast": np.nan, "delta": "PASS" if verdict else "FAIL"},
    ]
    pd.DataFrame(fold_rows).to_csv(REP / "wg3_c4.tsv", sep="\t", index=False)
    print("\n[C4 vol-forecast sizing]"); print(pd.DataFrame(fold_rows).to_string(index=False))
    return verdict


# ───────────────────────── C5 path-signature（Lévy area） ─────────────────────────
def run_c5():
    W = 64
    frames = []
    for s in UNIVERSE9:
        c = load_close(s, "4hour")
        c = c[c.index < DEV_END]
        x = np.log(c.to_numpy())
        n = len(x)
        r1 = pd.Series(x).diff()
        sig = r1.ewm(span=180, min_periods=60).std().to_numpy()
        idx = np.arange(W + 180, n - HC, HC)
        tau = np.linspace(0, 1, W)
        dtau = np.diff(tau)
        levy, r64, qv = [], [], []
        for t in idx:
            seg = x[t - W + 1:t + 1] - x[t - W + 1]
            dx = np.diff(seg)
            mid_t = (tau[:-1] + tau[1:]) / 2
            mid_x = (seg[:-1] + seg[1:]) / 2
            levy.append(0.5 * float(np.sum(mid_t * dx - mid_x * dtau)))
            r64.append(float(seg[-1]))
            qv.append(float(np.sum(dx ** 2)))
        sc = sig[idx] + 1e-12
        fwd = np.array([x[min(t + HC, n - 1)] - x[t] for t in idx])
        fwd_vol = np.array([r1.iloc[t + 1:t + 1 + HC].std() for t in idx])
        frames.append(pd.DataFrame({
            "sym": s, "levy": np.array(levy) / (sc * W), "r64": np.array(r64) / (sc * np.sqrt(W)),
            "qv": np.array(qv) / (sc ** 2 * W), "y_dir": fwd / (sc * np.sqrt(HC)),
            "y_vol": fwd_vol / sc,
        }).dropna())
    pool = pd.concat(frames, ignore_index=True)

    def rank_resid(y, x):
        b = np.polyfit(x, y, 1)
        return y - np.polyval(b, x)

    rows = []
    for face, ycol, ctrl in [("dir", "y_dir", "r64"), ("vol", "y_vol", "qv")]:
        ic = float(spearmanr(pool.levy, pool[ycol]).statistic)
        rk = pool[["levy", ctrl, ycol]].rank()
        icp = float(spearmanr(rank_resid(rk.levy.to_numpy(), rk[ctrl].to_numpy()),
                              rank_resid(rk[ycol].to_numpy(), rk[ctrl].to_numpy())).statistic)
        nulls, nulls_p = [], []
        for _ in range(24):
            sh = []
            for _, g in pool.groupby("sym"):
                off = int(RNG.integers(100, len(g) - 100))
                sh.append(np.roll(g[ycol].to_numpy(), off))
            yn = np.concatenate(sh)
            nulls.append(abs(float(spearmanr(pool.levy, yn).statistic)))
            rkn = pd.Series(yn).rank().to_numpy()
            nulls_p.append(abs(float(spearmanr(
                rank_resid(rk.levy.to_numpy(), rk[ctrl].to_numpy()),
                rank_resid(rkn, rk[ctrl].to_numpy())).statistic)))
        p95, p95p = float(np.quantile(nulls, 0.95)), float(np.quantile(nulls_p, 0.95))
        ok = (abs(ic) > p95) and (abs(icp) > p95p)
        rows.append({"face": face, "ic_levy": round(ic, 4), "null_p95": round(p95, 4),
                     "ic_partial_ctrl": round(icp, 4), "null_p95_partial": round(p95p, 4),
                     "ic_ctrl": round(float(spearmanr(pool[ctrl], pool[ycol]).statistic), 4),
                     "gate": "PASS" if ok else "fail"})
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wg3_c5.tsv", sep="\t", index=False)
    print("\n[C5 path-signature Lévy area]"); print(out.to_string(index=False))
    verdict = bool((out.gate == "PASS").any())
    print(f"  n_pooled={len(pool)}")
    return verdict


def main():
    REP.mkdir(parents=True, exist_ok=True)
    data, df = build_equity()
    print(f"equity segments: {len(df)} rows, {df.ts.min().date()} → {df.ts.max().date()}")
    e1 = run_e1(data)
    e2 = run_e2(data, df)
    c4 = run_c4()
    c5 = run_c5()
    print(f"\n=== well_gen3: E1={'PASS' if e1 else 'FAIL'} E2={'PASS' if e2 else 'FAIL'} "
          f"C4={'PASS' if c4 else 'FAIL'} C5={'PASS' if c5 else 'FAIL'} ===")


if __name__ == "__main__":
    main()
