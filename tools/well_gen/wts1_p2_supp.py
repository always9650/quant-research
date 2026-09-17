"""well_trendsess1 P2 supp — WHEN do 6b good / bad triggers happen, and how stable is the label under a +-n kline entry error?
(user questions 2026-09-17; descriptive, record-only, no gate). Representative 6b arm n=3, kappa=0.4 (G2 representative), U9 2020-24.
  (A) good% by volume-defined session / UTC session / hour; by vol regime (ATR15 quintile, per symbol); by 4h regime quadrant (T168 x vol hi/lo)
  (B) good% around scheduled macro events (FOMC / CPI / NFP, D-2..D+2) vs a same-size random-day null (2000 draws)
  (C) buy vs sell: good% by trigger direction, and direction x 168h trend alignment
  (D) label stability under a +-n grid-step entry shift (n = 1, 2, 3): P(label unchanged), P(still good | good), mean R retention
Writes reports/wts1_p2_supp.md."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wts1_common import *                                        # noqa: F401,F403,E402
from tools.well_gen.wts1_p2_labels import trends5, triggers, classify_vec, SRC3, GRIDS, TREND5   # noqa: E402
from tools.mcts_oracle.s6b_labels import L_MIN                                  # noqa: E402

N_REP, K_REP = 3, 0.4
EV = ROOT / "autoresearch" / "event_news_probe"
SHIFTS = (1, 2, 3)


def event_days(name):
    return sorted(set(pd.to_datetime(pd.read_csv(EV / f"dates_{name}.txt", header=None)[0]).dt.normalize()))


def label_arm(t, gname, ex):
    R = t[f"{gname}_{ex}_R"].to_numpy(); mae = t[f"{gname}_{ex}_mae"].to_numpy(); ln = np.broadcast_to(t[f"{gname}_{ex}_len"].to_numpy(), R.shape)
    vio = classify_vec(R, mae, ln, N_REP, K_REP); vio[~t[f"{gname}_ok"].to_numpy()] = 1
    return vio


def shifted_geometry(S, s, d, W, ok, shift):
    """Re-evaluate he / mfe geometry with entry moved by `shift` grid steps (negative = earlier)."""
    s2 = s + shift; ok2 = ok & (s2 >= 0) & (s2 + W < len(S))
    sf = np.where(ok2, s2, 0); M = S[sf[:, None] + np.arange(1, W + 1)[None, :]] - S[sf][:, None]; vD = d[:, None] * M
    R_he = vD[:, -1]; mae_he = np.maximum(0, -vD.min(1)); j = vD.argmax(1); R_mfe = vD[np.arange(len(vD)), j]; ln_mfe = j + 1
    mae_mfe = np.maximum(0, -np.array([vD[i, :ln_mfe[i]].min() for i in range(len(vD))]))
    return ok2, dict(he=(R_he, mae_he, np.full(len(R_he), W)), mfe=(R_mfe, mae_mfe, ln_mfe))


def main():
    tabs = {s: [] for s in SRC3}; shift_rows = []
    for sym in UNIVERSE9:
        p = load_1min(sym); T = trends5(sym, p["m"]); cmap, day0 = session_class_map(p)
        tr = triggers(sym, p, T, cmap, day0)
        ts = (p["m"] * 60).astype("datetime64[s]"); O, H, L, C15, cidx = tf_resample(ts, p["o"], p["h"], p["l"], p["c"], TF_MIN); atr = wilder_atr(H, L, C15)
        S1 = np.log(p["c"]); S15 = np.log(C15)
        for src, t in tr.items():
            k = np.searchsorted(cidx, t.e0.to_numpy() - 1)                 # 15min bar closed at e0-1
            t["atr_bps"] = atr[np.minimum(k, len(atr) - 1)] / C15[np.minimum(k, len(atr) - 1)] * 1e4
            # (D) label stability under +-n entry shift (representative arm)
            for gname, (gmin, W) in GRIDS.items():
                S = S1 if gmin == 1 else S15; s = t[f"{gname}_s"].to_numpy(); d = t.d.to_numpy().astype(float); ok = t[f"{gname}_ok"].to_numpy()
                base = {ex: label_arm(t, gname, ex) for ex in ("he", "mfe")}
                for sh in [-3, -2, -1, 1, 2, 3]:
                    ok2, geo = shifted_geometry(S, s, d, W, ok, sh)
                    for ex in ("he", "mfe"):
                        R, mae, ln = geo[ex]; v2 = classify_vec(R, mae, ln, N_REP, K_REP); v2[~ok2] = 1
                        b0 = base[ex] != 0; b2 = v2 != 0; m = ok & ok2
                        g0 = (~b0) & m
                        shift_rows.append(dict(sym=sym, src=src, grid=gname, exit=ex, shift=sh, n=int(m.sum()), agree=float((b0[m] == b2[m]).mean()),
                                               still_good=float((~b2[g0]).mean()) if g0.sum() else np.nan, newly_good=float((~b2[b0 & m]).mean()),
                                               R_ret=float(R[g0].mean() / t[f"{gname}_{ex}_R"].to_numpy()[g0].mean()) if g0.sum() else np.nan))
            tabs[src].append(t)
        print(sym, flush=True)
    df = pd.concat([pd.concat(v, ignore_index=True) for v in tabs.values()], ignore_index=True)
    for gname in GRIDS:
        for ex in ("he", "mfe"):
            df[f"good_{gname}_{ex}"] = (label_arm(df, gname, ex) == 0)
    df["clsn"] = df.cls.map(CLS).fillna("undef"); df["date"] = pd.to_datetime(df.m * 60, unit="s").dt.normalize()
    # vol quintile per symbol, regime quadrant
    df["vol_q"] = df.groupby("sym").atr_bps.transform(lambda x: pd.qcut(x, 5, labels=False, duplicates="drop"))
    df["vol_hi"] = df.groupby("sym").atr_bps.transform(lambda x: x > x.median())
    df["quad"] = np.where(df.T168 > 0, "up", "down") + "_" + np.where(df.vol_hi, "hiVol", "loVol")
    goods = [c for c in df.columns if c.startswith("good_")]
    L = ["# P2 supp — 好 / 壞觸發發生時機（時段 / regime / 事件）與 ±n K 線容錯（well_trendsess1）", "",
         f"代表臂 n={N_REP}, κ={K_REP}（6b G2 代表格）；donch / zz / engulf @15min、U9 2020-01 → 2024-12；good% = 6b 三條件全過的觸發比例（未來驗證標籤）。記錄件、無 gate。", "",
         "## 基準 good%（全觸發）", md(df.groupby("src")[goods].mean().mul(100).reset_index(), 1), ""]
    def by(col, title, extra_cols=None):
        g = df.groupby(["src", col])[goods].mean().mul(100).reset_index(); cnt = df.groupby(["src", col]).size().rename("n").reset_index()
        g = g.merge(cnt, on=["src", col]); return [f"## {title}", md(g, 1), ""]
    L += by("clsn", "(A1) volume-defined 時段（hot = 成交量前 8 小時 / cold = 後 8 / mid）")
    L += by("sess_utc", "(A2) UTC 四時段")
    hr = df.groupby("hour")[goods].mean().mul(100).reset_index(); hr["n"] = df.groupby("hour").size().values
    L += ["(A3) UTC 進場小時（三源合併）", md(hr, 1), ""]
    L += by("vol_q", "(A4) 進場時 ATR15 五分位（逐幣；0 = 最低 vol）")
    L += by("quad", "(A5) 4h regime 象限（T168 方向 × ATR15 高 / 低於逐幣中位）")
    # (B) events
    ev_rows = []; rng = np.random.default_rng(0); alld = np.array(sorted(df.date.unique()))
    for name in ("fomc", "cpi_bls", "nfp_bls"):
        days = pd.DatetimeIndex(event_days(name)); days = days[(days >= STAT_START) & (days < DEV_END)]
        for rel in range(-2, 3):
            win = set(days + pd.Timedelta(days=rel)); m = df.date.isin(win)
            for gcol in ("good_d1W60_he", "good_d15W300_he", "good_d15W300_mfe"):
                act = df.loc[m, gcol].mean() * 100; base = df[gcol].mean() * 100
                nd = len(win & set(alld)); null = np.empty(300)
                for i in range(300):
                    rd = set(rng.choice(alld, nd, replace=False)); null[i] = df.loc[df.date.isin(rd), gcol].mean() * 100
                ev_rows.append(dict(event=name, rel=rel, label=gcol, n_days=nd, n_trig=int(m.sum()), good_pct=act, base=base, null_p05=np.percentile(null, 5), null_p95=np.percentile(null, 95),
                                    flag=("LOW" if act < np.percentile(null, 5) else "HIGH" if act > np.percentile(null, 95) else "")))
    L += ["## (B) 排程總經事件前後（D−2…D+2；null = 同日數隨機日 300 抽）", md(pd.DataFrame(ev_rows), 1), ""]
    # (C) buy vs sell
    df["dir"] = np.where(df.d > 0, "buy", "sell"); df["align"] = np.where(df.T168 == df.d, "with", np.where(df.T168 == -df.d, "against", "none"))
    L += by("dir", "(C1) 買點 vs 賣點（觸發方向）good%")
    g = df.groupby(["src", "dir", "align"])[goods].mean().mul(100).reset_index(); g["n"] = df.groupby(["src", "dir", "align"]).size().values
    L += ["## (C2) 方向 × 168h 趨勢對齊", md(g, 1), ""]
    # (D) shift stability
    sr = pd.DataFrame(shift_rows)
    agg = sr.groupby(["src", "grid", "exit", "shift"]).apply(lambda x: pd.Series(dict(n=int(x.n.sum()), agree=np.average(x.agree, weights=x.n), still_good=np.nanmean(x.still_good), newly_good=np.nanmean(x.newly_good), R_ret=np.nanmean(x.R_ret)))).reset_index()
    L += ["## (D) 進場點移動 ±n 格（d1W60：n 分鐘；d15W300：n × 15 分鐘）後，6b 標籤是否不變", md(agg, 3), "",
          "`agree` = 好/壞標籤與原進場一致的比例；`still_good` = 原本好觸發、移動後仍好的比例；`newly_good` = 原本壞觸發、移動後變好的比例；`R_ret` = 原好觸發移動後 R 的均值比。負 shift = 提前進場。", ""]
    pooled = sr.groupby(["grid", "exit", "shift"]).apply(lambda x: pd.Series(dict(agree=np.average(x.agree, weights=x.n), still_good=np.nanmean(x.still_good)))).reset_index()
    L += ["### 三源合併", md(pooled, 3), ""]
    (REP / "wts1_p2_supp.md").write_text("\n".join(L)); print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
