"""well_trendsess1 P1 supp — (a) year x class consistency of the non-preregistered he_W60 cold > hot gross reading,
(b) UTC fixed four-session breakdown (design 'session (ii)', report layer), (c) hour-of-day gross profile of with-trend he_W60."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wts1_common import *   # noqa: F401,F403,E402


def main():
    tabs = []
    for sym in UNIVERSE9:
        p = load_1min(sym); tr = trend_per_minute(sym, p["m"]); cmap, day0 = session_class_map(p)
        tabs.append(trade_table(sym, p, tr, cmap, day0))
    df = pd.concat(tabs, ignore_index=True)
    df["clsn"] = df.cls.map(CLS).fillna("undef")
    L = ["# P1 supp — 年 × 時段一致性 / UTC 四時段 / 小時剖面（well_trendsess1）", ""]
    # (a) he_W60 with-trend: gross bps per trade by (src, trend, cls, year) + sign count
    w = df[df.W == W60]
    for trend in ("T168", "Tagree"):
        t = w[(w.d == w[trend]) & (w[trend] != 0) & (w.clsn.isin(["hot", "cold"]))]
        g = t.groupby(["src", "clsn", "year"]).he.agg(["mean", "count"]).reset_index()
        piv = g.pivot_table(index=["src", "clsn"], columns="year", values="mean").reset_index()
        L += [f"## (a) he_W60 順勢 gross bps/筆 × 年（{trend}）", md(piv, 2), ""]
        # cold - hot per year
        d = g.pivot_table(index=["src", "year"], columns="clsn", values="mean").reset_index(); d["cold_minus_hot"] = d["cold"] - d["hot"]
        L += [md(d[["src", "year", "hot", "cold", "cold_minus_hot"]], 2), f"cold − hot > 0 的 (src, 年)：{int((d.cold_minus_hot > 0).sum())}/{len(d)}", ""]
        # per symbol
        s = t.groupby(["src", "clsn", "sym"]).he.mean().unstack("clsn"); s["cold_minus_hot"] = s["cold"] - s["hot"]
        L += [f"逐幣 cold − hot > 0：{int((s.cold_minus_hot > 0).sum())}/{len(s)}（{trend}）", ""]
    # (b) UTC four sessions, with-trend, he_W60 / he_W300
    rows = []
    for W, col in ((W60, "he"), (W300, "he")):
        t = df[df.W == W]
        for trend in ("T168", "Tagree"):
            tt = t[(t.d == t[trend]) & (t[trend] != 0)]
            for (src, sess), gg in tt.groupby(["src", "sess_utc"]):
                rows.append(dict(exit=f"he_W{W}", trend=trend, src=src, sess_utc=sess, n=len(gg), gross_bps=gg[col].mean(), net_taker_bps=gg[col].mean() - 2 * TAKER, hit=(gg[col] > 0).mean()))
    L += ["## (b) UTC 固定四時段（順勢子集；ASIA 00–08 / EU 08–13:30 / US 13:30–20 / LATE 20–24）", md(pd.DataFrame(rows), 2), ""]
    # (c) hour-of-day gross profile (with-trend he_W60, pooled src, T168)
    t = w[(w.d == w.T168) & (w.T168 != 0)]
    prof = t.groupby("hour").he.agg(["mean", "count"]).reset_index().rename(columns={"mean": "gross_bps", "count": "n"})
    hotfrac = df.groupby("hour").clsn.apply(lambda s: (s == "hot").mean()).rename("hot_frac").reset_index()
    coldfrac = df.groupby("hour").clsn.apply(lambda s: (s == "cold").mean()).rename("cold_frac").reset_index()
    prof = prof.merge(hotfrac, on="hour").merge(coldfrac, on="hour")
    L += ["## (c) he_W60 順勢（T168、donch+zz 合併）gross bps/筆 × UTC 進場小時，附該小時被標 hot / cold 的比例", md(prof, 2), ""]
    # against-trend in hot hours (fade both directions?)
    rows = []
    for src in SRCS:
        for clsn in ("hot", "cold"):
            for side, mk in (("with", w.d == w.T168), ("against", w.d == -w.T168)):
                gg = w[(w.src == src) & (w.clsn == clsn) & mk & (w.T168 != 0)]
                rows.append(dict(src=src, cls=clsn, side=side, n=len(gg), gross_bps=gg.he.mean(), hit=(gg.he > 0).mean()))
    L += ["## (d) he_W60 hot / cold × 順勢 / 逆勢 gross（T168）：熱門時段 15min 突破是否雙向被 fade", md(pd.DataFrame(rows), 2), ""]
    (REP / "wts1_p1_supp.md").write_text("\n".join(L)); print("\n".join(L[:40]))


def asia_thread():
    """(e) non-preregistered open-thread reading: ASIA (00-08 UTC) he_W60 with-trend — yearly / per-symbol sign, maker & taker basket Sharpe."""
    tabs, alive_days = [], {}
    for sym in UNIVERSE9:
        p = load_1min(sym); tr = trend_per_minute(sym, p["m"]); cmap, day0 = session_class_map(p)
        d = trade_table(sym, p, tr, cmap, day0); tabs.append(d)
        alive_days[sym] = (max(int(p["m"][0] // 1440), int(STAT_START.value // 86_400_000_000_000)), int(p["m"][-1] // 1440))
    df = pd.concat(tabs, ignore_index=True); alive = alive_panel(alive_days)
    w = df[(df.W == W60)]
    L = ["## (e) open-thread 讀數（非預註冊）：ASIA 00–08 UTC × he_W60 順勢", ""]
    rows = []
    for trend in ("T168", "Tagree"):
        for src in SRCS:
            for sess in ("ASIA", "ASIA_01_08", "US", "LATE"):
                t = w[(w.src == src) & (w.d == w[trend]) & (w[trend] != 0)]
                t = t[(t.hour >= 1) & (t.hour < 8)] if sess == "ASIA_01_08" else t[t.sess_utc == sess]
                st = cell_stats(t, "he", alive); st.pop("_daily_taker", None)
                yr = t.groupby("year").he.mean(); sy = t.groupby("sym").he.mean()
                rows.append(dict(trend=trend, src=src, sess=sess, n=st["n"], gross_bps=st["gross_bps"], net_maker_bps=st["net_maker_bps"], net_taker_bps=st["net_taker_bps"],
                                 sh_gross=st["sh_gross"], sh_maker=st["sh_maker"], sh_taker=st["sh_taker"], yrs_gross_pos=int((yr > 0).sum()), yrs_maker_pos=int((yr > 2 * MAKER).sum()),
                                 syms_maker_pos=int((sy > 2 * MAKER).sum()), trades_per_day=len(t) / alive.sum().sum() * len(UNIVERSE9)))
    L += [md(pd.DataFrame(rows), 2), "", "`ASIA_01_08` = 去掉 00 UTC（日界 / 4h 收盤與 W1 換倉相位共振的小時）。`trades_per_day` = 每日筆數（九幣合計）。", ""]
    with open(REP / "wts1_p1_supp.md", "a") as f: f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(); asia_thread()
