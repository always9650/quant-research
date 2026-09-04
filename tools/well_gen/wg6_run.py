"""wg6 — PIT universe axis for the W1 carrier (TSMOM 4H sign(r_168h), rebalance 24h). Zero training.
Reads Datas/external/pit_universe/*.parquet (fapi 4h, all USDT-M perps ever listed), dev ≤ 2024-12-10.
Writes autoresearch/well_gen6/reports/wg6_pit.md + wg6_results.tsv."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "Datas" / "external" / "pit_universe"; OUT = ROOT / "autoresearch" / "well_gen6"
U9 = ["BTCUSDT","ETHUSDT","BNBUSDT","ADAUSDT","XRPUSDT","TRXUSDT","DOGEUSDT","SOLUSDT","AVAXUSDT"]
L, H, BPY = 42, 6, 2190                      # 168h / 24h in 4h bars; bars per year
MAKER, TAKER = 2.0, 7.0
DEV_END = pd.Timestamp("2024-12-10 23:59", tz="UTC"); MIN_AGE_BARS = 14 * 6
WIN_START, WIN_END, TAG = None, DEV_END, ""   # overridden by --start/--end (one-shot sealed-window read, user-authorised)

def load_panel():
    ro = pd.read_csv(SRC / "roster.tsv", sep="\t"); ro = ro[ro.n_bars > L + H]
    closes, qvs = {}, {}
    for s in ro.symbol:
        d = pd.read_parquet(SRC / f"{s}_4h.parquet").set_index("ts"); d = d[~d.index.duplicated()]
        closes[s] = d.Close; qvs[s] = d.qv
    C = pd.DataFrame(closes).sort_index(); Q = pd.DataFrame(qvs).reindex(C.index)
    C = C[C.index <= WIN_END]; Q = Q[Q.index <= WIN_END]
    return C, Q

def per_symbol(c: np.ndarray, sig_roll=0):
    """pos/gross/turnover arrays on the panel grid (NaN outside the symbol's life)."""
    n = len(c); pos = np.full(n, np.nan); alive = np.isfinite(c)
    idx = np.where(alive)[0]
    if len(idx) <= L + H: return pos, np.full(n, np.nan), np.zeros(n)
    first, last = idx[0], idx[-1]
    cf = pd.Series(c).ffill().to_numpy()          # gaps inside life ffilled (rare)
    reb = np.arange(first + L, last + 1, H)
    sig = np.sign(cf[reb] - cf[reb - L])
    if sig_roll: sig = np.roll(sig, sig_roll)
    for i, t in enumerate(reb): pos[t:min(t + H, last + 1)] = sig[i]
    ret = np.full(n, np.nan); ret[first + 1:last + 1] = cf[first + 1:last + 1] / cf[first:last] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]]); gross = pos_prev * ret
    turn = np.zeros(n); prev = np.concatenate([[0.0], sig[:-1]]); turn[reb] = np.abs(sig - prev)
    if last + 1 < n: turn[last] += np.abs(pos[last]) if np.isfinite(pos[last]) else 0.0   # forced close at delisting
    return pos, gross, turn

def membership(C, Q, kind, N=None):
    """Boolean member matrix on the grid using only info ≤ t (age from first bar; liquidity = trailing 30d median qv)."""
    alive = C.notna(); first = alive.idxmax(); age = (np.arange(len(C))[:, None] - alive.values.argmax(0)[None, :])
    age_ok = alive.values & (age >= MIN_AGE_BARS)
    if kind == "U9": return pd.DataFrame(age_ok & np.isin(C.columns, U9)[None, :], index=C.index, columns=C.columns)
    if kind == "all": return pd.DataFrame(age_ok, index=C.index, columns=C.columns)
    if kind == "young": return pd.DataFrame(age_ok & (age < 180 * 6), index=C.index, columns=C.columns)
    liq = Q.rolling(30 * 6, min_periods=7 * 6).median().shift(1).where(age_ok)
    rank = liq.rank(axis=1, ascending=False)
    if kind == "top": return (rank <= N) & age_ok
    if kind == "tail": return pd.DataFrame(age_ok & ~((rank <= 40).values), index=C.index, columns=C.columns)

def basket(gross, turn, M):
    """Equal-weight pooled per-bar gross/turnover across members (membership frozen between rebalances)."""
    G = np.where(M.values & np.isfinite(gross), gross, np.nan); T = np.where(M.values, turn, 0.0)
    if WIN_START is not None:
        keep = np.asarray(M.index >= WIN_START); G = G[keep]; T = T[keep]; M = M[keep]
    cnt = np.isfinite(G).sum(1); g = np.nansum(G, 1) / np.maximum(cnt, 1); t = T.sum(1) / np.maximum(cnt, 1)
    ok = cnt > 0
    return pd.DataFrame({"gross": g, "turnover": t, "n": cnt}, index=M.index)[ok]

def stats(b):
    g, t = b.gross.values, b.turnover.values; be = 1e4 * g.sum() / max(t.sum(), 1e-12)
    out = dict(breakeven_bps=be, net_maker_bps=be - MAKER, net_taker_bps=be - TAKER, n_med=float(b.n.median()))
    for tag, c in [("gross", 0), ("maker", MAKER / 1e4), ("taker", TAKER / 1e4)]:
        net = g - t * c; out[f"sharpe_{tag}"] = net.mean() / (net.std() + 1e-12) * np.sqrt(BPY); out[f"ann_{tag}_pct"] = net.mean() * BPY * 100
    iv = b.index.asi8; edges = np.linspace(iv[0], iv[-1], 5); folds = []
    for i in range(4):
        m = (iv >= edges[i]) & (iv <= edges[i + 1]); st = t[m].sum(); folds.append((1e4 * g[m].sum() / st if st > 0 else np.nan) - MAKER)
    out["folds_pos_maker"] = int(sum(f > 0 for f in folds)); out["folds"] = [round(f, 1) for f in folds]
    net_m = pd.Series(g - t * MAKER / 1e4, index=b.index)
    out["per_year_maker_pct"] = {int(y): round(v * BPY * 100, 1) for y, v in net_m.groupby(net_m.index.year).mean().items()}
    ex = net_m[~net_m.index.year.isin([2020, 2021])]; out["sharpe_maker_ex2021"] = ex.mean() / (ex.std() + 1e-12) * np.sqrt(BPY)
    return out, net_m

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--null", type=int, default=20); ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--start", default=None); ap.add_argument("--end", default=None); ap.add_argument("--tag", default="")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); (OUT / "reports").mkdir(exist_ok=True)
    global WIN_START, WIN_END, TAG
    if a.end: WIN_END = pd.Timestamp(a.end + " 23:59", tz="UTC")
    if a.start: WIN_START = pd.Timestamp(a.start, tz="UTC")
    TAG = a.tag
    C, Q = load_panel(); print(f"panel {C.shape} {C.index[0].date()}→{C.index[-1].date()}", flush=True)
    n, S = C.shape; POS = np.full((n, S), np.nan); GR = np.full((n, S), np.nan); TU = np.zeros((n, S))
    for j, s in enumerate(C.columns): POS[:, j], GR[:, j], TU[:, j] = per_symbol(C[s].values)
    if a.overlay:   # causal vol-sizing: clip(σ*_expanding_median / σ_t, 0.25, 1.5) applied to gross & turnover proportionally
        r1 = C.pct_change(); sig = r1.ewm(span=180, min_periods=60).std(); sstar = sig.expanding(min_periods=180).median()
        w = (sstar / sig).clip(0.25, 1.5).shift(1).fillna(1.0).values; GR *= w; TU *= w
    unis = {"U9": membership(C, Q, "U9"), "PIT_top9": membership(C, Q, "top", 9), "PIT_top20": membership(C, Q, "top", 20),
            "PIT_top40": membership(C, Q, "top", 40), "PIT_top80": membership(C, Q, "top", 80), "PIT_all": membership(C, Q, "all"),
            "PIT_young": membership(C, Q, "young"), "PIT_tail": membership(C, Q, "tail")}
    rows, nets = [], {}
    for name, M in unis.items():
        b = basket(GR, TU, M); st, net_m = stats(b); nets[name] = net_m
        # null: per-symbol signal circular roll, pooled
        nb = []
        for k in range(a.null):
            off = (k + 1) * 97 + 5   # bars; distinct offsets ≫ H
            G2 = np.full((n, S), np.nan); T2 = np.zeros((n, S))
            for j, s in enumerate(C.columns): _, G2[:, j], T2[:, j] = per_symbol(C[s].values, sig_roll=off)
            if a.overlay: G2 *= w; T2 *= w
            b2 = basket(G2, T2, M); g2, t2 = b2.gross.values, b2.turnover.values; nm = g2 - t2 * MAKER / 1e4
            nb.append(nm.mean() / (nm.std() + 1e-12) * np.sqrt(BPY))
        st["null_p95_sharpe_maker"] = float(np.percentile(nb, 95)) if nb else np.nan; st["null_mean"] = float(np.mean(nb)) if nb else np.nan
        # B_eff: (mean σ_i)² / σ_basket² using member gross returns
        Gm = pd.DataFrame(np.where(M.values, GR, np.nan), index=C.index).reindex(b.index)
        st["B_eff"] = float((np.nanmean(Gm.std()) ** 2) / (b.gross.std() ** 2 + 1e-12))
        st["corr_U9"] = float(nets[name].groupby(nets[name].index.date).sum().corr(nets["U9"].groupby(nets["U9"].index.date).sum())) if "U9" in nets else 1.0
        rows.append(dict(universe=name, **st)); print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items() if k not in ("per_year_maker_pct",)}, flush=True)
    # G3 delisting drift: strategy return in the last 30 days of delisted symbols, long vs short leg
    ro = pd.read_csv(SRC / "roster.tsv", sep="\t"); delisted = [s for s in C.columns if ro.set_index("symbol").loc[s, "ex_status"] == "DELISTED" or pd.Timestamp(ro.set_index("symbol").loc[s, "last"], tz="UTC") < WIN_END - pd.Timedelta(days=3)]
    dl = []
    for s in delisted:
        j = C.columns.get_loc(s); idx = np.where(np.isfinite(C[s].values))[0]
        if len(idx) < 30 * 6 + L: continue
        last = idx[-1]; win = slice(last - 30 * 6, last + 1); p = POS[win, j]; g = GR[win, j]
        dl.append(dict(symbol=s, last=str(C.index[last].date()), long_sum=float(np.nansum(np.where(p > 0, g, 0))), short_sum=float(np.nansum(np.where(p < 0, g, 0))), raw_ret=float(C[s].values[last] / C[s].values[last - 180] - 1)))
    dl = pd.DataFrame(dl)
    res = pd.DataFrame(rows); res.to_csv(OUT / (f"wg6_results{TAG}_overlay.tsv" if a.overlay else f"wg6_results{TAG}.tsv"), sep="\t", index=False)
    dl.to_csv(OUT / "reports" / f"wg6_delist{TAG}.tsv", sep="\t", index=False)
    print("\n" + res.drop(columns=["per_year_maker_pct"]).round(3).to_string()); print("\ndelisted n=%d long_sum=%.3f short_sum=%.3f median raw_ret_30d=%.3f" % (len(dl), dl.long_sum.sum() if len(dl) else 0, dl.short_sum.sum() if len(dl) else 0, dl.raw_ret.median() if len(dl) else np.nan))
    pd.DataFrame({k: v for k, v in res.set_index("universe").per_year_maker_pct.items()}).to_csv(OUT / "reports" / (f"wg6_per_year{TAG}_overlay.tsv" if a.overlay else f"wg6_per_year{TAG}.tsv"), sep="\t")

if __name__ == "__main__": main()
