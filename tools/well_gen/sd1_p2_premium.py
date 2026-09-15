"""session_drift1 P2 — S3 Coinbase premium probe (BTC; spec design.md, frozen 30fddf6).
premium at UTC hour boundary H = Coinbase candle close (bucket H-1h) / Binance close at H - 1
features: prem, prem_z30d (720h rolling z), prem_ma24, prem_chg24 ; targets: next 1h / 4h / 24h Binance log return from H
IC Spearman pooled + yearly; null = circular shift of the premium series (>= 720h) 200 draws (two-sided p2.5 / p97.5)
W1 segment level (BTC): prem_ma24 at decision 08:00 vs seg_fwd ; same null
Writes reports/sd1_p2_premium.md, sd1_p2_cells.tsv"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.sd1_common import hourly_close, build_segments_full, REP, DEV_END, MAIN_START   # noqa: E402

N_NULL = 200; SEED = 20260914
CB = Path(__file__).resolve().parents[2] / "Datas" / "universal" / "coinbase_BTCUSD_1h.csv"


def main():
    REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    cb = pd.read_csv(CB, parse_dates=["time_utc"]).set_index("time_utc").close
    cb.index = cb.index + pd.Timedelta(hours=1)                      # bucket start -> boundary at which the candle closes
    bn = hourly_close("BTCUSDT")
    idx = cb.index.intersection(bn.index); idx = idx[(idx >= MAIN_START) & (idx < DEV_END)]
    prem = (cb.reindex(idx) / bn.reindex(idx) - 1.0)
    lc = np.log(bn.reindex(idx))
    F = pd.DataFrame({"prem": prem})
    F["prem_ma24"] = prem.rolling(24, min_periods=12).mean()
    F["prem_chg24"] = F.prem_ma24 - F.prem_ma24.shift(24)
    F["prem_z30d"] = (prem - prem.rolling(720, min_periods=240).mean()) / prem.rolling(720, min_periods=240).std()
    T = pd.DataFrame({f"r{h}h": lc.shift(-h) - lc for h in (1, 4, 24)})
    audit = dict(n_hours=len(idx), prem_p50_bps=float(prem.median() * 1e4), prem_p1_bps=float(prem.quantile(0.01) * 1e4), prem_p99_bps=float(prem.quantile(0.99) * 1e4),
                 coverage_pct=float(100 * len(idx) / max(1, len(bn[(bn.index >= MAIN_START) & (bn.index < DEV_END)]))))
    rows = []
    for f in F.columns:
        x = F[f].to_numpy()
        for t in T.columns:
            y = T[t].to_numpy(); m = np.isfinite(x) & np.isfinite(y)
            ic = float(spearmanr(x[m], y[m]).statistic)
            null = []
            for k in rng.integers(720, len(x) - 720, size=N_NULL):
                xs = np.roll(x, int(k)); mm = m & np.isfinite(xs)
                null.append(float(spearmanr(xs[mm], y[mm]).statistic))
            null = np.array(null)
            yrs = pd.Series(np.nan, index=sorted(set(idx.year)))
            for yv in yrs.index:
                mm = m & (idx.year == yv); yrs[yv] = spearmanr(x[mm], y[mm]).statistic if mm.sum() > 100 else np.nan
            rows.append(dict(feature=f, target=t, n=int(m.sum()), ic=ic, null_p025=float(np.percentile(null, 2.5)), null_p975=float(np.percentile(null, 97.5)),
                             years_same_sign=int((np.sign(yrs.dropna()) == np.sign(ic)).sum()), n_years=int(yrs.notna().sum()),
                             yearly=" ".join(f"{y}:{v:+.3f}" for y, v in yrs.items()),
                             gate=bool(abs(ic) > 0.03 and (ic > np.percentile(null, 97.5) or ic < np.percentile(null, 2.5)) and (np.sign(yrs.dropna()) == np.sign(ic)).sum() >= 4)))
            print(f"{f:11s} {t:5s} IC {ic:+.4f} null[{np.percentile(null,2.5):+.4f},{np.percentile(null,97.5):+.4f}]", flush=True)
    # W1 segment level (BTC)
    seg = build_segments_full(); seg = seg[(seg.sym == "BTCUSDT") & (seg.ts + pd.Timedelta(hours=24) <= DEV_END) & (seg.ts >= MAIN_START)]
    dec = seg.ts + pd.Timedelta(hours=4)
    xs = F.prem_ma24.reindex(dec).to_numpy(); ys = seg.seg_fwd.to_numpy(); m = np.isfinite(xs) & np.isfinite(ys)
    ic = float(spearmanr(xs[m], ys[m]).statistic)
    full = F.prem_ma24.to_numpy()
    null = []
    for k in rng.integers(720, len(full) - 720, size=N_NULL):
        sh = pd.Series(np.roll(full, int(k)), index=F.index).reindex(dec).to_numpy(); mm = np.isfinite(sh) & np.isfinite(ys)
        null.append(float(spearmanr(sh[mm], ys[mm]).statistic))
    null = np.array(null)
    rows.append(dict(feature="prem_ma24@W1dec", target="seg_fwd24h", n=int(m.sum()), ic=ic, null_p025=float(np.percentile(null, 2.5)), null_p975=float(np.percentile(null, 97.5)),
                     years_same_sign=-1, n_years=-1, yearly="-", gate=bool(abs(ic) > 0.03 and (ic > np.percentile(null, 97.5) or ic < np.percentile(null, 2.5)))))
    D = pd.DataFrame(rows); D.to_csv(REP / "sd1_p2_cells.tsv", sep="\t", index=False, float_format="%.4f")
    def md(df):
        cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.tolist()) + " |")
        return "\n".join(out)
    L = ["# session_drift1 P2 — Coinbase premium（BTC；零訓練）", "",
         f"對齊審計：{audit['n_hours']} 小時（覆蓋 {audit['coverage_pct']:.1f}%）、premium 中位 {audit['prem_p50_bps']:+.1f} bps、p1/p99 {audit['prem_p1_bps']:+.1f}/{audit['prem_p99_bps']:+.1f} bps。"
         "null = premium 序列 circular shift（≥ 720h）200 抽，雙側 p2.5/p97.5。gate = |IC|>0.03 ∧ 超 null ∧ 逐年同號 ≥ 4/5。", "",
         f"- 過 gate：**{int(D.gate.sum())}/{len(D)}**", "", md(D[["feature", "target", "n", "ic", "null_p025", "null_p975", "years_same_sign", "n_years", "gate", "yearly"]]), ""]
    (REP / "sd1_p2_premium.md").write_text("\n".join(L))
    print(f"gate {int(D.gate.sum())}/{len(D)}")


if __name__ == "__main__":
    main()
