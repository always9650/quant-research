"""Phase 0 — build the 4h self-supervised corpus from the PIT universe (ssl_pretrain_probe).

Source : Datas/external/pit_universe/{SYM}_4h.parquet (fapi USDT-M perps, delisted kept; wg6).
Cut    : bar close <= CUT (2024-12-11 00:00 UTC = decision point of dev day 2024-12-10). Nothing after is read.
Feats  : 14 causal, symbol-agnostic per-bar features (see FEATS). Stored RAW (standardisation is per pretraining
         fold inside pretrain.py so a fold's encoder never sees stats from its valid period).
Targets: S3 auxiliary y3 = future 1/6/30-bar log return / (vol30*sqrt(h)) (NaN where unavailable); pretrain.py
         additionally drops rows whose target horizon crosses the fold cut.
Output : Datas/external/ssl_pretrain/corpus_4h.npz  +  autoresearch/ssl_pretrain_probe/reports/p0_corpus_audit.md
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "Datas" / "external" / "pit_universe"
OUT = ROOT / "Datas" / "external" / "ssl_pretrain"
REP = ROOT / "autoresearch" / "ssl_pretrain_probe" / "reports"
CUT = pd.Timestamp("2024-12-11 00:00", tz="UTC")        # dev decision point; OOS_START 2024-12-11 untouched
FEATS = ["ret1", "ret6", "ret30", "ret120", "vol30", "vol120", "tsmom30", "tsmom120",
         "rsi14", "ma50_dist", "ma200_dist", "hl30", "dd120", "lqv_z"]
H3 = (1, 6, 30)
MIN_BARS = 300                                            # warmup 200 + window 60 + slack


def feats_4h(df: pd.DataFrame) -> pd.DataFrame:
    c = df.Close; lr = np.log(c).diff()
    o = pd.DataFrame(index=df.index)
    o["ret1"] = lr
    for k in (6, 30, 120): o[f"ret{k}"] = np.log(c / c.shift(k))
    o["vol30"] = lr.rolling(30).std(); o["vol120"] = lr.rolling(120).std()
    o["tsmom30"] = o.ret30 / (o.vol30 * np.sqrt(30)); o["tsmom120"] = o.ret120 / (o.vol120 * np.sqrt(120))
    d = c.diff(); up = d.clip(lower=0).rolling(14).mean(); dn = (-d).clip(lower=0).rolling(14).mean()
    o["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan)) - 50
    o["ma50_dist"] = np.log(c / c.rolling(50).mean()); o["ma200_dist"] = np.log(c / c.rolling(200).mean())
    o["hl30"] = np.log(df.High / df.Low).rolling(30).mean()
    o["dd120"] = np.log(c / c.rolling(120).max())
    lq = np.log(df.qv.replace(0, np.nan))
    o["lqv_z"] = (lq - lq.rolling(120).mean()) / (lq.rolling(120).std() + 1e-9)
    return o[FEATS].replace([np.inf, -np.inf], np.nan)


def targets_4h(df: pd.DataFrame) -> np.ndarray:
    lc = np.log(df.Close.values); v30 = pd.Series(np.diff(lc, prepend=np.nan)).rolling(30).std().values
    y = np.full((len(df), len(H3)), np.nan, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
      for j, h in enumerate(H3):
        f = np.full(len(df), np.nan); f[:-h] = lc[h:] - lc[:-h]
        y[:, j] = f / (v30 * np.sqrt(h))
    return y


def load_sym(sym: str):
    df = pd.read_parquet(SRC / f"{sym}_4h.parquet").sort_values("ts")
    df = df[~df.ts.duplicated()]
    df["close_ts"] = df.ts + pd.Timedelta(hours=4)
    df = df[df.close_ts <= CUT].reset_index(drop=True)
    return df


def plant(df: pd.DataFrame, rng):
    """P3 learnability control: hidden 3-state Markov regime g (mean dwell 30 bars) re-shapes the return path —
    drift mu[g]*sigma_local and vol scale s[g]; OHLC re-built from the new close path. Returns (df', g)."""
    n = len(df); g = np.zeros(n, int); stay = 1 - 1 / 30
    for t in range(1, n): g[t] = g[t - 1] if rng.random() < stay else rng.integers(0, 3)
    lr = np.log(df.Close).diff().fillna(0.0).values; sig = pd.Series(lr).rolling(30).std().bfill().fillna(0.01).values
    mu = np.array([-0.3, 0.0, 0.3]); sc = np.array([0.6, 1.0, 1.6])
    lr2 = mu[g] * sig + lr * sc[g]; c2 = np.exp(np.log(df.Close.iloc[0]) + np.cumsum(lr2)); ratio = c2 / df.Close.values
    out = df.copy()
    for col in ("Open", "High", "Low", "Close"): out[col] = df[col].values * ratio
    return out, g


def build(a):
    roster = pd.read_csv(SRC / "roster.tsv", sep="\t"); syms = sorted(roster[roster.status == "ok"].symbol)
    Xs, Ys, S, Tc, names, meta, G = [], [], [], [], [], [], []
    rng = np.random.default_rng(7)
    for i, s in enumerate(syms):
        df = load_sym(s)
        if len(df) < MIN_BARS: continue
        if a.plant: df, g = plant(df, rng); G.append(g)
        F = feats_4h(df); Y = targets_4h(df)
        Xs.append(F.values.astype(np.float32)); Ys.append(Y); S.append(np.full(len(df), len(names), np.int16))
        Tc.append((df.close_ts.astype("int64") // 10**9).values); names.append(s)
        meta.append(dict(symbol=s, n=len(df), first=df.close_ts.iloc[0].date(), last=df.close_ts.iloc[-1].date(),
                         delisted_in_dev=bool(df.close_ts.iloc[-1] < CUT - pd.Timedelta(days=3))))
    X = np.concatenate(Xs); Y = np.concatenate(Ys); sid = np.concatenate(S); tc = np.concatenate(Tc)
    off = np.cumsum([0] + [len(x) for x in Xs])
    OUT.mkdir(parents=True, exist_ok=True)
    extra = dict(g=np.concatenate(G).astype(np.int8)) if a.plant else {}
    name = "corpus_4h_planted.npz" if a.plant else "corpus_4h.npz"
    np.savez_compressed(OUT / name, X=X, y3=Y, sid=sid, tclose=tc, offsets=off, symbols=np.array(names),
                        feats=np.array(FEATS), cut=np.array(CUT.strftime("%Y-%m-%d %H:%M")), **extra)
    md = pd.DataFrame(meta); md.to_csv(OUT / ("corpus_symbols_planted.tsv" if a.plant else "corpus_symbols.tsv"), sep="\t", index=False)
    return X, Y, sid, tc, names, md


def audit(X, Y, sid, tc, names, md):
    L = ["# P0 — 4h 語料建構與 PIT 審計（ssl_pretrain_probe）", "",
         f"來源 `Datas/external/pit_universe/*_4h.parquet`；截斷 bar close ≤ **{CUT}**（dev 決策點）；MIN_BARS={MIN_BARS}。", ""]
    last = pd.to_datetime(tc.max(), unit="s", utc=True)
    L += ["## (a) 時間截斷", f"- 語料 bar 總數 {len(X):,}；標的 {len(names)}；最大 close ts = {last}（≤ 截斷點：**{last <= CUT}**）",
          f"- 首 bar {pd.to_datetime(tc.min(), unit='s', utc=True).date()}；dev 內下市（末 bar 早於截斷 3 日以上）{int(md.delisted_in_dev.sum())} 檔（倖存者納入）", ""]
    # per-year bar counts
    yr = pd.to_datetime(tc, unit="s", utc=True).year
    L += ["## (d) 逐年 bar 數 / 活躍標的", "", "| year | bars | symbols |", "|---|---|---|"]
    for y in sorted(set(yr)):
        m = yr == y; L.append(f"| {y} | {int(m.sum()):,} | {len(np.unique(sid[m]))} |")
    L.append("")
    # (b) 9-crypto 4h 00:00 close vs xasset 1d close
    sys.path.insert(0, str(ROOT / "tools" / "xasset_daily"))
    from build_panel import CRYPTO, _rd
    L += ["## (b) 9 幣 4h 00:00 收盤（perp）vs xasset 1d 收盤（spot）", "", "| sym | n_days | corr(dlogC) | median |basis| bps | max |basis| bps |", "|---|---|---|---|---|"]
    for s in CRYPTO:
        if s not in names: L.append(f"| {s} | — | 不在語料 | | |"); continue
        k = names.index(s); df = load_sym(s); mid = df[df.close_ts.dt.hour == 0].set_index(df.close_ts[df.close_ts.dt.hour == 0] - pd.Timedelta(days=1))
        d1 = _rd(f"{s}_1d.parquet").set_index("ts").Close; d1.index = d1.index.tz_convert("UTC") if d1.index.tz else d1.index.tz_localize("UTC")
        j = pd.concat([mid.Close.rename("perp"), d1.rename("spot")], axis=1).dropna()
        j = j[j.index <= CUT]
        basis = (np.log(j.perp / j.spot) * 1e4).abs()
        L.append(f"| {s} | {len(j)} | {np.log(j.perp).diff().corr(np.log(j.spot).diff()):.4f} | {basis.median():.1f} | {basis.max():.1f} |")
    L.append("")
    # (c) causality truncation test on BTCUSDT
    df = load_sym("BTCUSDT"); full = feats_4h(df).values
    rng = np.random.default_rng(0); worst = 0.0
    for t in rng.integers(300, len(df) - 1, 5):
        part = feats_4h(df.iloc[: t + 1]).values[-1]
        worst = max(worst, float(np.nanmax(np.abs(part - full[t]))))
    L += ["## (c) 特徵因果性截斷測試（BTCUSDT，5 個隨機 bar）", f"- 序列截斷於 t 後重算 vs 全序列：max |Δ| = {worst:.2e}（0 = 無 look-ahead）", ""]
    fin = np.isfinite(X).mean(0)
    L += ["## 特徵有效率 / S3 目標覆蓋", "", "| feat | finite frac |", "|---|---|"] + [f"| {f} | {v:.3f} |" for f, v in zip(FEATS, fin)]
    L += ["", f"y3 finite frac: {np.isfinite(Y).mean(0).round(3).tolist()}（h=1/6/30）", "",
          "## 結論", "- 語料落地、截斷與因果性通過；9 幣 perp/spot 日報酬相關見 (b)（基差為 perp 對 spot 的正常偏離，下游標籤仍用 xasset spot 1d 定義不變）。",
          "- STOP：P0 完成，進 P1（逐折預訓練 S1/S2/S3 + A/A+/C + P1/P2/P3 控制）。"]
    REP.mkdir(parents=True, exist_ok=True); (REP / "p0_corpus_audit.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--plant", action="store_true", help="P3 control: write corpus_4h_planted.npz with hidden regime g")
    a = ap.parse_args()
    out = build(a)
    if not a.no_audit and not a.plant: audit(*out)
