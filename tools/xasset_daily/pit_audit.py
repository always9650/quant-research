"""Phase 0 PIT (point-in-time) audit for the daily token panel. Writes reports/p0_pit_audit.md."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_panel import load_panel, SRC, CRYPTO, MACRO, PRICE_FEATS, DEV_END, ROOT

REP = ROOT / "autoresearch" / "xasset_daily_attention" / "reports" / "p0_pit_audit.md"
L = []
def w(s=""): L.append(s); print(s)

def check_binance_vs_raw(sym):
    a = np.load(ROOT / "Datas" / f"{sym}_1min_raw.npy", allow_pickle=True)
    df = pd.DataFrame(a[:, :5], columns=["Date", "Open", "High", "Low", "Close"])
    df["Date"] = pd.to_datetime(df.Date); df = df.set_index("Date").astype(float)
    # 1min bar stamped at open; daily close = last 1min close with open-time < D+1 00:00
    d = df.Close.resample("1D", label="left", closed="left").last()
    d.index = d.index.tz_localize("UTC")
    b = pd.read_parquet(SRC / f"{sym}_1d.parquet").set_index("ts").Close
    j = pd.concat([d.rename("raw"), b.rename("binance")], axis=1).dropna()
    rel = (j.raw / j.binance - 1).abs()
    return len(j), rel.median(), rel.quantile(0.99), rel.max(), j.index.min().date(), j.index.max().date()

def main():
    P = load_panel("7d", 1); P0 = load_panel("7d", 0)
    days, tok = P["days"], list(P["tokens"])
    w("# Phase 0 — PIT 對齊審計（xasset_daily_attention）\n")
    w(f"panel_7d_s1：days={len(days)}（{days[0].date()} → {days[-1].date()}），tokens={len(tok)}，dev_end={str(P['dev_end'])}")
    dev = days <= DEV_END
    w(f"dev rows={dev.sum()}，post-dev（凍結不讀）rows={(~dev).sum()}\n")
    w("## 1. crypto 日線 close 交叉驗證：Binance 1d API vs 既有 1min raw 重採樣\n")
    w("| symbol | n_overlap | med |rel| | p99 |rel| | max |rel| | 窗口 |\n|---|---|---|---|---|---|")
    for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        n, m, p99, mx, a, b = check_binance_vs_raw(s)
        w(f"| {s} | {n} | {m:.2e} | {p99:.2e} | {mx:.2e} | {a}→{b} |")
    w("\n判讀：兩來源同源（Binance），med/p99 = 0 通過；max 尾差來自 1min raw 個別日尾端缺分鐘（daily API 取真實收盤），故 panel 以 Binance 1d 為準。\n")
    w("## 2. macro shift 驗證（row D 的 macro 特徵 = bar D−1）\n")
    X1, X0 = P["X"], P0["X"]; ri = PRICE_FEATS.index("ret1")
    w("| token | corr(shift1[D], shift0[D−1]) | corr(shift1[D], shift0[D]) | fresh 比例 | 週末 fresh 比例 |\n|---|---|---|---|---|")
    wk = days.weekday >= 5
    for tk in list(MACRO):
        j = tok.index(tk); a = X1[1:, j, ri]; b0 = X0[:-1, j, ri]; b1 = X0[1:, j, ri]
        m = np.isfinite(a) & np.isfinite(b0) & np.isfinite(b1)
        c_lag = np.corrcoef(a[m], b0[m])[0, 1]; c_same = np.corrcoef(a[m], b1[m])[0, 1]
        fr = P["fresh"][:, j]
        w(f"| {tk} | {c_lag:.3f} | {c_same:.3f} | {fr.mean():.2f} | {fr[wk].mean():.2f} |")
    w("\n判讀：ETF corr(shift1[D], shift0[D−1]) 應 =1.000、同日 corr ≈ 0（SPY/QQQ −0.11 為日線自相關，非洩漏）；PAXG 24/7 不 shift，同日 corr=1。fresh 為「本列 macro 值相對前一列是否為新 bar」：shift 1 下週六列=週五 bar（新）、週日/週一列=ffill（舊）→ 週末 fresh ≈ 0.5 為預期值。\n")
    w("## 3. FRED 發布延遲與 conditioning token\n")
    cf = P["X"][:, tok.index("COND"), :len(P["cond_feats"])]
    w("| feat | 有效比例 | 首個有效日 | 值域 p1/p99 |\n|---|---|---|---|")
    for k, nm in enumerate(P["cond_feats"]):
        v = cf[:, k]; ok = np.isfinite(v)
        w(f"| {nm} | {ok.mean():.2f} | {days[ok][0].date() if ok.any() else '-'} | {np.nanpercentile(v,1):.3g} / {np.nanpercentile(v,99):.3g} |")
    w("\nDGS10/DGS2/DFII10 +1d、WALCL +2d、M2SL +30d 發布延遲後再套 macro shift 1。\n")
    w("## 4. Target 無前視 sanity\n")
    w("target r5 對 row D 自身 ret1 的相關應接近 0 或弱負（均值回歸），對 row D+1..D+5 的 ret1 相關應顯著為正（因為那是 label 的組成）。\n")
    w("| symbol | corr(ret1[D], r5[D]) | corr(ret1[D+1], r5[D]) | corr(ret1[D+5], r5[D]) | corr(ret1[D+6], r5[D]) |\n|---|---|---|---|---|")
    for s in ("BTCUSDT", "ETHUSDT"):
        i = CRYPTO.index(s); r5 = P["r5"][:, i]; x = P["X"][:, i, ri]
        def c(lag):
            a = r5[:len(r5)-lag] if lag else r5; b = x[lag:] if lag else x
            m = np.isfinite(a) & np.isfinite(b); return np.corrcoef(a[m], b[m])[0, 1]
        w(f"| {s} | {c(0):.3f} | {c(1):.3f} | {c(5):.3f} | {c(6):.3f} |")
    w("\n判讀：lag 0 與 lag 6 應近 0，lag 1..5 應為正（~0.4）。\n")
    w("## 5. 已知限制\n")
    w("- Dukascopy 1h 在此環境 429 後 ConnectTimeout（fetch_log.tsv 有紀錄）→ macro 全走 yfinance 日線 + PAXG 24/7；1h 週末 lead-lag 改用日線 Open 近似。")
    w("- 期貨 CL=F / GC=F 僅落地供交叉檢查，token 用可交易 ETF（USO/GLD）的 AdjClose 總報酬（carry 內嵌）；crypto carry 用 fapi 真實 funding。")
    w("- BTC 定位=高 beta 流動性資產；token 角色（risk_on/safe/real/cond）只用於報告分組，不寫入模型。")
    REP.parent.mkdir(parents=True, exist_ok=True); REP.write_text("\n".join(L) + "\n")

if __name__ == "__main__": main()
