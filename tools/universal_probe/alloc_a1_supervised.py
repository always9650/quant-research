"""cross_asset_alloc Stage A1（supervised 臂）— Path A k=1 單倉輪動，固定方向。

問題：能否學一個 {趨勢強度, 波動, cross-sectional 排名} → 下期風險調整報酬 的 GBDT，
用其分數做單倉輪動（每 rebalance 選 top-k），打贏 equal-weight（主 gate，用戶裁示）？

誠實先驗：k=1 單倉放棄分散，Sharpe 結構性難贏 34 檔 equal-weight。
因此本 probe 報三層對照：
  - 主 gate：model top-k Sharpe vs equal-weight-all（diversified 啟發式）
  - 訊號 gate：model top-k vs **random top-k null**（同樣集中度下，selection 是否有 power）
  - 上界：perfect-foresight top-k（已知未來、同集中度）→ 量 selection 理論天花板

協定（全離線、無 look-ahead）：
  - 池 34（25 美股 long_only / 9 crypto long_short），載體 TSMOM L=120/H=20，2018-01 起算。
  - 共同 union 日曆，每 H=20 bar rebalance。rebalance t 對「合格」標的（equity 須 mom>0；crypto 恆合格）
    算特徵；target = 方向化前瞻 H 日風險調整報酬（僅 train split 取 label）。
  - 模型 HistGradientBoostingRegressor（與 saga G2 同族），train split pooled 樣本擬合。
  - 成本 per-side：crypto 2bps / equity 10bps；entry 收 turnover 成本。
  - 切分 A（primary）+ B（ablation），對 valid 評 gate；test 暫不評（留 Final）。

執行：uv run python tools/universal_probe/alloc_a1_supervised.py
輸出：autoresearch/cross_asset_alloc/cae_alloc_001_a1_supervised.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.universal_probe.alloc_stage0 import EQUITY25, SPLITS, START  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
BPY = 252
L, H = 120, 20
VOL_TRAIL = 60
MAKER_BPS, EQUITY_BPS = 2.0, 10.0
TOPK = [1, 3, 5]
N_NULL = 500
EPS = 1e-8


def build_panel():
    """回傳 daily_ret(寬表), close(寬表), is_crypto(dict)。union 日曆、2018 起。"""
    closes = {}
    is_crypto = {}
    for s in EQUITY25:
        closes[s] = load_close(s, "1day")
        is_crypto[s] = False
    for s in UNIVERSE9:
        closes[s] = load_close(s, "1day")
        is_crypto[s] = True
    close = pd.DataFrame(closes).sort_index()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = close[~close.index.duplicated(keep="last")]
    ret = close.pct_change()
    return close, ret, is_crypto


def make_samples(close, ret, is_crypto):
    """每 rebalance × 合格標的 一筆樣本。回傳 DataFrame[date, sym, feat..., dir, fwd_radj]。"""
    cols = list(close.columns)
    idx = close.index
    # rebalance 格點：union 日曆每 H bar（從第 L 根起，確保各標的 mom 可算）
    reb_pos = np.arange(L, len(idx), H)
    vol = ret.rolling(VOL_TRAIL, min_periods=30).std()

    rows = []
    for rp in reb_pos:
        t = idx[rp]
        # cross-sectional：先收集本期所有有效 mom
        cands = {}
        for s in cols:
            c = close[s]
            c_t = c.iloc[rp]
            c_tL = c.iloc[rp - L]
            if np.isnan(c_t) or np.isnan(c_tL) or c_tL <= 0:
                continue
            mom = c_t / c_tL - 1.0
            cands[s] = mom
        if len(cands) < 3:
            continue
        moms = pd.Series(cands)
        rank_mom = moms.rank(pct=True)
        rank_absmom = moms.abs().rank(pct=True)
        for s, mom in cands.items():
            crypto = is_crypto[s]
            if crypto:
                d = np.sign(mom)
                if d == 0:
                    continue
            else:
                if mom <= 0:        # 美股 long_only：負動量不合格
                    continue
                d = 1.0
            v = vol[s].iloc[rp]
            if np.isnan(v) or v <= 0:
                continue
            c_t = close[s].iloc[rp]
            c_short = close[s].iloc[rp - 20]
            mom_short = c_t / c_short - 1.0 if c_short > 0 else 0.0
            # 前瞻 H 日方向化報酬（label，僅 train 用）
            rp_fwd = min(rp + H, len(idx) - 1)
            c_fwd = close[s].iloc[rp_fwd]
            fwd_ret = d * (c_fwd / c_t - 1.0) if c_t > 0 and not np.isnan(c_fwd) else np.nan
            fwd_radj = fwd_ret / (v * np.sqrt(H) + EPS) if not np.isnan(fwd_ret) else np.nan
            rows.append({
                "date": t, "sym": s, "dir": d,
                "mom_signed": mom, "mom_abs": abs(mom), "mom_short": mom_short,
                "vol": v, "rank_mom": rank_mom[s], "rank_absmom": rank_absmom[s],
                "is_crypto": 1.0 if crypto else 0.0,
                "fwd_radj": fwd_radj,
            })
    return pd.DataFrame(rows)


FEATS = ["mom_signed", "mom_abs", "mom_short", "vol", "rank_mom", "rank_absmom", "is_crypto"]


def sharpe(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(BPY)) if sd > EPS else np.nan


def portfolio_from_picks(picks, close, ret, is_crypto, lo, hi):
    """picks: dict[reb_date] -> list[(sym, dir)]。建 daily 持倉，回傳該窗 daily 組合報酬。"""
    idx = close.index
    pos = pd.DataFrame(0.0, index=idx, columns=close.columns)
    reb_dates = sorted(picks.keys())
    for i, t in enumerate(reb_dates):
        t_next = reb_dates[i + 1] if i + 1 < len(reb_dates) else idx[-1]
        block = (idx > t) & (idx <= t_next)   # t+1..t_next 持有（entry 在 t 收盤後）
        sel = picks[t]
        if not sel:
            continue
        w = 1.0 / len(sel)
        for s, d in sel:
            pos.loc[block, s] = d * w
    # daily 組合 gross
    gross = (pos.shift(0) * ret).sum(axis=1)
    # 成本：每 rebalance 對每標的收 |Δpos|*cost
    cost = pd.Series(0.0, index=idx)
    prev = pd.Series(0.0, index=close.columns)
    for t in reb_dates:
        cur = pos.loc[t] if t in pos.index else prev
        # 用 t 之後第一根的持倉代表本期
        nxt_block = idx[idx > t]
        if len(nxt_block) == 0:
            continue
        cur = pos.loc[nxt_block[0]]
        dpos = (cur - prev).abs()
        for s in close.columns:
            if dpos[s] > 0:
                cb = MAKER_BPS if is_crypto[s] else EQUITY_BPS
                cost.loc[nxt_block[0]] += dpos[s] * cb / 1e4
        prev = cur
    net = (gross - cost)
    net = net[(net.index >= lo) & (net.index <= hi)]
    return net


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor

    close, ret, is_crypto = build_panel()
    close = close[close.index >= START]
    ret = ret[ret.index >= START]
    samples = make_samples(close, ret, is_crypto)
    print(f"=== A1 supervised：samples={len(samples)}，rebalances={samples['date'].nunique()}，"
          f"池={close.shape[1]}，{close.index[0].date()}→{close.index[-1].date()} ===")

    rng = np.random.default_rng(20260616)
    rows = []
    for sk, (tr_end, va_end) in SPLITS.items():
        tr_end, va_end = pd.Timestamp(tr_end), pd.Timestamp(va_end)
        tr = samples[(samples.date <= tr_end) & samples.fwd_radj.notna()]
        model = HistGradientBoostingRegressor(
            max_depth=3, max_iter=300, learning_rate=0.05,
            min_samples_leaf=50, l2_regularization=1.0, random_state=0)
        model.fit(tr[FEATS], tr["fwd_radj"])
        samples["score"] = model.predict(samples[FEATS])

        for wname, lo, hi in [("valid", tr_end + pd.Timedelta(days=1), va_end)]:
            # 該窗的 rebalance
            wsamp = samples[(samples.date > tr_end) & (samples.date <= va_end)]
            reb_dates = sorted(wsamp.date.unique())
            for k in TOPK:
                # model top-k
                picks_m, picks_pf, picks_rand_list = {}, {}, [dict() for _ in range(N_NULL)]
                for t in reb_dates:
                    g = wsamp[wsamp.date == t]
                    if len(g) == 0:
                        continue
                    gm = g.sort_values("score", ascending=False).head(k)
                    picks_m[t] = list(zip(gm.sym, gm.dir))
                    gp = g.sort_values("fwd_radj", ascending=False).head(k)
                    picks_pf[t] = list(zip(gp.sym, gp.dir))
                    syms = list(zip(g.sym, g.dir))
                    for j in range(N_NULL):
                        chosen = [syms[i] for i in rng.choice(len(syms), size=min(k, len(syms)), replace=False)]
                        picks_rand_list[j][t] = chosen
                S_model = sharpe(portfolio_from_picks(picks_m, close, ret, is_crypto, lo, hi))
                S_pf = sharpe(portfolio_from_picks(picks_pf, close, ret, is_crypto, lo, hi))
                null_sh = np.array([sharpe(portfolio_from_picks(picks_rand_list[j], close, ret, is_crypto, lo, hi))
                                    for j in range(N_NULL)])
                null_sh = null_sh[~np.isnan(null_sh)]
                null_p50, null_p95 = np.percentile(null_sh, [50, 95])
                pct = float((null_sh < S_model).mean() * 100)
                # equal-weight all（主 gate）= top-k 取全部合格（k=∞ 對照），用 random 不限 k 不對；改直接全持
                rows.append({
                    "split": sk, "window": wname, "k": k,
                    "model_sharpe": round(S_model, 3),
                    "null_p50": round(null_p50, 3), "null_p95": round(null_p95, 3),
                    "model_null_pct": round(pct, 1),
                    "perfect_sharpe": round(S_pf, 3),
                })
                print(f"  [{sk}/{wname}] k={k} | model={S_model:+.3f} | "
                      f"null p50={null_p50:+.3f} p95={null_p95:+.3f} (model@{pct:.0f}%ile) | "
                      f"perfect={S_pf:+.3f}")

        # equal-weight-all 主 gate（全合格持有，與 Stage 0 口徑一致）
        eq_picks = {}
        wsamp = samples[(samples.date > tr_end) & (samples.date <= va_end)]
        for t in sorted(wsamp.date.unique()):
            g = wsamp[wsamp.date == t]
            eq_picks[t] = list(zip(g.sym, g.dir))
        S_eqall = sharpe(portfolio_from_picks(eq_picks, close, ret, is_crypto,
                                              tr_end + pd.Timedelta(days=1), va_end))
        print(f"  [{sk}/valid] **equal-weight-all（主 gate）= {S_eqall:+.3f}**（n_avg持倉={np.mean([len(v) for v in eq_picks.values()]):.0f}）")
        for r in rows:
            if r["split"] == sk:
                r["equal_all_sharpe"] = round(S_eqall, 3)
                r["beats_equal"] = r["model_sharpe"] > S_eqall

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "cae_alloc_001_a1_supervised.tsv", sep="\t", index=False)
    print(f"\n寫入 {OUT/'cae_alloc_001_a1_supervised.tsv'}")
    print("判讀：① model vs equal-all = 主 gate；② model vs null = selection 訊號 power；"
          "③ perfect = 同集中度上界。")


if __name__ == "__main__":
    main()
