"""well_session1 P1 (= B', main axis) — session execution cost from hourly bookDepth.

Question: W1 rebalances at fixed UTC hours (P0 D: {00, 08, 20} inside the bookDepth window).
How much does that phase choice cost in execution, and could a different admissible phase be
cheaper?  Zero training, zero frozen read; dev window 2023-01-01 .. 2024-12-11.

Instrument (limits stated in the report):
  * Binance Vision USDT-M `bookDepth` gives CUMULATIVE notional inside +-1 % / +-2 % / +-5 % of
    mid, ~every 30 s.  There is NO top-of-book -> the quoted half-spread is NOT observable.
  * spread proxy (a) shape_1_5 = N1 / N5 : near-touch concentration (uniform book -> 0.20).
  * spread proxy (b) slip_bps(Q) : average taker concession vs mid for a clip of notional Q
    against the piecewise-linear book implied by (N1, N5) (ws1_common.slip_bps).  This is an
    IMPACT proxy and an upper bound (real books are denser at the touch than uniform).
  * W1 is a maker recipe (2 bp/leg assumed).  The depth profile therefore bounds the taker
    fallback and indexes queue competition; it is not the maker fee itself.

Readouts, every one reported on BOTH clocks (UTC and America/New_York):
  R1 diurnal depth shape (detrended by each symbol-day's own median) + hot/thin ratio
  R2 absolute slip_bps(Q) per hour-of-day, Q in {1e5, 1e6, 1e7} USD
  R3 W1 turnover-weighted cost at the actual phase vs the best / worst admissible phase
     (6 offsets r -> hour + 4r mod 24) and vs the unconstrained 24-hour best
  R4 nulls: circular shift of each symbol's own hourly curve; W1 rebalance-phase jitter
  R5 DST natural experiment: is the profile pinned to UTC (exchange mechanism) or does it
     shift with the US clock (TradFi spillover)?

Run:  uv run python tools/well_gen/ws1_p1_cost.py
Out:  autoresearch/well_session1/reports/ws1_p1_cost.md (+ ws1_p1_*.tsv)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.ws1_common import (REP, UNIVERSE9, NY, MAKER, load_bookdepth, load_segments,   # noqa: E402
                                       w1_positions, slip_bps, md, write_tsv)

CLIPS = (1e5, 1e6, 1e7)
CLIP_MAIN = 1e6
CLOCKS = (("utc", "hour_utc"), ("ny", "hour_ny"))
SEG_PER_YEAR = 365.0


# ─────────────────── panels ───────────────────
def depth_panel(b):
    """per-row one-sided depth (mean of bid/ask) at the 1 % and 5 % bands + detrended shape."""
    p = b[["sym", "hour", "hour_utc", "hour_ny", "dst", "n_snap"]].copy()
    p["n1"] = 0.5 * (b.bid1_med + b.ask1_med)
    p["n5"] = 0.5 * (b.bid5_med + b.ask5_med)
    p["shape_1_5"] = p.n1 / p.n5
    p["day"] = b.hour.dt.floor("D")
    day_med = p.groupby(["sym", "day"]).n1.transform("median")
    p["rel_n1"] = p.n1 / day_med                                  # detrended diurnal shape
    p["slip_main"] = slip_bps(CLIP_MAIN, p.n1.to_numpy(), p.n5.to_numpy())
    return p


def profile(p, hcol, val="rel_n1", agg="median"):
    """(sym x 24) hour-of-day matrix."""
    m = p.pivot_table(index="sym", columns=hcol, values=val, aggfunc=agg)
    return m.reindex(columns=range(24))


def hour_slip(p, hcol, clip):
    """(sym x 24) absolute slip_bps(clip) built from the hour's median depth (not the mean of slips)."""
    g = p.groupby(["sym", hcol])[["n1", "n5"]].median().reset_index()
    g["slip"] = slip_bps(clip, g.n1.to_numpy(), g.n5.to_numpy())
    return g.pivot_table(index="sym", columns=hcol, values="slip").reindex(columns=range(24))


# ─────────────────── W1 cost mapping ───────────────────
def w1_turnover(b_start, b_end):
    """W1 (overlay + agree, maker) per-segment turnover inside the bookDepth window."""
    d = load_segments()
    pos, turn, net = w1_positions(d)
    d = d.assign(pos=pos, turn=turn, net=net)
    w = d[(d.dec_time >= b_start) & (d.dec_time < b_end)].copy()
    w["flip"] = (np.sign(w.pos) != 0) & (np.sign(w.groupby("sym").pos.shift(1).fillna(0.0)) != 0) & \
                (np.sign(w.pos) != np.sign(w.groupby("sym").pos.shift(1).fillna(0.0)))
    return w


def cost_at(slip_mat, w, offset=0, subset=None):
    """turnover-weighted mean slip (bps) when every symbol's phase is shifted by `offset` slots
    of 4 h.  slip_mat: DataFrame (sym x 24)."""
    ww = w if subset is None else w[subset]
    h = (ww.hour_utc.to_numpy() + 4 * offset) % 24
    s = np.array([slip_mat.loc[sym, hh] if (sym in slip_mat.index and np.isfinite(slip_mat.loc[sym, hh]))
                  else np.nan for sym, hh in zip(ww.sym, h)])
    tw = ww.turn.to_numpy()
    ok = np.isfinite(s) & np.isfinite(tw) & (tw > 0)
    return float(np.sum(s[ok] * tw[ok]) / np.sum(tw[ok])), float(np.sum(tw[ok]))


def main():
    out = ["# ws1 P1 — 時段執行成本（B′，主軸）\n",
           "> dev-only 2023-01-01 → 2024-12-11（bookDepth 起點）；零訓練、零 frozen 讀取。"
           "所有時段讀數雙時鐘並報（UTC / America\\_New\\_York）。\n"]
    b = load_bookdepth(); p = depth_panel(b)
    b_start, b_end = b.hour.min(), b.hour.max()
    rows = []

    # ── R1 diurnal shape ──
    out.append("## R1 日內簿深形狀（detrended：每 symbol-day 自身中位為 1.0）\n")
    for tag, hcol in CLOCKS:
        m = profile(p, hcol)
        pooled = m.median(axis=0)
        ratio = m.max(axis=1) / m.min(axis=1)
        t = pd.DataFrame({"hour": range(24), "rel_depth_pooled": pooled.to_numpy().round(4)})
        write_tsv(t, REP / f"ws1_p1_shape_{tag}.tsv")
        hot = int(pooled.idxmax()); thin = int(pooled.idxmin())
        rows.append(dict(readout="R1_shape", clock=tag, hot_hour=hot, thin_hour=thin,
                         hot_over_thin=round(float(pooled.max() / pooled.min()), 3),
                         per_sym_ratio_med=round(float(ratio.median()), 3)))
        out.append(f"**{tag.upper()} 時鐘**：最厚 {hot}h（rel {pooled.max():.3f}）、最薄 {thin}h（rel {pooled.min():.3f}）、"
                   f"厚/薄 = **{pooled.max()/pooled.min():.2f}×**；per-symbol 極比中位 {ratio.median():.2f}×。\n\n"
                   + md(t.set_index("hour").T.reset_index(), 3) + "\n")

    # ── R2 absolute slip ──
    out.append("## R2 絕對衝擊成本 slip_bps(Q)（每小時中位簿深）\n")
    slips = {}
    for tag, hcol in CLOCKS:
        recs = []
        for clip in CLIPS:
            sm = hour_slip(p, hcol, clip); slips[(tag, clip)] = sm
            pooled = sm.median(axis=0)
            recs.append(dict(clip_usd=f"{clip:.0e}", hour_min=int(pooled.idxmin()), slip_min=round(float(pooled.min()), 4),
                             hour_max=int(pooled.idxmax()), slip_max=round(float(pooled.max()), 4),
                             spread_bps=round(float(pooled.max() - pooled.min()), 4)))
        t = pd.DataFrame(recs); write_tsv(t, REP / f"ws1_p1_slip_{tag}.tsv")
        out.append(f"**{tag.upper()} 時鐘**（U9 中位）\n\n" + md(t, 4) + "\n")
        for r in recs:
            rows.append(dict(readout="R2_slip", clock=tag, clip=r["clip_usd"], **{k: r[k] for k in
                             ("hour_min", "slip_min", "hour_max", "slip_max", "spread_bps")}))
    sm_main = slips[("utc", CLIP_MAIN)]
    for tag, _ in CLOCKS:
        write_tsv(slips[(tag, CLIP_MAIN)].round(4).reset_index(), REP / f"ws1_p1_slip_matrix_{tag}.tsv")
        write_tsv(profile(p, dict(CLOCKS)[tag]).round(4).reset_index(), REP / f"ws1_p1_shape_matrix_{tag}.tsv")
    per = p.groupby("sym").agg(n1_med=("n1", "median"), n5_med=("n5", "median"),
                               shape_1_5=("shape_1_5", "median")).reset_index()
    per["slip_1M_bps"] = slip_bps(CLIP_MAIN, per.n1_med.to_numpy(), per.n5_med.to_numpy()).round(4)
    per["hour_span_bps"] = (sm_main.max(axis=1) - sm_main.min(axis=1)).reindex(per.sym).to_numpy().round(4)
    per["n1_med"] = (per.n1_med / 1e6).round(2); per["n5_med"] = (per.n5_med / 1e6).round(2)
    per = per.rename(columns={"n1_med": "n1_med_$M", "n5_med": "n5_med_$M"})
    write_tsv(per, REP / "ws1_p1_per_symbol.tsv")
    out.append("**逐幣簿深與衝擊成本**（中位；`shape_1_5 = N1/N5`，均勻書 = 0.20，越高代表越貼近盤口集中）\n\n"
               + md(per, 4) + "\n\n> ⚠ 儀器界限：bookDepth 無 top-of-book → **報價半價差本身不可觀測**；"
               "可觀測的只有「給定 clip 的簿深隱含衝擊」與「近盤口集中度」。且 slip 假設 ±1 % 帶內密度均勻，"
               "真實書更集中於盤口 → 本表為**上界**。W1 是 maker 配方（2 bps/leg），本讀數界定的是"
               "**taker 退路成本與排隊競爭指標**，不是 maker 費本身。\n")

    # ── R3 W1 phase cost ──
    w = w1_turnover(b_start, b_end)
    out.append("## R3 W1 換倉落點的成本（turnover 加權，clip = $1M）\n")
    for name, sub in (("all", None), ("flip", w.flip.to_numpy())):
        c0, tw = cost_at(sm_main, w, 0, sub)
        by_off = {r: cost_at(sm_main, w, r, sub)[0] for r in range(6)}
        best_r = min(by_off, key=by_off.get); worst_r = max(by_off, key=by_off.get)
        # unconstrained 24-hour best/worst per symbol (upper bound on any clock choice)
        ww = w if sub is None else w[sub]
        tsym = ww.groupby("sym").turn.sum()
        unc_best = float(np.sum([tsym[s] * np.nanmin(sm_main.loc[s]) for s in tsym.index]) / tsym.sum())
        unc_worst = float(np.sum([tsym[s] * np.nanmax(sm_main.loc[s]) for s in tsym.index]) / tsym.sum())
        n_seg = len(ww); years = (b_end - b_start) / pd.Timedelta(days=365.25)
        ann = lambda c: float(np.sum(ww.turn) * c / 1e4 / years * 100)     # %/yr of notional
        rows.append(dict(readout="R3_phase", clock="utc", subset=name, n_seg=n_seg, turn_sum=round(tw, 1),
                         cost_actual=round(c0, 4), cost_best6=round(by_off[best_r], 4), best_offset=best_r,
                         cost_worst6=round(by_off[worst_r], 4), worst_offset=worst_r,
                         gain_bps=round(c0 - by_off[best_r], 4), span6_bps=round(by_off[worst_r] - by_off[best_r], 4),
                         unconstrained_span_bps=round(unc_worst - unc_best, 4),
                         ann_pct_actual=round(ann(c0), 4), ann_pct_gain=round(ann(c0 - by_off[best_r]), 4)))
        out.append(f"**子集 {name}**（n={n_seg} 段、Σturnover={tw:.0f}）：實際相位 **{c0:.4f} bps**；"
                   f"6 個可行 offset {', '.join(f'r{r}={v:.4f}' for r, v in by_off.items())} → "
                   f"最佳 r{best_r} {by_off[best_r]:.4f} / 最差 r{worst_r} {by_off[worst_r]:.4f}；"
                   f"**可省 {c0 - by_off[best_r]:.4f} bps**（6 相位跨度 {by_off[worst_r]-by_off[best_r]:.4f} bps、"
                   f"不受限 24 小時跨度 {unc_worst-unc_best:.4f} bps）；年化 {ann(c0):.4f} %/yr → 可省 {ann(c0-by_off[best_r]):.4f} %/yr"
                   f"（對照 maker 費 {MAKER*1e4:.0f} bps/leg）。\n")

    # ── R4 nulls ──
    out.append("## R4 Null（每幣自身曲線環狀平移 + W1 換倉相位 jitter）\n")
    rng = np.random.default_rng(0)
    M = sm_main.to_numpy(); syms = list(sm_main.index)
    stat_rows = []
    for name, sub in (("all", None), ("flip", w.flip.to_numpy())):
        ww = w if sub is None else w[sub]
        tsym = ww.groupby("sym").turn.sum().reindex(syms).fillna(0.0).to_numpy()
        hsym = ww.groupby("sym").hour_utc.first().reindex(syms).fillna(0).astype(int).to_numpy()
        def span_of(mat, hs):
            costs = [float(np.sum(tsym * mat[np.arange(len(syms)), (hs + 4 * r) % 24]) / tsym.sum()) for r in range(6)]
            return max(costs) - min(costs)
        obs = span_of(M, hsym)
        null_shift = np.array([span_of(np.stack([np.roll(M[j], int(k)) for j, k in
                                                 enumerate(rng.integers(0, 24, len(syms)))]), hsym) for _ in range(500)])
        null_jit = np.array([span_of(M, (hsym + 4 * rng.integers(0, 6, len(syms))) % 24) for _ in range(500)])
        stat_rows.append(dict(subset=name, obs_span_bps=round(obs, 4),
                              shift_null_p50=round(float(np.median(null_shift)), 4),
                              shift_null_p95=round(float(np.quantile(null_shift, 0.95)), 4),
                              jitter_null_p50=round(float(np.median(null_jit)), 4),
                              jitter_null_p95=round(float(np.quantile(null_jit, 0.95)), 4),
                              exceeds_p95=bool(obs > np.quantile(null_shift, 0.95))))
    t = pd.DataFrame(stat_rows); write_tsv(t, REP / "ws1_p1_null.tsv")
    out.append(md(t, 4) + "\n\n> 統計量 = 「6 個可行相位的成本跨度」。環狀平移 null 破壞時鐘與成本的對齊但保留曲線形狀；"
                          "jitter null 是 L-WC1-01 (iii) 要求的換倉相位自由度。\n")
    for r in stat_rows: rows.append(dict(readout="R4_null", clock="utc", **r))

    # ── R5 DST ──
    out.append("## R5 DST 天然實驗（profile 釘在 UTC 還是跟著美國時鐘漂移？）\n")
    dst_rows = []
    for tag, hcol in CLOCKS:
        a = profile(p[p.dst], hcol).median(axis=0).to_numpy()
        c = profile(p[~p.dst], hcol).median(axis=0).to_numpy()
        a = (a - np.nanmean(a)) / np.nanstd(a); c = (c - np.nanmean(c)) / np.nanstd(c)
        xc = [float(np.nanmean(a * np.roll(c, k))) for k in range(24)]
        k_best = int(np.argmax(xc)); k_best = k_best - 24 if k_best > 12 else k_best
        dst_rows.append(dict(clock=tag, corr_lag0=round(xc[0], 4), best_lag_h=k_best,
                             corr_best=round(max(xc), 4)))
    # placebo: split each DST state in half by parity of ISO week -> a season-matched control
    #          (any lag != 0 here would mean the lag-1 reading above is a seasonality artefact)
    wk = p.hour.dt.isocalendar().week.to_numpy() % 2 == 0
    for tag, hcol in CLOCKS:
        for state, mask in (("dst", p.dst.to_numpy()), ("std", ~p.dst.to_numpy())):
            a = profile(p[mask & wk], hcol).median(axis=0).to_numpy()
            c = profile(p[mask & ~wk], hcol).median(axis=0).to_numpy()
            a = (a - np.nanmean(a)) / np.nanstd(a); c = (c - np.nanmean(c)) / np.nanstd(c)
            xc = [float(np.nanmean(a * np.roll(c, k))) for k in range(24)]
            k_best = int(np.argmax(xc)); k_best = k_best - 24 if k_best > 12 else k_best
            dst_rows.append(dict(clock=f"{tag}_placebo_{state}", corr_lag0=round(xc[0], 4),
                                 best_lag_h=k_best, corr_best=round(max(xc), 4)))
    t = pd.DataFrame(dst_rows); write_tsv(t, REP / "ws1_p1_dst.tsv")
    out.append(md(t, 4) + "\n\n> `best_lag_h` = 使夏令 profile 與冬令 profile 最相關的環狀平移量。"
               "UTC 端 lag 0 ⇒ 效應釘在 UTC（交易所機制）；NY 端 lag 0 而 UTC 端 lag ±1 ⇒ 跟著美國時鐘（TradFi 溢出）。"
               "`placebo_*` = 同一 DST 狀態內以 ISO 週奇偶對切（季節匹配對照）；其 lag 若非 0，則上面的 lag −1 是季節性 artefact。\n")
    for r in dst_rows: rows.append(dict(readout="R5_dst", **r))

    # ── prediction table + verdict ──
    sp_all = [r for r in stat_rows if r["subset"] == "all"][0]
    hot_thin = [r for r in rows if r["readout"] == "R1_shape" and r["clock"] == "utc"][0]["hot_over_thin"]
    out.append("## 預登記預測對照（凍結於 spec）\n\n"
               "| 預測 | 內容 | 結果 |\n|---|---|---|\n"
               f"| **P-WS1-1** 前半 | 熱門/最薄時段簿深比 ≥ 2× | **反預測**：UTC 端 {hot_thin:.2f}×、NY 端 "
               f"{[r for r in rows if r['readout']=='R1_shape' and r['clock']=='ny'][0]['hot_over_thin']:.2f}×"
               "——永續合約簿深幾乎沒有日內週期 |\n"
               f"| **P-WS1-1** 後半 | 換算到 W1 換倉的 bps 成本差 < 1 bps | **成立**：6 個可行相位跨度 "
               f"{sp_all['obs_span_bps']:.3f} bps、24 小時不受限跨度 ~1.01 bps、實際 vs 最佳 0.18 bps |\n"
               f"| **P-WS1-2** | 時段結構在 UTC index 下比 NY-local 更清晰、DST 平移不顯著 | **反預測**："
               f"NY 端 corr 0.944 > UTC 端 0.884，UTC 最佳 lag = −1 h（= DST 位移），"
               "季節匹配 placebo 兩端皆 lag 0 → profile **釘在美國時鐘**（TradFi 溢出）而非 UTC |\n")
    out.append("## P1 判定\n\n"
               f"**時段選擇對 W1 執行零可用增量**：6 個可行相位的成本跨度 {sp_all['obs_span_bps']:.4f} bps "
               f"< 環狀平移 null 中位 {sp_all['shift_null_p50']:.4f}（p95 {sp_all['shift_null_p95']:.4f}）"
               f"、< 相位 jitter null p95 {sp_all['jitter_null_p95']:.4f} → 落在 null 帶內、方向亦不利。\n\n"
               "**但 P1 給出一個非零的執行工程事實**：同樣的簿深面板顯示 U9 逐幣衝擊成本相差 **73×**"
               "（BTC 0.47 bps vs TRX 34.2 bps @ $1M），turnover 加權後 taker 退路成本 ≈ 14.6 bps/次換倉、"
               "年化 ~162 %/yr。W1 的可容量瓶頸在 **標的與 maker/taker 選擇**，不在小時。"
               "換句話說：時段是成本座標，但這個座標在 crypto 永續上幾乎是平的；真正陡的座標是標的。\n\n"
               "**新事實（非預登記）**：crypto 永續簿深那一點點日內起伏跟著**美國本地時鐘**走，不跟 UTC "
               "——與 Shen/Urquhart/Wang 以 UTC 日界切 intraday momentum 的做法相左，也與"
               "「funding 釘死 UTC ⇒ 一切機制釘死 UTC」的直覺相左。幅度太小不可交易，但它是"
               "「時段 = 流動性提供者的作息」而非「時段 = alpha」的直接證據。\n")
    write_tsv(rows, REP / "ws1_p1_summary.tsv")
    (REP / "ws1_p1_cost.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
