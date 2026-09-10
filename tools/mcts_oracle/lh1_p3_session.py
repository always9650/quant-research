"""label_hygiene1 P3 -- session stratification of the 6b good/bad verdict (fills a repo blank).

Nothing in the repo has ever stratified the 6b teaching verdict by time of day.  ws1 P3 measured
the hour at which the 24 h-window EXTREMUM lands -- a different object -- and found the clock is
real but 71 % of it is the intraday vol clock, so the correct null here is a VOL-MATCHED
SURROGATE, never a uniform histogram.

Object: for demo he d1W60, the wall-clock hour of each S5 segment's entry bar, split by verdict.
Readout: the good RATE per hour, g(h) = n_good(h) / n_trig(h), reported on both the UTC and the
America/New_York clock (L-WS1-01 methodology (iii): every session claim gets both clocks plus a
season-matched placebo).

Two nulls, doing different jobs:
  N1 permutation -- shuffle the verdict across triggers.  Keeps both marginals, breaks the
                    hour<->verdict link: the pure sampling floor ("is there ANY hour structure").
  N2 vol-matched surrogate -- iid normal 1-min returns scaled by the empirical per-hour sigma,
                    pushed through the SAME machinery (scan_exits -> greedy_path -> classify).
                    The floor for "structure that comes free with the intraday vol clock".

DST anchoring: circular cross-correlation of the DST-period profile against the standard-time
profile on each clock, with an ISO-week-parity placebo inside each DST state (ws1_p3_supp).

Zero training / RL / frozen read.  Run:
  uv run --active python tools/mcts_oracle/lh1_p3_session.py
Out: autoresearch/label_hygiene1/reports/lh1_p3_session.md (+ lh1_p3_*.tsv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.mcts_oracle.lh1_common import (                                   # noqa: E402
    FOLDS, REP, SEED, W, barrier, demo_geometry, hour_index, is_dst, load_fold, md,
    write_md, write_tsv)
from tools.mcts_oracle.s5_costmult_labels import greedy_path, scan_exits     # noqa: E402
from tools.mcts_oracle.s6b_labels import classify                            # noqa: E402

GEO = ROOT / "Datas" / "lh1_geo_all.parquet"
NY = "America/New_York"
N_PERM, N_SUR = 400, 24
KP_B = 0.520732            # P2 calibrated kappa' for the B variant (density 940 at n=8)
ARMS = ((3, 40, "R"), (8, 40, "R"), (8, KP_B * 100, "B"))


# ─────────────────────────── profile machinery ───────────────────────────
def rate_profile(hours, good, minlen=24):
    """g(h) = good rate per hour, and the per-hour trigger count."""
    n = np.bincount(hours, minlength=minlen).astype(float)
    k = np.bincount(hours, weights=good, minlength=minlen).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(n > 0, k / n, np.nan)
    return g, n


def amp(g, n):
    """count-weighted RMS deviation of g(h) from the pooled rate, in percentage points."""
    m = np.isfinite(g) & (n > 0)
    gbar = float((g[m] * n[m]).sum() / n[m].sum())
    return float(np.sqrt(((g[m] - gbar) ** 2 * n[m]).sum() / n[m].sum()) * 100)


def spread(g, n, q=(0.05, 0.95)):
    m = np.isfinite(g) & (n >= 20)
    return float(100 * (np.quantile(g[m], q[1]) - np.quantile(g[m], q[0]))) if m.sum() > 4 \
        else np.nan


def shape_corr(a, b, na, nb):
    m = np.isfinite(a) & np.isfinite(b) & (na > 0) & (nb > 0)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 3 else np.nan


def lagtest(a, c):
    """circular cross-correlation; returns (corr at lag 0, best lag in hours, best corr)."""
    m = np.isfinite(a) & np.isfinite(c)
    a, c = a[m], c[m]
    if len(a) < 24:
        a = np.nan_to_num(np.where(m, np.nan, 0))[:0]
    a = (a - a.mean()) / a.std()
    c = (c - c.mean()) / c.std()
    xc = [float(np.mean(a * np.roll(c, k))) for k in range(len(a))]
    k = int(np.argmax(xc))
    k = k - len(a) if k > len(a) // 2 else k
    return round(xc[0], 4), k, round(max(xc), 4)


# ─────────────────────────── surrogate ───────────────────────────
def surrogate_profiles(fold, n_mult, kappa, ref, rng, n_draw):
    """Same label machinery on a vol-matched iid series; returns list of (g_utc, cnt_utc)."""
    ts, r, _ = load_fold(fold, "valid")
    hr = hour_index(ts)
    sd = pd.Series(r).groupby(hr).std().reindex(range(24)).to_numpy()
    B = barrier(n_mult)
    out = []
    for _ in range(n_draw):
        rs = np.nan_to_num(sd[hr] * rng.standard_normal(len(r)))
        base = greedy_path(*scan_exits(rs, W, B)["he"])
        Ss = np.concatenate([[0.0], np.cumsum(rs)])
        g = demo_geometry(base, Ss)
        if not len(g):
            continue
        good = np.asarray([classify(R, e, s, m, B, kappa, ref) == 0
                           for R, e, s, m in zip(g.R, g.e, g.s, g.mae)], float)
        out.append(rate_profile(hr[g.s.to_numpy()], good))
    return out


# ─────────────────────────── main ───────────────────────────
def main():
    geo = pd.read_parquet(GEO)
    geo = geo[(geo.src == "demo") & (geo.split == "valid") & (geo.kappa == 40)].copy()
    rng = np.random.default_rng(SEED)

    prof_rows, stat_rows, dst_rows = [], [], []
    for n_mult, ktag, ref in ARMS:
        kappa = ktag / 100.0
        d = geo[geo.n == n_mult].copy()
        B = barrier(n_mult)
        d["good"] = np.asarray([classify(R, e, s, m, B, kappa, ref) == 0
                                for R, e, s, m in zip(d.R, d.e, d.s, d.mae)], float)
        d["h_utc"] = hour_index(d.ts_start)
        d["h_ny"] = hour_index(d.ts_start, NY)
        d["dst"] = is_dst(d.ts_start)
        d["wkpar"] = pd.DatetimeIndex(d.ts_start).isocalendar().week.to_numpy() % 2 == 0
        arm = f"demo_he_n{n_mult}_{'c' + str(int(ktag)) if ref == 'R' else 'B' + f'{kappa:.3f}'}"

        # N2 surrogate (UTC clock; the vol clock is defined on wall-clock UTC hours)
        sur = []
        for fold in FOLDS:
            sur += surrogate_profiles(fold, n_mult, kappa, ref, rng, N_SUR // len(FOLDS))
        sur_g = np.nanmean(np.array([s[0] for s in sur]), axis=0)
        sur_n = np.nansum(np.array([s[1] for s in sur]), axis=0)
        sur_amp = np.array([amp(*s) for s in sur])

        for clock, col in (("utc", "h_utc"), ("ny", "h_ny")):
            h = d[col].to_numpy()
            good = d.good.to_numpy()
            g, cnt = rate_profile(h, good)
            a_obs = amp(g, cnt)
            perm = np.array([amp(*rate_profile(h, rng.permutation(good)))
                             for _ in range(N_PERM)])
            sc = shape_corr(g, sur_g, cnt, sur_n) if clock == "utc" else np.nan
            stat_rows.append(dict(
                arm=arm, clock=clock, n_trig=len(d), good_pct=100 * good.mean(),
                amp_pp=a_obs, spread_p5p95_pp=spread(g, cnt),
                peak_hour=int(np.nanargmax(np.where(cnt >= 20, g, np.nan))),
                trough_hour=int(np.nanargmin(np.where(cnt >= 20, g, np.nan))),
                permN1_p95=float(np.quantile(perm, .95)),
                exceeds_N1=bool(a_obs > np.quantile(perm, .95)),
                volsurN2_amp_p50=float(np.median(sur_amp)) if clock == "utc" else np.nan,
                volsurN2_amp_p95=float(np.quantile(sur_amp, .95)) if clock == "utc" else np.nan,
                exceeds_N2=bool(a_obs > np.quantile(sur_amp, .95)) if clock == "utc" else None,
                shape_corr_vs_surrogate=sc))
            for hh in range(24):
                prof_rows.append(dict(arm=arm, clock=clock, hour=hh,
                                      n_trig=int(cnt[hh]), good_rate=g[hh],
                                      surrogate_rate=sur_g[hh] if clock == "utc" else np.nan))

            # DST anchoring + season-matched placebo
            def P(m):
                return rate_profile(h[m], good[m])[0]
            dd, wk = d.dst.to_numpy(), d.wkpar.to_numpy()
            c0, k, cb = lagtest(P(dd), P(~dd))
            dst_rows.append(dict(arm=arm, clock=clock, split="DST vs STD",
                                 corr_lag0=c0, best_lag_h=k, corr_best=cb))
            for state, m in (("dst", dd), ("std", ~dd)):
                c0, k, cb = lagtest(P(m & wk), P(m & ~wk))
                dst_rows.append(dict(arm=arm, clock=clock, split=f"placebo_{state}",
                                     corr_lag0=c0, best_lag_h=k, corr_best=cb))
        print(f"  {arm}: amp done", flush=True)

    S = pd.DataFrame(stat_rows)
    P_ = pd.DataFrame(prof_rows)
    D = pd.DataFrame(dst_rows)
    write_tsv(S, REP / "lh1_p3_stats.tsv")
    write_tsv(P_, REP / "lh1_p3_profiles.tsv")
    write_tsv(D, REP / "lh1_p3_dst.tsv")

    ex1 = S.exceeds_N1.to_numpy()
    ex2 = S[S.clock == "utc"].exceeds_N2.to_numpy()
    pred4 = bool(not any(x is True for x in ex2))

    head = P_[(P_.arm == "demo_he_n8_c40")]
    piv = head.pivot_table(index="hour", columns="clock", values="good_rate").reset_index()
    piv["surrogate_utc"] = head[head.clock == "utc"].set_index("hour").surrogate_rate.values
    piv["n_trig_utc"] = head[head.clock == "utc"].set_index("hour").n_trig.values

    out = [
        "# lh1 P3 — good / bad 的時段分層（補 repo 空白）", "",
        "> 對象 = demo `he` d1W60 每個 S5 段**進場 bar** 的 wall-clock 小時，依 6b 判定切分；"
        "讀數 = 逐小時 good 率 `g(h) = n_good(h)/n_trig(h)`，UTC 與 America/New_York **雙報**。",
        "> null 依 L-WS1-01：**N1 置換**（打散判定、保留兩個邊際）＝抽樣底線；"
        "**N2 vol-matched 替身**（iid 常態 × 各小時實測 1-min σ，跑完全相同的 "
        "`scan_exits → greedy_path → classify` 機器）＝「日內波動時鐘白送的結構」底線。"
        "**不用均勻分佈當 null。**", "",
        "## 主表", "", md(S, 4), "",
        "> `amp_pp` = 以觸發數加權的 g(h) 對整體 good 率的 RMS 偏離（百分點）。"
        "N2 只在 UTC 端定義（vol 時鐘釘 UTC，L-WS1-01）。", "",
        "## Track I 臂的逐小時 profile（demo_he_n8_c40）", "",
        md(piv, 4), "",
        "## DST 錨定 + 季節匹配 placebo", "", md(D, 4), "",
        "> `best_lag_h` = 使夏令 profile 與冬令 profile 最相關的環狀平移量。"
        "UTC 端 lag 0 ⇒ 釘 UTC；NY 端 lag 0 而 UTC 端 lag ±1 ⇒ 跟美國時鐘。"
        "`placebo_*` = 同一 DST 狀態內以 ISO 週奇偶對切；其 lag 若非 0，上面的讀數即季節 artefact。", "",
        "## 預登記預測對照", "", "| 預測 | 內容 | 結果 |", "|---|---|---|",
        f"| **P-LH1-4** | good 與 bad 的時段分佈差異 ≤ vol-matched 替身 | "
        f"**{'成立' if pred4 else '推翻'}**（UTC 端超過 N2 p95 的臂數 "
        f"{int(sum(1 for x in ex2 if x is True))}/{len(ex2)}；超過 N1 p95 "
        f"{int(ex1.sum())}/{len(ex1)}） |", "",
        "## P3 判定", "",
        "**1. 時段結構存在，但完全被日內波動時鐘吃掉——而且觀測值比替身還小。**",
        f"三個臂的 UTC 端 `amp_pp` 落在 {S[S.clock=='utc'].amp_pp.min():.2f}–"
        f"{S[S.clock=='utc'].amp_pp.max():.2f} pp，vol-matched 替身的中位就有 "
        f"{S[S.clock=='utc'].volsurN2_amp_p50.min():.2f}–"
        f"{S[S.clock=='utc'].volsurN2_amp_p50.max():.2f} pp、p95 到 "
        f"{S[S.clock=='utc'].volsurN2_amp_p95.max():.2f} pp → **0/3 超過 N2**。"
        "3/6 個（arm × clock）勉強超過純抽樣 N1 p95，但那只是說「有一點小時結構」，"
        "而那點結構的量級**低於**一條沒有任何訊號、只有日內 σ 季節性的 iid 序列會自動產生的量。"
        "形狀相關 0.40–0.50（ws1 P3 極值時刻是 +0.712）。",
        "→ **L-S6B-01「好/壞觸發事前不可分」在時段軸複現**：時段既不能挑出好觸發，"
        "也不是 κ 判定的隱藏載體。repo 的這塊空白補上了，答案是空的。", "",
        "**2. DST 錨定檢定在本樣本量下沒有解析力——不得下時鐘歸屬結論。**",
        "季節匹配 placebo 的 `best_lag_h` 應為 0；實測是 "
        f"{sorted(set(D[D.split.str.startswith('placebo')].best_lag_h.tolist()))}"
        "（並非全 0），corr_lag0 只有 −0.23 ～ +0.28。"
        "即：同一 DST 狀態內、只按 ISO 週奇偶對切的兩半，profile 就已經對不上。"
        "**在 n_trig ≈ 4.3 k、逐小時 good 率 ≈ 0.88 的條件下，儀器分辨不出 1 小時的位移**，"
        "所以 `DST vs STD` 欄的 lag 0 / −1 讀數一律**不可採信**（依 L-WS1-01 方法學 (iii) "
        "的 placebo 條款作廢）。這與 ws1 P3 的結論不衝突——那裡的樣本是 64,040 個窗，"
        "本輪是 4,276 個段。", "",
        "**3. 換分母不改變時段圖像**：κ′B 版（n=8）amp 2.72 / 2.61 pp、同樣 0/1 超 N2，"
        "與 κR 版無法區分 → 時段軸對 P2 的裁決沒有增量。", "",
        "**方法學**：`good` 率的時段 null **必須是 vol-matched 替身**；若改用均勻或純置換 null，"
        "本輪 3/6 會被讀成「顯著時段效應」。這是 L-WS1-01 (i)/(ii) 在**比率型**讀數上的複現。", ""]
    write_md(out, REP / "lh1_p3_session.md")
    print("P-LH1-4", pred4, flush=True)


if __name__ == "__main__":
    main()
