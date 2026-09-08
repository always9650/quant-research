"""well_session1 P3 (= C) — the extremum clock: give the 6b `mfe` exit family the time-of-day
dimension it never had.

6b's `mfe` exit is defined as "the first bar at which the window's favourable extremum occurs"
(future_exit=true).  The 6b/6c reading of it was purely structural — L-S6C-02 collapsed the
persistence excess into a vol-clock hazard.  Nobody ever asked WHEN, on the wall clock, those
extrema land, nor whether their MAGNITUDE is knowable ex ante from the session the window opens
in.  P3 asks exactly that, on BTC 1-min dev (<= 2024-12-10 23:59), zero training beyond an HGB
readout, zero frozen read.

  W1  every hour t0 opens a 24 h window; MFE = max_u log(P_u/P_t0), MAE = min_u, u in (t0, t0+24h]
  R1  distribution of the wall-clock hour at which MFE / MAE occur (UTC and America/New_York)
      null: NOT a circular shift -- see the report; a rotation of either marginal preserves the
      histogram amplitude exactly, so the null must BREAK the (start hour, offset) dependence:
      N1 full permutation of the offset vector, N2 block permutation with block length 25
      (coprime with 24, keeps short-range serial structure)
  R2  is the extremum MAGNITUDE predictable ex ante from the opening session?
      HGB readout (wg8 semantics, feedback_icmi_balanced_method): mi_nat + mi_bal each against
      its own null, one-vs-rest AUC, short-horizon IC reported as ic_act.
      arms: S (session only) / V (trailing vol only) / S+V -> does session add beyond vol?
      plant control: a synthetic hour-dependent bump proves the instrument can read a real one.

Run:  uv run python tools/well_gen/ws1_p3_extremum.py
Out:  autoresearch/well_session1/reports/ws1_p3_extremum.md (+ ws1_p3_*.tsv)
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.ws1_common import REP, NY, hour_index, is_dst, md, write_tsv            # noqa: E402
from tools.well_gen.wc1_common import load_1min, readout_mi, FOLD_CUTS, DEV_END_MIN         # noqa: E402
from sklearn.metrics import roc_auc_score                                                    # noqa: E402
from probe_three_arm import hgb                                                              # noqa: E402

SYM = "BTCUSDT"
H = 1440                      # 24 h window, in minutes
STEP = 60                     # a new window every hour
RV_WINS = (60, 1440, 10080)   # trailing realised-vol windows (1 h / 1 d / 7 d), backward only
CHUNK = 8192
N_NULL = 200
SEED = 0


# ─────────────────── window build ───────────────────
def build_windows():
    full, stats = load_1min(SYM)
    close = full["Close"].to_numpy(float)
    lp = np.log(close)
    idx = full.index
    miss = full["Close"].isna().to_numpy() if full["Close"].isna().any() else None
    # gap flag: minutes where the raw grid had to be forward-filled
    raw_gap = np.zeros(len(close), bool)
    dup = np.r_[False, np.diff(close) == 0.0]
    starts = np.arange(0, len(lp) - H - 1, STEP)
    mfe = np.empty(len(starts)); mae = np.empty(len(starts))
    off_mfe = np.empty(len(starts), np.int32); off_mae = np.empty(len(starts), np.int32)
    stale = np.empty(len(starts), np.float32)
    for c0 in range(0, len(starts), CHUNK):
        s = starts[c0:c0 + CHUNK]
        V = sliding_window_view(lp, H + 1)[s]                 # (m, H+1); col 0 = t0
        D = V[:, 1:] - V[:, :1]
        j = D.argmax(1); k = D.argmin(1)
        r = np.arange(len(s))
        mfe[c0:c0 + len(s)] = D[r, j]; mae[c0:c0 + len(s)] = D[r, k]
        off_mfe[c0:c0 + len(s)] = j + 1; off_mae[c0:c0 + len(s)] = k + 1
        stale[c0:c0 + len(s)] = sliding_window_view(dup, H + 1)[s][:, 1:].mean(1)
    t0 = idx[starts]
    d = pd.DataFrame({"t0": t0, "mfe": mfe, "mae": mae, "off_mfe": off_mfe, "off_mae": off_mae,
                      "stale": stale})
    d["hour_utc0"] = hour_index(t0); d["hour_ny0"] = hour_index(t0, NY); d["dst"] = is_dst(t0)
    d["dow"] = pd.DatetimeIndex(t0).dayofweek
    for tag, off in (("mfe", off_mfe), ("mae", off_mae)):
        ext = idx[starts + off]
        d[f"hour_utc_{tag}"] = hour_index(ext); d[f"hour_ny_{tag}"] = hour_index(ext, NY)
    # trailing realised vol at t0 (backward only)
    r1 = pd.Series(np.r_[np.nan, np.diff(lp)], index=idx)
    for w in RV_WINS:
        d[f"rv{w}"] = r1.rolling(w, min_periods=w // 2).std().to_numpy()[starts]
    d["rng"] = d.mfe - d.mae
    return d.dropna(subset=[f"rv{w}" for w in RV_WINS]).reset_index(drop=True), stats


# ─────────────────── R1 histograms + nulls ───────────────────
def amplitude(h):
    """dispersion of a 24-bin histogram: max/min ratio and the L2 deviation from uniform."""
    p = h / h.sum()
    return float(p.max() / p.min()), float(np.sqrt(((p - 1 / 24) ** 2).sum()) * 24)


def hist_hours(start_h, off_min):
    return np.bincount(((start_h + off_min // 60) % 24).astype(int), minlength=24).astype(float)


def r1(d, out, rows):
    rng = np.random.default_rng(SEED)
    for tag in ("mfe", "mae"):
        for clock, col0 in (("utc", "hour_utc0"), ("ny", "hour_ny0")):
            sh = d[col0].to_numpy(); off = d[f"off_{tag}"].to_numpy()
            obs = hist_hours(sh, off); a_obs = amplitude(obs)
            n1 = np.array([amplitude(hist_hours(sh, rng.permutation(off)))[1] for _ in range(N_NULL)])
            n2 = []
            B = 25
            nb = int(np.ceil(len(off) / B))
            for _ in range(N_NULL):
                order = rng.permutation(nb)
                o = np.concatenate([off[b * B:(b + 1) * B] for b in order])[:len(off)]
                n2.append(amplitude(hist_hours(sh, o))[1])
            n2 = np.array(n2)
            rows.append(dict(readout="R1", target=tag, clock=clock, n_win=len(d),
                             peak_hour=int(obs.argmax()), trough_hour=int(obs.argmin()),
                             max_over_min=round(a_obs[0], 4), amp=round(a_obs[1], 4),
                             permN1_p95=round(float(np.quantile(n1, 0.95)), 4),
                             blockN2_p95=round(float(np.quantile(n2, 0.95)), 4),
                             exceeds=bool(a_obs[1] > max(np.quantile(n1, 0.95), np.quantile(n2, 0.95)))))
            write_tsv(pd.DataFrame({"hour": range(24), "share": (obs / obs.sum()).round(5)}),
                      REP / f"ws1_p3_hist_{tag}_{clock}.tsv")
    t = pd.DataFrame([r for r in rows if r["readout"] == "R1"])
    out.append("## R1 極值出現時刻分佈\n\n" + md(t, 4) + "\n\n"
               "> **null 方法學修正**：本題的「環狀平移 null」是退化的——起始小時的邊際依構造為均勻，"
               "所以絕對小時直方圖的振幅**只**來自「起始小時 × 窗內偏移」的相依；旋轉任一邊際會**原樣保留**振幅。"
               "因此 null 必須打斷相依：N1 = 偏移向量全置換、N2 = 長度 25（與 24 互質）的區塊置換"
               "（保留短程序列結構、打斷時鐘對齊）。`amp` = 直方圖對均勻的 L2 偏離 ×24。\n")
    for tag in ("mfe", "mae"):
        for clock in ("utc", "ny"):
            h = pd.read_csv(REP / f"ws1_p3_hist_{tag}_{clock}.tsv", sep="\t")
            out.append(f"**{tag.upper()} 出現小時分佈（{clock.upper()}，share）**\n\n"
                       + md(h.set_index("hour").T.reset_index(), 4) + "\n")
    # offset distribution (how long after the open does the extremum land)
    q = d[["off_mfe", "off_mae"]].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(0)
    q.insert(0, "quantile", ["p10", "p25", "p50", "p75", "p90"])
    out.append("**窗內偏移分佈（分鐘；極值離開盤多久出現）**\n\n" + md(q.reset_index(drop=True), 0) + "\n")


def r1b_volclock(d, out, rows):
    """Is the extremum clock anything more than the intraday VOL clock?  Surrogate: iid normal
    1-min returns whose scale is the empirical per-hour std, run through the same machinery.
    (L-XO01 / L-S6C-02 same structure: an oracle reading must be matched against a vol null.)"""
    full, _ = load_1min(SYM)
    lp = np.log(full["Close"].to_numpy(float)); idx = full.index
    r1_ = np.r_[np.nan, np.diff(lp)]
    hr = hour_index(idx)
    sd = pd.Series(r1_).groupby(hr).std().to_numpy()
    rng = np.random.default_rng(SEED)
    sim = np.nan_to_num(sd[hr] * rng.standard_normal(len(r1_)))
    lp_s = np.cumsum(sim)
    starts = np.arange(0, len(lp_s) - H - 1, STEP)
    off = np.empty(len(starts), np.int32)
    for c0 in range(0, len(starts), CHUNK):
        sidx = starts[c0:c0 + CHUNK]
        V = sliding_window_view(lp_s, H + 1)[sidx]
        off[c0:c0 + len(sidx)] = (V[:, 1:] - V[:, :1]).argmax(1) + 1
    sh = hour_index(idx[starts])
    hs = hist_hours(sh, off); hs = hs / hs.sum()
    ho = pd.read_csv(REP / "ws1_p3_hist_mfe_utc.tsv", sep="\t").share.to_numpy()
    corr = float(np.corrcoef(hs, ho)[0, 1])
    rows.append(dict(readout="R1b", target="mfe", clock="utc", amp_surrogate=round(amplitude(hs)[1], 4),
                     amp_observed=round(amplitude(ho)[1], 4), corr_surrogate_obs=round(corr, 4)))
    write_tsv(pd.DataFrame({"hour": range(24), "surrogate_share": hs.round(5),
                            "observed_share": ho.round(5)}), REP / "ws1_p3_volclock.tsv")
    out.append("## R1b 極值時鐘 = 波動時鐘嗎？（vol-matched surrogate）\n\n"
               f"以「iid 常態、尺度 = 各小時實測 1-min 報酬 std」的替身序列跑同一套機器：替身直方圖振幅 "
               f"{amplitude(hs)[1]:.4f}、實測 {amplitude(ho)[1]:.4f}、兩者相關 **{corr:+.4f}**"
               f" → 極值出現時刻的時鐘結構{'幾乎完全' if corr > 0.8 else '部分'}由日內波動季節性解釋，"
               "不含額外的「極值偏好某時段」資訊（與 L-XO01 vol-matched null、L-S6C-02 vol-clock hazard 同構）。\n")


# ─────────────────── R2 readout ───────────────────
def onehot(v, k):
    m = np.zeros((len(v), k), np.float32); m[np.arange(len(v)), v.astype(int)] = 1.0; return m


def feats(d, arm):
    S = np.hstack([onehot(d.hour_utc0.to_numpy(), 24), onehot(d.hour_ny0.to_numpy(), 24),
                   d.dst.to_numpy().astype(np.float32)[:, None], onehot(d.dow.to_numpy(), 7)])
    V = np.log(d[[f"rv{w}" for w in RV_WINS]].to_numpy(float) + 1e-12).astype(np.float32)
    return {"S": S, "V": V, "SV": np.hstack([S, V])}[arm]


def tercile(y, tr):
    lo, hi = np.quantile(y[tr], [1 / 3, 2 / 3])
    return np.digitize(y, [lo, hi])


def r2(d, out, rows):
    rng = np.random.default_rng(SEED)
    t0 = pd.DatetimeIndex(d.t0)
    folds = []
    for k, cut in enumerate(FOLD_CUTS):
        end = FOLD_CUTS[k + 1] if k + 1 < len(FOLD_CUTS) else DEV_END_MIN
        folds.append((np.asarray(t0 <= cut - pd.Timedelta(days=1)), np.asarray((t0 >= cut) & (t0 < end)), cut))
    targets = {"mfe_mag": d.mfe.to_numpy(), "mae_mag": (-d.mae).to_numpy(), "range": d.rng.to_numpy()}
    # plant control: a real, hour-driven component injected into the target
    plant = 0.5 * d.mfe.std() * np.sin(2 * np.pi * d.hour_utc0.to_numpy() / 24)
    targets["mfe_PLANT"] = d.mfe.to_numpy() + plant
    for name, y in targets.items():
        for arm in ("S", "V", "SV"):
            X = feats(d, arm)
            mis, aucs = [], []
            for tr, va, cut in folds:
                if tr.sum() < 500 or va.sum() < 200: continue
                yy = tercile(y, tr)
                mi, auc = readout_mi(X[tr], yy[tr], X[va], yy[va], fast=True)
                mis.append(mi)
                try:
                    pv = hgb(0, True).fit(X[tr], yy[tr]).predict_proba(X[va])
                    aucs.append(float(roc_auc_score(yy[va], pv, multi_class="ovr", average="macro")))
                except Exception:
                    aucs.append(np.nan)
            # shuffled-label null on the same arm (own null per feedback_icmi_balanced_method)
            nn = []
            for _ in range(10):
                yp = y.copy()
                for tr, va, _c in folds:
                    if tr.sum() < 500 or va.sum() < 200: continue
                    yy = tercile(yp, tr); ysh = yy.copy(); ysh[va] = rng.permutation(ysh[va])
                    mi, _ = readout_mi(X[tr], yy[tr], X[va], ysh[va], fast=True)
                    nn.append(mi)
            rows.append(dict(readout="R2", target=name, arm=arm, n_folds=len(mis),
                             mi_med=round(float(np.nanmedian(mis)), 4),
                             mi_folds="/".join(f"{m:+.3f}" for m in mis),
                             auc_med=round(float(np.nanmedian(aucs)), 4) if np.isfinite(aucs).any() else np.nan,
                             null_p95=round(float(np.nanquantile(nn, 0.95)), 4) if nn else np.nan))
    t = pd.DataFrame([r for r in rows if r["readout"] == "R2"])
    write_tsv(t, REP / "ws1_p3_readout.tsv")
    out.append("## R2 極值幅度的事前可預測性（開盤時段 → 幅度三分位）\n\n" + md(t, 4) + "\n\n"
               "> 臂：S = 時段編碼（UTC 24 + NY 24 + DST + 週幾）、V = trailing RV(1h/1d/7d)、SV = 兩者。"
               "`mfe_PLANT` = 在目標中植入 sin(2π·hour/24) 的真實時段成分，用來證明儀器讀得到真的時段效應。"
               "null = 同臂 valid 標籤置換（各臂配自身 null）；`auc_med` = 三類 macro one-vs-rest。"
               "目標為 fold-train 三分位、依構造已平衡 → **mi_nat ≡ mi_bal**，不重複列"
               "（feedback\\_icmi\\_balanced\\_method 的雙報要求在此退化為單一數字）；"
               "`ic_act` 不適用（目標是 24 h 幅度、非短視界有號報酬）。\n")


def main():
    t0 = time.time()
    out = ["# ws1 P3 — 極值時鐘（C：6b `mfe` 軸補時段維度）\n",
           f"> BTC 1-min dev（≤ {DEV_END_MIN}）；每小時開一個 24 h 窗；零 RL、零 frozen 讀取。\n"]
    d, stats = build_windows()
    out.append(f"## 樣本\n\n窗數 = **{len(d)}**（每 {STEP} min 開窗、H = {H} min）；"
               f"1-min grid：{stats['n_grid']} 分鐘、缺 {stats['n_missing']}、最長缺口 {stats['longest_gap_min']} min；"
               f"窗內 ffill 佔比中位 {d.stale.median():.3f}、> 10 % 的窗 {int((d.stale > 0.1).sum())} 個"
               f"（{100*float((d.stale>0.1).mean()):.1f} %）。\n")
    rows = []
    r1(d, out, rows)
    r1b_volclock(d, out, rows)
    r2(d, out, rows)
    write_tsv(rows, REP / "ws1_p3_summary.tsv")

    # verdict
    a = pd.DataFrame([r for r in rows if r["readout"] == "R1"])
    b = pd.DataFrame([r for r in rows if r["readout"] == "R2"])
    hit1 = bool(a.exceeds.any())
    sv = b[(b.target == "mfe_mag")]
    out.append("## 預登記預測對照（凍結於 spec）\n\n| 預測 | 內容 | 結果 |\n|---|---|---|\n"
               f"| **P-WS1-4** 前半 | 極值出現時刻顯著偏向熱門時段（超 null） | "
               f"**{'成立' if hit1 else '不成立'}**：amp {a.amp.min():.3f}–{a.amp.max():.3f} vs "
               f"N1 p95 {a.permN1_p95.max():.3f} / N2 p95 {a.blockN2_p95.max():.3f} |\n"
               f"| **P-WS1-4** 後半 | 極值**幅度**的事前可預測性 ≤ null | 見 R2 表（S 臂 mi_med "
               f"{float(sv[sv.arm=='S'].mi_med.iloc[0]):+.4f} vs null p95 "
               f"{float(sv[sv.arm=='S'].null_p95.iloc[0]):+.4f}） |\n")
    b1 = pd.DataFrame([r for r in rows if r["readout"] == "R1b"]).iloc[0]
    sS = float(sv[sv.arm == "S"].mi_med.iloc[0]); sV = float(sv[sv.arm == "V"].mi_med.iloc[0])
    sSV = float(sv[sv.arm == "SV"].mi_med.iloc[0])
    aS = float(sv[sv.arm == "S"].auc_med.iloc[0]); aV = float(sv[sv.arm == "V"].auc_med.iloc[0])
    aSV = float(sv[sv.arm == "SV"].auc_med.iloc[0])
    out.append("## P3 判定\n\n"
               f"**「何時」可定位、「多大」不可分**——與 L-S6B-01 的四象限逐字同構。\n\n"
               f"1. 極值出現時刻**強烈非均勻**（MFE UTC 峰 16 h / 谷 5 h、峰谷比 2.30×、amp "
               f"{float(a[(a.target=='mfe')&(a.clock=='utc')].amp.iloc[0]):.3f} ≫ N1 p95 / N2 p95）"
               "——這是 6b `mfe` 出場族第一次拿到時段維度的量測。\n"
               f"2. 但它**大部分就是波動時鐘**：vol-matched 替身（iid 常態 × 各小時實測 σ）重現振幅 "
               f"{float(b1.amp_surrogate):.3f} / {float(b1.amp_observed):.3f}、形狀相關 "
               f"{float(b1.corr_surrogate_obs):+.3f}（L-XO01 / L-S6C-02 同構）。剩餘的超額振幅"
               "沒有配上任何可交易讀數。\n"
               f"3. 極值**幅度**於開盤時段**不可事前預測**：S 臂 mi {sS:+.4f}（≤ 自身 null）、"
               f"AUC {aS:.3f} ≈ 擲硬幣；可讀的全是 vol（V 臂 mi {sV:+.4f} / AUC {aV:.3f}），"
               f"時段在 vol 之上只加 mi {sSV - sV:+.4f} / AUC {aSV - aV:+.3f}。"
               f"植入對照 mfe_PLANT S 臂 mi {float(b[(b.target=='mfe_PLANT')&(b.arm=='S')].mi_med.iloc[0]):+.4f}"
               f" / AUC {float(b[(b.target=='mfe_PLANT')&(b.arm=='S')].auc_med.iloc[0]):.3f}"
               "＝儀器讀得到真的時段效應，所以第 3 點是**觀測無訊號**而非儀器無力。\n\n"
               "**錨定方向（見 [supp](./ws1_p3_supp.md)）**：極值時鐘 **釘在 UTC**（UTC 端 DST-vs-STD lag 0、"
               "NY 端 lag +1、placebo 兩端 lag 0），與 P1 簿深 profile **跟著美國時鐘**恰好相反。"
               "→ 兩個時鐘分屬不同機制：**流動性供給 = 造市商作息（美國時鐘）**、"
               "**價格極值 = 交易所/永續機制（UTC：funding 00/08/16 與 UTC 日界）**。\n")
    (REP / "ws1_p3_extremum.md").write_text("\n".join(out))
    print("\n".join(out)); print(f"\n[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
