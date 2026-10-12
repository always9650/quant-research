"""well_frozen1 補格 P2 — W1v2 前向判準 C1／C2 的校準（HH-702，判準卡 HH-472 v2）。

**規則在 `../design_w1v2_criteria.md` 已凍結（commit 94ff050，早於本檔）**，本檔只執行它：
T0 儀器恆等式（原網格重現 wg2 / wf1 讀數）→ 1 單相位 dev 讀數 → 2 C1 視窗化 permuted-keep null
→ 3 C2 曝險帶寬 → 選做：凍結窗單相位對照（不進門檻）。

載體一字不改：W1v2 = wg2 臂 8、no-keep = 臂 5；keep 模型逐行沿用 `wg2_run.py:fit_keep` /
`wf1_run.py:fit_keep_frozen`（兩者只差折），只把**評估網格**換成前向的單相位（開盤 20:00 UTC 那根 4h）。

HH-755（HH-719 裁決 d）加 `--grid anchor`：評估網格換成前向的逐標的凍結錨點網格
（ForwardLedger `REBALANCE_ANCHOR`），對齊日＝決策 ts 的 UTC 日曆日（同 `daily_basket`）。
規則在 `../design_w1v2_criteria_anchor.md`（commit b9b24cc，早於本模式的第一筆計算）。
預設 `--grid single` 是 HH-702 原式，輸出不變。

執行：uv run python autoresearch/well_frozen1/tools/wf1_p2_w1v2_criteria.py [--grid single|anchor]
輸出：autoresearch/well_frozen1/reports/wf1_p2_w1v2_criteria[_anchor]*.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.well_gen import wg2_run, wf1_run  # noqa: E402
from tools.well_gen.wg2_run import FEATS, H, L168, L720, MAKER, sharpe  # noqa: E402

REP = ROOT / "autoresearch" / "well_frozen1" / "reports"
DEV_END = pd.Timestamp("2024-12-11")
META_START = pd.Timestamp("2021-01-01")
PHASE_HOUR = 20              # 左標 20:00 ＝ UTC 00:00 收盤那根（前向 same_bar_close）
# 前向的逐標的換倉時刻，照抄 ForwardLedger recipes/w1v2/recipe.py:REBALANCE_ANCHOR（2024-12-11 的時刻）
ANCHOR_HOUR = {"AVAXUSDT": 4, "SOLUSDT": 4, "ADAUSDT": 16, "BNBUSDT": 16,
               "BTCUSDT": 20, "DOGEUSDT": 20, "ETHUSDT": 20, "TRXUSDT": 20, "XRPUSDT": 20}

# ── design_w1v2_criteria.md 的凍結常數（不是可調參數）──────────────────────────
N_NULL = 400
SEED = 20261012
MARGIN = 30                  # §3 offset ~ U{30, …, D−30}
N_C1 = [240, 300, 365, 450, 548]
N_C2 = [120, 182, 240, 365, 548]
T_CRIT = 1.645
N_BOOT = 1000
GRIDS = [0.01, 0.02, 0.05, 0.1]
# T0：已發表的原網格讀數
PUB_WG2 = {"8_full": 1.53, "5_ov+agree": 1.463}           # wg2_a1.tsv:9,6
PUB_WF1 = {"W1v2_full": 0.380, "ov+agree_info": 0.205}    # wf1.tsv:6,11
DEV_FOLDS = [(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")) for y in wg2_run.FOLDS]


# ── keep 模型：fit_keep / fit_keep_frozen 同式，另把每折的 (model, tau, σ*) 留下 ──────────

def fit_models(df: pd.DataFrame, folds):
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = df[df.sig1 != 0].copy()
    prev = d.groupby("sym").sig1.shift(1).fillna(0.0)
    d["y"] = ((d.sig1 * d.seg_fwd - (d.sig1 - prev).abs() * MAKER) > 0).astype(int)
    d["keep"] = np.nan
    models = []
    for lo, hi in folds:
        tr_m = d.ts < lo
        te_m = (d.ts >= lo) & (d.ts < hi)
        if te_m.sum() == 0:
            continue
        sstar = d[tr_m].groupby("sym").sigma_t.median()
        for part in (tr_m, te_m):
            d.loc[part, "sigma_ratio"] = d.loc[part, "sigma_t"] / d.loc[part, "sym"].map(sstar)
        m = HistGradientBoostingClassifier(random_state=0, max_iter=200)
        m.fit(d.loc[tr_m, FEATS], d.loc[tr_m, "y"])
        tau = float(np.quantile(m.predict_proba(d.loc[tr_m, FEATS])[:, 1], 0.2))
        d.loc[te_m, "keep"] = (m.predict_proba(d.loc[te_m, FEATS])[:, 1] >= tau).astype(float)
        models.append((lo, hi, m, tau, sstar))
    return df.merge(d[["sym", "ts", "keep"]], on=["sym", "ts"], how="left"), models


def apply_models(sp: pd.DataFrame, models) -> pd.DataFrame:
    """把原網格訓練出的折模型套到單相位段（只換評估網格，§1）。"""
    sp = sp.copy()
    sp["keep"] = np.nan
    for lo, hi, m, tau, sstar in models:
        te = ((sp.ts >= lo) & (sp.ts < hi) & (sp.sig1 != 0)).to_numpy()
        if te.sum() == 0:
            continue
        x = sp.loc[te].copy()
        x["sigma_ratio"] = x.sigma_t / x.sym.map(sstar)
        sp.loc[te, "keep"] = (m.predict_proba(x[FEATS])[:, 1] >= tau).astype(float)
    return sp


# ── 單相位段表（§2）─────────────────────────────────────────────────────────────

def build_single_phase(cut: pd.Timestamp | None, grid: str = "single") -> tuple[pd.DataFrame, dict]:
    rows, sig_series, dropped = [], {}, {"lookback_gap": 0, "fwd_gap": 0}
    for s in UNIVERSE9:
        c = load_close(s, "4hour")
        if cut is not None:
            c = c[c.index < cut]
        arr, ts_all = c.to_numpy(), c.index
        n = len(arr)
        if n <= L720 + H:
            continue
        r1 = pd.Series(np.log(arr)).diff()
        sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
        dev_m = np.asarray(ts_all < DEV_END)
        sd = sigma[dev_m]
        sigma_star_dev = float(np.nanmedian(sd[~np.isnan(sd)]))     # W1 凍結配方：σ* = dev 中位
        hour = PHASE_HOUR if grid == "single" else ANCHOR_HOUR[s]
        idx = np.flatnonzero(np.asarray(ts_all.hour == hour))
        idx = idx[(idx >= L720) & (idx + H < n)]
        ok_lb = (ts_all[idx] - ts_all[idx - L720]) == pd.Timedelta(hours=4 * L720)
        ok_fw = (ts_all[idx + H] - ts_all[idx]) == pd.Timedelta(hours=4 * H)
        dropped["lookback_gap"] += int((~ok_lb).sum())
        dropped["fwd_gap"] += int((ok_lb & ~ok_fw).sum())
        reb = idx[ok_lb & ok_fw]
        sig1 = np.sign(arr[reb] - arr[reb - L168])
        sig7 = np.sign(arr[reb] - arr[reb - L720])
        flip = np.zeros(len(reb))
        age = 0
        for i in range(len(reb)):
            age = 0 if (i > 0 and sig1[i] != sig1[i - 1]) else age + 1
            flip[i] = age
        ts = ts_all[reb]
        sig_series[s] = pd.Series(sig1, index=ts)
        rows.append(pd.DataFrame({
            "sym": s, "ts": ts, "sig1": sig1, "sig7": sig7,
            "seg_fwd": arr[reb + H] / arr[reb] - 1.0, "sigma_t": sigma[reb],
            "vol_size": np.clip(sigma_star_dev / np.where(sigma[reb] > 0, sigma[reb], np.nan), 0.25, 1.5),
            "mom_strength": np.abs(np.log(arr[reb] / arr[reb - L168])) / (sigma[reb] * np.sqrt(L168)),
            "trend_r6": sig1 * np.log(arr[reb] / arr[reb - H]) / (sigma[reb] * np.sqrt(H)),
            "flip_age": np.log1p(flip),
        }))
    df = pd.concat(rows, ignore_index=True)
    panel = pd.DataFrame(sig_series).sort_index().ffill()
    aligned = panel.reindex(df.ts.unique()).ffill()
    breadth = []
    for sym, t, s1 in zip(df.sym, df.ts, df.sig1):
        others = aligned.loc[t].drop(labels=[sym]).dropna()
        breadth.append(float((others == s1).mean()) if len(others) else np.nan)
    df["breadth"] = breadth
    df = df.dropna(subset=["sigma_t", "mom_strength", "trend_r6", "breadth", "vol_size"])
    return df.reset_index(drop=True), dropped


# ── 向量化會計（與 wg2 arm_net 逐列相同，T0 斷言）──────────────────────────────────

class Book:
    """固定 (sym, ts) 列序的快速重算：pos = base × keep，Δpos 取同標的前一列。

    籃子按對齊日（決策 ts 的 UTC 日曆日，同 ForwardLedger `daily_basket`）平均；單相位網格上
    一日一個 ts，與按 ts 平均相同。`basket_ts` 是按 ts 平均（已發表的 pooled 口徑，T0 用）。
    """

    def __init__(self, d: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp):
        d = d.sort_values(["sym", "ts"]).reset_index(drop=True)
        self.d = d
        self.base_nokeep = np.where(d.sig1 == d.sig7, d.sig1, 0.0) * d.vol_size.to_numpy()
        first = (d.sym != d.sym.shift(1)).to_numpy()
        self.prev = np.where(first, -1, np.arange(len(d)) - 1)
        self.fwd = d.seg_fwd.to_numpy()
        win = ((d.ts >= lo) & (d.ts < hi)).to_numpy()
        self.win = win
        self.days, self.day_idx = np.unique(d.ts[win].dt.floor("D").to_numpy(), return_inverse=True)
        self.cnt = np.bincount(self.day_idx)
        self.tss, self.ts_idx = np.unique(d.ts[win].to_numpy(), return_inverse=True)

    def pos(self, keep: np.ndarray) -> np.ndarray:
        return self.base_nokeep * np.nan_to_num(keep, nan=1.0)

    def net(self, pos: np.ndarray) -> np.ndarray:
        pp = np.where(self.prev >= 0, pos[np.maximum(self.prev, 0)], 0.0)
        return (pos * self.fwd - np.abs(pos - pp) * MAKER)[self.win]

    def basket(self, pos: np.ndarray) -> np.ndarray:
        return np.bincount(self.day_idx, weights=self.net(pos)) / self.cnt

    def basket_ts(self, pos: np.ndarray) -> np.ndarray:
        return np.bincount(self.ts_idx, weights=self.net(pos)) / np.bincount(self.ts_idx)


def pooled_reading(d: pd.DataFrame, lo, hi) -> dict:
    """原網格（3 相位 pooled）讀數，經 wg2 arm_net 本尊。"""
    out = {}
    m = (d.ts >= lo) & (d.ts < hi)
    for name, kp in (("keep", True), ("nokeep", False)):
        net, pos = wg2_run.arm_net(d, True, True, kp)
        dd = d.assign(net=net, pos=pos)[m]
        out[name] = sharpe(dd.groupby("ts").net.mean())
        out[f"expo_{name}"] = float((dd.pos != 0).mean())
        out["n_seg"] = int(dd.ts.nunique())
    return out


def roll_sharpe(x: np.ndarray, n: int) -> np.ndarray:
    s = pd.Series(x)
    return (s.rolling(n).mean() / s.rolling(n).std(ddof=1) * np.sqrt(365.0)).to_numpy()[n - 1:]


def grid_round(val: float, se: float, down: bool) -> tuple[float, float]:
    g = next((g for g in GRIDS if g >= 2 * se), GRIDS[-1])
    q = np.floor(val / g) * g if down else np.ceil(val / g) * g
    return float(np.round(q, 4)), g


def keep_matches_index_grid(sp: pd.DataFrame, dk: pd.DataFrame, lo, hi) -> bool:
    """T0-grid（anchor §1）：錨點網格上套模型的 keep ≡ 原索引網格 fit_keep 的 keep，逐格、含格集合。"""
    cols = ["sym", "ts", "keep"]
    a = sp.loc[(sp.ts >= lo) & (sp.ts < hi), cols].sort_values(["sym", "ts"]).reset_index(drop=True)
    b = dk.loc[(dk.ts >= lo) & (dk.ts < hi), cols].sort_values(["sym", "ts"]).reset_index(drop=True)
    return (len(a) == len(b) and a[["sym", "ts"]].equals(b[["sym", "ts"]])
            and np.array_equal(a.keep.fillna(-1).to_numpy(), b.keep.fillna(-1).to_numpy()))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", choices=["single", "anchor"], default="single")
    grid = ap.parse_args().grid
    sfx = "" if grid == "single" else "_anchor"
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tsv = []

    # ── T0：原網格恆等式 ────────────────────────────────────────────────────────
    seg_dev = wg2_run.build_segments()
    dk, models_dev = fit_models(seg_dev, DEV_FOLDS)
    ref = wg2_run.fit_keep(seg_dev)
    assert np.array_equal(dk.keep.fillna(-1).to_numpy(), ref.keep.fillna(-1).to_numpy()), "fit_models ≠ wg2 fit_keep"
    pr = pooled_reading(dk, META_START, DEV_END)
    t0_dev = (round(pr["keep"], 3) == PUB_WG2["8_full"] and round(pr["nokeep"], 3) == PUB_WG2["5_ov+agree"])
    print(f"[T0 dev 原網格] keep {pr['keep']:.4f} (pub 1.53) nokeep {pr['nokeep']:.4f} (pub 1.463) "
          f"Δ {pr['keep'] - pr['nokeep']:+.4f} expo {pr['expo_keep']:.3f} n_seg {pr['n_seg']} → {'PASS' if t0_dev else 'FAIL'}")
    if not t0_dev:
        raise SystemExit("T0 恆等式不過：停手，不出任何門檻（design §2）")

    # ── 1. 單相位 dev 讀數 ─────────────────────────────────────────────────────
    sp_raw, dropped = build_single_phase(DEV_END, grid)
    sp = apply_models(sp_raw, models_dev)
    bk = Book(sp, META_START, DEV_END)
    # 斷言：Book 的會計 ≡ wg2 arm_net（按 ts 平均）；單相位網格上按日 ≡ 按 ts
    for kp in (True, False):
        net, _ = wg2_run.arm_net(bk.d, True, True, kp)
        ref_b = bk.d.assign(net=net)[bk.win].groupby("ts").net.mean().to_numpy()
        pos_k = bk.pos(bk.d.keep.to_numpy() if kp else np.ones(len(bk.d)))
        assert np.allclose(ref_b, bk.basket_ts(pos_k), atol=1e-15), "Book ≠ arm_net"
        if grid == "single":
            assert np.array_equal(bk.basket(pos_k), bk.basket_ts(pos_k)), "單相位：按日 ≠ 按 ts"
    if grid == "anchor":
        # T0-grid／T0-pooled（design_w1v2_criteria_anchor.md §3）
        t0_grid = keep_matches_index_grid(sp, dk, META_START, DEV_END)
        s8_ts = sharpe(bk.basket_ts(bk.pos(bk.d.keep.to_numpy())))
        s5_ts = sharpe(bk.basket_ts(bk.pos(np.ones(len(bk.d)))))
        t0_pool = round(s8_ts, 3) == PUB_WG2["8_full"] and round(s5_ts, 3) == PUB_WG2["5_ov+agree"]
        print(f"[T0 anchor dev] grid keep≡index-grid {t0_grid} | 按 ts：keep {s8_ts:.4f} nokeep {s5_ts:.4f} "
              f"Δ {s8_ts - s5_ts:+.4f} (pub +0.067) → {'PASS' if t0_grid and t0_pool else 'FAIL'}")
        if not (t0_grid and t0_pool):
            raise SystemExit("anchor T0 不過：停手，不出任何門檻（anchor §3）")
        tsv += [
            {"block": "T0_anchor", "item": "keep_equals_index_grid", "n": int(bk.win.sum()), "value": int(t0_grid), "note": "anchor §3.1"},
            {"block": "T0_anchor", "item": "per_ts_keep_sharpe", "n": len(bk.tss), "value": round(s8_ts, 4), "note": "pub 1.53"},
            {"block": "T0_anchor", "item": "per_ts_nokeep_sharpe", "n": len(bk.tss), "value": round(s5_ts, 4), "note": "pub 1.463"},
            {"block": "T0_anchor", "item": "per_ts_delta", "n": len(bk.tss), "value": round(s8_ts - s5_ts, 4), "note": "pub +0.067"},
        ]
    keep_real = bk.d.keep.to_numpy()
    pos8, pos5 = bk.pos(keep_real), bk.pos(np.ones(len(bk.d)))
    b8, b5 = bk.basket(pos8), bk.basket(pos5)
    s8, s5 = sharpe(b8), sharpe(b5)
    delta_dev = s8 - s5
    D = len(bk.days)
    # 單相位網格上 9 檔的日期軸（design §3 的 assert）
    sub = bk.d[bk.win]
    per_sym_days = sub.groupby("sym").ts.nunique()
    axis_same = bool((per_sym_days == D).all() and len(per_sym_days) == len(UNIVERSE9)
                     and (bk.cnt == len(UNIVERSE9)).all())
    step_ok = bool((np.diff(bk.days).astype("timedelta64[h]").astype(int) == 24).all())
    print(f"[1 {grid} dev] D={D} 日 axis_same={axis_same} 連續日={step_ok} 丟棄 {dropped}")
    assert axis_same, f"9 檔日期軸不一致：{per_sym_days.to_dict()}"
    nz8 = (pos8 != 0)[bk.win]
    nz5 = (pos5 != 0)[bk.win]
    expo_d = np.bincount(bk.day_idx, weights=nz8) / bk.cnt
    expo5_d = np.bincount(bk.day_idx, weights=nz5) / bk.cnt
    m_dev = float(np.median(expo_d))
    keep_rate_full = float(nz8.sum() / nz5.sum())
    print(f"  keep S={s8:.4f} nokeep S={s5:.4f} Δ_dev={delta_dev:+.4f} | pooled Δ {pr['keep'] - pr['nokeep']:+.4f}")
    print(f"  m_dev={m_dev:.4f} (pooled expo 0.546) mean expo {nz8.mean():.4f} keep_rate={keep_rate_full:.4f}")
    tsv += [
        {"block": "T0", "item": "pooled_keep_sharpe", "n": pr["n_seg"], "value": round(pr["keep"], 4), "note": "pub 1.53"},
        {"block": "T0", "item": "pooled_nokeep_sharpe", "n": pr["n_seg"], "value": round(pr["nokeep"], 4), "note": "pub 1.463"},
        {"block": "T0", "item": "pooled_delta", "n": pr["n_seg"], "value": round(pr["keep"] - pr["nokeep"], 4), "note": "pub +0.067"},
        {"block": "T0", "item": "pooled_expo_keep", "n": pr["n_seg"], "value": round(pr["expo_keep"], 4), "note": "pub 0.546"},
        {"block": "dev1p", "item": "keep_sharpe", "n": D, "value": round(s8, 4), "note": ""},
        {"block": "dev1p", "item": "nokeep_sharpe", "n": D, "value": round(s5, 4), "note": ""},
        {"block": "dev1p", "item": "delta_dev", "n": D, "value": round(delta_dev, 4), "note": "S_pub of §4"},
        {"block": "dev1p", "item": "m_dev", "n": D, "value": round(m_dev, 4), "note": "median daily exposure"},
        {"block": "dev1p", "item": "expo_mean_keep", "n": D, "value": round(float(nz8.mean()), 4), "note": ""},
        {"block": "dev1p", "item": "expo_mean_nokeep", "n": D, "value": round(float(nz5.mean()), 4), "note": ""},
        {"block": "dev1p", "item": "keep_rate_full", "n": D, "value": round(keep_rate_full, 4), "note": ""},
        {"block": "dev1p", "item": "dropped_lookback_gap", "n": D, "value": dropped["lookback_gap"], "note": "all years"},
        {"block": "dev1p", "item": "dropped_fwd_gap", "n": D, "value": dropped["fwd_gap"], "note": "all years"},
        {"block": "dev1p", "item": "nonoverlap_548", "n": 548, "value": D // 548, "note": ""},
    ]
    for yr in range(2021, 2025):
        m = pd.DatetimeIndex(bk.days).year == yr
        tsv.append({"block": "dev1p_yearly", "item": f"delta_{yr}", "n": int(m.sum()),
                    "value": round(sharpe(b8[m]) - sharpe(b5[m]), 4),
                    "note": f"keep {sharpe(b8[m]):.3f} nokeep {sharpe(b5[m]):.3f}"})

    # ── 2. C1：視窗化 permuted-keep null（共用 offset 的 circular shift）──────────
    sym_codes = {s: i for i, s in enumerate(UNIVERSE9)}
    wrow = np.flatnonzero(bk.win)
    r_sym = bk.d.sym.map(sym_codes).to_numpy()[wrow]
    r_day = bk.day_idx
    K = np.full((D, len(UNIVERSE9)), np.nan)
    K[r_day, r_sym] = keep_real[wrow]
    # 已知偏差（HH-705 實測，不改凍結的 null）：sig1==0 的格 keep 為 NaN（dev 窗 12951 格中 10 格），
    # 位移後若落到有部位的格，Book.pos 的 nan_to_num 把它當 keep=1。每抽平均 6.6 格（max 10）／
    # 有部位 8551 格 = 0.078%；真 keep 率 0.81，null 臂 keep 率偏高約 0.015 個百分點
    null_w = {n: [] for n in N_C1}
    offs = rng.integers(MARGIN, D - MARGIN + 1, size=N_NULL)
    rs5 = {n: roll_sharpe(b5, n) for n in N_C1}
    for off in offs:
        K2 = np.roll(K, int(off), axis=0)
        kk = keep_real.copy()
        kk[wrow] = K2[r_day, r_sym]
        bn = bk.basket(bk.pos(kk))
        for n in N_C1:
            null_w[n].append(roll_sharpe(bn, n) - rs5[n])
    print(f"[2 C1] offsets: {len(np.unique(offs))} distinct of {D - 2 * MARGIN + 1}")
    c1 = []
    for n in N_C1:
        arr = np.stack(null_w[n])                       # (N_NULL, W)
        pooled = arr.ravel()
        q05, q50, q95 = np.quantile(pooled, [0.05, 0.5, 0.95])
        t_n = delta_dev * np.sqrt(n / 365.0)
        branch = "p95" if t_n >= T_CRIT else "p05"
        qv = q95 if branch == "p95" else q05
        boots = np.empty(N_BOOT)
        for b in range(N_BOOT):
            pick = rng.integers(0, N_NULL, size=N_NULL)
            boots[b] = np.quantile(arr[pick].ravel(), 0.95 if branch == "p95" else 0.05)
        se = float(boots.std(ddof=1))
        thr, g = grid_round(qv, se, down=True)
        real_w = roll_sharpe(b8, n) - rs5[n]
        # 對交付值 T1(n)（=thr，向下取格，thr ≤ qv）算；HH-705 前是對未捨入的 qv，
        # 而 {real_w < thr} ⊆ {real_w < qv}，當時對 qv 已是 0%，本次讀數不變
        fail_rate = float((real_w < thr).mean())
        # 不重疊視窗（dev 起點切）
        non = [float(real_w[i * n]) for i in range(D // n)]
        c1.append({"n": n, "t_n": round(t_n, 3), "branch": branch, "null_p05": round(q05, 4),
                   "null_med": round(q50, 4), "null_p95": round(q95, 4), "q_se": round(se, 4),
                   "grid": g, "T1": thr, "windows_per_draw": arr.shape[1],
                   "dev_real_med": round(float(np.median(real_w)), 4),
                   "dev_fail_rate": round(fail_rate, 3),
                   "dev_nonoverlap": ";".join(f"{v:+.3f}" for v in non)})
    c1 = pd.DataFrame(c1)
    print(c1.to_string(index=False))

    # ── 3. C2：曝險帶寬 ────────────────────────────────────────────────────────
    cells = pd.Series(bk.cnt.astype(float))
    nz8_d = pd.Series(np.bincount(r_day, weights=nz8))
    nz5_d = pd.Series(np.bincount(r_day, weights=nz5))
    c2 = []
    for n in N_C2:
        ew = (nz8_d.rolling(n).sum() / cells.rolling(n).sum()).to_numpy()[n - 1:]
        kr = (nz8_d.rolling(n).sum() / nz5_d.rolling(n).sum()).to_numpy()[n - 1:]
        dev_abs = np.abs(ew - m_dev)
        t2 = float(np.quantile(dev_abs, 0.95))
        c2.append({"n": n, "windows": len(ew), "expo_med": round(float(np.median(ew)), 4),
                   "expo_p05": round(float(np.quantile(ew, 0.05)), 4),
                   "expo_p95": round(float(np.quantile(ew, 0.95)), 4),
                   "absdev_p95": round(t2, 4), "T2": float(np.ceil(t2 / 0.01) * 0.01).__round__(2),
                   "keep_rate_med": round(float(np.median(kr)), 4),
                   "keep_rate_p05": round(float(np.quantile(kr, 0.05)), 4),
                   "keep_rate_p95": round(float(np.quantile(kr, 0.95)), 4)})
    c2 = pd.DataFrame(c2)
    print("[3 C2]")
    print(c2.to_string(index=False))

    # ── 選做：凍結窗單相位對照（不進門檻）───────────────────────────────────────
    seg_full = wf1_run.build_segments_full()
    dfz, models_fz = fit_models(seg_full, wf1_run.KEEP_FOLDS)
    ref_fz = wf1_run.fit_keep_frozen(seg_full)
    assert np.array_equal(dfz.keep.fillna(-1).to_numpy(), ref_fz.keep.fillna(-1).to_numpy())
    END = pd.Timestamp("2100-01-01")
    pz = pooled_reading(dfz, DEV_END, END)
    t0_fz = round(pz["keep"], 3) == PUB_WF1["W1v2_full"] and round(pz["nokeep"], 3) == PUB_WF1["ov+agree_info"]
    spz = apply_models(build_single_phase(None, grid)[0], models_fz)
    bz = Book(spz, DEV_END, END)
    if grid == "anchor":
        t0z_grid = keep_matches_index_grid(spz, dfz, DEV_END, END)
        zs8 = sharpe(bz.basket_ts(bz.pos(bz.d.keep.to_numpy())))
        zs5 = sharpe(bz.basket_ts(bz.pos(np.ones(len(bz.d)))))
        t0z_pool = round(zs8, 3) == PUB_WF1["W1v2_full"] and round(zs5, 3) == PUB_WF1["ov+agree_info"]
        print(f"[T0 anchor frozen] grid keep≡index-grid {t0z_grid} | 按 ts：keep {zs8:.4f} nokeep {zs5:.4f} "
              f"Δ {zs8 - zs5:+.4f} (pub +0.175) → {'PASS' if t0z_grid and t0z_pool else 'FAIL'}")
        if not (t0z_grid and t0z_pool):
            raise SystemExit("anchor T0（凍結窗）不過：停手（anchor §3）")
        tsv += [
            {"block": "T0_anchor", "item": "frozen_keep_equals_index_grid", "n": int(bz.win.sum()), "value": int(t0z_grid), "note": ""},
            {"block": "T0_anchor", "item": "frozen_per_ts_delta", "n": len(bz.tss), "value": round(zs8 - zs5, 4), "note": "pub +0.175"},
        ]
    z8, z5 = bz.basket(bz.pos(bz.d.keep.to_numpy())), bz.basket(bz.pos(np.ones(len(bz.d))))
    nzz = (bz.pos(bz.d.keep.to_numpy()) != 0)[bz.win]
    print(f"[選做 frozen] pooled keep {pz['keep']:.4f} nokeep {pz['nokeep']:.4f} T0={'PASS' if t0_fz else 'FAIL'} | "
          f"單相位 keep {sharpe(z8):.4f} nokeep {sharpe(z5):.4f} Δ {sharpe(z8) - sharpe(z5):+.4f} "
          f"expo {nzz.mean():.4f} n={len(bz.days)}")
    tsv += [
        {"block": "frozen_optional", "item": "pooled_keep", "n": pz["n_seg"], "value": round(pz["keep"], 4),
         "note": f"pub 0.380 T0={'PASS' if t0_fz else 'FAIL'}"},
        {"block": "frozen_optional", "item": "pooled_nokeep", "n": pz["n_seg"], "value": round(pz["nokeep"], 4), "note": "pub 0.205"},
        {"block": "frozen_optional", "item": "1p_keep", "n": len(bz.days), "value": round(sharpe(z8), 4), "note": "not in criteria"},
        {"block": "frozen_optional", "item": "1p_nokeep", "n": len(bz.days), "value": round(sharpe(z5), 4), "note": "not in criteria"},
        {"block": "frozen_optional", "item": "1p_delta", "n": len(bz.days), "value": round(sharpe(z8) - sharpe(z5), 4), "note": "not in criteria"},
        {"block": "frozen_optional", "item": "1p_expo_keep", "n": len(bz.days), "value": round(float(nzz.mean()), 4), "note": "frozen pub 0.53 pooled"},
    ]

    pd.DataFrame(tsv).to_csv(REP / f"wf1_p2_w1v2_criteria{sfx}.tsv", sep="\t", index=False)
    c1.to_csv(REP / f"wf1_p2_w1v2_criteria_c1{sfx}.tsv", sep="\t", index=False)
    c2.to_csv(REP / f"wf1_p2_w1v2_criteria_c2{sfx}.tsv", sep="\t", index=False)
    # 單相位寫決策 ts（HH-702 原檔），錨點網格寫對齊日
    pd.DataFrame({"ts": pd.DatetimeIndex(bk.tss if grid == "single" else bk.days), "keep_net": b8, "nokeep_net": b5,
                  "expo_keep": expo_d, "expo_nokeep": expo5_d}).to_csv(
        REP / f"wf1_p2_w1v2_criteria_dev_daily{sfx}.tsv", sep="\t", index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
