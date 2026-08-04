#!/usr/bin/env python
"""Reward 分佈五臂量測（mcts_oracle 結案後補充實驗）。

規格：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_reward_dist.md（2026-08-03 核准）。

五臂（統一 step_pnl 單利重放引擎，dp_solver 語義）：
  (a) 冠軍 fix_data-002 RL（3 seeds，era-worktree 推論 dump）
  (b) oracle 貪婪路徑（D60 valid parquet best_target 逐 bar）
  (c) aux best（era dump）+ aux final（checkpoint 未落盤，依 L-MO11 重建 always-hold）
  (d) GBM 重跑（HGB、V3+MTF 13 特徵、label=oracle best_target_flat、train fit → valid predict）
  (e) aux best 的 masked policy MSP 過濾（過濾不通過 → hold=維持倉位）

統一會計：exposure = 50 × 0.85 = 42.5；cost_per_leg = 0.0007 × 42.5；
step = sign(target)·exposure·r(τ→τ+1) − legs·cost_per_leg。全臂不建模清算（a fortiori 利於 RL 臂）。
資料段：valid split、D=60；禁 test split。

執行（repo root）：
  uv run python tools/mcts_oracle/reward_dist_replay.py --dump-dir <era dumps dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

SIGNALS_DIR = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/reports"

# ── 統一會計 literals（== dp_solver.solve_dp 預設）────────────────────────────
LEVERAGE = 50.0
POSITION_RATIO = 0.85
COST_PER_SIDE = 0.0007
EXPOSURE = LEVERAGE * POSITION_RATIO          # 42.5
COST_PER_LEG = COST_PER_SIDE * EXPOSURE       # 0.02975 fractional-return / leg

SELL, BUY, HOLD = 0, 1, 2                     # env action ids
MIN_TRADES = 50                               # L-V01 0-trade artifact guard
TAUS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
BINS = [(0.60, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 0.80),
        (0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.0000001)]
BOOT_SEED = 20260803
N_BOOT = 20
BOOT_WIN = 20160                              # 14 天（1MIN bars）

# (d) HGB literals（confidence_gate_probe.py fold_proba 凍結配置）
HGB_KW = dict(max_iter=250, learning_rate=0.1, max_leaf_nodes=63,
              l2_regularization=1.0, early_stopping=True,
              validation_fraction=0.1, random_state=0)

# (d) 特徵 = phase2b joint「V3+MTF (13)」組合（phase2b_phase2c_joint_final.md §3.1）
V3_TOP4 = ["RSI_HLC3_100", "RSI_100", "Regime_Quadrant_100", "BB_Position_100"]
MTF9 = ["MTF_Hurst_100_6h", "MTF_BB_Width_50_12h", "MTF_MS_Range_240_12h",
        "MTF_BB_Width_HLC3_20_1D", "MTF_Skew_State_20_1D", "MTF_MS_Range_1440_1D",
        "MTF_Open_Position_vH100_1D", "MTF_Skew_HLC3_State_100_6h",
        "MTF_Regime_VolHigh_20_1D"]
FEATS_13 = V3_TOP4 + MTF9

V3MTF_NPY = REPO_ROOT / "Datas/BTCUSDT_1min_v3_mtf.npy"
V3MTF_TXT = REPO_ROOT / "Datas/BTCUSDT_1min_v3_mtf.txt"


# ══════════════════════════════════════════════════════════════ 引擎
def replay_targets(targets: np.ndarray, r: np.ndarray) -> dict:
    """統一 step_pnl 單利重放。targets ∈ {-1,0,1} per universe bar；r = r(τ→τ+1)。

    step_t = target_t · EXPOSURE · r_t − legs_t · COST_PER_LEG，
    legs_t = |target_t − target_{t−1}|（target_{-1}=0，起始 FLAT）。
    """
    t = np.asarray(targets, dtype=np.float64)
    prev = np.concatenate([[0.0], t[:-1]])
    legs = np.abs(t - prev)
    step = t * EXPOSURE * r - legs * COST_PER_LEG
    return {"step": step, "legs": legs, "targets": t}


def arm_stats(step: np.ndarray, legs: np.ndarray, dates: np.ndarray,
              hit: np.ndarray | None = None) -> dict:
    n = len(step)
    n_trades = int((legs > 0).sum())
    total_legs = float(legs.sum())
    active = np.abs(step) > 0
    daily = pd.Series(step).groupby(pd.Series(dates)).sum()
    sharpe = (float(daily.mean() / daily.std() * np.sqrt(365))
              if len(daily) > 1 and daily.std() > 0 else np.nan)
    out = {
        "n_bars": n,
        "n_trades": n_trades,
        "total_legs": total_legs,
        "exposure_frac": float((np.abs(np.asarray(legs)) >= 0).mean()) if n else np.nan,
        "active_frac": float(active.mean()) if n else np.nan,
        "mean_bps": float(step.mean() * 1e4) if n else np.nan,
        "median_bps": float(np.median(step) * 1e4) if n else np.nan,
        "cum_return": float(step.sum()) if n else np.nan,
        "sharpe_daily": sharpe,
        "q01_bps": float(np.quantile(step, 0.01) * 1e4) if n else np.nan,
        "q05_bps": float(np.quantile(step, 0.05) * 1e4) if n else np.nan,
        "q95_bps": float(np.quantile(step, 0.95) * 1e4) if n else np.nan,
        "q99_bps": float(np.quantile(step, 0.99) * 1e4) if n else np.nan,
        "below_min_trades_guard": bool(n_trades < MIN_TRADES),
    }
    if hit is not None and len(hit):
        out["hit3"] = float(np.mean(hit))
    return out


def oracle_hit(targets: np.ndarray, bt_by_curr: np.ndarray) -> np.ndarray:
    """3-class 命中率：臂在自身倉位條件下 vs oracle best_target(given pos)。

    bt_by_curr: (N,3) columns [short,flat,long]（-1=無效）。
    """
    t = np.asarray(targets, dtype=np.int64)
    prev = np.concatenate([[0], t[:-1]])                # 決策當下的持倉
    oracle = bt_by_curr[np.arange(len(t)), prev + 1]    # {-1,0,1}→col{0,1,2}
    valid = oracle >= 0
    return (t[valid] + 1) == oracle[valid]


# ══════════════════════════════════════════════════════════════ 資料層
def load_universe():
    """oracle D60 valid parquet → universe（best_target_flat ≥ 0 的頭段連續列）。"""
    df = pd.read_parquet(SIGNALS_DIR / "BTCUSDT_1min_D60_valid.parquet")
    valid = df["best_target_flat"].to_numpy() >= 0
    # oracle 尾端 D 根不可用；確認 valid 是「頭段連續 True」
    last_true = np.flatnonzero(valid).max()
    assert valid[:last_true + 1].all(), "universe 非連續，alignment 需重查"
    u = df.iloc[:last_true + 1].reset_index(drop=True)
    close = u["close"].to_numpy(np.float64)
    r = np.empty(len(u))
    r[:-1] = close[1:] / close[:-1] - 1.0
    r[-1] = 0.0
    ts = pd.to_datetime(u["ts"]).to_numpy()
    dates = pd.to_datetime(u["ts"]).dt.date.to_numpy()
    bt_by_curr = np.stack([u["best_target_short"].to_numpy(),
                           u["best_target_flat"].to_numpy(),
                           u["best_target_long"].to_numpy()], axis=1).astype(np.int64)
    print(f"[universe] {len(u)} bars  {u['ts'].iloc[0]} .. {u['ts'].iloc[-1]}")
    return u, ts, dates, r, bt_by_curr


def oracle_greedy_targets(u: pd.DataFrame) -> np.ndarray:
    """(b)：從 FLAT 起步、依 best_target(curr_pos) 逐 bar 貪婪（oracle_strategy_eval 語義）。"""
    bts = u["best_target_short"].to_numpy(np.int64)
    btf = u["best_target_flat"].to_numpy(np.int64)
    btl = u["best_target_long"].to_numpy(np.int64)
    by_curr = np.stack([bts, btf, btl], axis=1)
    pos = 0
    out = np.empty(len(u), dtype=np.int64)
    for i in range(len(u)):
        tgt = by_curr[i, pos + 1]
        if tgt < 0:
            tgt = pos + 1
        pos = int(tgt) - 1
        out[i] = pos
    return out


def load_dump(path: Path, ts_universe: np.ndarray) -> pd.DataFrame:
    """era dump TSV → 對齊 universe 的 targets（dump 外時段 = FLAT）與 probs。"""
    d = pd.read_csv(path, sep="\t")
    d["ts"] = pd.to_datetime(d["ts"])
    idx = pd.Series(np.arange(len(ts_universe)), index=ts_universe)
    d["u_idx"] = idx.reindex(d["ts"].to_numpy()).to_numpy()
    d = d.dropna(subset=["u_idx"]).copy()
    d["u_idx"] = d["u_idx"].astype(np.int64)
    return d


def dump_to_targets(d: pd.DataFrame, n: int) -> np.ndarray:
    tg = np.zeros(n, dtype=np.int64)
    tg[d["u_idx"].to_numpy()] = np.sign(d["position"].to_numpy()).astype(np.int64)
    return tg


def gated_action_replay(d: pd.DataFrame, n: int, tau: float | None,
                        band: tuple[float, float] | None = None) -> np.ndarray:
    """(e)：masked MSP 過濾的 action-level 重放（single_long 長多語義）。

    過濾不通過 → hold（維持倉位）。band 給定時改為 MSP∈band 才執行（p95–99 帶狀）。
    dump 外時段（頭 80 bars / 早終止之後）→ hold（倉位延續，起始 FLAT）。
    """
    acts = np.full(n, HOLD, dtype=np.int64)
    msp_ok = np.zeros(n, dtype=bool)
    ui = d["u_idx"].to_numpy()
    probs = d[["p_sell", "p_buy", "p_hold"]].to_numpy(np.float64)
    msp = probs.max(axis=1)
    acts[ui] = d["predict_action"].to_numpy(np.int64)
    if band is not None:
        ok = (msp >= band[0]) & (msp < band[1])
    elif tau is not None:
        ok = msp >= tau
    else:
        ok = np.ones(len(d), dtype=bool)
    msp_ok[ui] = ok
    pos = 0
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        a = acts[i] if msp_ok[i] else HOLD
        if a == BUY and pos == 0:
            pos = 1
        elif a == SELL and pos == 1:
            pos = 0
        out[i] = pos
    return out


# ══════════════════════════════════════════════════════════════ (d) GBM
def load_v3mtf_features(cols: list[str]):
    names = V3MTF_TXT.read_text().split()
    col_idx = {c: i for i, c in enumerate(names)}
    missing = [c for c in cols if c not in col_idx]
    assert not missing, f"v3_mtf cache 缺欄位: {missing}"
    arr = np.load(V3MTF_NPY, mmap_mode="r")
    date_i = col_idx["Date"]
    ts = pd.to_datetime(np.asarray(arr[:, date_i], dtype=np.float64), unit="s").to_numpy()
    X = np.asarray(arr[:, [col_idx[c] for c in cols]], dtype=np.float32)
    return ts, X


def fit_predict_gbm(ts_universe: np.ndarray):
    """HGB：train parquet label fit → valid universe predict_proba。回傳 (pred_target, msp, clf)。"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    ts_cache, X = load_v3mtf_features(FEATS_13)
    cache_pos = pd.Series(np.arange(len(ts_cache)), index=ts_cache)

    tr = pd.read_parquet(SIGNALS_DIR / "BTCUSDT_1min_D60_train.parquet")
    tr = tr[tr["best_target_flat"] >= 0]
    tr_idx = cache_pos.reindex(pd.to_datetime(tr["ts"]).to_numpy()).to_numpy()
    ok = np.isfinite(tr_idx)
    tr_rows = tr_idx[ok].astype(np.int64)
    y_tr = tr["best_target_flat"].to_numpy(np.int64)[ok]
    X_tr = X[tr_rows]
    fin = np.isfinite(X_tr).all(axis=1)
    print(f"[gbm] train rows={fin.sum():,}/{len(tr):,}  label dist="
          f"{np.bincount(y_tr[fin], minlength=3) / fin.sum()}")
    clf = HistGradientBoostingClassifier(**HGB_KW)
    clf.fit(X_tr[fin], y_tr[fin])

    va_idx = cache_pos.reindex(ts_universe).to_numpy()
    ok_v = np.isfinite(va_idx)
    assert ok_v.all(), f"valid universe 有 {np.sum(~ok_v)} bars 不在 cache"
    X_va = X[va_idx.astype(np.int64)]
    proba_part = clf.predict_proba(X_va)
    proba = np.zeros((len(X_va), 3))
    for j, c in enumerate(clf.classes_):
        proba[:, int(c)] = proba_part[:, j]
    pred = proba.argmax(axis=1) - 1          # {0,1,2}→{-1,0,1}
    msp = proba.max(axis=1)
    return pred.astype(np.int64), msp, proba


def iid_error_injection(pred_real: np.ndarray, y_true: np.ndarray,
                        seed: int = BOOT_SEED) -> np.ndarray:
    """附註 2：以真實 GBM 的 per-class confusion 生成 iid 錯誤序列（target 域 {-1,0,1}）。"""
    rng = np.random.default_rng(seed)
    out = np.empty(len(y_true), dtype=np.int64)
    for t in (0, 1, 2):
        m = y_true == t
        if not m.sum():
            continue
        sub = pred_real[m] + 1
        p = np.bincount(sub, minlength=3).astype(np.float64)
        p /= p.sum()
        out[m] = rng.choice(3, size=int(m.sum()), p=p) - 1
    return out


# ══════════════════════════════════════════════════════════════ MSP sweep
def msp_bin_rows(name: str, msp: np.ndarray, pred_t: np.ndarray,
                 bt_flat: np.ndarray, r: np.ndarray) -> list[dict]:
    """區間 bin 診斷（非路徑）：bin 內 bars 的預測品質與 gross per-step 分佈。"""
    rows = []
    rows.append({"arm": name, "kind": "bin", "lo": 0.0, "hi": 0.60,
                 "n_bars": int((msp < 0.60).sum()),
                 "mass_frac": float((msp < 0.60).mean())})
    for lo, hi in BINS:
        m = (msp >= lo) & (msp < hi)
        row = {"arm": name, "kind": "bin", "lo": lo, "hi": min(hi, 1.0),
               "n_bars": int(m.sum()), "mass_frac": float(m.mean())}
        if m.sum():
            gross = pred_t[m] * EXPOSURE * r[m]
            row.update(
                hit3=float(np.mean((pred_t[m] + 1) == bt_flat[m])),
                n_nonflat=int((pred_t[m] != 0).sum()),
                gross_mean_bps=float(gross.mean() * 1e4),
                gross_median_bps=float(np.median(gross) * 1e4),
            )
        rows.append(row)
    return rows


def msp_tau_rows(name: str, replay_fn, msp_for_cov: np.ndarray,
                 dates: np.ndarray, r: np.ndarray,
                 bt_by_curr: np.ndarray) -> list[dict]:
    """累積 τ 路徑重放 + p95–99 帶狀截斷。replay_fn(tau=..., band=...) → targets。"""
    rows = []
    for tau in [None] + TAUS:
        tg = replay_fn(tau=tau, band=None)
        rep = replay_targets(tg, r)
        st = arm_stats(rep["step"], rep["legs"], dates,
                       hit=oracle_hit(tg, bt_by_curr))
        st.update(arm=name, kind="tau", tau=(0.0 if tau is None else tau),
                  coverage=float((msp_for_cov >= (tau or 0.0)).mean()))
        rows.append(st)
    p95, p99 = np.quantile(msp_for_cov, [0.95, 0.99])
    tg = replay_fn(tau=None, band=(p95, p99))
    rep = replay_targets(tg, r)
    st = arm_stats(rep["step"], rep["legs"], dates, hit=oracle_hit(tg, bt_by_curr))
    st.update(arm=name, kind="band_p95_99", tau=float(p95),
              coverage=float(((msp_for_cov >= p95) & (msp_for_cov < p99)).mean()))
    rows.append(st)
    return rows


# ══════════════════════════════════════════════════════════════ bootstrap
def bootstrap_rows(step_by_arm: dict[str, np.ndarray], dates: np.ndarray) -> list[dict]:
    n = len(dates)
    rng = np.random.default_rng(BOOT_SEED)
    slots = np.arange(0, n - BOOT_WIN, BOOT_WIN)
    picks = rng.choice(len(slots), size=min(N_BOOT, len(slots)), replace=False)
    rows = []
    for w, si in enumerate(sorted(picks)):
        lo = int(slots[si])
        sl = slice(lo, lo + BOOT_WIN)
        for arm, step in step_by_arm.items():
            s = step[sl]
            rows.append({"window": w, "start": lo, "arm": arm,
                         "mean_bps": float(s.mean() * 1e4),
                         "median_bps": float(np.median(s) * 1e4),
                         "cum_return": float(s.sum()),
                         "q05_bps": float(np.quantile(s, 0.05) * 1e4)})
    return rows


# ══════════════════════════════════════════════════════════════ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", type=Path, required=True,
                    help="era 推論 dump TSV 目錄（dump_fixdata_seed{42,0,123}.tsv, dump_aux_best.tsv）")
    ap.add_argument("--skip-gbm", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    u, ts, dates, r, bt_by_curr = load_universe()
    n = len(u)
    bt_flat = u["best_target_flat"].to_numpy(np.int64)

    summary, msp_rows, step_by_arm = [], [], {}

    def add_arm(name, targets, note=""):
        rep = replay_targets(targets, r)
        st = arm_stats(rep["step"], rep["legs"], dates,
                       hit=oracle_hit(targets, bt_by_curr))
        st.update(arm=name, note=note)
        summary.append(st)
        step_by_arm[name] = rep["step"]
        print(f"[arm {name}] trades={st['n_trades']} mean={st['mean_bps']:.4f}bps "
              f"med={st['median_bps']:.4f} cum={st['cum_return']:.2f} "
              f"sharpe={st['sharpe_daily']:.2f} hit3={st.get('hit3', np.nan):.3f}")
        return rep

    # ── (b) oracle ──
    add_arm("b_oracle", oracle_greedy_targets(u), "greedy best_target from FLAT")

    # ── (a) 冠軍 3 seeds ──
    for seed, tag in [(42, "a_champion_s42"), (0, "a_champion_s0"), (123, "a_champion_s123")]:
        p = args.dump_dir / f"dump_fixdata_seed{seed}.tsv"
        if not p.exists():
            print(f"[warn] missing {p}, skip")
            continue
        d = load_dump(p, ts)
        cov = f"dump {len(d)} bars ({len(d)/n:.1%})"
        add_arm(tag, dump_to_targets(d, n), cov)

    # ── (c) aux best + final ──
    p_aux = args.dump_dir / "dump_aux_best.tsv"
    d_aux = None
    if p_aux.exists():
        d_aux = load_dump(p_aux, ts)
        add_arm("c_aux_best", dump_to_targets(d_aux, n),
                f"dump {len(d_aux)} bars ({len(d_aux)/n:.1%})")
    add_arm("c_aux_final", np.zeros(n, dtype=np.int64),
            "checkpoint 未落盤；L-MO11 末 10 評估點 Trades=0 → always-hold 重建")

    # ── (e) aux best MSP 過濾 ──
    if d_aux is not None:
        msp_aux = d_aux[["p_sell", "p_buy", "p_hold"]].to_numpy(np.float64).max(axis=1)
        pred_t_aux = dump_to_targets(d_aux, n)   # 診斷 bin 用其實際 target 序列的 gross
        # bin 診斷以「該 bar 的預測 action 對應 target 變化」過於路徑化；bin 表僅報質量與命中
        full = np.full(n, np.nan)
        full[d_aux["u_idx"].to_numpy()] = msp_aux
        msp_cov = np.where(np.isfinite(full), full, 0.0)
        msp_rows += msp_bin_rows("e_aux_msp", msp_aux,
                                 pred_t_aux[d_aux["u_idx"].to_numpy()],
                                 bt_flat[d_aux["u_idx"].to_numpy()],
                                 r[d_aux["u_idx"].to_numpy()])
        msp_rows += msp_tau_rows(
            "e_aux_msp",
            lambda tau, band: gated_action_replay(d_aux, n, tau, band),
            msp_cov, dates, r, bt_by_curr)
        rep_e = replay_targets(gated_action_replay(d_aux, n, 0.60), r)
        step_by_arm["e_aux_tau060"] = rep_e["step"]

    # ── (d) GBM ──
    if not args.skip_gbm:
        pred_d, msp_d, proba_d = fit_predict_gbm(ts)
        add_arm("d_gbm_nofilter", pred_d, "HGB argmax, no MSP filter")
        np.savez_compressed(OUT_DIR / "reward_dist_gbm_valid_pred.npz",
                            pred=pred_d, msp=msp_d, proba=proba_d)
        msp_rows += msp_bin_rows("d_gbm_msp", msp_d, pred_d, bt_flat, r)

        def gbm_replay(tau, band):
            if band is not None:
                ok = (msp_d >= band[0]) & (msp_d < band[1])
            elif tau is not None:
                ok = msp_d >= tau
            else:
                ok = np.ones(n, dtype=bool)
            return np.where(ok, pred_d, 0)   # 過濾不通過 → FLAT（confidence_gate_probe 先例）

        msp_rows += msp_tau_rows("d_gbm_msp", gbm_replay, msp_d, dates, r, bt_by_curr)
        step_by_arm["d_gbm_tau060"] = replay_targets(gbm_replay(0.60, None), r)["step"]

        # 附註 2：iid 錯誤注入
        pred_iid = iid_error_injection(pred_d, bt_flat)
        add_arm("d_gbm_iid_inject", pred_iid,
                "iid per-class confusion-matched synthetic errors")

    # ── 輸出 ──
    pd.DataFrame(summary).to_csv(OUT_DIR / "reward_dist_5arm_summary.tsv",
                                 sep="\t", index=False, float_format="%.6g")
    pd.DataFrame(msp_rows).to_csv(OUT_DIR / "reward_dist_5arm_msp.tsv",
                                  sep="\t", index=False, float_format="%.6g")
    boot = bootstrap_rows(step_by_arm, dates)
    pd.DataFrame(boot).to_csv(OUT_DIR / "reward_dist_5arm_bootstrap.tsv",
                              sep="\t", index=False, float_format="%.6g")
    np.savez_compressed(OUT_DIR / "reward_dist_step_series.npz",
                        dates=dates.astype(str), **step_by_arm)
    print(f"[out] wrote summary/msp/bootstrap TSVs + step npz -> {OUT_DIR}")

    # ── 疊圖直方圖 ──
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        main_arms = [a for a in ["b_oracle", "a_champion_s42", "c_aux_best",
                                 "d_gbm_nofilter", "e_aux_tau060"] if a in step_by_arm]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        bins = np.linspace(-400, 400, 161)
        for a in main_arms:
            s = step_by_arm[a] * 1e4
            axes[0].hist(np.clip(s, -400, 400), bins=bins, histtype="step",
                         density=True, label=a)
        axes[0].set_yscale("log")
        axes[0].set_xlabel("step_pnl (bps, clipped ±400)")
        axes[0].set_title("5-arm step reward distribution (log density)")
        axes[0].legend(fontsize=7)
        for a in main_arms:
            s = step_by_arm[a]
            axes[1].plot(np.cumsum(s), lw=0.8, label=a)
        axes[1].set_xlabel("valid bar")
        axes[1].set_ylabel("cum simple return (fraction)")
        axes[1].set_title("cumulative simple-interest return")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "reward_dist_5arm_hist.png", dpi=130)
        print(f"[out] wrote {OUT_DIR / 'reward_dist_5arm_hist.png'}")
    except Exception as e:  # matplotlib 缺失不阻斷數據產出
        print(f"[warn] plot failed: {e}")


if __name__ == "__main__":
    main()
