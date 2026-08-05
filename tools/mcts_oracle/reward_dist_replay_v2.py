#!/usr/bin/env python
"""Reward 分佈五臂量測 v2：target-state 語義統一重跑。

規格：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_reward_dist_v2_target_state.md。
會計與 universe 照抄 v1（reward_dist_replay.py，統一 step_pnl 單利引擎直接 import 複用）。

v2 臂：
  (b)      oracle 貪婪路徑（沿用 v1 邏輯重算，數字應與 v1 一致 — 確定性）
  (b′-LO)  oracle long-only：D60 有限視野 DP 限 {FLAT,LONG} 重解 + 貪婪（附註臂）
  (a′)     冠軍參數 + single_longShort + target-state env 重訓 3 seeds（dump 重放）
  (c′)     aux λ=0.10 + target-state 重訓 best/final（dump 重放）
  (d)      GBM 沿用 v1 npz（HGB argmax，三態）
  (d′-LO)  GBM long-only：argmax 限 {0,+1}，SHORT 機率併入 FLAT（附註臂）
  (e′)     c′ best masked MSP 過濾 sweep

MSP fallback 統一（v2 主規格）：過濾不通過 → 維持前一 target；
附註加報 FLAT-fallback 版（與 v1 (d) 對照）。τ 0.60 起每 0.05；50 筆 guard 不變。

執行（repo root）：
  uv run python tools/mcts_oracle/reward_dist_replay_v2.py --dump-dir <v2 dumps dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle import reward_dist_replay as v1
from tools.mcts_oracle.reward_dist_replay import (
    EXPOSURE, COST_PER_LEG, MIN_TRADES, TAUS, BOOT_SEED,
    replay_targets, arm_stats, oracle_hit, load_universe,
    oracle_greedy_targets, load_dump, dump_to_targets,
    msp_bin_rows, bootstrap_rows, iid_error_injection,
)

OUT_DIR = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/reports"
SIGNALS_DIR = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/oracle_signals"

SHORT_T, FLAT_T, LONG_T = 0, 1, 2   # dp_solver 編碼
POS_SIGN = np.array([-1.0, 0.0, 1.0])
LEGS = np.abs(np.subtract.outer(POS_SIGN, POS_SIGN))   # (curr, target) legs


# ══════════════════════════════════════════════════════════ (b′-LO) 受限 DP
def solve_dp_restricted(close: np.ndarray, lookahead_D: int,
                        allowed=(FLAT_T, LONG_T)) -> np.ndarray:
    """dp_solver.solve_dp 的 target-受限版（long-only 重解）。

    回傳 best_target[τ, pos]（{0,1,2} 編碼；trim 尾 = -1）。
    與 dp_solver 逐式相同，僅把不允許的 target 候選設為 -inf。
    """
    n = len(close)
    close = np.asarray(close, dtype=np.float64)
    r = np.empty(n)
    r[:-1] = (close[1:] - close[:-1]) / close[:-1]
    r[-1] = 0.0
    tc = LEGS * COST_PER_LEG
    disallowed = [t for t in (SHORT_T, FLAT_T, LONG_T) if t not in allowed]

    V_prev = np.broadcast_to(-LEGS[:, FLAT_T] * COST_PER_LEG, (n, 3)).copy()
    best_final = np.full((n, 3), -1, dtype=np.int8)
    for d in range(1, lookahead_D + 1):
        holding = POS_SIGN[None, :] * EXPOSURE * r[:n - 1, None]
        step = holding[:, None, :] - tc[None, :, :]
        cand = step + V_prev[1:, None, :]
        for t in disallowed:
            cand[:, :, t] = -np.inf
        V_new = np.full((n, 3), -np.inf)
        V_new[:n - 1] = cand.max(axis=2)
        if d == lookahead_D:
            best_final[:n - 1] = cand.argmax(axis=2).astype(np.int8)
        V_prev = V_new
    best_final[n - lookahead_D:] = -1
    return best_final


def greedy_path(best_by_curr: np.ndarray, n: int, start_pos: int = 0) -> np.ndarray:
    """從 FLAT 起步逐 bar 貪婪（同 v1 oracle_greedy_targets 語義）。targets ∈ {-1,0,1}。"""
    pos = start_pos
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        tgt = best_by_curr[i, pos + 1]
        if tgt < 0:
            tgt = pos + 1
        pos = int(tgt) - 1
        out[i] = pos
    return out


# ══════════════════════════════════════════════════════════ gated replay v2
def gated_keep_prev(pred_t: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """統一 fallback 主規格：過濾不通過 → 維持前一（最後一次通過的）target。起始 FLAT。"""
    n = len(pred_t)
    idx = np.where(ok, np.arange(n), -1)
    np.maximum.accumulate(idx, out=idx)
    return np.where(idx >= 0, pred_t[np.clip(idx, 0, None)], 0).astype(np.int64)


def gated_flat_fb(pred_t: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """附註 fallback：過濾不通過 → FLAT（v1 (d) 語義）。"""
    return np.where(ok, pred_t, 0).astype(np.int64)


def msp_tau_rows_v2(name: str, pred_t: np.ndarray, msp: np.ndarray,
                    dates, r, bt_by_curr, fallback: str) -> list[dict]:
    """累積 τ 路徑重放 + p95–99 帶。fallback ∈ {keep_prev, flat}。"""
    fb = gated_keep_prev if fallback == "keep_prev" else gated_flat_fb
    rows = []
    for tau in [None] + TAUS:
        ok = np.ones(len(pred_t), bool) if tau is None else (msp >= tau)
        tg = fb(pred_t, ok)
        rep = replay_targets(tg, r)
        st = arm_stats(rep["step"], rep["legs"], dates, hit=oracle_hit(tg, bt_by_curr))
        st.update(arm=name, kind="tau", tau=(0.0 if tau is None else tau),
                  coverage=float(ok.mean()), fallback=fallback)
        rows.append(st)
    p95, p99 = np.quantile(msp, [0.95, 0.99])
    ok = (msp >= p95) & (msp < p99)
    tg = fb(pred_t, ok)
    rep = replay_targets(tg, r)
    st = arm_stats(rep["step"], rep["legs"], dates, hit=oracle_hit(tg, bt_by_curr))
    st.update(arm=name, kind="band_p95_99", tau=float(p95),
              coverage=float(ok.mean()), fallback=fallback)
    rows.append(st)
    return rows


# ══════════════════════════════════════════════════════════ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", type=Path, required=True,
                    help="v2 dump TSV 目錄（dump_a_s{42,0,123}.tsv, dump_c_best.tsv, dump_c_final.tsv）")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    u, ts, dates, r, bt_by_curr = load_universe()
    n = len(u)
    bt_flat = u["best_target_flat"].to_numpy(np.int64)

    summary, msp_rows, step_by_arm = [], [], {}

    def add_arm(name, targets, note=""):
        rep = replay_targets(targets, r)
        st = arm_stats(rep["step"], rep["legs"], dates, hit=oracle_hit(targets, bt_by_curr))
        st.update(arm=name, note=note)
        summary.append(st)
        step_by_arm[name] = rep["step"]
        print(f"[arm {name}] trades={st['n_trades']} mean={st['mean_bps']:.4f}bps "
              f"med={st['median_bps']:.4f} cum={st['cum_return']:.2f} "
              f"sharpe={st['sharpe_daily']:.2f} hit3={st.get('hit3', np.nan):.3f}")
        return rep

    # ── (b) oracle 三態（v1 邏輯重算；確定性 → 應與 v1 +170.673 一致）──────────
    tg_b = oracle_greedy_targets(u)
    add_arm("b_oracle", tg_b, "greedy best_target from FLAT（同 v1）")
    b_mean = summary[-1]["mean_bps"]
    assert abs(b_mean - 170.673) < 0.5, f"(b) 與 v1 不一致: {b_mean}"

    # ── (b′-LO) oracle long-only（D60 受限 DP 重解 + 貪婪）────────────────────
    # DP 用 valid parquet 全close 序列（含尾端 D 根 lookahead），取前 n 段對齊 universe
    full = pd.read_parquet(SIGNALS_DIR / "BTCUSDT_1min_D60_valid.parquet")
    bt_lo = solve_dp_restricted(full["close"].to_numpy(np.float64), 60)
    add_arm("b_oracle_LO", greedy_path(bt_lo[:n], n),
            "long-only 受限 D60 DP 重解貪婪（附註臂）")

    # ── (a′) 冠軍 target-state 3 seeds ────────────────────────────────────────
    d_a42 = None
    for seed, tag in [(42, "a_ts_s42"), (0, "a_ts_s0"), (123, "a_ts_s123")]:
        p = args.dump_dir / f"dump_a_s{seed}.tsv"
        if not p.exists():
            print(f"[warn] missing {p}, skip")
            continue
        d = load_dump(p, ts)
        if seed == 42:
            d_a42 = d
        add_arm(tag, dump_to_targets(d, n), f"dump {len(d)} bars ({len(d)/n:.1%})")

    # ── (a′) final checkpoints（附註臂，若 dump 存在）────────────────────────
    for seed in (42, 0, 123):
        p = args.dump_dir / f"dump_a_s{seed}_final.tsv"
        if p.exists():
            d = load_dump(p, ts)
            add_arm(f"a_ts_s{seed}_final", dump_to_targets(d, n),
                    f"final checkpoint 附註臂；dump {len(d)} bars ({len(d)/n:.1%})")

    # ── (c′) aux best + final ─────────────────────────────────────────────────
    d_c = None
    for fn, tag in [("dump_c_best.tsv", "c_ts_best"), ("dump_c_final.tsv", "c_ts_final")]:
        p = args.dump_dir / fn
        if not p.exists():
            print(f"[warn] missing {p}, skip")
            continue
        d = load_dump(p, ts)
        if tag == "c_ts_best":
            d_c = d
        add_arm(tag, dump_to_targets(d, n), f"dump {len(d)} bars ({len(d)/n:.1%})")

    # ── (d) GBM 沿用 v1 npz ───────────────────────────────────────────────────
    npz = np.load(OUT_DIR / "reward_dist_gbm_valid_pred.npz")
    pred_d, msp_d, proba_d = npz["pred"], npz["msp"], npz["proba"]
    assert len(pred_d) == n, f"npz 長度 {len(pred_d)} != universe {n}"
    add_arm("d_gbm_nofilter", pred_d.astype(np.int64), "沿用 v1 npz（HGB argmax 三態）")

    # ── (d′-LO) GBM long-only：SHORT 機率併入 FLAT，argmax 限 {0,+1} ─────────
    p_flat_lo = proba_d[:, 0] + proba_d[:, 1]     # cols [short, flat, long]
    pred_d_lo = np.where(proba_d[:, 2] > p_flat_lo, 1, 0).astype(np.int64)
    add_arm("d_gbm_LO", pred_d_lo, "SHORT 機率併入 FLAT 後 argmax（附註臂）")

    # ── (d) MSP sweep v2：keep-prev 主規格 + FLAT-fallback 附註 ───────────────
    msp_rows.extend(msp_bin_rows("d_gbm_msp", msp_d, pred_d, bt_flat, r))
    msp_rows.extend(msp_tau_rows_v2("d_gbm_msp", pred_d, msp_d, dates, r,
                                    bt_by_curr, "keep_prev"))
    msp_rows.extend(msp_tau_rows_v2("d_gbm_msp_flatfb", pred_d, msp_d, dates, r,
                                    bt_by_curr, "flat"))
    step_by_arm["d_gbm_tau060"] = replay_targets(
        gated_keep_prev(pred_d, msp_d >= 0.60), r)["step"]

    # ── (e′) c′ best masked MSP sweep ─────────────────────────────────────────
    if d_c is not None:
        ui = d_c["u_idx"].to_numpy()
        probs = d_c[["p_short", "p_flat", "p_long"]].to_numpy(np.float64)
        msp_cov = np.zeros(n)
        msp_cov[ui] = probs.max(axis=1)
        pred_e = np.zeros(n, dtype=np.int64)              # dump 外 = FLAT 意圖
        pred_e[ui] = d_c["predict_action"].to_numpy(np.int64) - 1
        # dump 覆蓋外（破產後）ok 恆 False → keep-prev 會維持最後 target；
        # 但破產後真實不可交易 → 覆蓋外 pred 設 FLAT 且 msp=0（τ≥0.60 自然排除）
        msp_rows.extend(msp_bin_rows("e_c_msp", probs.max(axis=1),
                                     pred_e[ui], bt_flat[ui], r[ui]))
        msp_rows.extend(msp_tau_rows_v2("e_c_msp", pred_e, msp_cov, dates, r,
                                        bt_by_curr, "keep_prev"))
        msp_rows.extend(msp_tau_rows_v2("e_c_msp_flatfb", pred_e, msp_cov, dates, r,
                                        bt_by_curr, "flat"))
        step_by_arm["e_c_tau060"] = replay_targets(
            gated_keep_prev(pred_e, msp_cov >= 0.60), r)["step"]

    # ── 附註：a′ s42 iid 錯誤注入（有交易時）─────────────────────────────────
    if d_a42 is not None:
        tg_a42 = dump_to_targets(d_a42, n)
        n_tr = int((np.abs(np.diff(np.concatenate([[0], tg_a42]))) > 0).sum())
        if n_tr >= MIN_TRADES:
            pred_iid = iid_error_injection(tg_a42, bt_flat)
            add_arm("a_ts_s42_iid_inject", pred_iid,
                    "iid per-class confusion-matched synthetic errors")
        else:
            print(f"[note] a′ s42 trades={n_tr} < {MIN_TRADES} guard，iid 注入略過")

    # ── 輸出 ──────────────────────────────────────────────────────────────────
    pd.DataFrame(summary).to_csv(OUT_DIR / "reward_dist_5arm_v2_summary.tsv",
                                 sep="\t", index=False, float_format="%.6g")
    pd.DataFrame(msp_rows).to_csv(OUT_DIR / "reward_dist_5arm_v2_msp.tsv",
                                  sep="\t", index=False, float_format="%.6g")
    boot = bootstrap_rows(step_by_arm, dates)
    pd.DataFrame(boot).to_csv(OUT_DIR / "reward_dist_5arm_v2_bootstrap.tsv",
                              sep="\t", index=False, float_format="%.6g")
    np.savez_compressed(OUT_DIR / "reward_dist_v2_step_series.npz",
                        dates=dates.astype(str), **step_by_arm)
    print(f"[out] wrote v2 summary/msp/bootstrap TSVs + step npz -> {OUT_DIR}")

    # ── 疊圖 ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        main_arms = [a for a in ["b_oracle", "b_oracle_LO", "a_ts_s42", "c_ts_best",
                                 "d_gbm_nofilter", "d_gbm_LO", "e_c_tau060"]
                     if a in step_by_arm]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        bins = np.linspace(-400, 400, 161)
        for a in main_arms:
            s = step_by_arm[a] * 1e4
            axes[0].hist(np.clip(s, -400, 400), bins=bins, histtype="step",
                         density=True, label=a)
        axes[0].set_yscale("log")
        axes[0].set_xlabel("step_pnl (bps, clipped ±400)")
        axes[0].set_title("v2 arm step reward distribution (log density)")
        axes[0].legend(fontsize=7)
        for a in main_arms:
            axes[1].plot(np.cumsum(step_by_arm[a]), lw=0.8, label=a)
        axes[1].set_xlabel("valid bar")
        axes[1].set_ylabel("cum simple return (fraction)")
        axes[1].set_title("cumulative simple-interest return")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "reward_dist_5arm_v2_hist.png", dpi=130)
        print(f"[out] wrote {OUT_DIR / 'reward_dist_5arm_v2_hist.png'}")
    except Exception as e:
        print(f"[warn] plot failed: {e}")


if __name__ == "__main__":
    main()
