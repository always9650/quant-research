#!/usr/bin/env python
"""補遺 S1 — 盈虧 × 持單長度 按進場點 vol regime 分層（純離線描述統計；零訓練；frozen 不讀）。

spec：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_rule_exit_regime.md §S1（預註冊）。
自問答輪 scratchpad `pnl_vs_runlen.py` 搬入，加 backward-only regime。

母體：
  B) census 8 個 base 臂（可執行口徑）：s6_ta_targets runs，net = v·(S[e]−S[s]) − 14bp、len = e − s。
  A) mfe 三主臂 d1W60（future-defined，認識論對照）：s6b_trigs 全觸發，
     窗 (s, s+60] 內 v·D 極值首現出場：net = max v·D − 14bp、len = 首現格。
regime（backward-only）：15min TF Wilder ATR(20)/Close 之 rolling percentile（8640 bars=90 天，
  min_periods 480）三分位 low/mid/high；進場點 regime = 執行 bar s 前一根已完成 15min bar 的讀數。
窗：F3 train / F3 valid（census + mfe）＋ census pooled valid F1–F4。
輸出：reports/pnl_runlen_regime.tsv / .md

執行（repo root）：uv run python tools/mcts_oracle/pnl_runlen_regime.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.stage6c_cells import recode7  # noqa: E402
from tools.mcts_oracle.s6_ta_scanner import (  # noqa: E402
    load_ohlc_aligned, tf_resample, wilder_atr, DEV_END)

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
COST_RT = 2 * COST_PER_SIDE_TAKER          # 14 bp
W_MFE = 60
TF_MIN = 15
PCT_WINDOW = 8640                          # 90 天 × 96 根 15min
PCT_MINP = 480
REGIMES = ("low", "mid", "high")
BASE = ["A_donch_N20_15min", "A_donch_N55_15min", "A_kline_engulf_15min",
        "A_kline_hammer_15min", "A_kline_invham_15min", "A_zz_kz3_15min",
        "A_sr_breakout_1h", "A_sr_bounce_4h"]
MFE = ["donch_mfe_n3_c40", "zz_mfe_n3_c40", "engulf_mfe_n3_c40"]


# ── regime ───────────────────────────────────────────────────────────────────

def vol_regime_15min(ts: np.ndarray):
    """回傳 (cidx, regime_tf)：每根 15min bar 的最後 1min index 與 regime 碼
    （0 low / 1 mid / 2 high / −1 warmup）。純 backward。"""
    o, h, l, c = load_ohlc_aligned(ts, np.full(len(ts), np.nan))
    O, H, L, C, cidx = tf_resample(ts, o, h, l, c, TF_MIN)
    atr = wilder_atr(H, L, C)
    x = pd.Series(atr / C)
    pct = x.rolling(PCT_WINDOW, min_periods=PCT_MINP).rank(pct=True).to_numpy()
    reg = np.full(len(C), -1, dtype=np.int8)
    ok = np.isfinite(pct)
    reg[ok & (pct < 1 / 3)] = 0
    reg[ok & (pct >= 1 / 3) & (pct < 2 / 3)] = 1
    reg[ok & (pct >= 2 / 3)] = 2
    return cidx, reg


def entry_regime(s_idx: np.ndarray, cidx: np.ndarray, reg: np.ndarray):
    """進場執行 bar s → 前一根已完成 15min bar（cidx ≤ s−1 之最後一根）的 regime。"""
    j = np.searchsorted(cidx, s_idx - 1, side="right") - 1
    out = np.full(len(s_idx), -1, dtype=np.int8)
    m = j >= 0
    out[m] = reg[j[m]]
    return out


# ── 統計 ─────────────────────────────────────────────────────────────────────

def stats_block(L, net, q75):
    L, net = np.asarray(L, float), np.asarray(net, float)
    n = len(L)
    if n == 0:
        return dict(n=0)
    rho, p = (spearmanr(L, net) if n >= 3 else (np.nan, np.nan))
    tail = L >= q75
    return dict(
        n=int(n),
        win=round(float((net > 0).mean()), 3),
        med_net_bp=round(float(np.median(net)) * 1e4, 1),
        mean_net_bp=round(float(net.mean()) * 1e4, 1),
        med_len=int(np.median(L)),
        rho=round(float(rho), 3) if np.isfinite(rho) else np.nan,
        rho_p=float(f"{p:.2g}") if np.isfinite(p) else np.nan,
        tail_share=round(float(tail.mean()), 3),
        tail_win=round(float((net[tail] > 0).mean()), 3) if tail.any() else np.nan,
        tail_med_net_bp=round(float(np.median(net[tail])) * 1e4, 1) if tail.any() else np.nan,
        tail_mean_net_bp=round(float(net[tail].mean()) * 1e4, 1) if tail.any() else np.nan,
    )


def emit(rows, arm, window, kind, L, net, reg):
    L, net, reg = np.asarray(L), np.asarray(net), np.asarray(reg)
    q75 = float(np.percentile(L, 75)) if len(L) else np.nan
    rows.append(dict(arm=arm, kind=kind, window=window, regime="all",
                     **stats_block(L, net, q75)))
    for code, name in enumerate(REGIMES):
        m = reg == code
        rows.append(dict(arm=arm, kind=kind, window=window, regime=name,
                         **stats_block(L[m], net[m], q75)))
    m = reg < 0
    if m.any():
        rows.append(dict(arm=arm, kind=kind, window=window, regime="na_warmup",
                         **stats_block(L[m], net[m], q75)))


# ── 母體 ─────────────────────────────────────────────────────────────────────

def census_runs(lab_col: np.ndarray, S: np.ndarray):
    _, runs = recode7(lab_col.astype(np.int8))
    s = np.array([a for a, _, _ in runs], dtype=np.int64)
    L = np.array([e - a for a, e, _ in runs], dtype=np.int64)
    net = np.array([v * (S[min(e, len(S) - 1)] - S[a]) - COST_RT
                    for a, e, v in runs])
    return s, L, net


def mfe_runs(trg: pd.DataFrame, col: str, S: np.ndarray):
    g = trg[trg.col == col]
    ss, Ls, nets = [], [], []
    for s, v in zip(g.s.to_numpy(int), g.v.to_numpy(int)):
        hi = min(s + W_MFE, len(S) - 1)
        if hi <= s:
            continue
        D = v * (S[s + 1:hi + 1] - S[s])
        k = int(np.argmax(D))
        ss.append(s)
        Ls.append(k + 1)
        nets.append(float(D[k]) - COST_RT)
    return np.array(ss), np.array(Ls), np.array(nets)


def fold_context(fold: str):
    """train∪valid 連續宇宙上算 regime（避免 valid 起點 warmup 損失），回傳各 split 的
    (ts, S, cidx, reg, offset)。"""
    parts = {}
    ts_all, r_all = [], []
    off = 0
    for split in ("train", "valid"):
        ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
        assert (ts < np.datetime64(DEV_END)).all(), "frozen test touched"
        parts[split] = dict(ts=ts, S=np.concatenate([[0.0], np.cumsum(r)]), off=off)
        ts_all.append(ts)
        off += len(ts)
    ts_cat = np.concatenate(ts_all)
    assert (np.diff(ts_cat).astype("timedelta64[s]").astype(np.int64) > 0).all()
    cidx, reg = vol_regime_15min(ts_cat)
    for split in parts:
        parts[split].update(cidx=cidx, reg=reg)
    return parts


def main():
    t0 = time.time()
    rows = []
    # F3 train / valid：census + mfe
    ctx = fold_context("F3")
    for split in ("train", "valid"):
        c = ctx[split]
        lab = pd.read_parquet(REPO_ROOT / "Datas" / f"s6_ta_targets_F3_{split}.parquet")
        for arm in BASE:
            s, L, net = census_runs(lab[arm].to_numpy(), c["S"])
            reg = entry_regime(s + c["off"], c["cidx"], c["reg"])
            emit(rows, arm, f"F3_{split}", "census_exec", L, net, reg)
        trg = pd.read_parquet(REPO_ROOT / "Datas" / f"s6b_trigs_F3_{split}_d1.parquet")
        for col in MFE:
            s, L, net = mfe_runs(trg, col, c["S"])
            reg = entry_regime(s + c["off"], c["cidx"], c["reg"])
            emit(rows, col, f"F3_{split}", "mfe_future_defined", L, net, reg)
        print(f"[F3/{split}] done ({time.time() - t0:.0f}s)", flush=True)

    # census pooled valid F1–F4
    pooled = {arm: ([], [], []) for arm in BASE}
    for fold in ("F1", "F2", "F3", "F4"):
        ctx = fold_context(fold) if fold != "F3" else ctx
        c = ctx["valid"]
        lab = pd.read_parquet(REPO_ROOT / "Datas" / f"s6_ta_targets_{fold}_valid.parquet")
        for arm in BASE:
            s, L, net = census_runs(lab[arm].to_numpy(), c["S"])
            reg = entry_regime(s + c["off"], c["cidx"], c["reg"])
            pooled[arm][0].append(L)
            pooled[arm][1].append(net)
            pooled[arm][2].append(reg)
        print(f"[{fold}/valid] pooled ({time.time() - t0:.0f}s)", flush=True)
    for arm, (Ls, nets, regs) in pooled.items():
        emit(rows, arm, "pooled_valid_F1-F4", "census_exec",
             np.concatenate(Ls), np.concatenate(nets), np.concatenate(regs))

    df = pd.DataFrame(rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "pnl_runlen_regime.tsv"
    df.to_csv(out, sep="\t", index=False)
    print(f"→ {out} ({len(df)} rows, {time.time() - t0:.0f}s)")
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(df[["arm", "window", "regime", "n", "win", "med_net_bp", "rho",
                  "tail_share", "tail_win", "tail_med_net_bp"]].to_string(index=False))


if __name__ == "__main__":
    main()
