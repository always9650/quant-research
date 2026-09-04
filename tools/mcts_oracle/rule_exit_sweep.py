#!/usr/bin/env python
"""§A — 規則出場參數 replay sweep（零訓練；frozen 不讀；進場規則不動）。

spec：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_rule_exit_regime.md §0/§A（預註冊）。

格點（凍結）：
  donch N20/N55 @15min：對向半通道視窗 M ∈ {N//4, N//2, N, 2N}（base N//2）
  zz @15min（聯合，kz 同定進出場）：kz ∈ {2,3,4,6}（base 3）
  zz @15min（純出場 overlay，進場 kz=3）：kz_exit ∈ {1,1.5,2}
  kline hammer/engulf/invham @15min：exit_bars ∈ {4,8,20,40} TF bars = W_exit {60,120,300,600}（base 300）
  sr_breakout @1h / sr_bounce @4h：exit_bars ∈ {10,20,40,80}（base 20）
會計：replay_1x 1× 單利，雙報 taker 7bp/leg 與 maker 3.5bp/leg；fold F1–F4 × train/valid。
儀器自檢：base 參數 targets 與 Datas/s6_ta_targets_{fold}_{split}.parquet 逐 bar 相等。
輸出：reports/rule_exit_sweep.tsv（逐列）＋ rule_exit_sweep_summary.tsv（pooled valid）。

執行（repo root）：uv run python tools/mcts_oracle/rule_exit_sweep.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_constrained_dp import replay_1x, segments  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import (  # noqa: E402
    SIGNALS_DIR, COST_PER_SIDE_TAKER, COST_PER_SIDE_MAKER)
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s6_ta_scanner import (  # noqa: E402
    BASE_PARAMS, TF_MIN, WARMUP_TF, DEV_END, load_ohlc_aligned, tf_resample,
    wilder_atr, kline_event_dirs, pos_from_events, scan_sr, scan_donch, scan_zz,
    expand_to_1min)

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
FOLDS = ("F1", "F2", "F3", "F4")
SPLITS = ("train", "valid")
COSTS = {"taker": COST_PER_SIDE_TAKER, "maker": COST_PER_SIDE_MAKER}


# ── 出場參數化（base 下與 s6_ta_scanner 原函式逐 bar 相等）────────────────────

def scan_donch_m(H, L, C, N: int, M: int, warm: int = WARMUP_TF):
    """scan_donch 逐字，唯出場半通道視窗 M 取代 N//2。"""
    hh = pd.Series(H).shift(1).rolling(N).max().to_numpy()
    ll = pd.Series(L).shift(1).rolling(N).min().to_numpy()
    hh2 = pd.Series(H).shift(1).rolling(M).max().to_numpy()
    ll2 = pd.Series(L).shift(1).rolling(M).min().to_numpy()
    n = len(C)
    pos = np.zeros(n, dtype=np.int8)
    p = 0
    for k in range(max(warm, N + 1), n):
        if C[k] > hh[k]:
            p = 1
        elif C[k] < ll[k]:
            p = -1
        elif p == 1 and C[k] < ll2[k]:
            p = 0
        elif p == -1 and C[k] > hh2[k]:
            p = 0
        pos[k] = p
    return pos


def scan_zz_exit(C, atr, kz: float, kz_exit: float | None, warm: int = WARMUP_TF):
    """scan_zz 狀態機逐字；kz_exit 非 None 時加純出場 overlay：
    持倉中自 run 起算 running extremum 回撤 ≥ kz_exit×ATR → 0（進場/翻倉仍由 kz 反轉確認）。"""
    n = len(C)
    pos = np.zeros(n, dtype=np.int8)
    dirn = 0
    hi, lo = -np.inf, np.inf
    p = 0
    run_ext = np.nan
    for k in range(n):
        a = atr[k]
        if not np.isfinite(a):
            pos[k] = p
            continue
        c = C[k]
        if c > hi:
            hi = c
        if c < lo:
            lo = c
        thr = kz * a
        if dirn >= 0 and hi - c >= thr:
            dirn = -1
            lo = c
            if k >= warm:
                p = -1
                run_ext = c
        elif dirn <= 0 and c - lo >= thr:
            dirn = 1
            hi = c
            if k >= warm:
                p = 1
                run_ext = c
        elif kz_exit is not None and p != 0:
            if p == 1:
                run_ext = max(run_ext, c)
                if run_ext - c >= kz_exit * a:
                    p = 0
            else:
                run_ext = min(run_ext, c)
                if c - run_ext >= kz_exit * a:
                    p = 0
        pos[k] = p
    return pos


# ── 格點 ─────────────────────────────────────────────────────────────────────

def build_grid():
    g = []
    for N in (20, 55):
        for lab, M in (("N/4", N // 4), ("N/2", N // 2), ("N", N), ("2N", 2 * N)):
            g.append(dict(config=f"donch_N{N}_M{lab}", family="donch",
                          base_arm=f"A_donch_N{N}_15min", tf="15min",
                          param="M", value=M, label=lab, is_base=(M == N // 2),
                          N=N))
    for kz in (2.0, 3.0, 4.0, 6.0):
        g.append(dict(config=f"zz_kz{kz:g}_joint", family="zz_joint",
                      base_arm="A_zz_kz3_15min", tf="15min", param="kz",
                      value=kz, label=f"{kz:g}", is_base=(kz == 3.0)))
    for kx in (1.0, 1.5, 2.0):
        g.append(dict(config=f"zz_kz3_exit{kx:g}", family="zz_exit_overlay",
                      base_arm="A_zz_kz3_15min", tf="15min", param="kz_exit",
                      value=kx, label=f"{kx:g}", is_base=False))
    for fam in ("hammer", "engulf", "invham"):
        for eb in (4, 8, 20, 40):
            g.append(dict(config=f"kline_{fam}_W{eb * 15}", family="kline",
                          base_arm=f"A_kline_{fam}_15min", tf="15min",
                          param="W_exit_1min", value=eb * 15, label=str(eb * 15),
                          is_base=(eb == 20), variant=fam, exit_bars=eb))
    for mode, tf in (("breakout", "1h"), ("bounce", "4h")):
        for eb in (10, 20, 40, 80):
            g.append(dict(config=f"sr_{mode}_{tf}_eb{eb}", family="sr",
                          base_arm=f"A_sr_{mode}_{tf}", tf=tf, param="exit_bars",
                          value=eb, label=str(eb), is_base=(eb == 20),
                          variant=mode, exit_bars=eb))
    return g


def scan_config(cfg, O, H, L, C, atr):
    fam = cfg["family"]
    if fam == "donch":
        return scan_donch_m(H, L, C, cfg["N"], int(cfg["value"]))
    if fam == "zz_joint":
        return scan_zz_exit(C, atr, kz=float(cfg["value"]), kz_exit=None)
    if fam == "zz_exit_overlay":
        return scan_zz_exit(C, atr, kz=BASE_PARAMS["kz"], kz_exit=float(cfg["value"]))
    if fam == "kline":
        evd = kline_event_dirs(O, H, L, C, atr, BASE_PARAMS["trend_atr"])[cfg["variant"]]
        return pos_from_events(evd, exit_bars=cfg["exit_bars"])[0]
    if fam == "sr":
        return scan_sr(O, H, L, C, atr, cfg["variant"], band=BASE_PARAMS["sr_band"],
                       exit_bars=cfg["exit_bars"])[0]
    raise ValueError(fam)


def run_stats(t: np.ndarray, r: np.ndarray, cost: float):
    S = np.concatenate([[0.0], np.cumsum(r)])
    runs = [(s, l, v) for s, l, v in segments(t) if v != 0.0]
    if not runs:
        return dict(n_runs=0, win_rate=np.nan, med_len=np.nan)
    net = np.array([v * (S[min(s + l, len(S) - 1)] - S[s]) - 2 * cost
                    for s, l, v in runs])
    return dict(n_runs=len(runs), win_rate=round(float((net > 0).mean()), 4),
                med_len=int(np.median([l for _, l, _ in runs])))


def self_check(fold, split, cfg, t, lab, ref_g0):
    """base 參數：targets 逐 bar 等於物化 parquet；net0@taker 等於 stage6_g0g1.tsv。"""
    arm = cfg["base_arm"]
    ref = lab[arm].to_numpy(np.int8)
    assert np.array_equal(t.astype(np.int8), ref), \
        f"[self_check] {arm} {fold}/{split}: targets differ from parquet"
    row = ref_g0[(ref_g0.arm == arm) & (ref_g0.fold == fold) & (ref_g0.split == split)]
    assert len(row) == 1, f"[self_check] g0g1 row missing {arm} {fold}/{split}"


def main():
    t_all = time.time()
    grid = build_grid()
    ref_g0 = pd.read_csv(REPORTS / "stage6_g0g1.tsv", sep="\t")
    rows, checks = [], []
    for fold in FOLDS:
        for split in SPLITS:
            ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
            assert (ts < np.datetime64(DEV_END)).all(), "frozen test touched"
            o, h, l, c = load_ohlc_aligned(ts, np.full(len(ts), np.nan))
            lab = pd.read_parquet(REPO_ROOT / "Datas" / f"s6_ta_targets_{fold}_{split}.parquet")
            tf_cache = {}
            for tf in sorted({g["tf"] for g in grid}, key=lambda x: TF_MIN[x]):
                O, H, L, C, cidx = tf_resample(ts, o, h, l, c, TF_MIN[tf])
                tf_cache[tf] = (O, H, L, C, cidx, wilder_atr(H, L, C))
            tgt_cache = {}
            for cfg in grid:
                O, H, L, C, cidx, atr = tf_cache[cfg["tf"]]
                pos = scan_config(cfg, O, H, L, C, atr)
                t = expand_to_1min(pos, cidx, len(ts)).astype(np.float64)
                tgt_cache[cfg["config"]] = t
                if cfg["is_base"]:
                    self_check(fold, split, cfg, t, lab, ref_g0)
                for cname, cps in COSTS.items():
                    rep = replay_1x(t, r, cps)
                    st = run_stats(t, r, cps)
                    row = dict(config=cfg["config"], family=cfg["family"],
                               base_arm=cfg["base_arm"], param=cfg["param"],
                               value=cfg["value"], is_base=cfg["is_base"],
                               fold=fold, split=split, cost=cname,
                               n_bars=len(t), coverage=round(float((t != 0).mean()), 4),
                               gross_bps=round(rep["gross"] * 1e4, 1),
                               net_bps=round(rep["net"] * 1e4, 1),
                               total_legs=int(rep["total_legs"]), **st)
                    if cfg["is_base"] and cname == "taker":
                        ref = ref_g0[(ref_g0.arm == cfg["base_arm"]) & (ref_g0.fold == fold)
                                     & (ref_g0.split == split)]["net0_bps"].iloc[0]
                        checks.append(dict(arm=cfg["base_arm"], fold=fold, split=split,
                                           net_here=row["net_bps"], net_g0g1=ref,
                                           ok=abs(row["net_bps"] - ref) <= 0.1))
                    rows.append(row)
            # 退化檢查（A0 推論：donch M ≥ N 與 M=N 相同）
            for N in (20, 55):
                a = tgt_cache[f"donch_N{N}_MN"]
                b = tgt_cache[f"donch_N{N}_M2N"]
                rows.append(dict(config=f"donch_N{N}_degeneracy_check", family="check",
                                 base_arm=f"A_donch_N{N}_15min", param="M=N vs M=2N",
                                 value=float(np.array_equal(a, b)), is_base=False,
                                 fold=fold, split=split, cost="-"))
            print(f"[{fold}/{split}] {len(ts)} bars done ({time.time() - t_all:.0f}s)",
                  flush=True)

    df = pd.DataFrame(rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS / "rule_exit_sweep.tsv", sep="\t", index=False)
    chk = pd.DataFrame(checks)
    chk.to_csv(REPORTS / "rule_exit_sweep_selfcheck.tsv", sep="\t", index=False)
    print(f"\nself-check: {int(chk.ok.sum())}/{len(chk)} base net0 match g0g1 "
          f"(targets equality asserted)")

    # ── 彙總：pooled valid（4 折和）、pos_folds、F3 train ──────────────────
    d = df[df.family != "check"]
    va = d[d.split == "valid"]
    tr3 = d[(d.split == "train") & (d.fold == "F3")]
    summ = []
    for (cfgn, cost), g in va.groupby(["config", "cost"], sort=False):
        meta = g.iloc[0]
        f3 = tr3[(tr3.config == cfgn) & (tr3.cost == cost)].iloc[0]
        summ.append(dict(
            config=cfgn, family=meta.family, base_arm=meta.base_arm, param=meta.param,
            value=meta.value, is_base=meta.is_base, cost=cost,
            pooled_valid_net_bps=round(float(g.net_bps.sum()), 1),
            pooled_valid_gross_bps=round(float(g.gross_bps.sum()), 1),
            pos_folds=int((g.net_bps > 0).sum()),
            fold_nets=";".join(f"{x:+.0f}" for x in g.sort_values("fold").net_bps),
            valid_legs=int(g.total_legs.sum()),
            valid_runs=int(g.n_runs.sum()),
            valid_win_rate=round(float(np.average(g.win_rate, weights=g.n_runs)), 4),
            valid_med_len=int(np.median(g.med_len)),
            f3_train_net_bps=f3.net_bps, f3_train_gross_bps=f3.gross_bps,
            f3_train_win_rate=f3.win_rate, f3_train_med_len=f3.med_len,
            report_flag=bool(g.net_bps.sum() > 0 and (g.net_bps > 0).sum() == 4),
        ))
    sm = pd.DataFrame(summ)
    sm.to_csv(REPORTS / "rule_exit_sweep_summary.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(sm[["config", "cost", "pooled_valid_net_bps", "pos_folds", "fold_nets",
                  "valid_win_rate", "valid_med_len", "f3_train_net_bps",
                  "report_flag"]].to_string(index=False))
    print(f"\nreport_flag (pooled>0 & 4/4): "
          f"{int(sm.report_flag.sum())}/{len(sm)}  total {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
