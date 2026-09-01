#!/usr/bin/env python
"""Stage 6c-B — mfe exit cell 聚焦審計（spec PROMPT_stage6c.md §6；offline-only）。

**紅線聲明**：mfe 出場由未來路徑定義（future_gate）——永不入執行路徑；
本量測為純認識論（標籤可重建性），不構成可執行報酬宣稱。
先驗：L-XO01（出場 oracle premium = vol-matched null 正中）＋ L-XT01
（極值 nowcast 洩漏前科）。零訓練；F3 only；frozen test 不讀。

執行序（§6.2）：
  1. run 長度分佈審計 → stage6c_b_runlen.tsv（觸頂 W=60 質量→分層讀數）。
  2. B1b-mfe exit cell：同 6c B1b 配方（hold bars、run 於 ±TOL 內終結、
     train hazard persistence baseline、超額、99-offset shift-null）；
     harness 沿 stage6c_cells.py 零 lookahead 對齊不動。另出
     觸頂/未觸頂分層診斷列（各配自身 train 分層 hazard）。
  3. B3 紀律分解（無條件出列供歸因）：
     - sign：HGB(obs+dur+run方向) − HGB(obs+dur) < 0.02 且雙向子集 AUC
       同構 → 非 sign-carried；
     - vol/timing：HGB(vol-proxy+dur) 追平 HGB(obs+dur)（差 <0.02）→
       塌縮為 vol/timing；另出 HGB(dur-only) 對 persistence 的 sanity。
  4. ctrl good/bad（mfe 口徑）：good/bad 由 mfe 出場實現淨損益重定義
     （對每觸發 (s,v) 於窗 (s, s+W] 求 v·D 極值首現格 e*，
     net = v·(S[e*]−S[s]) − c_rt，c_rt=14bp；good := net>0）後，
     於 pre-trigger flat bars（t ∈ {s−TOL..s−1}）複測。

輸出：reports/stage6c_b_cells.tsv / stage6c_b_runlen.tsv

執行（repo root）：
  uv run python tools/mcts_oracle/stage6c_b_cells.py [--smoke]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import (  # noqa: E402
    TOL, align_features, load_cache, ovr_auc)
from tools.mcts_oracle.stage6c_cells import (  # noqa: E402
    REPORTS, FOLD, DELTA, exit_targets, hgb_proba, null_offsets, p_value,
    persistence_score, recode7)

ARM_COLS = ("donch_mfe_n3_c40", "zz_mfe_n3_c40", "engulf_mfe_n3_c40")
# (delta, W_cap決策格, dW tag)：d15 pass 僅於預註冊條件（主臂 d1 exit cell
# 脫 null）成立時執行（--d15）——驗證 S5 mfe 大窗 pedigree 是否隨視窗增強。
COORDS = {1: (60, "d1W60"), 15: (20, "d15W300")}
COST_RT = 2 * COST_PER_SIDE_TAKER
VOL_PAT = ("atr", "vol", "rv_", "_rv", "bb_width", "resid")


def runlen_row(arm, split, runs, w_cap):
    """長度分佈（決策格單位）；bins 以 w_cap 四分位切（末 bin=觸頂）。"""
    L = np.array([e - s for s, e, _ in runs])
    q1, q2, q3 = w_cap // 4, w_cap // 2, w_cap
    bins = {f"n_len_lt_q1": int((L < q1).sum()),
            f"n_len_q1_q2": int(((L >= q1) & (L < q2)).sum()),
            f"n_len_q2_cap": int(((L >= q2) & (L < q3)).sum()),
            f"n_len_cap": int((L == w_cap).sum())}
    return dict(arm=arm, split=split, w_cap=w_cap, n_runs=len(L),
                len_min=int(L.min()), len_p25=float(np.percentile(L, 25)),
                len_med=float(np.median(L)),
                len_p75=float(np.percentile(L, 75)), len_max=int(L.max()),
                frac_cap=round(float((L == w_cap).mean()), 4), **bins)


def auc_with_null(yv, score):
    auc = ovr_auc(yv, score, 1)
    if not np.isfinite(auc):          # 單類子集：AUC 無定義，p 不得回報
        return float("nan"), float("nan"), float("nan")
    nulls = np.array([ovr_auc(yv, np.roll(score, o), 1)
                      for o in null_offsets(len(yv))])
    return auc, float(np.percentile(nulls, 95)), p_value(auc, nulls)


def exit_cell_rows(arm, cache, seg, enc, vol_idx, stride, w_cap):
    """B1b-mfe：all ＋ 觸頂/未觸頂分層 ＋ 分解列。"""
    t0 = time.time()
    d = {}
    for split in ("train", "valid"):
        hold, age, yy = exit_targets(enc[split]["s7"], enc[split]["runs"])
        m = hold & seg[split]["ok"]
        idx = np.flatnonzero(m)
        runs = enc[split]["runs"]
        # 每 bar 所屬 run 的長度與方向（hold bar 必屬唯一 run）
        starts = np.array([s for s, _, _ in runs])
        rl = np.array([e - s for s, e, _ in runs])
        rv = np.array([v for _, _, v in runs], dtype=np.int8)
        ri = np.searchsorted(starts, idx, side="right") - 1
        d[split] = dict(
            X=cache[1][seg[split]["pos"][m]], age=age[m], y=yy[m],
            L=rl[ri], v=rv[ri],
            runs=runs, run_len=rl)
    rows = []

    def fit(feats_tr, feats_va, tag):
        proba = hgb_proba(feats_tr[::stride], d["train"]["y"][::stride],
                          feats_va, 2)
        return proba[:, 1]

    Xd = {s: np.column_stack([d[s]["X"], d[s]["age"].astype(np.float32)])
          for s in ("train", "valid")}
    yv = d["valid"]["y"]
    score = fit(Xd["train"], Xd["valid"], "main")
    persist = persistence_score(d["train"]["runs"], d["valid"]["age"])
    auc_h, p95, p = auc_with_null(yv, score)
    auc_p = ovr_auc(yv, persist, 1)
    rows.append(dict(arm=arm, cell="B1b_mfe_exit",
                     n_tr=len(d["train"]["y"][::stride]), n_va=len(yv),
                     n_va_pos=int(yv.sum()), n_va_neg=int((yv == 0).sum()),
                     auc=round(auc_h, 4), auc_persist=round(auc_p, 4),
                     excess=round(auc_h - auc_p, 4),
                     null_p95=round(p95, 4), p=round(p, 4)))
    print(f"  [B1b-mfe] {arm}: hgb {auc_h:.4f} persist {auc_p:.4f} "
          f"excess {auc_h - auc_p:+.4f} (p95 {p95:.4f} p {p:.3f}) "
          f"({time.time() - t0:.0f}s)", flush=True)

    # 觸頂/未觸頂分層（診斷列；各配自身 train 分層 hazard）
    # capped 判定用 ≥（相鄰同號 run 合併可致 L > w_cap——demo/donch d15 實測）
    for tag, cond in (("uncapped", lambda L: L < w_cap), ("capped",
                                                      lambda L: L >= w_cap)):
        mtr = cond(d["train"]["L"])
        mva = cond(d["valid"]["L"])
        if mva.sum() < 50 or d["valid"]["y"][mva].sum() < 5:
            continue
        runs_tr = [r_ for r_ in d["train"]["runs"] if cond(r_[1] - r_[0])]
        sc = score[mva]
        yv_s = d["valid"]["y"][mva]
        per_s = persistence_score(runs_tr, d["valid"]["age"][mva])
        a_h, p95_s, p_s = auc_with_null(yv_s, sc)
        a_p = ovr_auc(yv_s, per_s, 1)
        rows.append(dict(arm=arm, cell=f"B1b_mfe_{tag}",
                         n_tr=int(mtr.sum()), n_va=int(mva.sum()),
                         n_va_pos=int(yv_s.sum()),
                         n_va_neg=int((yv_s == 0).sum()),
                         auc=round(a_h, 4), auc_persist=round(a_p, 4),
                         excess=round(a_h - a_p, 4),
                         null_p95=round(p95_s, 4), p=round(p_s, 4)))
        print(f"    [{tag}] auc {a_h:.4f} persist {a_p:.4f} "
              f"excess {a_h - a_p:+.4f} (p {p_s:.3f})", flush=True)

    # 分解列（B3 紀律）：dur-only / vol+dur / obs+dur+dir / 雙向子集
    t1 = time.time()
    dur = {s: d[s]["age"].astype(np.float32).reshape(-1, 1)
           for s in ("train", "valid")}
    s_dur = fit(dur["train"], dur["valid"], "dur")
    Xv = {s: np.column_stack([d[s]["X"][:, vol_idx],
                              d[s]["age"].astype(np.float32)])
          for s in ("train", "valid")}
    s_vol = fit(Xv["train"], Xv["valid"], "vol")
    Xdir = {s: np.column_stack([Xd[s], d[s]["v"].astype(np.float32)])
            for s in ("train", "valid")}
    s_dir = fit(Xdir["train"], Xdir["valid"], "dir")
    a_dur = ovr_auc(yv, s_dur, 1)
    a_vol = ovr_auc(yv, s_vol, 1)
    a_dir = ovr_auc(yv, s_dir, 1)
    mL, mS = d["valid"]["v"] > 0, d["valid"]["v"] < 0
    a_long = ovr_auc(yv[mL], score[mL], 1) if mL.any() else float("nan")
    a_short = ovr_auc(yv[mS], score[mS], 1) if mS.any() else float("nan")
    rows.append(dict(
        arm=arm, cell="B1b_mfe_decomp", n_tr=len(d["train"]["y"][::stride]),
        n_va=len(yv),
        auc=round(auc_h, 4),
        auc_dur_only=round(a_dur, 4), auc_vol_dur=round(a_vol, 4),
        auc_plus_dir=round(a_dir, 4),
        d_sign=round(a_dir - auc_h, 4),
        d_vol_gap=round(auc_h - a_vol, 4),
        auc_long_bars=round(a_long, 4), auc_short_bars=round(a_short, 4)))
    print(f"    [decomp] dur {a_dur:.4f} vol+dur {a_vol:.4f} "
          f"+dir {a_dir:.4f} (Δsign {a_dir - auc_h:+.4f} "
          f"Δvolgap {auc_h - a_vol:+.4f}) long/short bars "
          f"{a_long:.4f}/{a_short:.4f} ({time.time() - t1:.0f}s)",
          flush=True)
    return rows


def mfe_net(S, s, v, w_cap):
    """窗 (s, s+W] 內 v·D 極值首現出場之實現淨損益（c_rt=14bp）。"""
    hi = min(s + w_cap, len(S) - 1)
    if hi <= s:
        return float("nan")
    D = v * (S[s + 1:hi + 1] - S[s])
    return float(D.max() - COST_RT)


def ctrl_mfe(arm, col, cache, seg, enc, trigs, stride, S, vol_idx, w_cap):
    """good/bad mfe 口徑重定義後之 pre-trigger 鑑別複測。

    浮出時歸因儀器（B3 紀律的 ctrl 版）：auc_dir_only（score=觸發方向——
    牛市 dev 域方向邊際 artifact 檢查）、auc_volproxy（vol-proxy 特徵單獨
    fit——vol 捷徑檢查）。"""
    t0 = time.time()
    X, y, vdir = {}, {}, {}
    for split in ("train", "valid"):
        g = trigs[split][trigs[split]["col"] == col].sort_values("s")
        flat = (enc[split]["s7"] == 0) & seg[split]["ok"]
        mark = np.full(len(flat), -1, dtype=np.int8)
        dmark = np.zeros(len(flat), dtype=np.int8)
        svals = g["s"].to_numpy(int)
        vvals = g["v"].to_numpy(int)
        for s, v in zip(svals, vvals):
            net = mfe_net(S[split], s, v, w_cap)
            if np.isnan(net):
                continue
            lo = max(0, s - TOL)
            mark[lo:s] = int(net > 0)
            dmark[lo:s] = v
        m = (mark >= 0) & flat
        X[split] = cache[1][seg[split]["pos"][m]]
        y[split] = mark[m]
        vdir[split] = dmark[m]
    proba = hgb_proba(X["train"][::stride], y["train"][::stride],
                      X["valid"], 2)
    yv = y["valid"]
    auc, p95, p = auc_with_null(yv, proba[:, 1])
    auc_dir = ovr_auc(yv, vdir["valid"].astype(float), 1)
    proba_v = hgb_proba(X["train"][::stride][:, vol_idx],
                        y["train"][::stride], X["valid"][:, vol_idx], 2)
    auc_vol, vol_p95, p_vol = auc_with_null(yv, proba_v[:, 1])
    row = dict(arm=arm, cell="ctrl_mfe_goodbad",
               n_tr=len(y["train"][::stride]), n_va=len(yv),
               n_va_pos=int(yv.sum()), n_va_neg=int((yv == 0).sum()),
               auc=round(auc, 4), null_p95=round(p95, 4), p=round(p, 4),
               auc_dir_only=round(auc_dir, 4),
               auc_volproxy=round(auc_vol, 4),
               volproxy_null_p95=round(vol_p95, 4),
               p_volproxy=round(p_vol, 4))
    print(f"  [ctrl-mfe] {arm}: good-vs-bad(net) {auc:.4f} "
          f"(p95 {p95:.4f} p {p:.3f}) dir-only {auc_dir:.4f} "
          f"volproxy {auc_vol:.4f} (p {p_vol:.3f}) va {int(yv.sum())}+/"
          f"{int((yv == 0).sum())}- ({time.time() - t0:.0f}s)", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--d15", action="store_true",
                    help="預註冊條件步：主臂 d1 exit cell 脫 null 時加跑 d15W300")
    args = ap.parse_args()
    stride = 20 if args.smoke else 1
    tag = "_smoke" if args.smoke else ""
    t_all = time.time()

    rl_rows, rows = [], []
    out_cells = REPORTS / f"stage6c_b_cells{tag}.tsv"
    out_rl = REPORTS / f"stage6c_b_runlen{tag}.tsv"
    deltas = [1] + ([15] if args.d15 else [])
    for delta in deltas:
        w_cap, dw = COORDS[delta]
        cache = load_cache(delta)
        vol_idx = [i for i, c in enumerate(cache[2])
                   if any(pat in c.lower() for pat in VOL_PAT)]
        print(f"[cache d{delta}] {len(cache[0])} bars × {len(cache[2])} "
              f"feats; vol-proxy {len(vol_idx)} cols", flush=True)
        seg, S = {}, {}
        for split in ("train", "valid"):
            ts, r = load_universe_ts(FOLD, SIGNALS_DIR, split)
            ts_g, r_g = block_reduce(r, ts, delta)
            lab = pd.read_parquet(
                REPO_ROOT / "Datas" /
                f"s6b_labels_{FOLD}_{split}_d{delta}.parquet")
            assert (pd.to_datetime(lab["ts"]).to_numpy() == ts_g).all()
            pos, ok = align_features(delta, ts_g, cache)
            assert ok.mean() > 0.98, f"{FOLD}/{split} join {ok.mean():.3f}"
            seg[split] = dict(lab=lab, pos=pos, ok=ok)
            S[split] = np.concatenate([[0.0], np.cumsum(r_g)])
        trigs = {split: pd.read_parquet(
            REPO_ROOT / "Datas" /
            f"s6b_trigs_{FOLD}_{split}_d{delta}.parquet")
            for split in ("train", "valid")}
        for col in ARM_COLS:
            arm = f"s6b_{col.replace('_n', f'_{dw}_n')}"
            enc = {}
            for split in ("train", "valid"):
                lab4 = seg[split]["lab"][col].to_numpy(np.int8)
                s7, runs = recode7(lab4)
                enc[split] = dict(s7=s7, runs=runs)
                rl_rows.append(runlen_row(arm, split, runs, w_cap))
            pd.DataFrame(rl_rows).to_csv(out_rl, sep="\t", index=False)
            rows += exit_cell_rows(arm, cache, seg, enc, vol_idx, stride,
                                   w_cap)
            pd.DataFrame(rows).to_csv(out_cells, sep="\t", index=False)
            rows.append(ctrl_mfe(arm, col, cache, seg, enc, trigs, stride,
                                 S, vol_idx, w_cap))
            pd.DataFrame(rows).to_csv(out_cells, sep="\t", index=False)
    print(f"[write] {out_cells} / {out_rl} "
          f"({len(rows)} rows, {time.time() - t_all:.0f}s)")


if __name__ == "__main__":
    main()
