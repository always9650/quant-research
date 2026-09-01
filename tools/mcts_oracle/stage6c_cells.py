#!/usr/bin/env python
"""Stage 6c — 7-class state-conditional gate audit（B1a/B1b/B3 cells；offline-only）。

spec：PROMPT_stage6c.md（預註冊 eff7c24；預測 P-6C-1..4 執行前凍結）。
harness：逐字轉接 s6b_g2_mi_probe / s5_g2_mi_probe 協定——同 RL 觀測特徵
（BTCUSDT_1min_v5 cache、NON_FEAT 剔除）、同 fold F3 切分（load_universe_ts +
block_reduce d1）、同 align_features 零 lookahead 對齊、同 GBDT_KW HGB
（early_stopping 內部 split）、同 deterministic multi-offset circular-shift null
（本檔 N_OFF=99 個等距 offsets ≥ spec 下限 20，機制同 null_offsets 公式）。

七類重編碼（spec §2；標籤序列的確定性函數）：4 值標籤 {−1,0,+1,3} 先依
6b §9.3 collapse 3→0（active-0＝積極教 0＝觀望），非零 run 起點=開倉（±1）、
內部=持倉（±2）、終點=平倉（±3）、背景=觀望（0）。

cells（±TOL=2 bar 轉折鄰域容錯沿 S5/S6b）：
  B1a entry：state=0 之 bar，目標=±TOL 窗內是否開倉與方向（3-way one-vs-rest
       AUC + macro）；G2 Part C（stage6b_g2_pairdisc）之複測對照。
  B1b exit ：state=±2 之 bar，目標=run 於 ±TOL 內終結（binary）；特徵=觀測
       + in-run 已持續 bar 數；必配 persistence baseline（train 段 run 長度
       邊際分佈 hazard curve），報 HGB − baseline 超額；另附 obs-only 補充。
  B3 分解  ：B1a 改 direction-blind（有無開倉）重跑；blind ≈ directional
       （|Δ|<0.02）→ 資訊在 timing/vol 非 sign。
  B1a_ctrl（歸因 control，非 spec 判準格）：僅取觸發前鄰 flat bars
       （任一觸發起點 s 之 t ∈ {s−2, s−1}，good/bad 對稱取樣），目標=該觸發
       good vs bad（binary）。分離「觸發偵測」（規則=價格函數，可觀測為構造
       性）與「好/壞選擇」（G2 Part C 已判不可分）兩個 AUC 來源——B1a 若高
       而 ctrl 落 null，即證 B1a 讀數＝觸發偵測、無經濟增量（B4 規則 base
       全負）。
  B4 引用既有 stage6b_g0g1 讀數，不重跑（報告層）。

輸出：autoresearch/btcusdt_1min_mcts_oracle/reports/stage6c_cells.tsv
      （另 stage6c_states.tsv 重編碼統計）

執行（repo root）：
  uv run python tools/mcts_oracle/stage6c_cells.py [--smoke]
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

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import (  # noqa: E402
    GBDT_KW, TOL, align_features, load_cache, ovr_auc)

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
FOLD = "F3"
DELTA = 1
ARM_COLS = ("donch_he_n3_c40", "zz_he_n3_c40", "engulf_he_n3_c40")
N_OFF = 99          # ≥ spec 下限 20；同 s5_g2 null_offsets 等距公式，解析度 1/100


def null_offsets(n: int) -> list[int]:
    return [max(1, int(n * (k + 1) / (N_OFF + 1))) for k in range(N_OFF)]


def p_value(obs: float, nulls: np.ndarray) -> float:
    """右尾 p（+1 平滑）：P(null ≥ obs)。"""
    return float((1 + (nulls >= obs).sum()) / (1 + len(nulls)))


# ── 七類重編碼 ───────────────────────────────────────────────────────────────

def recode7(lab4: np.ndarray):
    """{−1,0,+1,3} → (s7, runs)。3→0 collapse（6b §9.3）後取非零 run。

    s7 ∈ {−3,−2,−1,0,+1,+2,+3}：run 起點 ±1、內部 ±2、終點 ±3、背景 0。
    len-1 run 記開倉（±1）；len-2 run 無持倉 bar。
    runs = list[(s, e_excl, v)]。
    """
    lab = np.where(lab4 == 3, 0, lab4).astype(np.int8)
    ch = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    st = np.concatenate([[0], ch])
    en = np.concatenate([ch, [len(lab)]])
    runs = [(int(s), int(e), int(lab[s]))
            for s, e in zip(st, en) if lab[s] != 0]
    s7 = np.zeros(len(lab), dtype=np.int8)
    for s, e, v in runs:
        s7[s:e] = 2 * v
        s7[s] = v
        if e - 1 > s:
            s7[e - 1] = 3 * v
    return s7, runs


def state_counts(s7: np.ndarray, lab4: np.ndarray, runs) -> dict:
    c = {f"n_{k}": int((s7 == k).sum()) for k in (-3, -2, -1, 0, 1, 2, 3)}
    lens = np.array([e - s for s, e, _ in runs]) if runs else np.empty(0)
    return dict(**c, n_active0=int((lab4 == 3).sum()), n_runs=len(runs),
                run_len_min=int(lens.min()) if len(lens) else 0,
                run_len_med=float(np.median(lens)) if len(lens) else 0.0,
                run_len_max=int(lens.max()) if len(lens) else 0)


# ── 目標構造 ────────────────────────────────────────────────────────────────

def entry_targets(n: int, runs) -> np.ndarray:
    """每 bar：±TOL 窗內最近 run 起點方向（無→0）。tie 取 forward 起點。"""
    y = np.zeros(n, dtype=np.int8)
    if not runs:
        return y
    starts = np.array([s for s, _, _ in runs])
    vals = np.array([v for _, _, v in runs], dtype=np.int8)
    idx = np.arange(n)
    j = np.searchsorted(starts, idx)                 # 下一個起點（≥ t）
    d_next = np.where(j < len(starts), starts[np.clip(j, 0, len(starts) - 1)]
                      - idx, np.iinfo(np.int64).max)
    d_prev = np.where(j > 0, idx - starts[np.clip(j - 1, 0, None)],
                      np.iinfo(np.int64).max)
    use_next = d_next <= d_prev                      # tie → forward
    dist = np.where(use_next, d_next, d_prev)
    src = np.where(use_next, np.clip(j, 0, len(starts) - 1),
                   np.clip(j - 1, 0, None))
    m = dist <= TOL
    y[m] = vals[src[m]]
    return y


def exit_targets(s7: np.ndarray, runs):
    """持倉 bar（|s7|=2）：age = t−s；y=1 iff run 於 ±TOL 內終結（t ≥ e−1−TOL）。"""
    hold = np.abs(s7) == 2
    age = np.zeros(len(s7), dtype=np.int64)
    y = np.zeros(len(s7), dtype=np.int8)
    for s, e, _ in runs:
        t = np.arange(s + 1, e - 1)
        age[t] = t - s
        y[t] = (t >= e - 1 - TOL).astype(np.int8)
    return hold, age, y


def persistence_score(train_runs, ages: np.ndarray) -> np.ndarray:
    """train run 長度邊際分佈 hazard：score(d)=P(L≤d+1+TOL | L≥d+2)。"""
    L = np.array([e - s for s, e, _ in train_runs])
    mx = int(max(ages.max() + TOL + 2, L.max()) + 1)
    cnt = np.bincount(L, minlength=mx + 1)
    surv = np.cumsum(cnt[::-1])[::-1]                # surv[k] = #{L ≥ k}
    cdf = np.cumsum(cnt)                             # cdf[k] = #{L ≤ k}
    d = ages
    num = cdf[np.clip(d + 1 + TOL, 0, mx)] - cdf[np.clip(d + 1, 0, mx)]
    den = surv[np.clip(d + 2, 0, mx)]
    return np.where(den > 0, num / np.maximum(den, 1), 1.0)


# ── HGB fit（沿 g2 fit_eval 協定：train fit → valid proba） ─────────────────

def hgb_proba(Xtr, ytr, Xva, n_classes: int) -> np.ndarray:
    clf = HistGradientBoostingClassifier(**GBDT_KW)
    clf.fit(Xtr, ytr)
    p_ok = clf.predict_proba(Xva)
    if p_ok.shape[1] == n_classes:
        return p_ok
    tmp = np.zeros((p_ok.shape[0], n_classes))
    tmp[:, clf.classes_.astype(int)] = p_ok
    return np.clip(tmp, 1e-9, None)


# ── cells ───────────────────────────────────────────────────────────────────

def macro_auc(y: np.ndarray, proba: np.ndarray) -> float:
    aucs = [ovr_auc(y, proba[:, c], c) for c in range(proba.shape[1])]
    return float(np.nanmean(aucs))


def cell_b1a(arm, X, y, stride):
    """3-way entry：y ∈ {0,1,2}（開空/無/開多）。回傳 row dict。"""
    t0 = time.time()
    proba = hgb_proba(X["train"][::stride], y["train"][::stride],
                      X["valid"], 3)
    yv = y["valid"]
    auc_p1 = ovr_auc(yv, proba[:, 2], 2)
    auc_m1 = ovr_auc(yv, proba[:, 0], 0)
    auc_mac = macro_auc(yv, proba)
    nulls = np.array([[ovr_auc(yv, np.roll(proba[:, 2], o), 2),
                       ovr_auc(yv, np.roll(proba[:, 0], o), 0),
                       macro_auc(yv, np.roll(proba, o, axis=0))]
                      for o in null_offsets(len(yv))])
    row = dict(
        arm=arm, cell="B1a_entry", n_tr=len(y["train"][::stride]),
        n_va=len(yv), n_va_long=int((yv == 2).sum()),
        n_va_short=int((yv == 0).sum()),
        auc=round(auc_mac, 4), auc_p1=round(auc_p1, 4),
        auc_m1=round(auc_m1, 4),
        null_p95=round(float(np.percentile(nulls[:, 2], 95)), 4),
        p=round(p_value(auc_mac, nulls[:, 2]), 4),
        p_p1=round(p_value(auc_p1, nulls[:, 0]), 4),
        p_m1=round(p_value(auc_m1, nulls[:, 1]), 4),
    )
    print(f"  [B1a] {arm}: macro {auc_mac:.4f} (p95 {row['null_p95']:.4f} "
          f"p {row['p']:.3f}) +1 {auc_p1:.4f} −1 {auc_m1:.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return row


def cell_b3(arm, X, y3, b1a_row, stride):
    """direction-blind：y=1 iff ±TOL 內有開倉（不分方向）。"""
    t0 = time.time()
    y = {s: (y3[s] != 1).astype(np.int8) for s in ("train", "valid")}
    proba = hgb_proba(X["train"][::stride], y["train"][::stride],
                      X["valid"], 2)
    yv = y["valid"]
    score = proba[:, 1]
    auc = ovr_auc(yv, score, 1)
    nulls = np.array([ovr_auc(yv, np.roll(score, o), 1)
                      for o in null_offsets(len(yv))])
    dir_mean = float(np.nanmean([b1a_row["auc_p1"], b1a_row["auc_m1"]]))
    row = dict(
        arm=arm, cell="B3_blind", n_tr=len(y["train"][::stride]),
        n_va=len(yv), n_va_long=int(yv.sum()), n_va_short=0,
        auc=round(auc, 4),
        null_p95=round(float(np.percentile(nulls, 95)), 4),
        p=round(p_value(auc, nulls), 4),
        d_blind_vs_dir=round(auc - dir_mean, 4),
    )
    print(f"  [B3 ] {arm}: blind {auc:.4f} (p95 {row['null_p95']:.4f} "
          f"p {row['p']:.3f}) Δ vs dir-mean {row['d_blind_vs_dir']:+.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return row


def pretrig_targets(n: int, trig: pd.DataFrame, col: str, flat: np.ndarray):
    """觸發前鄰 bars：每觸發起點 s 取 t ∈ {s−TOL..s−1} ∩ flat；y=good。

    兩類同構取樣（僅 pre-trigger bars，避免 bad span 內 bars 的不對稱洩漏）；
    一 bar 鄰接多觸發時取最近（後者覆蓋前者=較近者）。
    """
    g = trig[trig["col"] == col].sort_values("s")
    mark = np.full(n, -1, dtype=np.int8)
    for s, good in zip(g["s"].to_numpy(int), g["good"].to_numpy(bool)):
        lo = max(0, s - TOL)
        mark[lo:s] = int(good)
    m = (mark >= 0) & flat
    return m, mark


def cell_b1a_ctrl(arm, col, seg, enc, cache, trigs, stride):
    """good vs bad 觸發（pre-trigger flat bars）；G2 Part C 的 per-bar 對位。"""
    t0 = time.time()
    X, y = {}, {}
    for split in ("train", "valid"):
        flat = (enc[split]["s7"] == 0) & seg[split]["ok"]
        m, mark = pretrig_targets(len(flat), trigs[split], col, flat)
        X[split] = cache[1][seg[split]["pos"][m]]
        y[split] = mark[m]
    proba = hgb_proba(X["train"][::stride], y["train"][::stride],
                      X["valid"], 2)
    yv = y["valid"]
    score = proba[:, 1]
    auc = ovr_auc(yv, score, 1)
    nulls = np.array([ovr_auc(yv, np.roll(score, o), 1)
                      for o in null_offsets(len(yv))])
    row = dict(
        arm=arm, cell="B1a_ctrl_goodbad", n_tr=len(y["train"][::stride]),
        n_va=len(yv), n_va_long=int(yv.sum()),
        n_va_short=int((yv == 0).sum()),
        auc=round(auc, 4),
        null_p95=round(float(np.percentile(nulls, 95)), 4),
        p=round(p_value(auc, nulls), 4),
    )
    print(f"  [ctrl] {arm}: good-vs-bad {auc:.4f} (p95 {row['null_p95']:.4f} "
          f"p {row['p']:.3f}) va {int(yv.sum())}+/{int((yv == 0).sum())}- "
          f"({time.time() - t0:.0f}s)", flush=True)
    return row


def cell_b1b(arm, Xd, Xobs, y, persist_va, stride):
    """exit：HGB(obs+duration) vs persistence baseline；另附 obs-only。"""
    t0 = time.time()
    yv = y["valid"]
    auc_pers = ovr_auc(yv, persist_va, 1)
    proba = hgb_proba(Xd["train"][::stride], y["train"][::stride],
                      Xd["valid"], 2)
    score = proba[:, 1]
    auc_hgb = ovr_auc(yv, score, 1)
    nulls = np.array([ovr_auc(yv, np.roll(score, o), 1)
                      for o in null_offsets(len(yv))])
    proba_o = hgb_proba(Xobs["train"][::stride], y["train"][::stride],
                        Xobs["valid"], 2)
    score_o = proba_o[:, 1]
    auc_obs = ovr_auc(yv, score_o, 1)
    nulls_o = np.array([ovr_auc(yv, np.roll(score_o, o), 1)
                        for o in null_offsets(len(yv))])
    row = dict(
        arm=arm, cell="B1b_exit", n_tr=len(y["train"][::stride]),
        n_va=len(yv), n_va_pos=int(yv.sum()), n_va_neg=int((yv == 0).sum()),
        auc=round(auc_hgb, 4), auc_persist=round(auc_pers, 4),
        excess=round(auc_hgb - auc_pers, 4),
        null_p95=round(float(np.percentile(nulls, 95)), 4),
        p=round(p_value(auc_hgb, nulls), 4),
        auc_obs_only=round(auc_obs, 4),
        obs_null_p95=round(float(np.percentile(nulls_o, 95)), 4),
        p_obs_only=round(p_value(auc_obs, nulls_o), 4),
    )
    print(f"  [B1b] {arm}: hgb {auc_hgb:.4f} persist {auc_pers:.4f} "
          f"excess {row['excess']:+.4f} (p95 {row['null_p95']:.4f} "
          f"p {row['p']:.3f}) obs-only {auc_obs:.4f} "
          f"(p {row['p_obs_only']:.3f}) ({time.time() - t0:.0f}s)",
          flush=True)
    return row


# ── main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="train stride 20 快速驗證（不落正式 TSV）")
    args = ap.parse_args()
    stride = 20 if args.smoke else 1
    tag = "_smoke" if args.smoke else ""
    t_all = time.time()

    cache = load_cache(DELTA)
    print(f"[cache d{DELTA}] {len(cache[0])} bars × {len(cache[2])} feats",
          flush=True)
    seg = {}
    for split in ("train", "valid"):
        ts, r = load_universe_ts(FOLD, SIGNALS_DIR, split)
        ts_g, _ = block_reduce(r, ts, DELTA)
        lab = pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6b_labels_{FOLD}_{split}_d{DELTA}.parquet")
        assert (pd.to_datetime(lab["ts"]).to_numpy() == ts_g).all(), \
            f"{FOLD}/{split} label ts 與 grid 不一致"
        pos, ok = align_features(DELTA, ts_g, cache)
        assert ok.mean() > 0.98, f"{FOLD}/{split} join {ok.mean():.3f}"
        seg[split] = dict(lab=lab, pos=pos, ok=ok)
    trigs = {split: pd.read_parquet(
        REPO_ROOT / "Datas" / f"s6b_trigs_{FOLD}_{split}_d{DELTA}.parquet")
        for split in ("train", "valid")}

    st_rows, rows = [], []
    out_cells = REPORTS / f"stage6c_cells{tag}.tsv"
    out_states = REPORTS / f"stage6c_states{tag}.tsv"
    for col in ARM_COLS:
        arm = f"s6b_{col.replace('_n', '_d1W60_n')}"
        enc = {}
        for split in ("train", "valid"):
            lab4 = seg[split]["lab"][col].to_numpy(np.int8)
            s7, runs = recode7(lab4)
            enc[split] = dict(s7=s7, runs=runs)
            st_rows.append(dict(arm=arm, split=split,
                                **state_counts(s7, lab4, runs)))
        pd.DataFrame(st_rows).to_csv(out_states, sep="\t", index=False)

        # B1a / B3：flat（s7==0 且特徵可對齊）子集
        Xf, y3 = {}, {}
        for split in ("train", "valid"):
            m = (enc[split]["s7"] == 0) & seg[split]["ok"]
            Xf[split] = cache[1][seg[split]["pos"][m]]
            y3[split] = (entry_targets(len(m), enc[split]["runs"])[m]
                         + 1).astype(np.int8)
        b1a = cell_b1a(arm, Xf, y3, stride)
        rows.append(b1a)
        pd.DataFrame(rows).to_csv(out_cells, sep="\t", index=False)
        rows.append(cell_b3(arm, Xf, y3, b1a, stride))
        pd.DataFrame(rows).to_csv(out_cells, sep="\t", index=False)
        rows.append(cell_b1a_ctrl(arm, col, seg, enc, cache, trigs, stride))
        pd.DataFrame(rows).to_csv(out_cells, sep="\t", index=False)

        # B1b：hold（|s7|==2 且可對齊）子集；特徵 = obs ＋ in-run duration
        Xd, Xo, yb = {}, {}, {}
        persist_va = None
        for split in ("train", "valid"):
            hold, age, yy = exit_targets(enc[split]["s7"], enc[split]["runs"])
            m = hold & seg[split]["ok"]
            Xo[split] = cache[1][seg[split]["pos"][m]]
            Xd[split] = np.column_stack(
                [Xo[split], age[m].astype(np.float32)])
            yb[split] = yy[m]
            if split == "valid":
                persist_va = persistence_score(enc["train"]["runs"], age[m])
        rows.append(cell_b1b(arm, Xd, Xo, yb, persist_va, stride))
        pd.DataFrame(rows).to_csv(out_cells, sep="\t", index=False)

    print(f"[write] {out_cells} / {out_states} "
          f"({len(rows)} rows, {time.time() - t_all:.0f}s)")


if __name__ == "__main__":
    main()
