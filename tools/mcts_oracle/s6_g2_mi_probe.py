#!/usr/bin/env python
"""Stage 6 §4 G2' — MI 期望反轉＋配對鑑別 probe（期望校準，無 kill）。

spec：PROMPT_stage6_ta_demo.md §4 G2' + §8 執行 addendum（預註冊 ec521b8）。

三部件：
  A) MI probe（10 Track A 臂 × F1–F4）：沿 s5_g2_mi_probe 協定逐字——
     HGB（GBDT_KW seed 0）train fit → valid 評 MI_LB 雙權重（mi_nat/mi_bal
     各配 20-offset circular-roll null）、one-vs-rest AUC、balanced acc、
     交集統計（demo=臂自身 target、capture 對臂自身 replay）。
     8 個被 kill base 臂 = 純方法學讀數（不翻案 G0'）。
  B) MI 期望反轉配對測試（P-S6-2）：每臂配 S5 he_d1W300_n3（主對照）、
     教材臂另配 he_d1W60_n3（次對照）；等量下採樣（per split × class
     n_c = min(A, ref)，deterministic rng [8, pair, fold]，保持時間序）
     → 兩臂各自重 fit / 評 mi ＋自身 null；讀數 Δmi_nat = A − ref。
  C) 配對鑑別 probe（P-S6-4）：基底 s6_labels he_W60_n{5,3}_k030；
     kept（乾淨趨勢）vs masked（被濾反轉）段於進度 p ∈ {10%, 25%} 取
     v5 特徵＋方向欄；GBDT 二分類 train fit → valid AUC；
     null = label-shuffled 20 draws p95。裁決：AUC > null p95 於 ≥3/4
     folds → 可分。

輸出：reports/stage6_g2_mi.tsv / stage6_g2_pairtest.tsv / stage6_g2_pairdisc.tsv

執行（repo root）：
  uv run python tools/mcts_oracle/s6_g2_mi_probe.py [--part A B C] [--smoke]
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

from tools.mcts_oracle.dh_constrained_dp import replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import (  # noqa: E402
    GBDT_KW, NULL_OFFSETS, load_cache, align_features, mi_pair, ovr_auc,
    intersect_stats, null_offsets, runs_of)

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
FOLDS = ("F1", "F2", "F3", "F4")
PRIMARY_REF = "he_W300_n3"          # s5_labels 欄名（d1）
SECONDARY_REF = "he_W60_n3"
SURVIVORS = ("A_kline_engulf_15min_mfx", "A_kline_hammer_15min_mfx")
PAIRDISC_ARMS = ("he_W60_n5_k030", "he_W60_n3_k030")
PAIRDISC_P = (0.10, 0.25)


def load_slice(fold: str, split: str, cache):
    """(ts, r, S, pos, ok) — Δ=1 grid + v5 特徵對齊。"""
    ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
    pos, ok = align_features(1, ts, cache)
    assert ok.mean() > 0.98, f"{fold}/{split} join {ok.mean():.3f}"
    return dict(ts=ts, r=r, S=np.concatenate([[0.0], np.cumsum(r)]),
                pos=pos, ok=ok)


def fit_eval(cache, sl_tr, sl_va, ytr, yva, stride=1):
    """HGB fit（train ok 列）→ valid proba（缺列 1/3 均勻）。y ∈ {0,1,2}。"""
    Xtr = cache[1][sl_tr["pos"][sl_tr["ok"]]]
    ytr_ok = ytr[sl_tr["ok"]]
    if stride > 1:
        Xtr, ytr_ok = Xtr[::stride], ytr_ok[::stride]
    clf = HistGradientBoostingClassifier(**GBDT_KW)
    clf.fit(Xtr, ytr_ok)
    proba = np.full((len(yva), 3), 1 / 3.0)
    p_ok = clf.predict_proba(cache[1][sl_va["pos"][sl_va["ok"]]])
    if p_ok.shape[1] == 3:
        proba[sl_va["ok"]] = p_ok
    else:
        tmp = np.zeros((p_ok.shape[0], 3))
        tmp[:, clf.classes_.astype(int)] = p_ok
        proba[sl_va["ok"]] = np.clip(tmp, 1e-9, None)
    return proba, len(ytr_ok)


# ── Part A — Track A 10 臂 MI probe ─────────────────────────────────────────

def part_a(cache, stride):
    rows = []
    out = REPORTS / "stage6_g2_mi.tsv"
    for fold in FOLDS:
        sl = {s: load_slice(fold, s, cache) for s in ("train", "valid")}
        lab = {s: pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6_ta_targets_{fold}_{s}.parquet")
            for s in ("train", "valid")}
        for s in ("train", "valid"):
            assert (pd.to_datetime(lab[s]["ts"]).to_numpy()
                    == sl[s]["ts"]).all(), f"{fold}/{s} ts 不對齊"
        arms = [c for c in lab["train"].columns if c != "ts"]
        for arm in arms:
            t0 = time.time()
            ytr = lab["train"][arm].to_numpy(int) + 1
            yva = lab["valid"][arm].to_numpy(int) + 1
            proba, n_tr = fit_eval(cache, sl["train"], sl["valid"],
                                   ytr, yva, stride)
            mi_nat, mi_bal = mi_pair(yva, proba)
            nulls = [mi_pair(yva, np.roll(proba, o, axis=0))
                     for o in null_offsets(len(yva))]
            pred = proba.argmax(axis=1).astype(np.int8) - 1
            pred[~sl["valid"]["ok"]] = 0
            demo = (yva - 1).astype(np.int8)
            ist = intersect_stats(pred.astype(float), demo.astype(float),
                                  sl["valid"]["S"])
            hit_nulls = [intersect_stats(
                np.roll(pred, o).astype(float), demo.astype(float),
                sl["valid"]["S"])["seg_hit_rate"]
                for o in null_offsets(len(yva))]
            rep_p = replay_1x(pred.astype(float), sl["valid"]["r"],
                              COST_PER_SIDE_TAKER)
            rep_d = replay_1x(demo.astype(float), sl["valid"]["r"],
                              COST_PER_SIDE_TAKER)
            rows.append(dict(
                arm=arm, fold=fold,
                methodology_only=arm not in SURVIVORS,
                n_tr=n_tr, n_va=len(yva),
                flat_frac=round(float((yva == 1).mean()), 4),
                mi_nat=round(mi_nat, 5),
                mi_nat_p95=round(float(np.percentile(
                    [a for a, _ in nulls], 95)), 5),
                mi_bal=round(mi_bal, 5),
                mi_bal_p95=round(float(np.percentile(
                    [b for _, b in nulls], 95)), 5),
                auc_p1=round(ovr_auc(yva, proba[:, 2], 2), 4),
                auc_m1=round(ovr_auc(yva, proba[:, 0], 0), 4),
                bal_acc=round(float(np.mean([
                    (pred[demo == c] == c).mean()
                    for c in (-1, 0, 1) if (demo == c).any()])), 4),
                pred_net_bps=round(rep_p["net"] * 1e4, 1),
                rule_net_bps=round(rep_d["net"] * 1e4, 1),
                capture=round(rep_p["net"] / rep_d["net"], 4)
                if rep_d["net"] else float("nan"),
                seg_hit_null_p95=round(float(np.percentile(hit_nulls, 95)), 4)
                if hit_nulls else float("nan"),
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in ist.items()},
            ))
            print(f"  [A] {arm} {fold}: mi_nat {mi_nat:+.4f}"
                  f"(p95 {rows[-1]['mi_nat_p95']:+.4f})"
                  f" mi_bal {mi_bal:+.4f} hit {ist['seg_hit_rate']:.3f}"
                  f"(null {rows[-1]['seg_hit_null_p95']:.3f})"
                  f" ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(f"[A done] {out}")


# ── Part B — 等量下採樣配對測試 ──────────────────────────────────────────────

def subsample_idx(y: np.ndarray, quota: np.ndarray, rng) -> np.ndarray:
    """每類抽 quota[c] 列（不足取全量），回傳排序索引（保持時間序）。"""
    keep = []
    for c in range(3):
        idx = np.flatnonzero(y == c)
        q = int(min(quota[c], len(idx)))
        if q > 0:
            keep.append(rng.choice(idx, size=q, replace=False))
    return np.sort(np.concatenate(keep)) if keep else np.empty(0, dtype=int)


def mi_on_subsample(cache, sl_tr, sl_va, ytr, yva, quota_tr, quota_va, rng,
                    stride):
    itr = subsample_idx(ytr, quota_tr, rng)
    iva = subsample_idx(yva, quota_va, rng)
    sub_tr = {k: (v[itr] if isinstance(v, np.ndarray) and len(v) == len(ytr)
                  else v) for k, v in sl_tr.items()}
    sub_va = {k: (v[iva] if isinstance(v, np.ndarray) and len(v) == len(yva)
                  else v) for k, v in sl_va.items()}
    proba, n_tr = fit_eval(cache, sub_tr, sub_va, ytr[itr], yva[iva], stride)
    mi_nat, mi_bal = mi_pair(yva[iva], proba)
    nulls = [mi_pair(yva[iva], np.roll(proba, o, axis=0))
             for o in null_offsets(len(iva))]
    return dict(mi_nat=mi_nat,
                mi_nat_p95=float(np.percentile([a for a, _ in nulls], 95)),
                mi_bal=mi_bal,
                mi_bal_p95=float(np.percentile([b for _, b in nulls], 95)),
                n_tr=n_tr, n_va=len(iva))


def part_b(cache, stride):
    rows = []
    out = REPORTS / "stage6_g2_pairtest.tsv"
    for fi, fold in enumerate(FOLDS):
        sl = {s: load_slice(fold, s, cache) for s in ("train", "valid")}
        ta = {s: pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6_ta_targets_{fold}_{s}.parquet")
            for s in ("train", "valid")}
        s5 = {s: pd.read_parquet(
            REPO_ROOT / "Datas" / f"s5_labels_{fold}_{s}_d1.parquet")
            for s in ("train", "valid")}
        for s in ("train", "valid"):
            assert (pd.to_datetime(ta[s]["ts"]).to_numpy()
                    == sl[s]["ts"]).all()
            assert (pd.to_datetime(s5[s]["ts"]).to_numpy()
                    == sl[s]["ts"]).all()
        arms = [c for c in ta["train"].columns if c != "ts"]
        for pi, arm in enumerate(arms):
            refs = [PRIMARY_REF] + ([SECONDARY_REF] if arm in SURVIVORS else [])
            for ref in refs:
                t0 = time.time()
                yA = {s: ta[s][arm].to_numpy(int) + 1
                      for s in ("train", "valid")}
                yR = {s: s5[s][ref].to_numpy(int) + 1
                      for s in ("train", "valid")}
                quota = {s: np.minimum(np.bincount(yA[s], minlength=3),
                                       np.bincount(yR[s], minlength=3))
                         for s in ("train", "valid")}
                res = {}
                for tag, yy in (("A", yA), ("ref", yR)):
                    rng = np.random.default_rng([8, pi, fi])
                    res[tag] = mi_on_subsample(
                        cache, sl["train"], sl["valid"],
                        yy["train"], yy["valid"],
                        quota["train"], quota["valid"], rng, stride)
                rows.append(dict(
                    arm=arm, ref=ref, fold=fold,
                    n_tr=res["A"]["n_tr"], n_va=res["A"]["n_va"],
                    mi_nat_A=round(res["A"]["mi_nat"], 5),
                    mi_nat_A_p95=round(res["A"]["mi_nat_p95"], 5),
                    mi_nat_ref=round(res["ref"]["mi_nat"], 5),
                    mi_nat_ref_p95=round(res["ref"]["mi_nat_p95"], 5),
                    d_mi_nat=round(res["A"]["mi_nat"]
                                   - res["ref"]["mi_nat"], 5),
                    mi_bal_A=round(res["A"]["mi_bal"], 5),
                    mi_bal_ref=round(res["ref"]["mi_bal"], 5),
                    d_mi_bal=round(res["A"]["mi_bal"]
                                   - res["ref"]["mi_bal"], 5),
                ))
                print(f"  [B] {arm} vs {ref} {fold}: "
                      f"A {res['A']['mi_nat']:+.4f} ref "
                      f"{res['ref']['mi_nat']:+.4f} Δ "
                      f"{rows[-1]['d_mi_nat']:+.4f} "
                      f"(n_va {res['A']['n_va']}, "
                      f"{time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(f"[B done] {out}")


# ── Part C — 配對鑑別 probe（kept vs masked 段、進度對齊）────────────────────

def seg_samples(raw: np.ndarray, base: np.ndarray, pos, ok, p: float):
    """回傳 (X_idx, dir, y_bin)：每段於進度 p 處 bar 的 cache 列索引。
    y_bin：kept ±1 段 = 1（乾淨趨勢）、masked(2) 段 = 0（被濾反轉）。
    方向欄兩類皆取 s5 base 標籤之段首方向（masked 段原方向由 base 回收，
    避免方向欄成為 label 洩漏通道）。"""
    idxs, dirs, ys = [], [], []
    t_clean = np.where(raw == 2, 0, raw).astype(float)
    for s, e, v in runs_of(t_clean):
        k = min(e - 1, max(s + 1, s + int((e - s) * p)))
        if ok[k]:
            idxs.append(pos[k])
            dirs.append(float(base[s]))
            ys.append(1)
    t_mask = np.where(raw == 2, 1.0, 0.0)
    for s, e, _ in runs_of(t_mask):
        k = min(e - 1, max(s + 1, s + int((e - s) * p)))
        if ok[k]:
            idxs.append(pos[k])
            dirs.append(float(base[s]))
            ys.append(0)
    return (np.asarray(idxs, dtype=int), np.asarray(dirs),
            np.asarray(ys, dtype=int))


def part_c(cache, stride):
    rows = []
    out = REPORTS / "stage6_g2_pairdisc.tsv"
    for fold in FOLDS:
        sl = {s: load_slice(fold, s, cache) for s in ("train", "valid")}
        lab = {s: pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6_labels_{fold}_{s}_d1.parquet")
            for s in ("train", "valid")}
        base5 = {s: pd.read_parquet(
            REPO_ROOT / "Datas" / f"s5_labels_{fold}_{s}_d1.parquet")
            for s in ("train", "valid")}
        for s in ("train", "valid"):
            assert (pd.to_datetime(lab[s]["ts"]).to_numpy()
                    == sl[s]["ts"]).all()
            assert (pd.to_datetime(base5[s]["ts"]).to_numpy()
                    == sl[s]["ts"]).all()
        for arm in PAIRDISC_ARMS:
            base_col = "_".join(arm.split("_")[:3])       # he_W60_n5
            for p in PAIRDISC_P:
                t0 = time.time()
                samp = {}
                for s in ("train", "valid"):
                    raw = lab[s][arm].to_numpy(np.int8)
                    base = base5[s][base_col].to_numpy(np.int8)
                    samp[s] = seg_samples(raw, base, sl[s]["pos"],
                                          sl[s]["ok"], p)
                itr, dtr, ytr = samp["train"]
                iva, dva, yva = samp["valid"]
                n_pos, n_neg = int(yva.sum()), int((yva == 0).sum())
                if len(ytr) < 40 or n_pos < 10 or n_neg < 10 \
                        or ytr.sum() < 10 or (ytr == 0).sum() < 10:
                    rows.append(dict(arm=arm, p=p, fold=fold,
                                     n_tr=len(ytr), n_va=len(yva),
                                     n_va_clean=n_pos, n_va_masked=n_neg,
                                     auc=float("nan"),
                                     auc_null_p95=float("nan"),
                                     verdict="insufficient"))
                    continue
                Xtr = np.column_stack([cache[1][itr], dtr])
                Xva = np.column_stack([cache[1][iva], dva])
                clf = HistGradientBoostingClassifier(**GBDT_KW)
                clf.fit(Xtr, ytr)
                score = clf.predict_proba(Xva)[:, 1]
                auc = ovr_auc(yva, score, 1)
                arm_key = sum(ord(c) for c in arm) % 997
                null_aucs = []
                for d in range(NULL_OFFSETS):
                    rng = np.random.default_rng([12, arm_key,
                                                 int(p * 100), d])
                    null_aucs.append(ovr_auc(rng.permutation(yva), score, 1))
                p95 = float(np.nanpercentile(null_aucs, 95))
                rows.append(dict(
                    arm=arm, p=p, fold=fold, n_tr=len(ytr), n_va=len(yva),
                    n_va_clean=n_pos, n_va_masked=n_neg,
                    auc=round(auc, 4), auc_null_p95=round(p95, 4),
                    verdict="separable" if auc > p95 else "null"))
                print(f"  [C] {arm} p{int(p * 100)} {fold}: AUC {auc:.4f} "
                      f"(null p95 {p95:.4f}) va {n_pos}+/{n_neg}- "
                      f"({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(f"[C done] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--smoke", action="store_true",
                    help="train stride 20 快速驗證")
    args = ap.parse_args()
    stride = 20 if args.smoke else 1
    t0 = time.time()
    cache = load_cache(1)
    print(f"[cache d1] {len(cache[0])} bars × {len(cache[2])} feats", flush=True)
    if "C" in args.part:
        part_c(cache, stride)
    if "A" in args.part:
        part_a(cache, stride)
    if "B" in args.part:
        part_b(cache, stride)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
