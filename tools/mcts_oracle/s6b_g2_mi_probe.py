#!/usr/bin/env python
"""Stage 6b §5 — G2：MI probe＋等量下採樣配對＋好/壞觸發配對鑑別（無臂級 kill）。

spec：PROMPT_stage6b.md §5（預註冊 27c660b）；儀器沿 S6 spec §4＋§8 逐字
（s5_g2_mi_probe 協定：HGB GBDT_KW seed 0、MI_LB mi_nat/mi_bal 各配 20-offset
circular-roll null、one-vs-rest AUC、交集統計；capture 負/負禁經濟解讀、
circular-roll null 對長 run 標籤失鑑別力——L-S6-02 紀律照用）。

臂集（預註冊規則）：G0∩G1 存活臂中每 (src × exit × ΔW) cell 取代表 1 臂
——(n=3, c40) 優先，缺格取最近（主序 |n−3|、次序 |κ−40|、tie 取 n 小）；
另 κ-sweep：donch×he×d1W60 n=3 全存活 κ 格點對 c40 等量配對。

  A) MI probe：教材語意三類（active-0=3 → 0）；obs d1=1min v5、d15=15min v5。
  B) 等量配對：主對照 S5 he_d1W300_n3（全代表臂）；次對照 he_d1W60_n3
     （掛 d1W60 臂）；κ-sweep 對 c40。per (pair×fold) 各類
     n_c = min(兩側 count)，deterministic 下採樣（rng [8, pair, fold]，
     保持時間序）→ 兩側各自重 fit；Δmi = 6b臂 − ref。
  C) 配對鑑別：好觸發（±1）vs 壞觸發（active-0）每觸發一列，取樣點 =
     進場格（決策點）v5 特徵＋方向欄（觸發方向，兩類同源）；GBDT 二分類
     train fit → valid AUC；null = label-shuffled 20 draws p95；
     裁決（S6 §4 凍結）：AUC > null p95 於 ≥3/4 folds → 可分。

輸出：reports/stage6b_g2_mi.tsv / stage6b_g2_pairtest.tsv /
      stage6b_g2_pairdisc.tsv / stage6b_g2_arms.json

執行（repo root）：
  uv run python tools/mcts_oracle/s6b_g2_mi_probe.py [--part C A B] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from tools.mcts_oracle.dh_constrained_dp import replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import (  # noqa: E402
    GBDT_KW, NULL_OFFSETS, align_features, intersect_stats, load_cache,
    mi_pair, null_offsets, ovr_auc)

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
FOLDS = ("F1", "F2", "F3", "F4")
ARM_RE = re.compile(r"^s6b_(\w+?)_(he|mfe)_(d1W60|d15W300)_n(\d)_c(\d+)$")
SRC_ORDER = ("donch", "zz", "engulf", "demo")
PRIMARY_REF = ("s5", "he_W300_n3", 1)
SECONDARY_REF = ("s5", "he_W60_n3", 1)
SWEEP_CELL = ("donch", "he", "d1W60")


def parse_arm(arm):
    src, exit_name, dw, n_s, ktag = ARM_RE.match(arm).groups()
    return dict(arm=arm, src=src, exit=exit_name, dw=dw,
                delta=1 if dw == "d1W60" else 15,
                n=int(n_s), k=int(ktag),
                col=f"{src}_{exit_name}_n{n_s}_c{ktag}")


def select_arms():
    """代表臂（每 cell 1）＋κ-sweep 臂。回傳 (reps, sweep_pairs)。"""
    surv = [parse_arm(a) for a in json.loads(
        (REPORTS / "stage6b_survivors.json").read_text())]
    reps = []
    for src, ex, dw in product(SRC_ORDER, ("he", "mfe"), ("d1W60", "d15W300")):
        cands = [a for a in surv
                 if (a["src"], a["exit"], a["dw"]) == (src, ex, dw)]
        if not cands:
            print(f"  [cell empty] {src}_{ex}_{dw}（無存活臂，略過）")
            continue
        cands.sort(key=lambda a: (abs(a["n"] - 3), abs(a["k"] - 40), a["n"]))
        reps.append(cands[0])
    sweep_ref = next((a for a in surv
                      if (a["src"], a["exit"], a["dw"]) == SWEEP_CELL
                      and a["n"] == 3 and a["k"] == 40), None)
    sweep_pairs = []
    if sweep_ref:
        for a in surv:
            if ((a["src"], a["exit"], a["dw"]) == SWEEP_CELL and a["n"] == 3
                    and a["k"] != 40):
                sweep_pairs.append((a, sweep_ref))
    return reps, sweep_pairs


def load_slices(fold, delta, cache):
    out = {}
    for split in ("train", "valid"):
        ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
        ts_g, r_g = block_reduce(r, ts, delta)
        pos, ok = align_features(delta, ts_g, cache)
        assert ok.mean() > 0.98, f"{fold}/{split} d{delta} join {ok.mean():.3f}"
        out[split] = dict(ts=ts_g, r=r_g, pos=pos, ok=ok,
                          S=np.concatenate([[0.0], np.cumsum(r_g)]))
    return out


def teach_y(lab_col: np.ndarray) -> np.ndarray:
    """{−1,0,1,3} → 教材三類 y ∈ {0,1,2}（active-0 → 1=flat）。"""
    t = np.where(lab_col == 3, 0, lab_col).astype(int)
    return t + 1


def fit_eval(cache, sl_tr, sl_va, ytr, yva, stride=1):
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


# ── Part A ───────────────────────────────────────────────────────────────────

def part_a(reps, caches, stride):
    rows = []
    out = REPORTS / "stage6b_g2_mi.tsv"
    for fold in FOLDS:
        sls = {d: load_slices(fold, d, caches[d]) for d in (1, 15)}
        labs = {(d, s): pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6b_labels_{fold}_{s}_d{d}.parquet")
            for d in (1, 15) for s in ("train", "valid")}
        for a in reps:
            t0 = time.time()
            d = a["delta"]
            sl = sls[d]
            ytr = teach_y(labs[(d, "train")][a["col"]].to_numpy(np.int8))
            yva = teach_y(labs[(d, "valid")][a["col"]].to_numpy(np.int8))
            proba, n_tr = fit_eval(caches[d], sl["train"], sl["valid"],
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
                arm=a["arm"], fold=fold, n_tr=n_tr, n_va=len(yva),
                flat_frac=round(float((yva == 1).mean()), 4),
                mi_nat=round(mi_nat, 5),
                mi_nat_p95=round(float(np.percentile(
                    [x for x, _ in nulls], 95)), 5),
                mi_bal=round(mi_bal, 5),
                mi_bal_p95=round(float(np.percentile(
                    [y for _, y in nulls], 95)), 5),
                auc_p1=round(ovr_auc(yva, proba[:, 2], 2), 4),
                auc_m1=round(ovr_auc(yva, proba[:, 0], 0), 4),
                bal_acc=round(float(np.mean([
                    (pred[demo == c] == c).mean()
                    for c in (-1, 0, 1) if (demo == c).any()])), 4),
                pred_net_bps=round(rep_p["net"] * 1e4, 1),
                teach_net_bps=round(rep_d["net"] * 1e4, 1),
                capture=round(rep_p["net"] / rep_d["net"], 4)
                if rep_d["net"] else float("nan"),
                seg_hit_null_p95=round(float(np.percentile(hit_nulls, 95)), 4)
                if hit_nulls else float("nan"),
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in ist.items()},
            ))
            print(f"  [A] {a['arm']} {fold}: mi_nat {mi_nat:+.4f}"
                  f"(p95 {rows[-1]['mi_nat_p95']:+.4f})"
                  f" hit {ist['seg_hit_rate']:.3f}"
                  f"(null {rows[-1]['seg_hit_null_p95']:.3f})"
                  f" ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(f"[A done] {out}")


# ── Part B ───────────────────────────────────────────────────────────────────

def subsample_idx(y, quota, rng):
    keep = []
    for c in range(3):
        idx = np.flatnonzero(y == c)
        q = int(min(quota[c], len(idx)))
        if q > 0:
            keep.append(rng.choice(idx, size=q, replace=False))
    return np.sort(np.concatenate(keep)) if keep else np.empty(0, dtype=int)


def side_mi(cache, sl, y, quota, rng, stride):
    idx = {s: subsample_idx(y[s], quota[s], rng) for s in ("train", "valid")}
    sub = {}
    for s in ("train", "valid"):
        n = len(y[s])
        sub[s] = {k: (v[idx[s]] if isinstance(v, np.ndarray) and len(v) == n
                      else v) for k, v in sl[s].items()}
    proba, n_tr = fit_eval(cache, sub["train"], sub["valid"],
                           y["train"][idx["train"]],
                           y["valid"][idx["valid"]], stride)
    yv = y["valid"][idx["valid"]]
    mi_nat, mi_bal = mi_pair(yv, proba)
    nulls = [mi_pair(yv, np.roll(proba, o, axis=0))
             for o in null_offsets(len(yv))]
    return dict(mi_nat=mi_nat, mi_bal=mi_bal,
                mi_nat_p95=float(np.percentile([x for x, _ in nulls], 95)),
                n_tr=n_tr, n_va=len(yv))


def part_b(reps, sweep_pairs, caches, stride):
    # pair 列表：(6b 臂, ref 描述, kind)；ref = ("s5", col, delta) 或 6b arm dict
    pairs = []
    for a in reps:
        pairs.append((a, PRIMARY_REF, "s5_main"))
        if a["dw"] == "d1W60":
            pairs.append((a, SECONDARY_REF, "s5_w60"))
    for a, ref in sweep_pairs:
        pairs.append((a, ref, "kappa_sweep"))
    rows = []
    out = REPORTS / "stage6b_g2_pairtest.tsv"
    for fi, fold in enumerate(FOLDS):
        sls = {d: load_slices(fold, d, caches[d]) for d in (1, 15)}
        labs = {(d, s): pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6b_labels_{fold}_{s}_d{d}.parquet")
            for d in (1, 15) for s in ("train", "valid")}
        s5 = {s: pd.read_parquet(
            REPO_ROOT / "Datas" / f"s5_labels_{fold}_{s}_d1.parquet")
            for s in ("train", "valid")}
        for pi, (a, ref, kind) in enumerate(pairs):
            t0 = time.time()
            dA = a["delta"]
            yA = {s: teach_y(labs[(dA, s)][a["col"]].to_numpy(np.int8))
                  for s in ("train", "valid")}
            if isinstance(ref, dict):
                ref_name, dR = ref["arm"], ref["delta"]
                yR = {s: teach_y(labs[(dR, s)][ref["col"]].to_numpy(np.int8))
                      for s in ("train", "valid")}
            else:
                _, ref_col, dR = ref
                ref_name = f"s5_{ref_col}"
                yR = {s: s5[s][ref_col].to_numpy(int) + 1
                      for s in ("train", "valid")}
            quota = {s: np.minimum(np.bincount(yA[s], minlength=3),
                                   np.bincount(yR[s], minlength=3))
                     for s in ("train", "valid")}
            res = {}
            for tag, yy, dd in (("A", yA, dA), ("ref", yR, dR)):
                rng = np.random.default_rng([8, pi, fi])
                res[tag] = side_mi(caches[dd], sls[dd], yy, quota, rng, stride)
            rows.append(dict(
                arm=a["arm"], ref=ref_name, kind=kind, fold=fold,
                n_tr=res["A"]["n_tr"], n_va=res["A"]["n_va"],
                mi_nat_A=round(res["A"]["mi_nat"], 5),
                mi_nat_A_p95=round(res["A"]["mi_nat_p95"], 5),
                mi_nat_ref=round(res["ref"]["mi_nat"], 5),
                mi_nat_ref_p95=round(res["ref"]["mi_nat_p95"], 5),
                d_mi_nat=round(res["A"]["mi_nat"] - res["ref"]["mi_nat"], 5),
                mi_bal_A=round(res["A"]["mi_bal"], 5),
                mi_bal_ref=round(res["ref"]["mi_bal"], 5),
                d_mi_bal=round(res["A"]["mi_bal"] - res["ref"]["mi_bal"], 5),
            ))
            print(f"  [B] {a['arm']} vs {ref_name} {fold}: "
                  f"A {res['A']['mi_nat']:+.4f} ref {res['ref']['mi_nat']:+.4f}"
                  f" Δ {rows[-1]['d_mi_nat']:+.4f}"
                  f" (n_va {res['A']['n_va']}, {time.time() - t0:.0f}s)",
                  flush=True)
            pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(f"[B done] {out}")


# ── Part C ───────────────────────────────────────────────────────────────────

def trig_samples(trig, col, pos, ok):
    g = trig[trig["col"] == col]
    s_arr = g["s"].to_numpy(int)
    m = ok[s_arr]
    return (pos[s_arr[m]], g["v"].to_numpy(float)[m],
            g["good"].to_numpy(bool)[m].astype(int))


def part_c(reps, caches, stride):
    rows = []
    out = REPORTS / "stage6b_g2_pairdisc.tsv"
    for fold in FOLDS:
        sls = {d: load_slices(fold, d, caches[d]) for d in (1, 15)}
        trigs = {(d, s): pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6b_trigs_{fold}_{s}_d{d}.parquet")
            for d in (1, 15) for s in ("train", "valid")}
        for a in reps:
            t0 = time.time()
            d = a["delta"]
            samp = {s: trig_samples(trigs[(d, s)], a["col"],
                                    sls[d][s]["pos"], sls[d][s]["ok"])
                    for s in ("train", "valid")}
            itr, dtr, ytr = samp["train"]
            iva, dva, yva = samp["valid"]
            n_pos, n_neg = int(yva.sum()), int((yva == 0).sum())
            if len(ytr) < 40 or n_pos < 10 or n_neg < 10 \
                    or ytr.sum() < 10 or (ytr == 0).sum() < 10:
                rows.append(dict(arm=a["arm"], fold=fold,
                                 n_tr=len(ytr), n_va=len(yva),
                                 n_va_good=n_pos, n_va_bad=n_neg,
                                 auc=float("nan"),
                                 auc_null_p95=float("nan"),
                                 verdict="insufficient"))
                continue
            Xtr = np.column_stack([caches[d][1][itr], dtr])
            Xva = np.column_stack([caches[d][1][iva], dva])
            clf = HistGradientBoostingClassifier(**GBDT_KW)
            clf.fit(Xtr, ytr)
            score = clf.predict_proba(Xva)[:, 1]
            auc = ovr_auc(yva, score, 1)
            arm_key = sum(ord(c) for c in a["arm"]) % 997
            null_aucs = []
            for dr in range(NULL_OFFSETS):
                rng = np.random.default_rng([12, arm_key, dr])
                null_aucs.append(ovr_auc(rng.permutation(yva), score, 1))
            p95 = float(np.nanpercentile(null_aucs, 95))
            rows.append(dict(
                arm=a["arm"], fold=fold, n_tr=len(ytr), n_va=len(yva),
                n_va_good=n_pos, n_va_bad=n_neg,
                auc=round(auc, 4), auc_null_p95=round(p95, 4),
                verdict="separable" if auc > p95 else "null"))
            print(f"  [C] {a['arm']} {fold}: AUC {auc:.4f} "
                  f"(null p95 {p95:.4f}) va {n_pos}+/{n_neg}- "
                  f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(f"[C done] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["C", "A", "B"])
    ap.add_argument("--smoke", action="store_true",
                    help="train stride 20 快速驗證")
    args = ap.parse_args()
    stride = 20 if args.smoke else 1
    t0 = time.time()
    reps, sweep_pairs = select_arms()
    print(f"[arms] reps {len(reps)} + sweep {len(sweep_pairs)}")
    (REPORTS / "stage6b_g2_arms.json").write_text(json.dumps(
        dict(reps=[a["arm"] for a in reps],
             sweep=[a["arm"] for a, _ in sweep_pairs]), indent=1))
    caches = {1: load_cache(1), 15: load_cache(15)}
    for d in (1, 15):
        print(f"[cache d{d}] {len(caches[d][0])} bars × "
              f"{len(caches[d][2])} feats", flush=True)
    if "C" in args.part:
        part_c(reps, caches, stride)
    if "A" in args.part:
        part_a(reps, caches, stride)
    if "B" in args.part:
        part_b(reps, sweep_pairs, caches, stride)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
