#!/usr/bin/env python
"""Stage 5 §3 G2 — MI probe（期望校準非否決）＋交集率天花板。

spec：PROMPT_stage5_costmult_demo.md §3 G2 + §7 執行參數 addendum（預註冊）。

每 (臂 × fold)：HGB 自然先驗 fit（train 段 demo 三類標籤 × market-only v5 特徵）
→ valid 段評估：
  - MI_LB = H(y) − CE（Barber–Agakov；mi_nat 自然權重 / mi_bal 以 (1/3)/π_y
    樣本權重對 ln3——單一 fit 雙權重評估，鏡像 L-IMB01）；null = 20 個
    deterministic circular-roll offsets（roll proba 對 label），各配自身 p95。
  - one-vs-rest AUC（+1/−1）、balanced accuracy。
  - 交集率（G3 預測天花板）：argmax 路徑活躍區間 ⊆ demo 段（±2 bar 容差）且
    區間單獨重放（gross − c_rt）> 0 → 命中；circular-shift null p95；
    capture ratio、demo bar 覆蓋、進場延遲、多空分開。

特徵對齊：d1 = 1min v5 cache ts 直接 join（缺列 pred=0）；d15 = block 決策時點
backward searchsorted 最後一根已完成 15min cache bar（零 lookahead）。

輸出：autoresearch/btcusdt_1min_mcts_oracle/reports/stage5_g2_mi.tsv

執行（repo root）：
  uv run python tools/mcts_oracle/s5_g2_mi_probe.py                 # 全 36 臂
  uv run python tools/mcts_oracle/s5_g2_mi_probe.py --smoke         # 快速驗證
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
from sklearn.metrics import log_loss  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from tools.mcts_oracle.dh_constrained_dp import replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce, COST_RT  # noqa: E402
from tools.mcts_oracle.sequence_joint_probe import NON_FEAT  # noqa: E402

REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
FOLDS = ("F1", "F2", "F3", "F4")
NULL_OFFSETS = 20
TOL = 2                     # 交集 ±bar 容差
GBDT_KW = dict(max_iter=250, learning_rate=0.1, max_depth=None,
               max_leaf_nodes=63, l2_regularization=1.0,
               early_stopping=True, validation_fraction=0.1, random_state=0)


def load_cache(delta: int):
    """回傳 (bar_close_ns int64 sorted, X float32)。bar_close = ts + Δmin。"""
    npy = REPO_ROOT / "Datas" / ("BTCUSDT_1min_v5.npy" if delta == 1
                                 else "BTCUSDT_15min_v5.npy")
    cols = npy.with_suffix(".txt").read_text().split()
    arr = np.load(npy, allow_pickle=True)
    df = pd.DataFrame(arr, columns=cols)
    ts = pd.to_datetime(df["Date"].astype(np.int64), unit="s")
    feat_cols = [c for c in cols if c not in NON_FEAT]
    X = df[feat_cols].to_numpy(np.float32)
    bar_close = (ts.to_numpy().astype("datetime64[ns]")
                 + np.timedelta64(delta, "m")).astype(np.int64)
    order = np.argsort(bar_close)
    return bar_close[order], X[order], feat_cols


def align_features(delta: int, ts_grid: np.ndarray, cache) -> tuple[np.ndarray, np.ndarray]:
    """grid 每列 → cache 特徵列索引與有效遮罩（零 lookahead）。

    決策時點 = grid ts + 1min（該 1min bar 收盤；d15 block 首 bar 收盤）。
    取 bar_close ≤ 決策時點的最後一根已完成 cache bar；d1 時即 ts 對齊 bar 自身。
    staleness 上限：d1 = 0、d15 < 30min（超過視為缺列）。
    """
    bar_close, _, _ = cache
    decide = ts_grid.astype("datetime64[ns]").astype(np.int64) + 60 * 10 ** 9
    pos = np.searchsorted(bar_close, decide, side="right") - 1
    ok = pos >= 0
    stale_cap = (1 if delta == 1 else 30) * 60 * 10 ** 9
    ok &= (decide - bar_close[np.clip(pos, 0, None)]) < stale_cap
    return pos, ok


def mi_pair(y: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """(mi_nat, mi_bal) in nats。y ∈ {0,1,2}；proba (N,3)。

    類別可缺席（極高覆蓋臂 valid 段 flat 近零）：pi 以 minlength=3 計；
    balanced 參考熵 = ln(k)，k = 在場類數（k=3 時退化為 ln3 標準式）。
    """
    cnt = np.bincount(y, minlength=3)
    pi = cnt / cnt.sum()
    present = pi > 0
    k = int(present.sum())
    h_nat = float(-(pi[present] * np.log(pi[present])).sum())
    mi_nat = h_nat - log_loss(y, proba, labels=[0, 1, 2])
    w = np.zeros(3)
    w[present] = (1.0 / k) / pi[present]
    mi_bal = float(np.log(k)) - log_loss(y, proba, labels=[0, 1, 2],
                                         sample_weight=w[y])
    return float(mi_nat), float(mi_bal)


def ovr_auc(y: np.ndarray, score: np.ndarray, cls: int) -> float:
    yb = y == cls
    if yb.sum() == 0 or yb.sum() == len(yb):
        return float("nan")
    r = rankdata(score)
    u = r[yb].sum() - yb.sum() * (yb.sum() + 1) / 2.0
    return float(u / (yb.sum() * (len(yb) - yb.sum())))


def runs_of(t: np.ndarray) -> list[tuple[int, int, float]]:
    if len(t) == 0:
        return []
    change = np.flatnonzero(t[1:] != t[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(t)]])
    return [(int(s), int(e), float(t[s])) for s, e in zip(starts, ends)
            if t[s] != 0]


def intersect_stats(pred: np.ndarray, demo: np.ndarray, S: np.ndarray) -> dict:
    """交集率（±TOL 容差 ⊆ + 區間單獨重放為正）＋覆蓋/延遲/多空。"""
    p_runs = runs_of(pred)
    d_runs = runs_of(demo)
    d_starts = np.array([s for s, _, _ in d_runs]) if d_runs else np.empty(0)
    hits, delays, hit_l, n_l, hit_s, n_s = 0, [], 0, 0, 0, 0
    for s, e, v in p_runs:
        if v > 0:
            n_l += 1
        else:
            n_s += 1
        net = v * (S[e] - S[s]) - COST_RT
        if net <= 0 or not len(d_runs):
            continue
        # 候選 demo 段：start ≤ s+TOL 的最後數個（⊆ 要求 s ≥ s2−TOL）
        i = int(np.searchsorted(d_starts, s + TOL, side="right")) - 1
        matched = False
        for k in range(max(0, i - 1), i + 1):
            s2, e2, v2 = d_runs[k]
            if v2 == v and s >= s2 - TOL and e <= e2 + TOL:
                matched = True
                delays.append(s - s2)
                break
        if matched:
            hits += 1
            if v > 0:
                hit_l += 1
            else:
                hit_s += 1
    n = len(p_runs)
    return {
        "n_pred_seg": n,
        "seg_hit_rate": hits / n if n else float("nan"),
        "hit_rate_long": hit_l / n_l if n_l else float("nan"),
        "hit_rate_short": hit_s / n_s if n_s else float("nan"),
        "entry_delay_med": float(np.median(delays)) if delays else float("nan"),
        "bar_cov": float((pred[demo != 0] == demo[demo != 0]).mean())
        if (demo != 0).any() else float("nan"),
    }


def null_offsets(n: int) -> list[int]:
    return [max(1, int(n * (k + 1) / (NULL_OFFSETS + 1))) for k in range(NULL_OFFSETS)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=list(FOLDS))
    ap.add_argument("--arms", nargs="+", default=None,
                    help="臂名過濾（label 欄名，如 he_W300_n3）；預設全部")
    ap.add_argument("--deltas", nargs="+", type=int, default=[15, 1])
    ap.add_argument("--smoke", action="store_true",
                    help="train stride 20 快速驗證（不落正式 TSV）")
    args = ap.parse_args()

    rows = []
    out_tsv = REPORTS / ("stage5_g2_mi_smoke.tsv" if args.smoke
                         else "stage5_g2_mi.tsv")
    t_all = time.time()
    for delta in args.deltas:
        cache = load_cache(delta)
        print(f"[cache d{delta}] {len(cache[0])} bars × {len(cache[2])} feats",
              flush=True)
        for fold in args.folds:
            seg = {}
            for split in ("train", "valid"):
                ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
                ts_g, r_g = block_reduce(r, ts, delta)
                lab = pd.read_parquet(
                    REPO_ROOT / "Datas" / f"s5_labels_{fold}_{split}_d{delta}.parquet")
                assert (pd.to_datetime(lab["ts"]).to_numpy() == ts_g).all()
                pos, ok = align_features(delta, ts_g, cache)
                assert ok.mean() > 0.98, f"{fold}/{split} d{delta} join {ok.mean():.3f}"
                seg[split] = dict(lab=lab, r=r_g, pos=pos, ok=ok,
                                  S=np.concatenate([[0.0], np.cumsum(r_g)]))
            arm_cols = [c for c in seg["train"]["lab"].columns if c != "ts"]
            if args.arms:
                arm_cols = [c for c in arm_cols if c in args.arms]
            for col in arm_cols:
                t0 = time.time()
                tr, va = seg["train"], seg["valid"]
                ytr = tr["lab"][col].to_numpy(int) + 1
                yva = va["lab"][col].to_numpy(int) + 1
                Xtr = cache[1][tr["pos"][tr["ok"]]]
                ytr_ok = ytr[tr["ok"]]
                if args.smoke:
                    Xtr, ytr_ok = Xtr[::20], ytr_ok[::20]
                clf = HistGradientBoostingClassifier(**GBDT_KW)
                clf.fit(Xtr, ytr_ok)

                proba = np.full((len(yva), 3), 1 / 3.0)
                p_ok = clf.predict_proba(cache[1][va["pos"][va["ok"]]])
                if p_ok.shape[1] == 3:
                    proba[va["ok"]] = p_ok
                else:                    # 訓練段類別缺失 → 對映 classes_
                    tmp = np.zeros((p_ok.shape[0], 3))
                    tmp[:, clf.classes_.astype(int)] = p_ok
                    proba[va["ok"]] = np.clip(tmp, 1e-9, None)
                mi_nat, mi_bal = mi_pair(yva, proba)
                nulls = [mi_pair(yva, np.roll(proba, o, axis=0))
                         for o in null_offsets(len(yva))]
                mi_nat_p95 = float(np.percentile([a for a, _ in nulls], 95))
                mi_bal_p95 = float(np.percentile([b for _, b in nulls], 95))

                pred = proba.argmax(axis=1).astype(np.int8) - 1
                pred[~va["ok"]] = 0
                demo = (yva - 1).astype(np.int8)
                ist = intersect_stats(pred.astype(float), demo.astype(float),
                                      va["S"])
                hit_nulls = [intersect_stats(
                    np.roll(pred, o).astype(float), demo.astype(float),
                    va["S"])["seg_hit_rate"] for o in null_offsets(len(yva))[:NULL_OFFSETS]]
                rep_p = replay_1x(pred.astype(float), va["r"], COST_PER_SIDE_TAKER)
                rep_d = replay_1x(demo.astype(float), va["r"], COST_PER_SIDE_TAKER)

                W, n_mult = col.split("_")[1][1:], col.split("_")[2][1:]
                rows.append(dict(
                    arm=f"{col.split('_')[0]}_d{delta}W{W}_n{n_mult}",
                    fold=fold, n_tr=len(ytr_ok), n_va=len(yva),
                    flat_frac=round(float((yva == 1).mean()), 4),
                    mi_nat=round(mi_nat, 5), mi_nat_p95=round(mi_nat_p95, 5),
                    mi_bal=round(mi_bal, 5), mi_bal_p95=round(mi_bal_p95, 5),
                    auc_p1=round(ovr_auc(yva, proba[:, 2], 2), 4),
                    auc_m1=round(ovr_auc(yva, proba[:, 0], 0), 4),
                    bal_acc=round(float(np.mean([
                        (pred[demo == c] == c).mean()
                        for c in (-1, 0, 1) if (demo == c).any()])), 4),
                    pred_net_bps=round(rep_p["net"] * 1e4, 1),
                    demo_net_bps=round(rep_d["net"] * 1e4, 1),
                    capture=round(rep_p["net"] / rep_d["net"], 4)
                    if rep_d["net"] else float("nan"),
                    seg_hit_null_p95=round(float(np.percentile(hit_nulls, 95)), 4)
                    if hit_nulls else float("nan"),
                    **{k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in ist.items()},
                ))
                print(f"  {rows[-1]['arm']} {fold}: mi_nat {mi_nat:+.4f}"
                      f"(p95 {mi_nat_p95:+.4f}) mi_bal {mi_bal:+.4f}"
                      f"(p95 {mi_bal_p95:+.4f}) hit {ist['seg_hit_rate']:.3f}"
                      f"(null {rows[-1]['seg_hit_null_p95']:.3f})"
                      f" capture {rows[-1]['capture']:+.4f}"
                      f" ({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(out_tsv, sep="\t", index=False)
    print(f"[write] {out_tsv} ({len(rows)} rows, {time.time() - t_all:.0f}s)")


if __name__ == "__main__":
    main()
