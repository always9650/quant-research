"""Feature stability hypothesis-test battery (time-series aware).

針對「walk-forward 下 train/valid 相近但 test 漂移」的特徵篩選問題，
對已 materialize 的 processed cache（如 Datas/BTCUSDT_1min_v3.npy）執行三層檢定：

  ① 分佈穩定性（marginal drift）— 效果量為主，不用 i.i.d. p 值：
       - PSI(dev_early vs dev_late)、PSI(dev vs test)（quantile bins 固定於參照樣本）
       - KS statistic（僅效果量；1MIN 自相關使 p 值虛低，不採）
       - 單變量 domain AUC（Mann-Whitney，等量子抽樣控 n confound）
  ② 關係穩定性（feature → forward return）— 只用 dev 內部資訊：
       - 30 天不重疊 block Spearman IC 序列 + Newey-West HAC t 檢定
       - 符號一致性（block sign vs pooled sign，二項檢定）
       - dev 前/後半 IC 符號一致
       - circular-shift label null（保留自相關的 permutation null，N_OFFSETS 個偏移）
  ③ BH-FDR（per horizon，跨特徵校正 NW p 值）

  最終 frozen-test 一次性 readout：依 dev-only 判準選出的 stable set，在 test 上
  的 IC 符號一致率 vs rejected set（僅報告，不回饋選擇）。

前提假設對應（見對話紀錄 2026-07-06）：
  - 自相關 → 不驗證，直接 HAC / block / circular-shift（第 2 層協定）
  - 平穩性 → 不假設，主判準為 permutation null + 符號一致性（第 3 層協定）
  - label 重疊 → block 間連續、subsample 先算 label 再抽格（L-FF01）

Labels 以 raw Close 計 forward log return（cache 保留原始 OHLC 欄）。

用法：
  uv run python tools/feature_diagnostics/feature_stability_tests.py \
      --npy Datas/BTCUSDT_1min_v3.npy \
      --train-end 2022-01-01 --test-start 2022-01-01 \
      --horizons 1,5,30,60 --out-dir autoresearch/feature_diag/btcusdt_1min/stat_tests
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

SEED = 20260706
HEAD_DROP = 5000          # 頭部 ffill/0 非真實區（長窗 warmup）
MIN_BLOCK_ROWS = 500      # block 內最少（已 subsample）樣本數
PSI_BINS = 10
DIST_SAMPLE = 200_000     # 分佈檢定等量子抽樣上限（控 n confound）
N_OFFSETS = 20            # circular-shift null 偏移數
NW_LAG = 2                # block IC 序列的 NW lag（30 天不重疊 block）
CATEGORICAL_MAX_UNIQUE = 12

BAR_PER_DAY = 1440        # 1MIN


# ── helpers ──────────────────────────────────────────────────────────────────

def _rank(x: np.ndarray) -> np.ndarray:
    """average-rank（Spearman 用）。"""
    return stats.rankdata(x, method="average")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return np.nan
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 30:
        return np.nan
    return _corr(_rank(x[m]), _rank(y[m]))


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    """Population Stability Index；bins 固定於 ref 的 quantiles。

    近三值/類別特徵（nunique 小）改用值頻率。
    """
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 100 or len(cur) < 100:
        return np.nan
    uniq = np.unique(ref)
    if len(uniq) <= CATEGORICAL_MAX_UNIQUE:
        cats = uniq
        p = np.array([(ref == c).mean() for c in cats])
        q = np.array([(cur == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, PSI_BINS + 1)))
        if len(edges) < 3:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(ref, bins=edges)[0] / len(ref)
        q = np.histogram(cur, bins=edges)[0] / len(cur)
    eps = 1e-6
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(((q - p) * np.log(q / p)).sum())


def domain_auc(ref: np.ndarray, cur: np.ndarray, rng: np.random.Generator) -> float:
    """單變量 domain-classifier AUC（Mann-Whitney）；等量子抽樣控 n。"""
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    n = min(len(ref), len(cur), DIST_SAMPLE)
    if n < 100:
        return np.nan
    a = rng.choice(ref, n, replace=False)
    b = rng.choice(cur, n, replace=False)
    r = _rank(np.concatenate([a, b]))
    auc = (r[:n].sum() - n * (n + 1) / 2) / (n * n)
    return float(max(auc, 1 - auc))


def ks_stat(ref: np.ndarray, cur: np.ndarray, rng: np.random.Generator) -> float:
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    n = min(len(ref), len(cur), DIST_SAMPLE)
    if n < 100:
        return np.nan
    a = rng.choice(ref, n, replace=False)
    b = rng.choice(cur, n, replace=False)
    return float(stats.ks_2samp(a, b).statistic)


def nw_tstat(series: np.ndarray, lag: int = NW_LAG) -> tuple[float, float]:
    """Newey-West HAC t 檢定 H0: mean=0。回傳 (t, two-sided p, 正態近似)。"""
    s = series[np.isfinite(series)]
    n = len(s)
    if n < 8:
        return np.nan, np.nan
    mu = s.mean()
    e = s - mu
    lrv = (e * e).mean()
    for k in range(1, min(lag, n - 1) + 1):
        w = 1 - k / (lag + 1)
        lrv += 2 * w * (e[k:] * e[:-k]).mean()
    lrv = max(lrv, 1e-18)
    t = mu / np.sqrt(lrv / n)
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return float(t), float(p)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values（NaN 保留）。"""
    q = np.full_like(pvals, np.nan, dtype=float)
    m = np.isfinite(pvals)
    p = pvals[m]
    n = len(p)
    if n == 0:
        return q
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    q[m] = out
    return q


def circular_null_p(rx: np.ndarray, ry: np.ndarray, real_ic: float,
                    rng: np.random.Generator) -> tuple[float, float]:
    """circular-shift null：label rank 序列循環平移，保留兩序列各自自相關。

    回傳 (p_null, null |IC| 95 分位)。p = (1 + #{|null|>=|real|}) / (1 + N)。
    """
    n = len(ry)
    if n < 1000 or not np.isfinite(real_ic):
        return np.nan, np.nan
    lo = max(100, n // 20)
    offsets = rng.integers(lo, n - lo, size=N_OFFSETS)
    rxc = rx - rx.mean()
    ryc = ry - ry.mean()
    denom = rx.std() * ry.std() * n
    nulls = np.array([
        abs(float(np.dot(rxc, np.roll(ryc, int(k)))) / denom) for k in offsets
    ])
    p = (1 + (nulls >= abs(real_ic)).sum()) / (1 + N_OFFSETS)
    return float(p), float(np.quantile(nulls, 0.95))


# ── main ─────────────────────────────────────────────────────────────────────

@dataclass
class Split:
    dev: np.ndarray       # bool mask
    test: np.ndarray


def load_cache(npy_path: str) -> tuple[pd.DataFrame, list[str]]:
    cols_path = os.path.splitext(npy_path)[0] + ".txt"
    with open(cols_path) as f:
        cols = [line.strip() for line in f if line.strip()]
    arr = np.load(npy_path, allow_pickle=True)
    if arr.shape[1] != len(cols):
        raise ValueError(f"欄位數不符: npy {arr.shape[1]} vs txt {len(cols)}")
    df = pd.DataFrame(arr, columns=cols)
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Date"] = pd.to_datetime(df["Date"], unit="s")
    return df.iloc[HEAD_DROP:].reset_index(drop=True), cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True)
    ap.add_argument("--train-end", default="2022-01-01")
    ap.add_argument("--test-start", default="2022-01-01")
    ap.add_argument("--horizons", default="1,5,30,60")
    ap.add_argument("--block-days", type=int, default=30)
    ap.add_argument("--subsample", type=int, default=10,
                    help="IC 取樣格間距（label 先算後抽格，L-FF01）")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    horizons = [int(h) for h in args.horizons.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"載入 {args.npy} ...", flush=True)
    df, cols = load_cache(args.npy)
    non_feature = {"Date", "Open", "High", "Low", "Close", "Volume"}
    features = [c for c in cols if c not in non_feature]
    print(f"rows={len(df)}  features={len(features)}", flush=True)

    close = df["Close"].to_numpy(dtype=float)
    dates = df["Date"]
    labels: dict[int, np.ndarray] = {}
    for h in horizons:
        y = np.full(len(df), np.nan)
        y[:-h] = np.log(close[h:] / close[:-h])
        labels[h] = y

    dev_mask = (dates < pd.Timestamp(args.train_end)).to_numpy()
    test_mask = (dates >= pd.Timestamp(args.test_start)).to_numpy()
    dev_idx = np.where(dev_mask)[0]
    test_idx = np.where(test_mask)[0]
    half = len(dev_idx) // 2
    early_idx, late_idx = dev_idx[:half], dev_idx[half:]
    print(f"dev={len(dev_idx)}  (early/late={half}/{len(dev_idx)-half})  "
          f"test={len(test_idx)}", flush=True)

    # IC 取樣格（label 已算好才抽格）
    grid_dev = dev_idx[::args.subsample]
    grid_early = early_idx[::args.subsample]
    grid_late = late_idx[::args.subsample]
    grid_test = test_idx[::args.subsample]

    # 30 天不重疊 block（依 bar 數切，資料連續近似 calendar）
    block_len = args.block_days * BAR_PER_DAY // args.subsample
    n_blocks = len(grid_dev) // block_len
    print(f"blocks={n_blocks} × {block_len} sampled rows "
          f"({args.block_days}d each)", flush=True)

    # ── ① 分佈穩定性 ────────────────────────────────────────────────────────
    dist_rows = []
    fmat = df[features].to_numpy(dtype=float)
    for j, feat in enumerate(features):
        x = fmat[:, j]
        dist_rows.append({
            "feature": feat,
            "psi_early_late": psi(x[early_idx], x[late_idx]),
            "psi_dev_test": psi(x[dev_idx], x[test_idx]),
            "ks_dev_test": ks_stat(x[dev_idx], x[test_idx], rng),
            "auc_early_late": domain_auc(x[early_idx], x[late_idx], rng),
            "auc_dev_test": domain_auc(x[dev_idx], x[test_idx], rng),
        })
        if (j + 1) % 20 == 0:
            print(f"  分佈檢定 {j+1}/{len(features)}", flush=True)
    dist_df = pd.DataFrame(dist_rows)
    dist_df["drift_flag"] = (
        (dist_df["psi_dev_test"] > 0.25) | (dist_df["auc_dev_test"] > 0.60)
    )
    dist_path = os.path.join(args.out_dir, "distribution_stability.tsv")
    dist_df.to_csv(dist_path, sep="\t", index=False, float_format="%.4f")
    print(f"① 分佈穩定性 → {dist_path}", flush=True)

    # ── ② 關係穩定性 ────────────────────────────────────────────────────────
    rel_rows = []
    for h in horizons:
        y = labels[h]
        y_dev, y_early, y_late, y_test = (
            y[grid_dev], y[grid_early], y[grid_late], y[grid_test])
        # label ranks（有限值 mask 每特徵略異，label 端 NaN 只在尾端 h bars — 統一遮）
        for j, feat in enumerate(features):
            x = fmat[:, j]
            x_dev = x[grid_dev]
            m = np.isfinite(x_dev) & np.isfinite(y_dev)
            if m.sum() < 5000:
                continue
            rx, ry = _rank(x_dev[m]), _rank(y_dev[m])
            ic_pooled = _corr(rx, ry)

            # block IC 序列
            block_ics = []
            for b in range(n_blocks):
                sl = slice(b * block_len, (b + 1) * block_len)
                xb, yb = x_dev[sl], y_dev[sl]
                mb = np.isfinite(xb) & np.isfinite(yb)
                if mb.sum() < MIN_BLOCK_ROWS:
                    block_ics.append(np.nan)
                    continue
                block_ics.append(spearman(xb, yb))
            block_ics = np.array(block_ics)
            valid = block_ics[np.isfinite(block_ics)]
            t_nw, p_nw = nw_tstat(block_ics)
            pooled_sign = np.sign(ic_pooled) if np.isfinite(ic_pooled) else 0
            n_agree = int((np.sign(valid) == pooled_sign).sum()) if pooled_sign else 0
            sign_consist = n_agree / len(valid) if len(valid) else np.nan
            p_binom = (stats.binomtest(n_agree, len(valid), 0.5).pvalue
                       if len(valid) >= 8 else np.nan)

            ic_early = spearman(x[grid_early], y_early)
            ic_late = spearman(x[grid_late], y_late)
            el_agree = (np.isfinite(ic_early) and np.isfinite(ic_late)
                        and np.sign(ic_early) == np.sign(ic_late))

            p_null, null_q95 = circular_null_p(rx, ry, ic_pooled, rng)
            ic_test = spearman(x[grid_test], y_test)

            rel_rows.append({
                "feature": feat, "horizon": h,
                "ic_dev": ic_pooled, "ic_early": ic_early, "ic_late": ic_late,
                "early_late_sign_agree": bool(el_agree),
                "n_blocks": len(valid), "ic_block_mean": valid.mean() if len(valid) else np.nan,
                "ic_block_std": valid.std() if len(valid) else np.nan,
                "t_nw": t_nw, "p_nw": p_nw,
                "sign_consistency": sign_consist, "p_sign_binom": p_binom,
                "p_null_circ": p_null, "null_q95": null_q95,
                "ic_test": ic_test,   # 僅 frozen readout，不參與 verdict
            })
        print(f"② 關係穩定性 h={h} 完成", flush=True)

    rel_df = pd.DataFrame(rel_rows)

    # ── ③ BH-FDR per horizon（校正 NW p）+ verdict ───────────────────────────
    rel_df["q_nw"] = np.nan
    for h in horizons:
        m = rel_df["horizon"] == h
        rel_df.loc[m, "q_nw"] = bh_fdr(rel_df.loc[m, "p_nw"].to_numpy())

    drift_map = dict(zip(dist_df["feature"], dist_df["drift_flag"]))

    def verdict(r) -> str:
        beats_null = np.isfinite(r["p_null_circ"]) and r["p_null_circ"] <= 0.05
        fdr_ok = np.isfinite(r["q_nw"]) and r["q_nw"] <= 0.10
        stable_sign = (r["early_late_sign_agree"]
                       and np.isfinite(r["sign_consistency"])
                       and r["sign_consistency"] >= 0.70)
        if not beats_null:
            return "no_power"
        if not stable_sign:
            return "unstable_flip"
        if not fdr_ok:
            return "weak"
        return "stable_drifted" if drift_map.get(r["feature"], False) else "stable"

    rel_df["verdict"] = rel_df.apply(verdict, axis=1)
    rel_path = os.path.join(args.out_dir, "relation_stability.tsv")
    rel_df.to_csv(rel_path, sep="\t", index=False, float_format="%.5f")
    print(f"②③ 關係穩定性 + FDR → {rel_path}", flush=True)

    # ── frozen-test readout：stable set vs others 的 test 符號一致率 ─────────
    summary_lines = []
    for h in horizons:
        sub = rel_df[rel_df["horizon"] == h]
        stable = sub[sub["verdict"].isin(["stable", "stable_drifted"])]
        rest = sub[~sub["verdict"].isin(["stable", "stable_drifted"])]

        def agree_rate(g):
            gg = g[np.isfinite(g["ic_test"]) & np.isfinite(g["ic_dev"])]
            if len(gg) == 0:
                return np.nan, 0
            return ((np.sign(gg["ic_dev"]) == np.sign(gg["ic_test"])).mean(),
                    len(gg))

        a_s, n_s = agree_rate(stable)
        a_r, n_r = agree_rate(rest)
        summary_lines.append(
            f"h={h}: stable={n_s} 檔 dev→test 符號一致率={a_s if n_s else float('nan'):.2f}"
            f" | mean|IC_test|={stable['ic_test'].abs().mean() if n_s else float('nan'):.4f}"
            f" ;; rest={n_r} 檔 一致率={a_r if n_r else float('nan'):.2f}"
            f" | mean|IC_test|={rest['ic_test'].abs().mean() if n_r else float('nan'):.4f}")
    summary = "\n".join(summary_lines)
    print(summary, flush=True)
    with open(os.path.join(args.out_dir, "frozen_test_readout.txt"), "w") as f:
        f.write(summary + "\n")
    print("完成。", flush=True)


if __name__ == "__main__":
    sys.exit(main())
