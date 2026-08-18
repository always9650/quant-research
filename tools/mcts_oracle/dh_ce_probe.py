#!/usr/bin/env python
"""Stage 1.5 — 可學性 gate：position-aware CE 探針（PROMPT_oracle_tolerance_explore.md §2/§9-3）。

對過 premium gate 的 (Δ, h) cells × WF fold，量測「受限 oracle 的決策是否可從
observation 判別」——C″ 設計移植（position-aware）+ L-XO01 紀律（oracle 讀數必配
vol-matched null）：

  任務 T（轉換判別）：自由決策點（min-hold 已滿足、可變更倉位）上，分類
     「oracle 此刻變更倉位 vs 續持」。特徵含 position-aware 狀態（前一倉位、
     距上次變更 block 數）——此為合法狀態資訊（RL agent 同樣可見）。
  任務 D（方向判別）：自由決策點上以 **market-only 特徵**分類 post-decision
     目標號 LONG vs SHORT——倉位特徵被排除（FLAT≈0% 時轉換方向由 prev_pos
     決定論翻轉、續持方向由 prev_pos 恆等映射，兩者皆結構性平凡解；
     v2/v3 position-feedback 汙染教訓）。null 用 circular-shift（保留方向
     run 結構；permutation 在持續性標籤下反保守）＋ binomial hit（預登記字面）。

  模型：HistGradientBoosting（同 sequence_joint_probe.run_gbdt 參數；
     capacity_sweep 已證 GBDT≈tiny-Transformer 於此類讀數）。
  特徵：dev OHLCV resample 至 Δ TF → v5 全特徵（§9-4 Δ-重採樣視窗變體；
     causal、同 bar-window 語義沿 gate 002）；決策點以 merge_asof 對齊
     「完成時間 ≤ 決策時點」的最後一根 TF bar（零洩漏）。
  Null：**vol-matched label permutation**——valid 決策點按 trailing RV
     （60 根 1min）十分位分箱，label 於箱內置換、model score 固定，
     200 draws → AUC null 分佈。讀數 = AUC vs null p95 / p-value；
     方向另附 dir_hit binomial p（預登記 §9-3）。
  切分：labels 由 per-segment 獨立 DP 產生（train 段、valid 段各自求解，
     不跨界；train = universe ts < valid_start，valid 沿 wf_folds.json）。

跳過條款：fold 內 trades < 50（premium gate 結構性不足，h≥4320 cells）或
任一類 valid 樣本 < 30 → status=insufficient（不計入 gate 分母以外的宣稱）。

執行（repo root；~2hr 全 grid，背景跑）：
  uv run python tools/mcts_oracle/dh_ce_probe.py --folds F1 F2 F3 F4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from tools.mcts_oracle.dh_constrained_dp import solve_dh  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import (  # noqa: E402
    load_universe, SIGNALS_DIR, FOLDS_JSON, OUT_DIR,
    COST_PER_SIDE_TAKER, DELTAS, HS,
)
from tools.mcts_oracle.sequence_joint_probe_wf import (  # noqa: E402
    load_dev_ohlcv, resample_tf,
)
from tools.mcts_oracle.sequence_joint_probe_wf import build_v5  # noqa: E402

RV_WIN = 60          # trailing realized-vol window（1min bars；沿 exitoracle RV_WIN）
N_VOL_BINS = 10
N_DRAWS = 200
NULL_SEED = 20260812
MIN_CLASS_N = 30
MIN_TRADES = 50
TRAIN_CAP = 200_000
GBDT_KW = dict(max_iter=250, learning_rate=0.1, max_depth=None,
               max_leaf_nodes=63, l2_regularization=1.0,
               early_stopping=True, validation_fraction=0.1, random_state=0)

TF_RULE = {1: "1min", 5: "5min", 15: "15min", 60: "60min", 240: "240min"}


def load_universe_ts(fold: str, signals_dir: Path, segment: str):
    """回傳 (ts, r) — segment ∈ {train, valid}；train = ts < valid_start（同 fold 語義）。"""
    frames = [pd.read_parquet(signals_dir / f"BTCUSDT_1min_D60_{s}.parquet",
                              columns=["ts", "close", "best_target_flat"])
              for s in ("train", "valid")]
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts").reset_index(drop=True)
    m = df["best_target_flat"].to_numpy() >= 0
    spec = json.loads(FOLDS_JSON.read_text())["folds"][fold]
    if segment == "train":
        m &= (df["ts"] < spec["valid_start"]).to_numpy()
    else:
        m &= (df["ts"] >= spec["valid_start"]).to_numpy()
        m &= (df["ts"] < spec["valid_end_excl"]).to_numpy()
    u = df[m].reset_index(drop=True)
    close = u["close"].to_numpy(np.float64)
    r = np.empty(len(u))
    r[:-1] = close[1:] / close[:-1] - 1.0
    r[-1] = 0.0
    ts = pd.to_datetime(u["ts"])
    gap = ts.diff().dt.total_seconds().to_numpy()
    r[np.flatnonzero(gap[1:] > 60.0)] = 0.0
    return ts.to_numpy(), r


def decision_table(r: np.ndarray, ts: np.ndarray, delta: int, h: int) -> pd.DataFrame:
    """解 DP → 自由決策點表：ts、prev_pos、new_pos、transition、blocks_since_change、rv。"""
    res = solve_dh(r, delta, h, cost_per_side=COST_PER_SIDE_TAKER, exposure=1.0)
    bp = res["block_pos"].astype(int)  # 0=S,1=F,2=L
    K, H = res["K"], res["H"]
    prev = np.concatenate([[1], bp[:-1]])          # 起始 FLAT
    change = prev != bp
    # 決策當下「距前一次變更」的 block 數（**不含本次變更**——否則 since=0 ⟺
    # transition，label 直接洩入特徵；初始無變更段 → 視為「很久」= K）
    ar = np.arange(K)
    last_chg = np.maximum.accumulate(np.where(change, ar, -1))
    last_chg_prev = np.concatenate([[-1], last_chg[:-1]])
    since = np.where(last_chg_prev >= 0, ar - last_chg_prev, K)
    free = since >= H
    assert bool(change[free].sum() == change.sum()), "DP change at locked point"
    # 決策點 bar index 與 trailing RV（60 根 1min，決策點前、不含未來）
    bar = np.arange(K) * delta
    rv = np.full(K, np.nan)
    csum = np.concatenate([[0.0], np.cumsum(r ** 2)])
    lo = np.maximum(bar - RV_WIN, 0)
    valid_rv = bar > 0
    rv[valid_rv] = np.sqrt((csum[bar[valid_rv]] - csum[lo[valid_rv]])
                           / np.maximum(bar[valid_rv] - lo[valid_rv], 1))
    df = pd.DataFrame({
        "ts": ts[np.minimum(bar, len(ts) - 1)],
        "block": np.arange(K),
        "prev_pos": prev - 1,                       # -1/0/1
        "new_pos": bp - 1,
        "transition": change.astype(int),
        "since_chg": np.log1p(np.minimum(since, K)),
        "rv": rv,
        "free": free,
    })
    return df[df["free"]].reset_index(drop=True)


def build_features(delta: int) -> pd.DataFrame:
    """Δ TF v5 特徵表；close_time = bar 起始 + Δ 分鐘（完成時點，merge_asof 鍵）。"""
    t0 = time.time()
    dev = load_dev_ohlcv()
    if delta == 1:
        df_tf = dev
    else:
        g = dev.set_index("Date").resample(TF_RULE[delta]).agg(
            {"Open": "first", "High": "max", "Low": "min",
             "Close": "last", "Volume": "sum"})
        df_tf = g.dropna().reset_index()
    close_v5, X, feat = build_v5(df_tf)
    out = pd.DataFrame(X, columns=feat)
    # ── BUG FIX（2026-08-18，Stage 3 立案時發現）─────────────────────────────
    # V5 processor 於 process() 內剔除 warmup（頭端 n_trim 列），X 因此比 df_tf 短；
    # 原寫法把 close_time 從**未剔除的** df_tf["Date"] 依 RangeIndex 對齊插入 →
    # close_time 系統性比特徵實際 bar 早 n_trim 列（Δ15 = 1440 列 = 15 天）。
    # merge_asof 後下游（dh_ce_probe / dh_exec_probe / B2）在決策點 t 實際使用
    # t + n_trim·Δ 的**未來特徵**（lookahead）。修正：close_time 取剔除後的尾段。
    n_trim = len(df_tf) - len(out)
    close_series = df_tf["Close"].to_numpy(float)[n_trim:]
    assert np.allclose(close_v5, close_series, equal_nan=True), \
        "warmup 剔除對齊驗證失敗（processor 非頭端剔除？）"
    out.insert(0, "close_time",
               (pd.to_datetime(df_tf["Date"]) + pd.Timedelta(minutes=delta))
               .iloc[n_trim:].reset_index(drop=True))
    print(f"  [feat Δ{delta}] {len(out)} bars × {len(feat)} feats "
          f"(warmup trim {n_trim}) ({time.time() - t0:.0f}s)", flush=True)
    return out


def attach_features(dec: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    d = dec.sort_values("ts")
    m = pd.merge_asof(d, feats, left_on="ts", right_on="close_time",
                      direction="backward", allow_exact_matches=True)
    return m.dropna(subset=[feats.columns[1]]).reset_index(drop=True)


def vol_matched_auc_null(y: np.ndarray, score: np.ndarray, rv: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """label 於 RV 十分位箱內置換、score 固定 → AUC null 分佈（任務 T 用；
    transition 標籤點狀弱自相關，permutation 合法且 vol-matched 排除
    「高波動時段更常交易」的混淆）。"""
    edges = np.nanquantile(rv, np.linspace(0.1, 0.9, N_VOL_BINS - 1))
    bins = np.searchsorted(edges, rv)
    out = np.empty(N_DRAWS)
    idx_by_bin = [np.flatnonzero(bins == b) for b in range(N_VOL_BINS)]
    yp = y.copy()
    for d in range(N_DRAWS):
        for ib in idx_by_bin:
            if len(ib) > 1:
                yp[ib] = y[ib][rng.permutation(len(ib))]
        out[d] = roc_auc_score(yp, score) if len(np.unique(yp)) == 2 else np.nan
    return out


def shift_auc_null(y: np.ndarray, score: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """circular-shift null（任務 D 用；方向標籤高度持續（run 結構），
    permutation 破壞自相關會反保守——shift 保留 run 結構，L-RD-V3 精神）。"""
    n = len(y)
    out = np.empty(N_DRAWS)
    for d in range(N_DRAWS):
        yp = np.roll(y, int(rng.integers(1, n)))
        out[d] = roc_auc_score(yp, score) if len(np.unique(yp)) == 2 else np.nan
    return out


def probe_cell(fold: str, delta: int, h: int, seg_train, seg_valid,
               feats: pd.DataFrame) -> dict:
    ts_tr, r_tr = seg_train
    ts_va, r_va = seg_valid
    dec_tr = decision_table(r_tr, ts_tr, delta, h)
    dec_va = decision_table(r_va, ts_va, delta, h)
    n_trades_va = int(dec_va["transition"].sum())
    row = {"fold": fold, "delta": delta, "h": h,
           "n_dec_tr": len(dec_tr), "n_dec_va": len(dec_va),
           "n_trans_va": n_trades_va}
    if n_trades_va < MIN_TRADES:
        row["status"] = "insufficient_trades"
        return row

    tr = attach_features(dec_tr, feats)
    va = attach_features(dec_va, feats)
    feat_cols = [c for c in feats.columns if c != "close_time"] + \
                ["prev_pos", "since_chg"]
    if len(tr) > TRAIN_CAP:
        tr = tr.iloc[-TRAIN_CAP:]
    rng = np.random.default_rng(NULL_SEED)

    # ── 任務 T：轉換判別 ────────────────────────────────────────────────
    yt_tr, yt_va = tr["transition"].to_numpy(), va["transition"].to_numpy()
    if yt_va.sum() >= MIN_CLASS_N and (1 - yt_va).sum() >= MIN_CLASS_N \
            and yt_tr.sum() >= MIN_CLASS_N:
        clf = HistGradientBoostingClassifier(**GBDT_KW)
        clf.fit(tr[feat_cols], yt_tr)
        sc = clf.predict_proba(va[feat_cols])[:, 1]
        auc = roc_auc_score(yt_va, sc)
        null = vol_matched_auc_null(yt_va, sc, va["rv"].to_numpy(), rng)
        row.update(auc_trans=auc,
                   trans_null_p95=float(np.nanquantile(null, 0.95)),
                   p_trans=float(np.nanmean(null >= auc)))
    else:
        row.update(auc_trans=np.nan, trans_null_p95=np.nan, p_trans=np.nan)

    # ── 任務 D：決策點方向（LONG vs SHORT，market-only 特徵）──────────────
    # 排除倉位特徵：FLAT≈0% 時轉換方向由 prev_pos 決定論翻轉（交替平凡解）、
    # 續持方向由 prev_pos 恆等映射——market-only 才是「obs 是否含方向資訊」的
    # 真讀數。標的 = 自由決策點的 post-decision 目標號（含續持決策）。
    mkt_cols = [c for c in feat_cols if c not in ("prev_pos", "since_chg")]
    dtr = tr[tr["new_pos"] != 0]
    dva = va[va["new_pos"] != 0]
    yd_tr = (dtr["new_pos"] > 0).to_numpy().astype(int)
    yd_va = (dva["new_pos"] > 0).to_numpy().astype(int)
    if min(yd_va.sum(), (1 - yd_va).sum()) >= MIN_CLASS_N \
            and min(yd_tr.sum(), (1 - yd_tr).sum()) >= MIN_CLASS_N:
        clf = HistGradientBoostingClassifier(**GBDT_KW)
        clf.fit(dtr[mkt_cols], yd_tr)
        sc = clf.predict_proba(dva[mkt_cols])[:, 1]
        auc = roc_auc_score(yd_va, sc)
        null = shift_auc_null(yd_va, sc, rng)      # run 結構保留 null
        hit = int(((sc > 0.5).astype(int) == yd_va).sum())
        bt = binomtest(hit, len(yd_va), 0.5, alternative="greater")
        row.update(auc_dir=auc,
                   dir_null_p95=float(np.nanquantile(null, 0.95)),
                   p_dir_shift=float(np.nanmean(null >= auc)),
                   dir_hit=hit / len(yd_va), n_dir=len(yd_va),
                   p_dir_binom=float(bt.pvalue))
    else:
        row.update(auc_dir=np.nan, dir_null_p95=np.nan, p_dir_shift=np.nan,
                   dir_hit=np.nan, n_dir=int(len(yd_va)), p_dir_binom=np.nan)

    # gate（§9-3 預登記字面）：T 過 vol-matched null ∩ D binomial p<0.05。
    # p_dir_shift 為 robustness 欄（持續性下 binomial 反保守；判讀必引，L-RD-V3 精神）。
    ok_t = (not np.isnan(row.get("p_trans", np.nan))) and row["p_trans"] < 0.05 \
        and row["auc_trans"] > row["trans_null_p95"]
    ok_d = (not np.isnan(row.get("p_dir_binom", np.nan))) and row["p_dir_binom"] < 0.05
    row["learn_gate"] = bool(ok_t and ok_d)
    row["learn_gate_robust"] = bool(
        row["learn_gate"] and not np.isnan(row.get("p_dir_shift", np.nan))
        and row["p_dir_shift"] < 0.05)
    row["status"] = "ok"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["F1", "F2", "F3", "F4"])
    ap.add_argument("--deltas", type=int, nargs="+", default=DELTAS)
    ap.add_argument("--hs", type=int, nargs="+", default=HS)
    ap.add_argument("--h-max", type=int, default=1440,
                    help="fold 內 h 上限（h≥4320 trades<50 結構性不足，premium 面已標）")
    ap.add_argument("--signals-dir", default=str(SIGNALS_DIR))
    ap.add_argument("--out", default=str(OUT_DIR / "dh_ce_probe.tsv"))
    args = ap.parse_args()
    sd = Path(args.signals_dir)
    out_path = Path(args.out)

    rows = []
    for delta in args.deltas:
        feats = build_features(delta)
        hs = sorted({h for h in ([delta] + args.hs)
                     if delta <= h <= args.h_max})
        for fold in args.folds:
            seg_tr = load_universe_ts(fold, sd, "train")
            seg_va = load_universe_ts(fold, sd, "valid")
            for h in hs:
                t0 = time.time()
                row = probe_cell(fold, delta, h, seg_tr, seg_va, feats)
                row["probe_s"] = round(time.time() - t0, 1)
                rows.append(row)
                print(f"  {fold} Δ{delta:>3} h{h:>5}: {row.get('status')} "
                      f"aucT {row.get('auc_trans', float('nan')):.4f} "
                      f"pT {row.get('p_trans', float('nan'))} "
                      f"aucD {row.get('auc_dir', float('nan')):.4f} "
                      f"hitD {row.get('dir_hit', float('nan')):.4f} "
                      f"pD {row.get('p_dir_binom', float('nan'))} "
                      f"gate {'PASS' if row.get('learn_gate') else '-'} "
                      f"({row['probe_s']}s)", flush=True)
                pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False,
                                          float_format="%.6g")
    print(f"\nwrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
