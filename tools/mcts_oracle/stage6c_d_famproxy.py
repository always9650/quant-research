#!/usr/bin/env python
"""Stage 6c-D supplementary — family-matched proxy control（用戶指示追加）。

§8.1 凍結 proxy（close-vs-rolling-extremum 通道幾何）對 K 線事件家族與
OHLC 通道規則存在幾何失配；本補充 control 以**該規則家族的當下可觀測幾何**
重測 residual 臂，分辨「規則重算（家族幾何）」vs「真殘留」：

  (a) engulf mfe d15 residual_sign 8 臂 → 2-bar OHLC 關係 proxy（decision
      對齊之最後兩根已完成 15min bar）：body 符號 ×2、body 大小比、上/下
      影線比、body/range、engulf 條件方向（多/空/無）、2-bar 高低點關係
      符號 ×2 — 9 欄，零未來資訊。
  (b) census residual_exit 3 臂 → 家族通道/swing 幾何（1min OHLC，
      rolling 統計一律 shift(1) 排除當根未完成資訊之虞——實際 close 已
      完成，shift 為保守化）＋ in-run duration：
      - donch N20/N55：ch_hi=rollmax(High,N).shift(1)、ch_lo=rollmin(Low,N)
        .shift(1)；Close/High/Low 對通道距離（/Close 正規化）、band ratio、
        crossed_up/dn 指示 — 7 欄（N=300/825 = 15min TF 原生 20/55 bar）。
      - zz_kz3：ATR=TR rolling mean 300；自 rollmax(High,300)/rollmin(Low,
        300) 之回撤（ATR 單位）、swing 符號、±3ATR 回撤越閾指示 — 5 欄。

判準同 B3′：fam-proxy ≥ full − 0.02 → fam_rule_recompute（歸因=規則重算，
家族幾何）；追不平 → true_residual（呈報）。full 讀數引 stage6c_d_cells.tsv
既有列（同 harness 確定性）。輸出：附加列（cell=B3p_entry_fam / B3p_exit_fam，
note=supplementary）寫回 stage6c_d_cells.tsv。

零訓練；F3 only；99-offset null 紀律沿用（AUC 對照為主判準）。

執行（repo root）：
  uv run python tools/mcts_oracle/stage6c_d_famproxy.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import (  # noqa: E402
    align_features, load_cache, ovr_auc)
from tools.mcts_oracle.stage6c_cells import (  # noqa: E402
    FOLD, REPORTS, entry_targets, exit_targets, hgb_proba, recode7)

ENTRY_FAM = [f"s6b_engulf_mfe_d15W300_n{n}_c{k}"
             for n in (2, 3, 5) for k in (30, 40, 50)
             if not (n == 3 and k == 40)]          # n3_c40 於 6c-B 已審
EXIT_FAM = {"A_donch_N20_15min": ("donch", 300),
            "A_donch_N55_15min": ("donch", 825),
            "A_zz_kz3_15min": ("zz", 300)}
BAND = 0.02


def load_ohlc(delta: int):
    """與 load_cache 完全同序（bar_close 排序）的 OHLC 矩陣。"""
    npy = REPO_ROOT / "Datas" / ("BTCUSDT_1min_v5.npy" if delta == 1
                                 else "BTCUSDT_15min_v5.npy")
    cols = npy.with_suffix(".txt").read_text().split()
    arr = np.load(npy, allow_pickle=True)
    df = pd.DataFrame(arr, columns=cols)
    ts = pd.to_datetime(df["Date"].astype(np.int64), unit="s")
    bar_close = (ts.to_numpy().astype("datetime64[ns]")
                 + np.timedelta64(delta, "m")).astype(np.int64)
    order = np.argsort(bar_close)
    return df[["Open", "High", "Low", "Close"]].to_numpy(np.float64)[order]


def engulf_fam_feats(ohlc: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """2-bar OHLC 關係幾何（bar=pos 與 pos−1；當下可觀測）。"""
    p0 = np.clip(pos, 1, None)
    o1, h1, l1, c1 = ohlc[p0 - 1].T
    o2, h2, l2, c2 = ohlc[p0].T
    b1, b2 = c1 - o1, c2 - o2
    rng2 = np.maximum(h2 - l2, 1e-12)
    bull = ((b2 > 0) & (b1 < 0) & (o2 <= c1) & (c2 >= o1)).astype(np.float32)
    bear = ((b2 < 0) & (b1 > 0) & (o2 >= c1) & (c2 <= o1)).astype(np.float32)
    return np.column_stack([
        np.sign(b1), np.sign(b2),
        np.abs(b2) / (np.abs(b1) + 1e-12),
        (h2 - np.maximum(o2, c2)) / rng2,
        (np.minimum(o2, c2) - l2) / rng2,
        np.abs(b2) / rng2,
        bull - bear,
        np.sign(h2 - h1), np.sign(l2 - l1),
    ]).astype(np.float32)


def channel_fam_feats(ohlc: np.ndarray, pos: np.ndarray, N: int,
                      kind: str) -> np.ndarray:
    """donch/zz 家族幾何（cache 全序列 rolling → 取 pos 列）。"""
    H = pd.Series(ohlc[:, 1])
    L = pd.Series(ohlc[:, 2])
    C = pd.Series(ohlc[:, 3])
    ch_hi = H.rolling(N, min_periods=1).max().shift(1).bfill().to_numpy()
    ch_lo = L.rolling(N, min_periods=1).min().shift(1).bfill().to_numpy()
    c = C.to_numpy()
    if kind == "donch":
        f = np.column_stack([
            (c - ch_hi) / c, (c - ch_lo) / c,
            (ohlc[:, 1] - ch_hi) / c, (ohlc[:, 2] - ch_lo) / c,
            (c - ch_lo) / np.maximum(ch_hi - ch_lo, 1e-12),
            (ohlc[:, 1] >= ch_hi).astype(np.float32),
            (ohlc[:, 2] <= ch_lo).astype(np.float32),
        ])
    else:                                # zz：ATR 單位回撤
        prev_c = C.shift(1)
        tr = np.maximum.reduce([(H - L).to_numpy(),
                                (H - prev_c).abs().to_numpy(),
                                (L - prev_c).abs().to_numpy()])
        atr = pd.Series(tr).rolling(N, min_periods=1).mean() \
            .shift(1).bfill().to_numpy()
        atr = np.maximum(atr, 1e-12)
        r_max = (ch_hi - c) / atr
        r_min = (c - ch_lo) / atr
        f = np.column_stack([
            r_max, r_min, np.sign(r_min - r_max),
            (r_max >= 3).astype(np.float32),
            (r_min >= 3).astype(np.float32),
        ])
    return np.nan_to_num(f[pos]).astype(np.float32)


def build_ctx(delta):
    cache = load_cache(delta)
    ohlc = load_ohlc(delta)
    assert len(ohlc) == len(cache[0])
    seg = {}
    for split in ("train", "valid"):
        ts, r = load_universe_ts(FOLD, SIGNALS_DIR, split)
        ts_g, _ = block_reduce(r, ts, delta)
        pos, ok = align_features(delta, ts_g, cache)
        assert ok.mean() > 0.98
        seg[split] = dict(pos=pos, ok=ok, ts=ts_g)
    print(f"[ctx d{delta}] ready", flush=True)
    return cache, ohlc, seg


def main():
    t0 = time.time()
    out = REPORTS / "stage6c_d_cells.tsv"
    cells = pd.read_csv(out, sep="\t")
    cells = cells.drop_duplicates(  # resume 重疊 artifact 去重（保留首次）
        subset=[c for c in ("arm", "cell") if c in cells.columns],
        keep="first").reset_index(drop=True)
    rows = cells.to_dict("records")
    b3p = cells[cells.cell.isin(["B3p_entry", "B3p_exit"])].set_index("arm")

    # (a) engulf mfe d15 entry
    cache, ohlc, seg = build_ctx(15)
    labs = {s: pd.read_parquet(
        REPO_ROOT / "Datas" / f"s6b_labels_{FOLD}_{s}_d15.parquet")
        for s in ("train", "valid")}
    for arm in ENTRY_FAM:
        if b3p.loc[arm, "verdict"] != "residual_sign":
            continue
        t1 = time.time()
        col = arm.replace("s6b_", "").replace("_d15W300", "")
        Xf, y3 = {}, {}
        for split in ("train", "valid"):
            lab4 = labs[split][col].to_numpy(np.int8)
            s7, runs = recode7(lab4)
            m = (s7 == 0) & seg[split]["ok"]
            Xf[split] = engulf_fam_feats(ohlc, seg[split]["pos"][m])
            y3[split] = (entry_targets(len(m), runs)[m] + 1).astype(np.int8)
        proba = hgb_proba(Xf["train"], y3["train"], Xf["valid"], 3)
        yv = y3["valid"]
        dir_fam = float(np.nanmean([ovr_auc(yv, proba[:, 2], 2),
                                    ovr_auc(yv, proba[:, 0], 0)]))
        full = float(b3p.loc[arm, "dir_full"])
        verdict = ("fam_rule_recompute" if dir_fam >= full - BAND
                   else "true_residual")
        rows.append(dict(arm=arm, cell="B3p_entry_fam", n_va=len(yv),
                         auc=round(dir_fam, 4), dir_full=round(full, 4),
                         d_proxy_vs_full=round(dir_fam - full, 4),
                         verdict=verdict, note="supplementary"))
        print(f"  [fam] {arm}: fam-dir {dir_fam:.4f} vs full {full:.4f} "
              f"→ {verdict} ({time.time() - t1:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out, sep="\t", index=False)

    # (b) census exit
    cache, ohlc, seg = build_ctx(1)
    labs1 = {s: pd.read_parquet(
        REPO_ROOT / "Datas" / f"s6_ta_targets_{FOLD}_{s}.parquet")
        for s in ("train", "valid")}
    for arm, (kind, N) in EXIT_FAM.items():
        if b3p.loc[arm, "verdict"] != "residual_exit":
            continue
        t1 = time.time()
        d = {}
        for split in ("train", "valid"):
            lab4 = labs1[split][arm].to_numpy(np.int8)
            s7, runs = recode7(lab4)
            hold, age, yy = exit_targets(s7, runs)
            m = hold & seg[split]["ok"]
            Xg = channel_fam_feats(ohlc, seg[split]["pos"][m], N, kind)
            d[split] = dict(X=np.column_stack(
                [Xg, age[m].astype(np.float32)]), y=yy[m])
        proba = hgb_proba(d["train"]["X"], d["train"]["y"],
                          d["valid"]["X"], 2)
        yv = d["valid"]["y"]
        auc_fam = ovr_auc(yv, proba[:, 1], 1)
        full = float(b3p.loc[arm, "auc_full"])
        verdict = ("fam_rule_recompute" if auc_fam >= full - BAND
                   else "true_residual")
        rows.append(dict(arm=arm, cell="B3p_exit_fam", n_va=len(yv),
                         auc=round(auc_fam, 4), auc_full=round(full, 4),
                         d_proxy_vs_full=round(auc_fam - full, 4),
                         verdict=verdict, note="supplementary"))
        print(f"  [fam] {arm}: fam+dur {auc_fam:.4f} vs full {full:.4f} "
              f"→ {verdict} ({time.time() - t1:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out, sep="\t", index=False)

    # runlen 去重（resume artifact）
    out_rl = REPORTS / "stage6c_d_runlen.tsv"
    rl = pd.read_csv(out_rl, sep="\t").drop_duplicates(
        subset=["arm", "split"], keep="first")
    rl.to_csv(out_rl, sep="\t", index=False)
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
