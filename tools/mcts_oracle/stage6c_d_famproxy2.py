#!/usr/bin/env python
"""Stage 6c-D supplementary round 2 — census residual_exit 的 exact rule-state
replay control（B3p_exit_fam2）。

第一輪 fam proxy（stage6c_d_famproxy.py）對 census 出場用了近似幾何
（1min rolling N 全通道），與規則實態不符：scan_donch 出場 = **15min TF 的
N/2 對向半通道**（shift(1)）；scan_zz 出場/翻倉 = **pivot 起算 running
extremum 回撤 ≥ kz×ATR(15min, Wilder)**——皆為當下可回算的規則內部狀態。
本輪沿 s6_ta_scanner 自身函式（tf_resample / wilder_atr / scan_donch 通道
定義逐字、scan_zz 狀態機逐字複刻並記錄 per-bar 狀態）重建 rule state，
對齊 1min 決策格（最後已完成 15min bar），特徵＝rule state ＋當前 1min close
對各水位距離＋run 方向（position side，規則狀態一部分）＋in-run duration。
判準同 B3′（±0.02 帶）：追平 full → fam_rule_recompute（exact）；
仍追不平 → true_residual 定案。

零未來資訊：所有 rolling/state 皆只用已完成 15min bar；1min close 為當根
已收盤。零訓練；F3 only。輸出：cell=B3p_exit_fam2 附加列（note=
supplementary_exact）寫回 stage6c_d_cells.tsv。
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
from tools.mcts_oracle.s5_g2_mi_probe import (  # noqa: E402
    align_features, load_cache, ovr_auc)
from tools.mcts_oracle.stage6c_cells import (  # noqa: E402
    FOLD, REPORTS, exit_targets, hgb_proba, recode7)
from tools.mcts_oracle.stage6c_d_famproxy import load_ohlc  # noqa: E402
from tools.mcts_oracle.s6_ta_scanner import (  # noqa: E402
    tf_resample, wilder_atr, BASE_PARAMS)

ARMS = {"A_donch_N20_15min": ("donch", 20),
        "A_donch_N55_15min": ("donch", 55),
        "A_zz_kz3_15min": ("zz", 3)}
BAND = 0.02


def donch_levels(H, L, N):
    hh = pd.Series(H).shift(1).rolling(N).max().to_numpy()
    ll = pd.Series(L).shift(1).rolling(N).min().to_numpy()
    hh2 = pd.Series(H).shift(1).rolling(N // 2).max().to_numpy()
    ll2 = pd.Series(L).shift(1).rolling(N // 2).min().to_numpy()
    return hh, ll, hh2, ll2


def zz_state(C, atr, kz):
    """scan_zz 狀態機逐字複刻，記錄 per-bar (dirn, hi, lo)（bar 收盤後狀態）。"""
    n = len(C)
    dirn_a = np.zeros(n, dtype=np.int8)
    hi_a = np.full(n, np.nan)
    lo_a = np.full(n, np.nan)
    dirn = 0
    hi, lo = -np.inf, np.inf
    for k in range(n):
        a = atr[k]
        c = C[k]
        if np.isfinite(a):
            if c > hi:
                hi = c
            if c < lo:
                lo = c
            thr = kz * a
            if dirn >= 0 and hi - c >= thr:
                dirn = -1
                lo = c
            elif dirn <= 0 and c - lo >= thr:
                dirn = 1
                hi = c
        dirn_a[k] = dirn
        hi_a[k] = hi if np.isfinite(hi) else np.nan
        lo_a[k] = lo if np.isfinite(lo) else np.nan
    return dirn_a, hi_a, lo_a


def main():
    t0 = time.time()
    out = REPORTS / "stage6c_d_cells.tsv"
    cells = pd.read_csv(out, sep="\t")
    rows = cells.to_dict("records")
    full_ref = cells[cells.cell == "B3p_exit"].set_index("arm")["auc_full"]

    cache = load_cache(1)
    ohlc1 = load_ohlc(1)
    ts1 = pd.to_datetime(cache[0] - 60 * 10 ** 9)   # bar open
    O, H, L, C, cidx = tf_resample(ts1.to_numpy(), ohlc1[:, 0], ohlc1[:, 1],
                                   ohlc1[:, 2], ohlc1[:, 3], 15)
    atr15 = wilder_atr(H, L, C)
    # 15min bar close 時刻（ns）：TF bar 含 1min bars [start, start+15)
    close15 = (ts1.to_numpy()[cidx].astype("datetime64[ns]")
               + np.timedelta64(15, "m")).astype(np.int64)
    print(f"[tf] {len(C)} 15min bars", flush=True)

    seg = {}
    for split in ("train", "valid"):
        ts, r = load_universe_ts(FOLD, SIGNALS_DIR, split)
        pos, ok = align_features(1, ts, cache)
        decide = ts.astype("datetime64[ns]").astype(np.int64) + 60 * 10 ** 9
        k15 = np.searchsorted(close15, decide, side="right") - 1
        seg[split] = dict(pos=pos, ok=ok & (k15 >= 0),
                          k15=np.clip(k15, 0, None))
    labs = {s: pd.read_parquet(
        REPO_ROOT / "Datas" / f"s6_ta_targets_{FOLD}_{s}.parquet")
        for s in ("train", "valid")}

    for arm, (kind, prm) in ARMS.items():
        t1 = time.time()
        if kind == "donch":
            hh, ll, hh2, ll2 = donch_levels(H, L, int(prm))
            levels = np.column_stack([hh, ll, hh2, ll2])
        else:
            dirn_a, hi_a, lo_a = zz_state(C, atr15, float(prm))
        d = {}
        for split in ("train", "valid"):
            lab4 = labs[split][arm].to_numpy(np.int8)
            s7, runs = recode7(lab4)
            hold, age, yy = exit_targets(s7, runs)
            m = hold & seg[split]["ok"]
            idx = np.flatnonzero(m)
            starts = np.array([s for s, _, _ in runs])
            rv = np.array([v for _, _, v in runs], dtype=np.int8)
            ri = np.searchsorted(starts, idx, side="right") - 1
            k = seg[split]["k15"][m]
            kn = np.clip(k + 1, 0, len(C) - 1)   # 下一次規則評估 bar 的水位
            c1 = ohlc1[seg[split]["pos"][m], 3]
            v = rv[ri].astype(np.float32)
            if kind == "donch":
                lv = levels[kn]
                f = np.column_stack([
                    (c1 - lv[:, 0]) / c1, (c1 - lv[:, 1]) / c1,
                    (c1 - lv[:, 2]) / c1, (c1 - lv[:, 3]) / c1,
                    (c1 >= lv[:, 0]), (c1 <= lv[:, 1]),
                    (c1 <= lv[:, 3]), (c1 >= lv[:, 2]), v])
            else:
                a = np.maximum(atr15[k], 1e-12)
                hi_c = (hi_a[k] - np.minimum(c1, hi_a[k]))
                lo_c = (np.maximum(c1, lo_a[k]) - lo_a[k])
                f = np.column_stack([
                    dirn_a[k].astype(np.float32),
                    np.maximum(hi_a[k], c1) - c1, c1 - np.minimum(lo_a[k], c1),
                    hi_c / a, lo_c / a,
                    (hi_c / a >= prm), (lo_c / a >= prm), v])
            f = np.nan_to_num(np.column_stack(
                [f, age[m].astype(np.float32)])).astype(np.float32)
            d[split] = dict(X=f, y=yy[m])
        proba = hgb_proba(d["train"]["X"], d["train"]["y"],
                          d["valid"]["X"], 2)
        yv = d["valid"]["y"]
        auc2 = ovr_auc(yv, proba[:, 1], 1)
        full = float(full_ref[arm])
        verdict = ("fam_rule_recompute" if auc2 >= full - BAND
                   else "true_residual")
        rows.append(dict(arm=arm, cell="B3p_exit_fam2", n_va=len(yv),
                         auc=round(auc2, 4), auc_full=round(full, 4),
                         d_proxy_vs_full=round(auc2 - full, 4),
                         verdict=verdict, note="supplementary_exact"))
        print(f"  [fam2] {arm}: rule-state+dur {auc2:.4f} vs full {full:.4f} "
              f"→ {verdict} ({time.time() - t1:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
