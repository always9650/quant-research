#!/usr/bin/env python
"""Stage 6c-D — S6b mfe 餘部 52 臂 + S6 TA census 13 臂全 battery
（spec PROMPT_stage6c.md §8；offline-only；預測 P-6CD-1..5 凍結）。

**紅線**：零訓練；F3 only；frozen test 不讀；null 全實跑（99 offsets）。
mfe 臂出場 future-defined——永不入執行路徑（聲明限縮於 mfe 臂；census 臂
出場=規則自身翻倉/反向觸發，屬可執行語義）。先驗：L-XO01＋L-XT01。

## B3′ rule-recompute control（§8.1，凍結 proxy 集）

directional−blind gap >0.02 且 B1a 顯著 → 僅用「規則狀態 proxy」預測進場
方向。proxy 特徵（per 視窗 N，4 欄）：close（以決策格累積報酬 S 為價格
代理）相對 rolling max/min 距離 ×2、上/下軌距離比 (S−min)/(max−min)、
最近 swing 符號（最後觸 max vs 觸 min 的先後，O(n) 觸點累積實作）。
視窗凍結：d1 mfe 臂 {20,60,300}；d15 mfe 臂 {20}（15min TF 原生）；
census 臂用規則 TF 原生 N（決策格=1min 單位）：donch_N20→300、N55→825、
kline→15、zz_kz3→300（15min TF 泛用 20 bar 尺度）、sr_1h→1200、
sr_4h→4800。判準：proxy dir-mean ≥ full dir-mean − 0.02 → sign=規則重算，
不呈報；追不平 → 殘留 sign，呈報。census B1b 出場同樣過 B3′
（proxy+dur vs obs+dur，同 −0.02 帶）。

## census 臂構造適配（§8.2 (i)–(iii)；先驗證語義再套 battery）

s6_ta_targets = 1min grid、3 值 {−1,0,+1}（無 active-0）＝規則 canonical
持倉/教材狀態；翻倉（+1↔−1 相鄰）為合法 run 邊界；zz 幾乎無 flat（純翻倉）
→ B1a/ctrl 樣本樓層照 6c-C note 標註。無窗上限 → 無觸頂分層；runlen 補報
flip-start / flip-end 佔比。ctrl good/bad 用**規則自身出場實現淨損益**
（run (s,e,v)：net = v·(S[e]−S[s]) − 14bp；可執行口徑）。B4 引用
stage6_census.tsv / stage6_g0g1.tsv，不重跑。

輸出：reports/stage6c_d_cells.tsv / stage6c_d_runlen.tsv
（checkpoint：done 清單 reports/stage6c_d_done.txt，--resume 續跑）

執行（repo root）：
  uv run python tools/mcts_oracle/stage6c_d_cells.py [--smoke] [--resume]
      [--only ARM ...]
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

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import (  # noqa: E402
    TOL, align_features, load_cache, ovr_auc)
from tools.mcts_oracle.stage6c_cells import (  # noqa: E402
    FOLD, REPORTS, cell_b1a, cell_b3, entry_targets, exit_targets, hgb_proba,
    null_offsets, p_value, persistence_score, recode7)
from tools.mcts_oracle.stage6c_b_cells import (  # noqa: E402
    COORDS, VOL_PAT, auc_with_null, ctrl_mfe, exit_cell_rows, runlen_row)

COST_RT = 2 * COST_PER_SIDE_TAKER
B3P_BAND = 0.02
GAP_BAND = 0.02
MIN_FLAT_VA = 200
MIN_CLASS_VA = 10

AUDITED = {f"s6b_{s}_mfe_{dw}_n3_c40"
           for s in ("donch", "zz", "engulf") for dw in ("d1W60", "d15W300")} | {
    "s6b_donch_mfe_d15W300_n2_c50", "s6b_zz_mfe_d15W300_n2_c40",
    "s6b_engulf_mfe_d1W60_n5_c30", "s6b_demo_mfe_d15W300_n5_c30",
    "s6b_donch_mfe_d15W300_n3_c50"}

PROXY_N = {1: [20, 60, 300], 15: [20]}
CENSUS_N = {"donch_N20": [300], "donch_N55": [825], "kline": [15],
            "zz": [300], "sr_breakout_1h": [1200], "sr_bounce_4h": [4800]}


def usable_stride(y_tr: np.ndarray, stride: int, n_classes: int) -> int | None:
    """HGB 內部 stratified split 需每類 ≥2；不足時回退 stride=1，再不足回 None。"""
    for st in dict.fromkeys((stride, 1)):
        if np.bincount(y_tr[::st], minlength=n_classes).min() >= 5:
            return st
    return None


def insufficient_row(arm, cell, y3va, note):
    return dict(arm=arm, cell=cell, n_va=len(y3va), auc=float("nan"),
                note=note)


def census_proxy_windows(arm: str) -> list[int]:
    if "donch_N20" in arm:
        return CENSUS_N["donch_N20"]
    if "donch_N55" in arm:
        return CENSUS_N["donch_N55"]
    if "kline" in arm:
        return CENSUS_N["kline"]
    if arm.startswith("A_zz"):
        return CENSUS_N["zz"]
    if "breakout_1h" in arm:
        return CENSUS_N["sr_breakout_1h"]
    return CENSUS_N["sr_bounce_4h"]


def proxy_matrix(S_seg: np.ndarray, windows: list[int]) -> np.ndarray:
    """凍結 proxy 集：S（決策格累積報酬）→ 4 欄/視窗。O(n)。"""
    s = pd.Series(S_seg[1:])          # S 長 n+1，對齊 grid n 列
    n = len(s)
    cols = []
    idx = np.arange(n)
    for N in windows:
        roll = s.rolling(N, min_periods=1)
        mx, mn = roll.max().to_numpy(), roll.min().to_numpy()
        v = s.to_numpy()
        d_max, d_min = v - mx, v - mn
        ratio = (v - mn) / (mx - mn + 1e-12)
        touch_max = np.where(v >= mx, idx, -1)
        touch_min = np.where(v <= mn, idx, -1)
        last_max = np.maximum.accumulate(touch_max)
        last_min = np.maximum.accumulate(touch_min)
        swing = np.sign(last_max - last_min).astype(np.float32)
        cols += [d_max, d_min, ratio, swing]
    return np.column_stack(cols).astype(np.float32)


def cell_b3p_entry(arm, Xp, y3, b1a, stride):
    """B3′ entry：proxy-only 3-way fit；proxy dir-mean 追 full dir-mean。"""
    t0 = time.time()
    proba = hgb_proba(Xp["train"][::stride], y3["train"][::stride],
                      Xp["valid"], 3)
    yv = y3["valid"]
    p1 = ovr_auc(yv, proba[:, 2], 2)
    m1 = ovr_auc(yv, proba[:, 0], 0)
    dir_proxy = float(np.nanmean([p1, m1]))
    dir_full = float(np.nanmean([b1a["auc_p1"], b1a["auc_m1"]]))
    verdict = ("rule_recompute" if dir_proxy >= dir_full - B3P_BAND
               else "residual_sign")
    row = dict(arm=arm, cell="B3p_entry", n_tr=len(y3["train"][::stride]),
               n_va=len(yv), auc=round(dir_proxy, 4),
               auc_p1=round(p1, 4), auc_m1=round(m1, 4),
               dir_full=round(dir_full, 4),
               d_proxy_vs_full=round(dir_proxy - dir_full, 4),
               verdict=verdict)
    print(f"  [B3p] {arm}: proxy-dir {dir_proxy:.4f} vs full {dir_full:.4f} "
          f"→ {verdict} ({time.time() - t0:.0f}s)", flush=True)
    return row


def census_runlen_row(arm, split, runs, lab):
    L = np.array([e - s for s, e, _ in runs])
    n = len(lab)
    flip_start = flip_end = 0
    for s, e, v in runs:
        if s > 0 and lab[s - 1] == -np.sign(v) * 1:
            flip_start += 1
        if e < n and lab[e] == -np.sign(v) * 1:
            flip_end += 1
    return dict(arm=arm, split=split, w_cap=0, n_runs=len(L),
                len_min=int(L.min()), len_p25=float(np.percentile(L, 25)),
                len_med=float(np.median(L)),
                len_p75=float(np.percentile(L, 75)), len_max=int(L.max()),
                frac_cap=float("nan"),
                flip_start_frac=round(flip_start / max(len(L), 1), 4),
                flip_end_frac=round(flip_end / max(len(L), 1), 4))


def census_ctrl(arm, cache, seg, enc, S, stride):
    """ctrl good/bad（可執行口徑）：規則自身出場實現淨損益 good:=net>0。"""
    t0 = time.time()
    X, y = {}, {}
    for split in ("train", "valid"):
        flat = (enc[split]["s7"] == 0) & seg[split]["ok"]
        mark = np.full(len(flat), -1, dtype=np.int8)
        for s, e, v in enc[split]["runs"]:
            net = v * (S[split][e] - S[split][s]) - COST_RT
            lo = max(0, s - TOL)
            mark[lo:s] = int(net > 0)
        m = (mark >= 0) & flat
        X[split] = cache[1][seg[split]["pos"][m]]
        y[split] = mark[m]
    if min(np.bincount(y["train"], minlength=2)) < 10 \
            or min(np.bincount(y["valid"], minlength=2)) < 10:
        row = dict(arm=arm, cell="ctrl_exec_goodbad",
                   n_tr=len(y["train"]), n_va=len(y["valid"]),
                   n_va_pos=int(y["valid"].sum()),
                   n_va_neg=int((y["valid"] == 0).sum()),
                   auc=float("nan"), note="insufficient_pretrig")
        print(f"  [ctrlX] {arm}: insufficient "
              f"({row['n_va_pos']}+/{row['n_va_neg']}-)", flush=True)
        return row
    proba = hgb_proba(X["train"][::stride], y["train"][::stride],
                      X["valid"], 2)
    yv = y["valid"]
    auc, p95, p = auc_with_null(yv, proba[:, 1])
    row = dict(arm=arm, cell="ctrl_exec_goodbad",
               n_tr=len(y["train"][::stride]), n_va=len(yv),
               n_va_pos=int(yv.sum()), n_va_neg=int((yv == 0).sum()),
               auc=round(auc, 4), null_p95=round(p95, 4), p=round(p, 4))
    print(f"  [ctrlX] {arm}: good-vs-bad(exec) {auc:.4f} "
          f"(p95 {p95:.4f} p {p:.3f}) va {int(yv.sum())}+/"
          f"{int((yv == 0).sum())}- ({time.time() - t0:.0f}s)", flush=True)
    return row


def census_exit_rows(arm, cache, seg, enc, vol_idx, Xp_grid, stride):
    """census B1b：無窗上限（無觸頂分層）＋分解＋B3′ exit。"""
    t0 = time.time()
    d = {}
    for split in ("train", "valid"):
        hold, age, yy = exit_targets(enc[split]["s7"], enc[split]["runs"])
        m = hold & seg[split]["ok"]
        idx = np.flatnonzero(m)
        runs = enc[split]["runs"]
        starts = np.array([s for s, _, _ in runs])
        rv = np.array([v for _, _, v in runs], dtype=np.int8)
        ri = np.searchsorted(starts, idx, side="right") - 1
        d[split] = dict(X=cache[1][seg[split]["pos"][m]], age=age[m],
                        y=yy[m], v=rv[ri], runs=runs,
                        Xp=Xp_grid[split][m])
    yv = d["valid"]["y"]
    Xd = {s: np.column_stack([d[s]["X"], d[s]["age"].astype(np.float32)])
          for s in ("train", "valid")}

    def fit(a, b):
        return hgb_proba(a[::stride], d["train"]["y"][::stride], b, 2)[:, 1]

    score = fit(Xd["train"], Xd["valid"])
    persist = persistence_score(d["train"]["runs"], d["valid"]["age"])
    auc_h, p95, p = auc_with_null(yv, score)
    auc_p = ovr_auc(yv, persist, 1)
    rows = [dict(arm=arm, cell="B1b_exit",
                 n_tr=len(d["train"]["y"][::stride]), n_va=len(yv),
                 n_va_pos=int(yv.sum()), n_va_neg=int((yv == 0).sum()),
                 auc=round(auc_h, 4), auc_persist=round(auc_p, 4),
                 excess=round(auc_h - auc_p, 4),
                 null_p95=round(p95, 4), p=round(p, 4))]
    print(f"  [B1bX] {arm}: hgb {auc_h:.4f} persist {auc_p:.4f} "
          f"excess {auc_h - auc_p:+.4f} (p95 {p95:.4f} p {p:.3f}) "
          f"({time.time() - t0:.0f}s)", flush=True)

    # 分解（§7.2 配方）
    t1 = time.time()
    dur = {s: d[s]["age"].astype(np.float32).reshape(-1, 1)
           for s in ("train", "valid")}
    s_dur = fit(dur["train"], dur["valid"])
    Xv = {s: np.column_stack([d[s]["X"][:, vol_idx],
                              d[s]["age"].astype(np.float32)])
          for s in ("train", "valid")}
    s_vol = fit(Xv["train"], Xv["valid"])
    Xdir = {s: np.column_stack([Xd[s], d[s]["v"].astype(np.float32)])
            for s in ("train", "valid")}
    s_dir = fit(Xdir["train"], Xdir["valid"])
    a_dur, a_vol, a_dir = (ovr_auc(yv, s_, 1) for s_ in (s_dur, s_vol, s_dir))
    mL, mS = d["valid"]["v"] > 0, d["valid"]["v"] < 0
    rows.append(dict(
        arm=arm, cell="B1b_decomp", n_tr=len(d["train"]["y"][::stride]),
        n_va=len(yv), auc=round(auc_h, 4),
        auc_dur_only=round(a_dur, 4), auc_vol_dur=round(a_vol, 4),
        auc_plus_dir=round(a_dir, 4), d_sign=round(a_dir - auc_h, 4),
        d_vol_gap=round(auc_h - a_vol, 4),
        auc_long_bars=round(ovr_auc(yv[mL], score[mL], 1)
                            if mL.any() else float("nan"), 4),
        auc_short_bars=round(ovr_auc(yv[mS], score[mS], 1)
                             if mS.any() else float("nan"), 4)))
    print(f"    [decomp] dur {a_dur:.4f} vol+dur {a_vol:.4f} "
          f"+dir {a_dir:.4f} ({time.time() - t1:.0f}s)", flush=True)

    # B3′ exit（§8.1：翻倉出場=反向觸發 → proxy+dur 追 obs+dur）
    if auc_h > p95 and (auc_h - auc_p) > GAP_BAND:
        t2 = time.time()
        Xpd = {s: np.column_stack([d[s]["Xp"],
                                   d[s]["age"].astype(np.float32)])
               for s in ("train", "valid")}
        s_p = fit(Xpd["train"], Xpd["valid"])
        a_p3 = ovr_auc(yv, s_p, 1)
        verdict = ("rule_recompute" if a_p3 >= auc_h - B3P_BAND
                   else "residual_exit")
        rows.append(dict(arm=arm, cell="B3p_exit",
                         n_tr=len(d["train"]["y"][::stride]), n_va=len(yv),
                         auc=round(a_p3, 4), auc_full=round(auc_h, 4),
                         d_proxy_vs_full=round(a_p3 - auc_h, 4),
                         verdict=verdict))
        print(f"    [B3p-exit] proxy+dur {a_p3:.4f} vs full {auc_h:.4f} "
              f"→ {verdict} ({time.time() - t2:.0f}s)", flush=True)
    return rows


def build_ctx(delta):
    cache = load_cache(delta)
    vol_idx = [i for i, c in enumerate(cache[2])
               if any(pat in c.lower() for pat in VOL_PAT)]
    seg, S = {}, {}
    for split in ("train", "valid"):
        ts, r = load_universe_ts(FOLD, SIGNALS_DIR, split)
        ts_g, r_g = block_reduce(r, ts, delta)
        pos, ok = align_features(delta, ts_g, cache)
        assert ok.mean() > 0.98
        seg[split] = dict(pos=pos, ok=ok, ts=ts_g)
        S[split] = np.concatenate([[0.0], np.cumsum(r_g)])
    print(f"[ctx d{delta}] {len(cache[0])} bars × {len(cache[2])} feats; "
          f"vol-proxy {len(vol_idx)}", flush=True)
    return dict(cache=cache, vol_idx=vol_idx, seg=seg, S=S, labs={},
                trigs=None, proxies={})


def get_labels(ctx, delta, kind):
    if kind not in ctx["labs"]:
        if kind == "s6b":
            ctx["labs"][kind] = {s: pd.read_parquet(
                REPO_ROOT / "Datas" /
                f"s6b_labels_{FOLD}_{s}_d{delta}.parquet")
                for s in ("train", "valid")}
            ctx["trigs"] = {s: pd.read_parquet(
                REPO_ROOT / "Datas" /
                f"s6b_trigs_{FOLD}_{s}_d{delta}.parquet")
                for s in ("train", "valid")}
        else:
            ctx["labs"][kind] = {s: pd.read_parquet(
                REPO_ROOT / "Datas" / f"s6_ta_targets_{FOLD}_{s}.parquet")
                for s in ("train", "valid")}
        for s in ("train", "valid"):
            assert (pd.to_datetime(ctx["labs"][kind][s]["ts"]).to_numpy()
                    == ctx["seg"][s]["ts"]).all()
    return ctx["labs"][kind]


def get_proxy(ctx, windows):
    key = tuple(windows)
    if key not in ctx["proxies"]:
        ctx["proxies"][key] = {s: proxy_matrix(ctx["S"][s], list(windows))
                               for s in ("train", "valid")}
    return ctx["proxies"][key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", nargs="+", default=None)
    args = ap.parse_args()
    stride = 20 if args.smoke else 1
    tag = "_smoke" if args.smoke else ""
    t_all = time.time()

    surv = json.loads((REPORTS / "stage6b_survivors.json").read_text())
    mfe_rest = sorted(a for a in surv if "_mfe_" in a and a not in AUDITED)
    census = [a["arm"] for a in json.loads(
        (REPORTS / "stage6_arms.json").read_text())]
    assert len(mfe_rest) == 52 and len(census) == 13
    plan = [("s6b", a) for a in mfe_rest] + [("census", a) for a in census]
    if args.only:
        plan = [(k, a) for k, a in plan if a in args.only]

    out_cells = REPORTS / f"stage6c_d_cells{tag}.tsv"
    out_rl = REPORTS / f"stage6c_d_runlen{tag}.tsv"
    done_f = REPORTS / f"stage6c_d_done{tag}.txt"
    rows, rl_rows, done = [], [], set()
    if args.resume:
        if out_cells.exists():
            rows = pd.read_csv(out_cells, sep="\t").to_dict("records")
        if out_rl.exists():
            rl_rows = pd.read_csv(out_rl, sep="\t").to_dict("records")
        if done_f.exists():
            done = set(done_f.read_text().split())
        print(f"[resume] {len(done)} arms done, {len(rows)} rows", flush=True)

    ctxs = {}

    def flush():
        pd.DataFrame(rows).to_csv(out_cells, sep="\t", index=False)
        pd.DataFrame(rl_rows).to_csv(out_rl, sep="\t", index=False)

    for kind, arm in plan:
        if arm in done:
            continue
        t_arm = time.time()
        delta = 15 if (kind == "s6b" and "d15W300" in arm) else 1
        if delta not in ctxs:
            ctxs[delta] = build_ctx(delta)
        ctx = ctxs[delta]
        cache, vol_idx, seg, S = (ctx["cache"], ctx["vol_idx"],
                                  ctx["seg"], ctx["S"])
        labs = get_labels(ctx, delta, kind)
        print(f"── {arm} ({kind} d{delta}) ──", flush=True)
        if kind == "s6b":
            col = arm.replace("s6b_", "").replace("_d1W60", "") \
                     .replace("_d15W300", "")
            w_cap = COORDS[delta][0]
            pwins = PROXY_N[delta]
        else:
            col = arm
            w_cap = None
            pwins = census_proxy_windows(arm)
        enc = {}
        for split in ("train", "valid"):
            lab4 = labs[split][col].to_numpy(np.int8)
            s7, runs = recode7(lab4)
            enc[split] = dict(s7=s7, runs=runs, lab=np.where(
                lab4 == 3, 0, lab4))
            rl_rows.append(runlen_row(arm, split, runs, w_cap)
                           if w_cap else
                           census_runlen_row(arm, split, runs,
                                             enc[split]["lab"]))
        seg2 = {s: dict(seg[s], lab=labs[s]) for s in ("train", "valid")}

        # B1a + B3（＋條件 B3′）
        Xf, y3, mflat = {}, {}, {}
        for split in ("train", "valid"):
            m = (enc[split]["s7"] == 0) & seg[split]["ok"]
            mflat[split] = m
            Xf[split] = cache[1][seg[split]["pos"][m]]
            y3[split] = (entry_targets(len(m), enc[split]["runs"])[m]
                         + 1).astype(np.int8)
        cnt_va = np.bincount(y3["valid"], minlength=3)
        insuff = (len(y3["valid"]) < MIN_FLAT_VA
                  or cnt_va[0] < MIN_CLASS_VA or cnt_va[2] < MIN_CLASS_VA)
        st3 = usable_stride(y3["train"], stride, 3)
        if st3 is None:
            rows += [insufficient_row(arm, "B1a_entry", y3["valid"],
                                      "insufficient_train_class"),
                     insufficient_row(arm, "B3_blind", y3["valid"],
                                      "insufficient_train_class")]
            print(f"  [B1a/B3] {arm}: insufficient train classes "
                  f"{np.bincount(y3['train'], minlength=3)}", flush=True)
            b1a = None
            flush()
        else:
            b1a = cell_b1a(arm, Xf, y3, st3)
            b3 = cell_b3(arm, Xf, y3, b1a, st3)
            if insuff:
                b1a["note"] = b3["note"] = "insufficient_flat"
            rows += [b1a, b3]
            flush()
        if b1a is not None:
            dir_full = float(np.nanmean([b1a["auc_p1"], b1a["auc_m1"]]))
            gap = dir_full - b3["auc"]
            if (not insuff) and b1a["p"] <= 0.05 and gap > GAP_BAND:
                Xp_grid = get_proxy(ctx, pwins)
                Xp = {s: Xp_grid[s][mflat[s]] for s in ("train", "valid")}
                rows.append(cell_b3p_entry(arm, Xp, y3, b1a, st3))
                flush()

        # ctrl good/bad
        if kind == "s6b":
            c = ctrl_mfe(arm, col, cache, seg2, enc, ctx["trigs"], stride,
                         S, vol_idx, w_cap)
            if not np.isfinite(c.get("auc", float("nan"))) or \
                    min(c["n_va_pos"], c["n_va_neg"]) < MIN_CLASS_VA:
                c["note"] = "insufficient_pretrig"
            rows.append(c)
        else:
            rows.append(census_ctrl(arm, cache, seg, enc, S, stride))
        flush()

        # B1b exit
        if kind == "s6b":
            rows += exit_cell_rows(arm, cache, seg2, enc, vol_idx, stride,
                                   w_cap)
        else:
            Xp_grid = get_proxy(ctx, pwins)
            rows += census_exit_rows(arm, cache, seg, enc, vol_idx,
                                     Xp_grid, stride)
        flush()
        done.add(arm)
        done_f.write_text("\n".join(sorted(done)))
        print(f"  [arm done] {arm} ({time.time() - t_arm:.0f}s; "
              f"total {time.time() - t_all:.0f}s)", flush=True)

    print(f"[write] {out_cells} / {out_rl} ({len(rows)} rows, "
          f"{time.time() - t_all:.0f}s)")


if __name__ == "__main__":
    main()
