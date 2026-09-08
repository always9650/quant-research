"""well_session1 P0 — audit before any reading is taken.

  A  bookDepth hourly panel: rows / missing days / missing hours / snapshots per hour /
     band monotonicity (n1 < n2 < n5) / coverage against the 4h W1 decision grid
  B  DST transition table (America/New_York + Europe/London) and the UTC <-> NY hour map in
     both states (spec point 6: every session reading is reported on both clocks)
  C  S5 / 6b label recomputation reconciled bit-for-bit against the frozen
     reports/stage6b_label_stats.tsv (>= 800 rows required before P2 may be believed)
  D  W1 six-phase symbol attribution (why axis A is degenerate)
  E  BTC 1-min dev grid gap statistics (P3 input)

Run:  uv run python tools/well_gen/ws1_p0_audit.py [--skip-c]
Out:  autoresearch/well_session1/reports/ws1_p0_audit.md (+ ws1_p0_*.tsv)
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.ws1_common import (REP, UNIVERSE9, NY, PHASES, SEG_DEV_END, load_bookdepth,   # noqa: E402
                                       load_segments, dst_transitions, hour_index, md, write_tsv)

OLD_STATS = ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports" / "stage6b_label_stats.tsv"


# ─────────────────── A. bookDepth ───────────────────
def audit_bookdepth(out):
    b = load_bookdepth()
    rows = []
    for sym, g in b.groupby("sym"):
        days = pd.DatetimeIndex(g.hour).normalize().unique()
        full_days = pd.date_range(g.hour.min().normalize(), g.hour.max().normalize(), freq="D")
        full_h = pd.date_range(g.hour.min(), g.hour.max(), freq="h")
        mono = (g.bid1_med < g.bid2_med).mean(), (g.bid2_med < g.bid5_med).mean()
        rows.append(dict(sym=sym, n_hours=len(g), start=str(g.hour.min()), end=str(g.hour.max()),
                         missing_days=len(full_days.difference(days)),
                         missing_hours=len(full_h.difference(pd.DatetimeIndex(g.hour))),
                         nsnap_med=int(g.n_snap.median()), nsnap_p05=int(g.n_snap.quantile(0.05)),
                         hours_lt30snap=int((g.n_snap < 30).sum()),
                         mono_1lt2=round(float(mono[0]), 4), mono_2lt5=round(float(mono[1]), 4)))
    t = write_tsv(rows, REP / "ws1_p0_bookdepth.tsv")
    seg = load_segments()
    dec = seg[seg.dec_time >= b.hour.min()]
    cov = []
    for sym, g in dec.groupby("sym"):
        have = set(pd.DatetimeIndex(b[b.sym == sym].hour))
        h = pd.DatetimeIndex(g.dec_time).floor("h")
        cov.append(dict(sym=sym, n_dec_in_window=len(g), dec_hour_covered=int(sum(x in have for x in h)),
                        cov=round(float(np.mean([x in have for x in h])), 4)))
    c = write_tsv(cov, REP / "ws1_p0_bd_coverage.tsv")
    out.append("## A. bookDepth 小時面板\n\n" + md(t) + "\n\n**W1 決策小時覆蓋（bookDepth 窗內）**\n\n" + md(c, 4) + "\n")
    return b


# ─────────────────── B. DST ───────────────────
def audit_dst(b, out):
    tr = pd.concat([dst_transitions(NY, "2021-01-01"), dst_transitions("Europe/London", "2021-01-01")]
                   ).sort_values("utc").reset_index(drop=True)
    tr["utc"] = tr.utc.astype(str)
    write_tsv(tr, REP / "ws1_p0_dst.tsv")
    hh = pd.DataFrame({"utc_hour": range(24)})
    ref_s = pd.Timestamp("2023-07-01"); ref_w = pd.Timestamp("2023-01-15")
    hh["ny_hour_dst"] = hour_index(ref_s + pd.to_timedelta(hh.utc_hour, "h"), NY)
    hh["ny_hour_std"] = hour_index(ref_w + pd.to_timedelta(hh.utc_hour, "h"), NY)
    write_tsv(hh, REP / "ws1_p0_hourmap.tsv")
    share = float(b.dst.mean())
    out.append(f"## B. DST 天然實驗\n\n轉換表（2021-01-01 起，UTC 時刻）：\n\n{md(tr)}\n\n"
               f"UTC ↔ NY 小時對照（夏令 = UTC−4、冬令 = UTC−5）：\n\n{md(hh)}\n\n"
               f"bookDegth 窗內 DST 佔比 = {share:.3f}（夏令小時 / 全部小時）；"
               f"歐美切換錯位 ≈ 2 週 × 2 次/年，是把「TradFi 溢出」與「交易所 UTC 機制」分開的槓桿。\n")


# ─────────────────── C. label recompute ───────────────────
def audit_labels(out, folds, splits, reuse=False):
    cache = REP / "ws1_p0_label_recompute.tsv"
    if reuse and cache.exists():
        new = pd.read_csv(cache, sep="\t"); return _reconcile(new, out)
    from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR
    from tools.mcts_oracle.dh_ce_probe import load_universe_ts
    from tools.mcts_oracle.s5_costmult_labels import block_reduce, COST_RT
    from tools.mcts_oracle.s5_g2_mi_probe import runs_of
    from tools.mcts_oracle.s6b_labels import (DW, EXITS, KAPPA_MAIN, N_LIST, RULE_SOURCES,
                                              build_demo_arm, build_rule_arm, rule_entries, snap_grid)
    stats = []
    for fold in folds:
        for split in splits:
            t0 = time.time()
            ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
            entries = rule_entries(ts, r)
            for delta, (W, dw, w5) in DW.items():
                ts_g, r_g = block_reduce(r, ts, delta)
                n_grid = len(ts_g); S = np.concatenate([[0.0], np.cumsum(r_g)])
                base = pd.read_parquet(ROOT / "Datas" / f"s5_labels_{fold}_{split}_d{delta}.parquet")
                assert len(base) == n_grid and (pd.to_datetime(base["ts"]).to_numpy() == ts_g).all()
                for src in list(RULE_SOURCES) + ["demo"]:
                    if src != "demo":
                        e0s, dirs, _ = entries[src]; sg = snap_grid(e0s, delta); keep = sg < n_grid
                        seen, trigs = set(), []
                        for s_, v_ in zip(sg[keep].tolist(), dirs[keep].tolist()):
                            if s_ not in seen: seen.add(s_); trigs.append((s_, v_))
                    for ex in EXITS:
                        mfe = ex == "mfe"
                        for n_mult in N_LIST:
                            B = n_mult * COST_RT
                            for ktag in KAPPA_MAIN:
                                kap = ktag / 100.0
                                if src == "demo":
                                    bb = base[f"{ex}_{w5}_n{n_mult}"].to_numpy(np.int8)
                                    _, recs = build_demo_arm(bb, S, B, kap)
                                else:
                                    _, recs = build_rule_arm(trigs, S, n_grid, W, B, kap, mfe)
                                stats.append(dict(fold=fold, split=split, delta=delta,
                                                  arm=f"s6b_{src}_{ex}_{dw}_n{n_mult}_c{ktag}",
                                                  n_trig=len(recs), n_good=sum(1 for x in recs if x[3]),
                                                  n_bad_cost=sum(1 for x in recs if x[4] == 1),
                                                  n_bad_mae=sum(1 for x in recs if x[4] == 2),
                                                  n_bad_short=sum(1 for x in recs if x[4] == 3)))
            print(f"  {fold}/{split}: {time.time()-t0:.0f}s", flush=True)
    new = pd.DataFrame(stats)
    write_tsv(new, REP / "ws1_p0_label_recompute.tsv")
    return _reconcile(new, out)


def _reconcile(new, out):
    old = pd.read_csv(OLD_STATS, sep="\t")
    key = ["fold", "split", "delta", "arm"]
    m = old.merge(new, on=key, suffixes=("_old", "_new"), how="inner")
    cols = ["n_trig", "n_good", "n_bad_cost", "n_bad_mae", "n_bad_short"]
    diff = {c: int((m[f"{c}_old"] != m[f"{c}_new"]).sum()) for c in cols}
    ok = sum(diff.values()) == 0
    out.append(f"## C. S5 / 6b 標籤重算對帳\n\n對帳列數 = **{len(m)}**（既有 TSV {len(old)} 列、重算 {len(new)} 列）；"
               f"逐欄不符筆數 {diff} → **{'PASS（逐 bit 相同）' if ok else 'FAIL'}**。\n")
    return ok, len(m)


# ─────────────────── D. W1 phases ───────────────────
def audit_phases(out):
    seg = load_segments()
    rows = []
    for sym, g in seg.groupby("sym"):
        vc = g.hour_utc.value_counts().sort_index()
        rows.append(dict(sym=sym, n_seg=len(g), phase_utc=int(vc.index[0]) if len(vc) == 1 else -1,
                         n_distinct_utc_hours=len(vc), n_distinct_ny_hours=int(g.hour_ny.nunique()),
                         first=str(g.ts.min()), last=str(g.ts.max())))
    t = write_tsv(rows, REP / "ws1_p0_phases.tsv")
    pooled = seg.hour_utc.value_counts().sort_index()
    win = seg[seg.ts >= pd.Timestamp("2023-01-01")]
    wrows = [dict(sym=sym, n_seg=len(g), phase_utc=int(g.hour_utc.iloc[0]),
                  n_distinct_utc=int(g.hour_utc.nunique()),
                  ny_hours="/".join(str(int(h)) for h in sorted(g.hour_ny.unique())))
             for sym, g in win.groupby("sym")]
    wt = write_tsv(wrows, REP / "ws1_p0_phases_window.tsv")
    wp = win.hour_utc.value_counts().sort_index()
    out.append("## D. W1 六相位歸屬\n\n" + md(t) + "\n\npooled 決策小時分佈（UTC，全 dev）："
               + ", ".join(f"{int(h)}h={int(n)}" for h, n in pooled.items())
               + f"；相異小時數 = {seg.hour_utc.nunique()}。\n\n"
               "**⚠ 對 spec「既有事實 #1」的修正**：`reb = arange(L720, n-H, H)` 是**索引**步長，"
               "不是 wall-clock 步長；4h 序列一旦有缺口，相位就整段平移。全 dev 上每幣相位是"
               "**分段常數**（換相位次數 0–8 次，等於 dt≠24h 的段數），主相位佔 72–100 % 段數，"
               "非 spec 假設的「恆定單一相位」。\n\n"
               "**bookDepth 窗內（2023-01-01 起）**則確實恆定，且 U9 只落在 **3 個** UTC 小時：\n\n"
               + md(wt) + "\n\npooled（窗內）："
               + ", ".join(f"{int(h)}h={int(n)}" for h, n in wp.items())
               + "。→ 方向層的相位軸比 spec 假設更退化（6 格→窗內 3 格、且與 symbol 完全共線），"
               "但 P1 的執行成本問題不受影響（成本掛在小時、不掛在方向）。\n")
    return seg


# ─────────────────── E. 1-min grid ───────────────────
def audit_1min(out):
    from tools.well_gen.wc1_common import load_1min
    rows = []
    for sym in ("BTCUSDT",):
        _, st = load_1min(sym)
        rows.append(st)
    t = write_tsv(rows, REP / "ws1_p0_1min.tsv")
    out.append("## E. BTC 1-min dev grid\n\n" + md(t) + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-c", action="store_true")
    ap.add_argument("--reuse-c", action="store_true")
    ap.add_argument("--folds", nargs="+", default=["F1", "F2", "F3", "F4"])
    ap.add_argument("--splits", nargs="+", default=["train", "valid"])
    a = ap.parse_args()
    out = ["# ws1 P0 — 審計報告\n",
           "> dev-only（W1 段 ts+24h ≤ 2024-12-11、1-min ≤ 2024-12-10 23:59）；零 RL、零訓練、零 frozen 讀取。\n"]
    b = audit_bookdepth(out); audit_dst(b, out); audit_phases(out); audit_1min(out)
    if not a.skip_c:
        audit_labels(out, a.folds, a.splits, a.reuse_c)
    (REP / "ws1_p0_audit.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
