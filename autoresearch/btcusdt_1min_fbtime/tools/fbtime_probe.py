#!/usr/bin/env python
"""btcusdt_1min_fbtime — maker-chain taker-fallback repricing probe.

design FROZEN 2026-09-30 (HH-99). Zero model fits. Consumes the parent
campaign's frozen E3 event table verbatim and re-derives the maker-chain
accounting three ways:

  A   baseline, verbatim l2_exec_pilot.stage_metrics2 maths — the taker
      fallback is priced in the EXIT minute [xt+55s, xt+60s)
  B1  fallback priced at the moment the 300 s maker exit is known unfilled
      (t_d = xt+360s): base VWAP [t_d, t_d+5s); spread still exit-minute
  B2  as B1, but the half-spread is also measured at [t_d, t_d+60s)

K1b gate: A must reproduce the frozen results_e3_m1m4.tsv net_chain column
row-for-row before B1/B2 are reported. Failing that, B is not printed.

Stages:
  scope    fallback / boundary counts from the frozen per-event table only
  stage0b  T1 anchor re-derivation against current data, report not assert
  read     K1 + K1b gates, then the A/B1/B2 summary
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

TOOLS = os.path.join("tools", "feature_diagnostics")
sys.path.insert(0, TOOLS)
import gbdt_3class_probe as g3          # frozen: FOLDS, DEV_END, NPY, _f
import gbdt_execdom_probe as x10        # frozen: v3_arr, load_npz
import l2_exec_pilot as l2              # frozen: tape loader + constants
import gbdt_calibtape_probe as ct       # frozen: TAU_CALIB, T1 literals

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_fbtime")
PARENT = os.path.join("autoresearch", "btcusdt_1min_calib_tape")
EV_TSV = os.path.join(PARENT, "results_e3_events.tsv")
FROZEN_M = os.path.join(PARENT, "results_e3_m1m4.tsv")
S0_TSV = os.path.join(OUT_DIR, "results_stage0.tsv")
S1_TSV = os.path.join(OUT_DIR, "results_stage1.tsv")
S1_EV = os.path.join(OUT_DIR, "results_stage1_events.tsv")

FILL_FLOOR = 0.60                      # K1
EV_COLS = ["set", "fold", "date", "pos", "side", "spread_bps",
           "spread_bps_dec", "net_tape", "net_tape_b1", "net_tape_b2",
           "last5_fallback", "fb_b", "ent_def60", "exit_def300",
           "day_tape_extended", "win_crosses_day", "net_chain",
           "net_chain_b1", "net_chain_b2"]
SUM_COLS = ["fold", "n_ev", "n_chain", "n_fb", "fb_rate",
            "exit_def300_rate", "chain_med", "chain_med_b1",
            "chain_med_b2", "chain_mean", "chain_mean_b1",
            "chain_mean_b2", "chain_q1", "chain_q1_b1", "chain_q1_b2"]


class Tape:
    """Day tape with on-demand next-day concatenation.

    stage_metrics2 groups by date and never reaches past the day file; the
    repriced windows can run to xt+420s, so a handful of events need the
    following day. Keeps at most two decoded days alive.
    """

    def __init__(self):
        self._cache: dict[str, tuple] = {}

    def _day(self, date_str):
        if date_str not in self._cache:
            if len(self._cache) >= 2:
                self._cache.pop(next(iter(self._cache)))
            self._cache[date_str] = l2._load_day(date_str)
        return self._cache[date_str]

    def span(self, date_str, need_ms):
        """(ts, px, q, tb) for `date_str`, extended if need_ms overruns."""
        ts, px, q, mkr = self._day(date_str)
        used_next = False
        if need_ms > ts[-1]:
            nxt = (pd.Timestamp(date_str) + pd.Timedelta(days=1)) \
                .strftime("%Y-%m-%d")
            f = os.path.join(l2.DATA_DIR, f"BTCUSDT-aggTrades-{nxt}.zip")
            if os.path.exists(f):
                ts2, px2, q2, mkr2 = self._day(nxt)
                ts = np.concatenate([ts, ts2])
                px = np.concatenate([px, px2])
                q = np.concatenate([q, q2])
                mkr = np.concatenate([mkr, mkr2])
                used_next = True
        return ts, px, q, ~mkr, used_next


def _half_spread(px, q, tb, sl, a, b):
    """(spread_bps, half_bps) over [a, b) — verbatim stage_metrics2 form."""
    w = sl(a, b)
    vb = l2._vwap(px[w][tb[w]], q[w][tb[w]])
    vs = l2._vwap(px[w][~tb[w]], q[w][~tb[w]])
    mid = (vb + vs) / 2.0
    sp = ((vb - vs) / mid * 1e4
          if np.isfinite(vb) and np.isfinite(vs) else float("nan"))
    return sp, (sp / 2.0 if np.isfinite(sp) else 0.0)


def _taker_net(px, q, sl, side, last5, minute, half, entry_close):
    """VWAP over `last5`, falling back to `minute` -> net_tape.

    Window pair verbatim stage_metrics2: primary = last 5 s of the pricing
    minute, fallback = that whole minute (NOT a 60 s span from the 55 s
    mark). Getting this wrong is what K1b exists to catch.
    """
    base = l2._vwap(px[sl(*last5)], q[sl(*last5)])
    fb = 0
    if not np.isfinite(base):
        w = sl(*minute)
        base, fb = l2._vwap(px[w], q[w]), 1
    if not np.isfinite(base):
        return float("nan"), fb, float("nan")
    p_tape = base * (1.0 - side * half / 1e4)
    net = side * (np.log(p_tape) - np.log(entry_close)) * 1e4 - l2.MIXED_RT
    return net, fb, p_tape


# --------------------------------------------------------------- stages
def stage_scope(args):
    m = pd.read_csv(FROZEN_M, sep="\t")
    ev = pd.read_csv(EV_TSV, sep="\t")
    filled = m[m["ent_def60"] == 1]
    fb = filled[filled["exit_def300"] == 0]
    print(f"events {len(ev)}; filled (ent_def60) {len(filled)}; "
          f"taker-fallback {len(fb)} "
          f"({len(fb) / len(filled) * 100:.2f}% of filled)")
    g = filled.groupby("fold")["exit_def300"]
    for k, s in g:
        print(f"  f{k}: n {len(s)}, fallback {int((s == 0).sum())}, "
              f"exit_def300_rate {float(s.mean()):.4f}")
    xt = ev["exit_ts"].astype(float)
    for reach in (365.0, 420.0):
        cross = xt.add(reach).map(l2.utc_date) != ev["date"]
        need = sorted(set(xt[cross].add(reach).map(l2.utc_date)))
        missing = [d for d in need
                   if not os.path.exists(os.path.join(
                       l2.DATA_DIR, f"BTCUSDT-aggTrades-{d}.zip"))]
        print(f"  xt+{reach:.0f}s crosses UTC day: {int(cross.sum())} "
              f"events; next-day files missing from mirror: {len(missing)}")


def stage_stage0b(args):
    """T1 anchors against current data — reports Delta, never asserts."""
    arr = x10.v3_arr()
    print(f"[0b] {g3.NPY} shape={arr.shape} DEV_END={g3.DEV_END}")
    close = np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64)
    rows, ok = [], True
    for k in g3.FOLDS:
        z = x10.load_npz(ct.H, k)
        pos_a = z["pos"].astype(np.int64)
        sd = z["p"][:, -1] - z["p"][:, 0]
        sgn = np.sign(sd).astype(np.int64)
        ps = np.where(sd > 0, z["p"][:, -1], z["p"][:, 0])
        idx = np.flatnonzero((ps >= ct.TAU_CALIB[k]) & (sgn != 0))
        first = np.concatenate([[True], np.diff(pos_a[idx]) > 1]) \
            if len(idx) else np.zeros(0, bool)
        heads = idx[first]
        pos_e, side_e = pos_a[heads], sgn[heads]
        keep = pos_e + ct.H < g3.DEV_END
        pos_e, side_e = pos_e[keep], side_e[keep]
        net = side_e * (np.log(close[pos_e + ct.H])
                        - np.log(close[pos_e])) * 1e4 - l2.MAKER_RT
        gn, ln = len(pos_e), ct.N_CLU_LIT[k]
        gs, ls = g3._f(float(np.mean(net)), 2), ct.NET_CLU_LIT[k]
        ok &= (gn == ln) and (gs == ls)
        rows += [dict(stage="0b", fold=k, anchor="n_clu", orig=ln,
                      retest=gn, delta=gn - ln),
                 dict(stage="0b", fold=k, anchor="net_clu@mk2", orig=ls,
                      retest=gs,
                      delta=f"{float(gs) - float(ls):+.2f}")]
        print(f"[0b] f{k}: n_clu {gn} (orig {ln}, d {gn - ln:+d}); "
              f"net_clu@mk2 {gs} (orig {ls}, "
              f"d {float(gs) - float(ls):+.2f})")
    pd.DataFrame(rows).to_csv(S0_TSV, sep="\t", index=False)
    print(f"[0b] all T1 anchors identical: {ok} -> wrote {S0_TSV}")


def stage_read(args):
    ev = pd.read_csv(EV_TSV, sep="\t")
    frozen = pd.read_csv(FROZEN_M, sep="\t")

    # ---- K1: exit definite-fill floor (instrument trust, pre-economics)
    filled = frozen[frozen["ent_def60"] == 1]
    rate = filled.groupby("fold")["exit_def300"].mean()
    print("[K1] exit_def300 rate per fold: "
          + ", ".join(f"f{k} {v:.4f}" for k, v in rate.items()))
    assert bool((rate >= FILL_FLOOR).all()), \
        f"K1 FAIL: exit definite-fill below {FILL_FLOOR} — STOP"
    print(f"[K1] PASS (floor {FILL_FLOOR})")

    tape, rows = Tape(), []
    for d_, day_ev in ev.groupby("date"):
        need = float(day_ev["exit_ts"].max()) * 1000 + 420_000
        ts, px, q, tb, used_next = tape.span(d_, need)
        day_end_ms = (pd.Timestamp(d_) + pd.Timedelta(days=1)).value // 10 ** 6

        def sl(a, b):
            return slice(np.searchsorted(ts, a), np.searchsorted(ts, b))

        for _, e in day_ev.iterrows():
            side = int(e["side"])
            et, xt = float(e["entry_ts"]) * 1000, float(e["exit_ts"]) * 1000
            ent_c, exit_c = float(e["entry_close"]), float(e["exit_close"])
            sp, half = _half_spread(px, q, tb, sl, xt, xt + 60_000)
            t_d = xt + 360_000
            sp_d, half_d = _half_spread(px, q, tb, sl, t_d, t_d + 60_000)

            a_w = ((xt + 55_000, xt + 60_000), (xt, xt + 60_000))
            d_w = ((t_d, t_d + 5_000), (t_d, t_d + 60_000))
            net_a, fb_a, _ = _taker_net(px, q, sl, side, *a_w, half, ent_c)
            net_b1, fb_b, _ = _taker_net(px, q, sl, side, *d_w, half,
                                         ent_c)
            net_b2, _, _ = _taker_net(px, q, sl, side, *d_w, half_d, ent_c)

            w60 = sl(et + 60_000, et + 120_000)
            ent_ok = bool((px[w60] < ent_c).any() if side > 0
                          else (px[w60] > ent_c).any())
            wx = sl(xt + 60_000, xt + 360_000)
            xdef = bool((px[wx] > exit_c).any() if side > 0
                        else (px[wx] < exit_c).any())
            gross = side * (np.log(exit_c) - np.log(ent_c)) * 1e4

            def chain(net_fb):
                if not ent_ok:
                    return float("nan")
                return gross - l2.MAKER_RT if xdef else net_fb

            rows.append([
                e["set"], int(e["fold"]), d_, int(e["pos"]), side,
                sp, sp_d, net_a, net_b1, net_b2, fb_a, fb_b,
                int(ent_ok), int(xdef), int(used_next),
                int(t_d + 60_000 > day_end_ms),
                chain(net_a), chain(net_b1), chain(net_b2)])
        print(f"[read] {d_}: {len(day_ev)} events"
              + (" (+next day)" if used_next else ""), flush=True)

    m = pd.DataFrame(rows, columns=EV_COLS)

    # ---- K1b: variant A must reproduce the frozen net_chain row-for-row
    key = ["fold", "pos"]
    j = m[key + ["net_chain", "ent_def60", "exit_def300"]].merge(
        frozen[key + ["net_chain"]], on=key, how="outer",
        suffixes=("_new", "_old"), indicator=True)
    assert bool((j["_merge"] == "both").all()), \
        f"K1b FAIL: event-key mismatch vs frozen table — STOP\n{j['_merge'].value_counts()}"
    a = j["net_chain_new"].to_numpy(np.float64)
    b = pd.to_numeric(j["net_chain_old"], errors="coerce").to_numpy()
    both_nan = np.isnan(a) & np.isnan(b)
    # frozen file stores net_chain rounded to 3 dp
    dev = np.abs(np.round(a, 3) - b)
    close_ = dev <= 1e-9
    bad = ~(both_nan | close_)
    worst = float(np.nanmax(dev)) if np.isfinite(dev).any() else 0.0
    print(f"[K1b] rows {len(j)}; nan-matched {int(both_nan.sum())}; "
          f"value-matched {int(close_.sum())}; mismatched {int(bad.sum())}; "
          f"max |dev| {worst:.2e}")
    if int(bad.sum()):
        print(j[bad].head(10).to_string())
    assert not int(bad.sum()), \
        "K1b FAIL: variant A does not reproduce frozen net_chain — STOP"
    print("[K1b] PASS — variant A is faithful; B1/B2 may be read")

    m.round(4).to_csv(S1_EV, sep="\t", index=False)

    out = []
    for k, g in m.groupby("fold"):
        ch = {v: pd.to_numeric(g[c], errors="coerce")
              for v, c in (("a", "net_chain"), ("b1", "net_chain_b1"),
                           ("b2", "net_chain_b2"))}
        n_fb = int(((g["ent_def60"] == 1) & (g["exit_def300"] == 0)).sum())
        fl = int((g["ent_def60"] == 1).sum())
        out.append([int(k), len(g), int(ch["a"].notna().sum()), n_fb,
                    round(n_fb / fl, 4),
                    round(float(g[g["ent_def60"] == 1]["exit_def300"]
                                .mean()), 4)]
                   + [round(float(ch[v].median()), 3)
                      for v in ("a", "b1", "b2")]
                   + [round(float(ch[v].mean()), 3)
                      for v in ("a", "b1", "b2")]
                   + [round(float(ch[v].quantile(.25)), 3)
                      for v in ("a", "b1", "b2")])
    s = pd.DataFrame(out, columns=SUM_COLS).sort_values("fold")
    s.to_csv(S1_TSV, sep="\t", index=False)

    print("\n[Stage 1 summary]")
    print(s.to_string(index=False))

    lines = []
    for stat in ("chain_med", "chain_mean"):
        va = s[stat].to_numpy(np.float64)
        for v in ("b1", "b2"):
            vb = s[f"{stat}_{v}"].to_numpy(np.float64)
            lines += [(f"{stat}_{v}_delta_per_fold",
                       ",".join(f"{x:+.3f}" for x in vb - va)),
                      (f"{stat}_{v}_med4",
                       f"{float(np.median(vb)):+.3f}"),
                      (f"{stat}_{v}_med4_delta",
                       f"{float(np.median(vb)) - float(np.median(va)):+.3f}")]
        lines.append((f"{stat}_med4", f"{float(np.median(va)):+.3f}"))

    # frozen G1/G2 gates re-evaluated under each variant (P4)
    for v, sfx in (("a", ""), ("b1", "_b1"), ("b2", "_b2")):
        cm = s[f"chain_med{sfx}"].to_numpy(np.float64)
        ca = s[f"chain_mean{sfx}"].to_numpy(np.float64)
        nv = s["n_chain"].to_numpy(np.int64)
        g1 = bool((cm > 0).all() and np.median(cm) > 0
                  and np.median(ca) > 0 and (nv >= 100).all())
        g2 = bool(g1 and np.median(cm) > ct.DC01_CHAIN_MED4
                  and np.median(ca) > ct.DC01_CHAIN_MEAN4)
        lines += [(f"G1_{v}", str(g1)), (f"G2_{v}", str(g2))]

    is_fb = (m["ent_def60"] == 1) & (m["exit_def300"] == 0)
    cross = m["win_crosses_day"] == 1
    lines += [("n_fallback_events", str(int(is_fb.sum()))),
              ("n_win_crosses_day", str(int(cross.sum()))),
              ("n_fallback_and_crosses_day",
               str(int((is_fb & cross).sum()))),
              ("n_events_on_extended_day_tape",
               str(int((m["day_tape_extended"] == 1).sum()))),
              ("K1", "PASS"), ("K1b", "PASS")]

    print("\n[Stage 1 verdict]")
    with open(S1_TSV, "a") as fh:
        for k_, v_ in lines:
            print(f"    {k_:34s} {v_}")
            fh.write("\t".join(["summary", k_, v_]
                               + [""] * (len(SUM_COLS) - 3)) + "\n")
    print(f"\n[done] wrote {S1_TSV} + {S1_EV}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["scope", "stage0b", "read"])
    args = ap.parse_args()
    dict(scope=stage_scope, stage0b=stage_stage0b,
         read=stage_read)[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
