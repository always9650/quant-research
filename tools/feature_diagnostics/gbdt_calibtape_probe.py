#!/usr/bin/env python
"""btcusdt_1min_calib_tape — E3: calib_pi0.5107 maker-chain tape single read.

Supervised-probe saga closer (design FROZEN 2026-07-27). Zero HGB fits.
Consumes the tape-face reading left open by tau_calib closure honest
boundary #3: clu tk10 med4 -1.48 is ~1.5 bps from breakeven, while the
R-L201 maker-chain measured cluster unit cost is 2/6 bps. Single question:
does calib_pi0.5107 clear deployment economics (G1) and beat R-DC01 (G2)?

Frozen carriers (verbatim, zero rewritten math):
  tau(pi_bar) = [0.605, 0.475, 0.645, 0.645]     (L-TC01 literal)
  E3 events   = cluster heads on the npz test p streams, head derivation
                verbatim l2_exec_pilot.build_events (E1-style, uncapped,
                all event days; UTC-day-boundary drop rule verbatim)
  tape chain  = l2_exec_pilot.stage_metrics2 (design_r2 51db7ee), reused
                via module import + OUT_DIR redirection

Stages (sequential, stop on any anchor fail):
  plan   build E3 events; T1 anchors: pre-drop n_clu == [2401, 7024, 117,
         298] and Close-accounting net_clu@mk2 string-identical to
         [+7.48, -1.79, +17.40, +5.57]
  fetch  idempotent aggTrades day-file download for E3 event days
  smoke  T2: re-run stage_metrics2 on the frozen l2_exec
         results_events2.tsv (output redirected); produced summary must
         be byte-identical to the frozen results_summary_r2.tsv
  read   E3 single read (stage_metrics2 on E3 events; requires T2 PASS
         marker) + pre-registered G1/G2 verdict

Pre-registered gates (design section 4):
  G1: chain_med > 0 on 4/4 folds AND med4(chain_med) > 0;
      med4(chain_mean) > 0; n_ev >= 100 on 4/4 folds.
  G2 (needs G1): med4(chain_med) > +7.481 AND med4(chain_mean) > +2.651
      (R-DC01 E2 r2 baseline, label_redesign section 7 R1-b verbatim).
Decision: G1 fail -> NoGo (L-CT01); G1 pass G2 fail -> GREY (R-CT01
record, R-DC01 stays deployment first choice); both pass -> R-CT01.
"""
from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3        # frozen: FOLDS, DEV_END, _f
import gbdt_execdom_probe as x10      # frozen: v3_arr, load_npz
import l2_exec_pilot as l2            # frozen: r2 chain accounting

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_calib_tape")
L2_DIR = os.path.join("autoresearch", "btcusdt_1min_l2_exec")
EV_TSV = os.path.join(OUT_DIR, "results_e3_events.tsv")
MAN_TSV = os.path.join(OUT_DIR, "results_e3_manifest.tsv")
NOTES = os.path.join(OUT_DIR, "plan_notes_e3.txt")
SMOKE_TSV = os.path.join(OUT_DIR, "results_smoke.tsv")
E3_TSV = os.path.join(OUT_DIR, "results_e3.tsv")
E3_M1M4 = os.path.join(OUT_DIR, "results_e3_m1m4.tsv")

H = 60
TAU_CALIB = {0: 0.605, 1: 0.475, 2: 0.645, 3: 0.645}   # L-TC01 literal
# T1 anchors — tau_calib results_test.tsv star-row literals
N_CLU_LIT = {0: 2401, 1: 7024, 2: 117, 3: 298}
NET_CLU_LIT = {0: "+7.48", 1: "-1.79", 2: "+17.40", 3: "+5.57"}
# G2 baseline — R-DC01 E2 r2 (label_redesign section 7 R1-b verbatim)
DC01_CHAIN_MED4 = 7.481
DC01_CHAIN_MEAN4 = 2.651
N_EV_FLOOR = 100


def build_e3_events():
    """E3 cluster-head events; head derivation verbatim l2.build_events."""
    arr = x10.v3_arr()
    close = np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64)
    dates_col = arr[:, 0]
    rows = []
    for k in g3.FOLDS:
        z = x10.load_npz(H, k)
        pos_a = z["pos"].astype(np.int64)
        sd = z["p"][:, -1] - z["p"][:, 0]
        sgn = np.sign(sd).astype(np.int64)
        ps = np.where(sd > 0, z["p"][:, -1], z["p"][:, 0])
        m = (ps >= TAU_CALIB[k]) & (sgn != 0)
        idx = np.flatnonzero(m)
        first = np.concatenate([[True], np.diff(pos_a[idx]) > 1]) \
            if len(idx) else np.zeros(0, bool)
        heads = idx[first]
        pos_e, side_e = pos_a[heads], sgn[heads]
        ok = pos_e + H < g3.DEV_END
        pos_e, side_e = pos_e[ok], side_e[ok]
        # ---- T1 anchors (stop on fail)
        assert len(pos_e) == N_CLU_LIT[k], (k, len(pos_e), N_CLU_LIT[k])
        net = side_e * (np.log(close[pos_e + H])
                        - np.log(close[pos_e])) * 1e4 - l2.MAKER_RT
        got = g3._f(float(np.mean(net)), 2)
        assert got == NET_CLU_LIT[k], (k, got, NET_CLU_LIT[k])
        for p_, s_ in zip(pos_e, side_e):
            t0 = float(dates_col[p_])
            rows.append(dict(
                set="E3", fold=k, date=l2.utc_date(t0), pos=int(p_),
                side=int(s_), entry_ts=t0, entry_close=float(close[p_]),
                exit_ts=float(dates_col[p_ + H]),
                exit_close=float(close[p_ + H])))
        print(f"[plan] f{k}: T1 OK (n_clu {len(pos_e)}, "
              f"net_clu@mk2 {got})", flush=True)
    return pd.DataFrame(rows)


def stage_plan(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    ev = build_e3_events()
    # boundary drop: whole window must sit inside the entry's UTC day
    end_day = ev["exit_ts"].astype(float).add(300.0).map(l2.utc_date)
    n_bound = int((end_day != ev["date"]).sum())
    kept = ev[end_day == ev["date"]].sort_values(["fold", "pos"])
    kept.to_csv(EV_TSV, sep="\t", index=False)
    man = kept.groupby(["fold", "date"]).size().reset_index(name="n_e3")
    man["fname"] = "BTCUSDT-aggTrades-" + man["date"] + ".zip"
    man.to_csv(MAN_TSV, sep="\t", index=False)
    with open(NOTES, "w") as fh:
        fh.write(f"boundary_dropped\t{n_bound}\n")
    per = kept.groupby("fold").size().reindex(g3.FOLDS, fill_value=0)
    print(f"[plan] {len(kept)} events kept ({n_bound} boundary-dropped); "
          f"per-fold n_ev {per.tolist()}; "
          f"{man['date'].nunique()} day files", flush=True)


def stage_fetch(args):
    man = pd.read_csv(MAN_TSV, sep="\t")
    run = os.path.join(OUT_DIR, "run_fetch")
    os.makedirs(run, exist_ok=True)
    man.rename(columns={"n_e3": "n_e1"}).assign(n_e2=0).to_csv(
        os.path.join(run, "results_manifest2.tsv"), sep="\t", index=False)
    old = l2.OUT_DIR
    try:
        l2.OUT_DIR = run
        l2.stage_fetch2(args)           # idempotent curl loop, verbatim
    finally:
        l2.OUT_DIR = old
        shutil.rmtree(run, ignore_errors=True)


def _run_metrics2(run_dir, events_src, notes_src):
    """stage_metrics2 verbatim with OUT_DIR redirected to run_dir."""
    os.makedirs(run_dir, exist_ok=True)
    shutil.copyfile(events_src,
                    os.path.join(run_dir, "results_events2.tsv"))
    shutil.copyfile(notes_src, os.path.join(run_dir, "plan_notes2.txt"))
    old = l2.OUT_DIR
    try:
        l2.OUT_DIR = run_dir
        l2.stage_metrics2(None)
    finally:
        l2.OUT_DIR = old


def stage_smoke(args):
    """T2: byte-identical reproduction of the frozen r2 summary."""
    run = os.path.join(OUT_DIR, "smoke_t2")
    _run_metrics2(run, os.path.join(L2_DIR, "results_events2.tsv"),
                  os.path.join(L2_DIR, "plan_notes2.txt"))
    same_sum = filecmp.cmp(os.path.join(run, "results_summary_r2.tsv"),
                           os.path.join(L2_DIR, "results_summary_r2.tsv"),
                           shallow=False)
    same_m = filecmp.cmp(os.path.join(run, "results_m1m4_r2.tsv"),
                         os.path.join(L2_DIR, "results_m1m4_r2.tsv"),
                         shallow=False)
    assert same_sum, "T2 FAIL: summary_r2 not byte-identical — STOP"
    with open(SMOKE_TSV, "w") as fh:
        fh.write("anchor\tresult\n")
        fh.write("T2_summary_r2_byte_identical\tTrue\n")
        fh.write(f"T2_m1m4_r2_byte_identical\t{same_m}\n")
    shutil.rmtree(run, ignore_errors=True)
    print(f"[smoke] T2 PASS: summary byte-identical (m1m4 {same_m})",
          flush=True)


def stage_read(args):
    assert os.path.exists(SMOKE_TSV), "T2 smoke marker missing — STOP"
    sm = pd.read_csv(SMOKE_TSV, sep="\t")
    assert str(sm.loc[sm["anchor"] == "T2_summary_r2_byte_identical",
                      "result"].iloc[0]) == "True", "T2 not PASS — STOP"
    run = os.path.join(OUT_DIR, "run_e3")
    _run_metrics2(run, EV_TSV, NOTES)
    shutil.move(os.path.join(run, "results_summary_r2.tsv"), E3_TSV)
    shutil.move(os.path.join(run, "results_m1m4_r2.tsv"), E3_M1M4)
    shutil.rmtree(run, ignore_errors=True)

    s = pd.read_csv(E3_TSV, sep="\t")
    e3 = s[s["set"] == "E3"].sort_values("fold")
    cm = e3["chain_med"].to_numpy(np.float64)
    ca = e3["chain_mean"].to_numpy(np.float64)
    cq = e3["chain_q1"].to_numpy(np.float64)
    nv = e3["n_ev"].to_numpy(np.int64)
    med_cm, med_ca = float(np.median(cm)), float(np.median(ca))

    g1_1 = bool((cm > 0).all() and med_cm > 0)
    g1_2 = bool(med_ca > 0)
    g1_3 = bool((nv >= N_EV_FLOOR).all())
    g1 = g1_1 and g1_2 and g1_3
    g2_1 = bool(med_cm > DC01_CHAIN_MED4)
    g2_2 = bool(med_ca > DC01_CHAIN_MEAN4)
    g2 = g1 and g2_1 and g2_2
    if not g1:
        decision = "NoGo (L-CT01)"
    elif not g2:
        decision = "GREY (R-CT01 record; R-DC01 stays first choice)"
    else:
        decision = "R-CT01 (deployment first choice -> calib_pi0.5107)"

    summary = [
        ("chain_med_per_fold", ",".join(g3._f(v, 3) for v in cm)),
        ("chain_med_med4", g3._f(med_cm, 3)),
        ("chain_mean_per_fold", ",".join(g3._f(v, 3) for v in ca)),
        ("chain_mean_med4", g3._f(med_ca, 3)),
        ("chain_q1_per_fold", ",".join(g3._f(v, 3) for v in cq)),
        ("chain_mean_4of4_pos", str(bool((ca > 0).all()))),
        ("n_ev_per_fold", ",".join(str(int(v)) for v in nv)),
        ("ent_excl_rate_per_fold",
         ",".join(f"{v:.4f}" for v in e3["ent_excl_rate"])),
        ("G1_1_chain_med_4of4_and_med4_pos", str(g1_1)),
        ("G1_2_chain_mean_med4_pos", str(g1_2)),
        ("G1_3_n_ev_floor_100", str(g1_3)),
        ("G1", str(g1)),
        ("G2_1_med4_gt_+7.481", str(g2_1)),
        ("G2_2_mean4_gt_+2.651", str(g2_2)),
        ("G2", str(g2)),
        ("decision", decision),
    ]
    print("\n[E3 verdict]")
    with open(E3_TSV, "a") as fh:
        for key, v in summary:
            print(f"    {key:36s} {v}")
            fh.write("\t".join(["summary", "-1", key, v]
                               + [""] * (len(l2.SUM2_COLS) - 4)) + "\n")
    print(f"\n[done] wrote {E3_TSV} + {E3_M1M4}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["plan", "fetch", "smoke", "read"])
    args = ap.parse_args()
    dict(plan=stage_plan, fetch=stage_fetch, smoke=stage_smoke,
         read=stage_read)[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
