"""BTC 1MIN held-out p_side economic frontier probe — gbdt series round 11.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_tau_heldout/design.md
(FROZEN 2026-07-21 — face definitions, the 12-point tau grid, the tau*
selection rule, GT-F' conditions and the L-XD02 trigger must NOT change
here without re-registration).

Round 11 = the L-XD01 prescription executed: the only deploy-honest
definition of a "train-side threshold" is a segment with ZERO overlap with
the fit sample = the round-7 frozen inner split's inner-val (343,560 /
PURGE 1440 / 115,000 tail). Geometric coincidence (design section 0): the
inner-val segment IS the round-10 train-tail segment (345,000 = 343,560 +
1,440), so the heldout face and the insample face are bar-for-bar paired —
the in-sample selection bias L-XD01 measured is isolated exactly.

Three faces (design decision A), p_side coordinate, per fold x h:
  heldout   inner-val predictions from the 8 NEW C00 inner fits
            (fit on inner-train only; zero overlap with the segment)
  insample  npz p_tr (round-10 stream: full-TRAIN fit, segment in-sample)
  test      npz p (round-9 anchor stream; zero new test contact)

Stages (sequential):
  --stage smoke     zero fit. Inner-split geometry, grid-subset assert,
                    battery/selection-rule/neighbor-sign toys, spot
                    cross-checks of the insample/test faces against the
                    round-10 results_frontier.tsv literals.
  --stage inner     the 8 fits (C00 x 4 folds x h{60,30}, fit inner-train
                    -> predict inner-val). h60 score_ic asserted vs the
                    round-7 results_inner.tsv literals; h30 has no prior
                    literal (round 7 tuned h60 only) and becomes a NEW
                    anchor written to results_inner_h30.tsv (decision H).
                    npz rewritten in place with p_iv/r_iv/pos_iv appended
                    (existing keys byte-preserved; pos_iv asserted == the
                    round-10 pos_tr — the paired-segment proof).
  --stage frontier  zero fit. 3-face x 12-tau battery (h{60,30} x 4 folds)
                    -> results_frontier.tsv; every insample/test row is
                    asserted string-identical to the round-10 TSV row
                    before writing (bit-identical anchors 3 and 4).

Verdicts (GT-F', mapping error, L-XD02 trigger, Phase-1 descriptive
readouts) are printed by gbdt_tauheldout_gate.py (reads the TSVs only).

Usage:
    uv run python tools/feature_diagnostics/gbdt_tauheldout_probe.py --stage smoke
    uv run python tools/feature_diagnostics/gbdt_tauheldout_probe.py --stage inner
    uv run python tools/feature_diagnostics/gbdt_tauheldout_probe.py --stage frontier
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3       # frozen: load_dev, folds, labels
import gbdt_hgbparam_probe as h7     # frozen: inner_rows, cfg_kwargs, TSV
import gbdt_topq_probe as t9         # frozen: fit_full, TAIL_LEN
import gbdt_execdom_probe as x10     # frozen: battery_coord, r64_at, npz

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_tau_heldout")
R10_FRONTIER = os.path.join("autoresearch", "btcusdt_1min_gbdt_execdom",
                            "results_frontier.tsv")

H_MAIN, H_TRANSFER = 60, 30

# design decision B: 12-point literal grid (non-uniform; "one step" =
# adjacent element of this tuple). All points lie on the round-10 87-point
# grid, so the insample/test faces cross-check bit-identically.
TAU_GRID = (0.400, 0.450, 0.480, 0.500, 0.520, 0.550,
            0.580, 0.600, 0.620, 0.650, 0.680, 0.700)

# design decision C: selection rule floors (inner-val face)
SEL_NET_MIN = 10.0                  # net@maker2 floor (bps)
SEL_N_MIN = 200                     # n_live floor
MIN_TEST_N = g3.MIN_TRADES          # GT-F' condition 3 (= 50)

FACES = ("heldout", "insample", "test")
FACE_TO_R10_SPLIT = {"insample": "train_tail", "test": "test"}

# round-7 results_inner.tsv C00 literals, h60 (f0 = stage a, f1-3 = stage
# b). h30 inner was never fit in round 7 (h60-only tuning target).
FROZEN_C00_INNER_H60 = {0: "+0.12039", 1: "+0.11639",
                        2: "+0.08588", 3: "+0.04861"}

# symbol-generalization override (see g3; default symbol = no-op)
if g3.ps.SPEC is not None:
    OUT_DIR = g3.ps.SPEC.out_dir("tau_heldout")
    R10_FRONTIER = os.path.join(g3.ps.SPEC.out_dir("execdom"),
                                "results_frontier.tsv")
    if g3.ps.ANCHORS is not None \
            and hasattr(g3.ps.ANCHORS, "FROZEN_C00_INNER"):
        FROZEN_C00_INNER_H60 = g3.ps.ANCHORS.FROZEN_C00_INNER

FRONTIER_COLUMNS = ["h", "fold", "face", "tau", "n_total", "n_sel",
                    "n_live", "hit", "hit_c", "gross_bps", "net_taker10",
                    "net_maker2", "net_maker4", "n_clu", "clu_med_len",
                    "net_clu_maker2"]
INNER_H30_COLUMNS = ["stage", "config", "fold", "n_train", "n_val",
                     "score_ic", "fit_s"]


# ---------------------------------------------------------------- helpers
def battery_row_literals(b, tau, n_total):
    """The frontier TSV cell strings for one battery dict — same g3._f
    formats as round-10 stage_frontier, so the insample/test faces can be
    compared string-identically against the round-10 TSV."""
    return {"tau": f"{tau:.3f}", "n_total": str(n_total),
            "n_sel": str(b["n_sel"]), "n_live": str(b["n_live"]),
            "hit": g3._f(b["hit"]), "hit_c": g3._f(b["hit_c"]),
            "gross_bps": g3._f(b["gross_bps"], 2),
            "net_taker10": g3._f(b["net_taker10"], 2),
            "net_maker2": g3._f(b["net_maker2"], 2),
            "net_maker4": g3._f(b["net_maker4"], 2),
            "n_clu": str(b["n_clu"]),
            "clu_med_len": g3._f(b["clu_med_len"], 1),
            "net_clu_maker2": g3._f(b["net_clu_maker2"], 2)}


def read_frontier(out_dir=OUT_DIR):
    return pd.read_csv(os.path.join(out_dir, "results_frontier.tsv"),
                       sep="\t")


def tau_pick(df, h, fold, face):
    """Design decision C / I: the selection rule and the per-face threshold
    solver tau-dagger share this one literal —
        min{tau in TAU_GRID: net@maker2(tau) >= +10bps and n_live >= 200}
    computed on `face`; NaN when no grid point qualifies (never relaxed)."""
    sub = df[(df.h == h) & (df.fold == fold)
             & (df.face == face)].sort_values("tau")
    net = pd.to_numeric(sub["net_maker2"], errors="coerce")
    ok = (net >= SEL_NET_MIN) & (sub["n_live"] >= SEL_N_MIN)
    return float(sub["tau"][ok].iloc[0]) if ok.any() else float("nan")


def face_point(df, h, fold, face, tau):
    sub = df[(df.h == h) & (df.fold == fold) & (df.face == face)]
    sub = sub[np.isclose(sub["tau"].astype(float), tau)]
    assert len(sub) == 1, (h, fold, face, tau, len(sub))
    return sub.iloc[0]


def load_r10_literals():
    """Round-10 results_frontier.tsv as a str-typed frame keyed for the
    insample/test face cross-checks (pside rows only)."""
    df = pd.read_csv(R10_FRONTIER, sep="\t", dtype=str,
                     keep_default_na=False)
    df = df[df.coord == "pside"]
    return {(int(r.h), int(r.fold), r.split, r.tau): r
            for r in df.itertuples()}


def assert_r10_row(r10, h, k, face, lit):
    """Bit-identical anchors 3/4: one computed face row vs the round-10
    TSV literal (string compare on every shared column)."""
    ref = r10[(h, k, FACE_TO_R10_SPLIT[face], lit["tau"])]
    for key, v in lit.items():
        rv = getattr(ref, key)
        assert v == rv, \
            f"r10 literal FAIL h{h} f{k} {face} tau{lit['tau']} " \
            f"{key}: {v} != {rv}"


# ------------------------------------------------------------------ smoke
def stage_smoke(args):
    print("[smoke 1] inner-split geometry == round-7 frozen (and == the "
          "round-10 tail segment)", flush=True)
    for k in g3.FOLDS:
        itr, ival = h7.inner_rows(k)
        tr, te = g3.fold_rows(k)
        assert len(itr) == h7.INNER_TRAIN and len(ival) == h7.INNER_VAL
        assert ival[-1] == tr[-1] and itr[0] == tr[0]
        assert ival[0] - itr[-1] - 1 == g3.PURGE
        assert np.array_equal(ival, tr[-t9.TAIL_LEN:]), k
        assert ival[-1] + g3.PURGE < te[0], k
    print(f"    OK (4 folds: {h7.INNER_TRAIN}/{g3.PURGE}/{h7.INNER_VAL}; "
          "inner-val == train-tail segment; outer purge intact)")

    print("[smoke 2] tau grid literals + round-10 grid subset", flush=True)
    assert len(TAU_GRID) == 12
    assert all(any(np.isclose(t, p) for p in x10.P_GRID)
               for t in TAU_GRID), "grid point off the round-10 87-pt grid"
    print("    OK (12 pts, all on the round-10 p_side grid)")

    print("[smoke 3] battery toy on the p_side coordinate (hand-computed)",
          flush=True)
    p2 = np.array([[0.20, 0.30, 0.50],     # side +1, p_side .50
                   [0.55, 0.35, 0.10],     # side -1, p_side .55
                   [0.42, 0.35, 0.23],     # side -1, p_side .42
                   [1 / 3, 1 / 3, 1 / 3]])   # score 0 -> never live
    r2 = np.array([+0.002, +0.001, -0.004, +0.005])
    pos2 = np.array([10, 11, 20, 21])
    b = tuple(x10.battery_coord(p2, r2, pos2, "pside", tau, min_trades=1)
              for tau in (0.500, 0.420))
    # tau .500: rows 0,1 -> sides [+1,-1] vs sign(r) [+1,+1] -> hit 1/2;
    # side*r = [+.002, -.001] -> gross +5 bps; one cluster of 2
    assert b[0]["n_live"] == 2 and np.isclose(b[0]["hit"], 0.5)
    assert np.isclose(b[0]["gross_bps"], 5.0)
    assert b[0]["n_clu"] == 1 and np.isclose(b[0]["clu_med_len"], 2.0)
    # tau .420: rows 0,1,2 -> row 2 short into r<0 hits; side*r in bps =
    # [+20, -10, +40] -> gross 50/3
    assert b[1]["n_live"] == 3 and np.isclose(b[1]["hit"], 2 / 3)
    assert np.isclose(b[1]["gross_bps"], 50.0 / 3)
    assert b[1]["n_clu"] == 2
    print("    OK (side resolution, sgn=0 exclusion, clusters)")

    print("[smoke 4] selection-rule toy (tau_pick)", flush=True)
    toy = pd.DataFrame(dict(
        h=60, fold=0, face="heldout",
        tau=[0.400, 0.450, 0.500, 0.550],
        net_maker2=[5.0, 12.0, 11.0, 20.0],
        n_live=[1000, 800, 300, 100]))
    assert tau_pick(toy, 60, 0, "heldout") == 0.450
    toy2 = toy.assign(n_live=[1000, 150, 150, 100])     # n floor kills all
    assert np.isnan(tau_pick(toy2, 60, 0, "heldout"))
    toy3 = toy.assign(net_maker2=[5.0, 8.0, 9.0, 9.5])  # net floor kills
    assert np.isnan(tau_pick(toy3, 60, 0, "heldout"))
    print("    OK (min-tau pick + n_live floor + no-solution -> NaN)")

    print("[smoke 5] neighbor-sign toy (GT-F' condition 4)", flush=True)
    import gbdt_tauheldout_gate as gate
    # interior tau*, both neighbors valid and positive -> pass
    star = {0: 0.500, 1: 0.500, 2: 0.550, 3: 0.550}
    net = {(k, t): +5.0 for k in g3.FOLDS for t in TAU_GRID}
    nl = {(k, t): 100 for k in g3.FOLDS for t in TAU_GRID}
    ok, det = gate.neighbor_sign_ok(star, net.get, nl.get, +5.0)
    assert ok, det
    # one side flips the median negative -> fail
    net2 = dict(net)
    for k in g3.FOLDS:
        net2[(k, 0.520)] = -9.0
        net2[(k, 0.580)] = -9.0
    ok, det = gate.neighbor_sign_ok(star, net2.get, nl.get, +5.0)
    assert not ok, det
    # endpoint tau* = 0.700 -> only the left side is checked
    star3 = {k: 0.700 for k in g3.FOLDS}
    ok, det = gate.neighbor_sign_ok(star3, net.get, nl.get, +5.0)
    assert ok and det["hi"] is None, det
    # neighbor capacity floor: <2 valid folds on a side -> fail
    nl2 = dict(nl)
    for k in (0, 1, 2):
        nl2[(k, 0.520)] = 10
        nl2[(k, 0.580)] = 10
    ok, det = gate.neighbor_sign_ok(star, net.get, nl2.get, +5.0)
    assert not ok, det
    print("    OK (interior pass, sign flip fail, endpoint one-sided, "
          "<2-fold neighbor fail)")

    print("[smoke 6] insample/test face spot checks vs round-10 TSV "
          "(zero fit)", flush=True)
    r10 = load_r10_literals()
    arr = x10.v3_arr()
    for h, k, face in ((60, 0, "test"), (60, 0, "insample"),
                       (30, 2, "test")):
        z = x10.load_npz(h, k, need_tail=True)
        p, pos = (z["p"], z["pos"]) if face == "test" \
            else (z["p_tr"], z["pos_tr"])
        r64 = x10.r64_at(arr, pos, h)
        for tau in (0.400, 0.650):
            b = x10.battery_coord(p, r64, pos, "pside", tau)
            assert_r10_row(r10, h, k, face,
                           battery_row_literals(b, tau, len(pos)))
    print("    OK (3 cells x 2 taus, all columns string-identical)")
    print("\n[smoke] ALL PASS", flush=True)


# ------------------------------------------------------------------ inner
def stage_inner(args, h30_tsv):
    """The 8 fits (design section 1). Per cell: fit inner-train -> predict
    inner-val via t9.fit_full (the shared g3.fit_arm/proba_full code path
    that keeps every prior literal bit-identical); h60 asserted vs the
    round-7 inner literals, h30 recorded as a NEW anchor; npz rewritten
    with p_iv/r_iv/pos_iv appended (decision F), existing keys
    byte-preserved, pos_iv asserted == pos_tr (paired-segment proof)."""
    _, close, feats = g3.load_dev("v3")
    for h in (H_MAIN, H_TRANSFER):
        r = g3.forward_return(close, h)
        for k in g3.FOLDS:
            fp = x10.npz_path(h, k)
            if args.resume and "p_iv" in np.load(fp).files:
                print(f"    [inner h{h} f{k}] already has p_iv — skip",
                      flush=True)
                continue
            itr, ival = h7.inner_rows(k)
            fit = t9.fit_full(feats, r, itr, ival, h7.cfg_kwargs("C00"))
            sic5 = g3._f(fit["sic"], 5)
            if h == H_MAIN:
                ref = FROZEN_C00_INNER_H60[k]
                assert sic5 == ref, \
                    f"round-7 inner literal FAIL h{h} f{k}: {sic5} != {ref}"
                tag = f"== round-7 {ref} OK"
            else:
                h7.write_row(h30_tsv, ["iv", "C00", k, fit["n_tr"],
                                       fit["n_te"], sic5,
                                       f"{fit['secs']:.0f}"])
                tag = "NEW anchor (no round-7 h30 inner literal)"
            z = np.load(fp)
            keep = {key: z[key] for key in z.files}
            z.close()
            assert "p_tr" in keep, f"npz h{h} f{k} lacks round-10 p_tr"
            p_iv = fit["p"].astype(np.float32)
            r_iv = fit["r_te"].astype(np.float32)
            pos_iv = fit["pos_te"].astype(np.int64)
            assert np.array_equal(pos_iv, keep["pos_tr"]), \
                f"pos_iv != pos_tr h{h} f{k} — segment pairing broken"
            assert np.array_equal(r_iv, keep["r_tr"]), \
                f"r_iv != r_tr h{h} f{k}"
            np.savez_compressed(
                fp, **keep, p_iv=p_iv, r_iv=r_iv, pos_iv=pos_iv,
                meta11=np.array(
                    "round11=gbdt_tau_heldout FROZEN 2026-07-21;"
                    f"p_iv/r_iv/pos_iv=inner-val {h7.INNER_VAL} held-out "
                    "stream (fit=inner-train 343560, design decision F)"))
            z2 = np.load(fp)
            for key, v in keep.items():
                assert np.array_equal(z2[key], v), f"key {key} mutated"
            z2.close()
            print(f"    [inner h{h} f{k}] sic={sic5} {tag}; "
                  f"pos_iv==pos_tr OK; npz keys preserved "
                  f"({fit['secs']:.0f}s)", flush=True)


# --------------------------------------------------------------- frontier
def stage_frontier(args, frontier_tsv):
    r10 = load_r10_literals()
    arr = x10.v3_arr()
    n_checked = 0
    for h in (H_MAIN, H_TRANSFER):
        for k in g3.FOLDS:
            z = x10.load_npz(h, k, need_tail=True)
            assert "p_iv" in z, \
                f"npz h{h} f{k} lacks p_iv — run --stage inner first"
            for face, (p, pos, r32) in (
                    ("heldout", (z["p_iv"], z["pos_iv"], z["r_iv"])),
                    ("insample", (z["p_tr"], z["pos_tr"], z["r_tr"])),
                    ("test", (z["p"], z["pos"], z["r"]))):
                r64 = x10.r64_at(arr, pos, h)
                d = np.nanmax(np.abs(r64 - r32.astype(np.float64)))
                assert d < 1e-6, (h, k, face, d)
                for tau in TAU_GRID:
                    b = x10.battery_coord(p, r64, pos, "pside",
                                          float(tau))
                    lit = battery_row_literals(b, tau, len(pos))
                    if face in FACE_TO_R10_SPLIT:
                        assert_r10_row(r10, h, k, face, lit)
                        n_checked += 1
                    h7.write_row(frontier_tsv,
                                 [h, k, face]
                                 + [lit[c] for c in FRONTIER_COLUMNS[3:]])
            print(f"    [frontier h{h} f{k}] 3 faces x {len(TAU_GRID)} "
                  "taus done", flush=True)
    print(f"\n[frontier] {n_checked} insample/test rows bit-identical vs "
          "round-10 TSV (anchors 3+4)")
    df = read_frontier(args.out_dir)
    for h in (H_MAIN, H_TRANSFER):
        for face in FACES:
            ts = [tau_pick(df, h, k, face) for k in g3.FOLDS]
            print(f"    tau-dagger {face} h{h}: "
                  f"{[g3._f(t, 3) for t in ts]}", flush=True)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "inner", "frontier"])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--symbol", default=g3.ps.PROBE_SYMBOL,
                    help="probe symbol (resolved at import; see g3)")
    ap.add_argument("--resume", action="store_true",
                    help="inner: skip cells whose npz already has p_iv")
    args = ap.parse_args()

    frontier_tsv = os.path.join(args.out_dir, "results_frontier.tsv")
    h30_tsv = os.path.join(args.out_dir, "results_inner_h30.tsv")

    t0 = time.time()
    if args.stage == "smoke":
        stage_smoke(args)
    elif args.stage == "inner":
        h7.ensure_tsv(h30_tsv, INNER_H30_COLUMNS)
        stage_inner(args, h30_tsv)
    elif args.stage == "frontier":
        assert not os.path.exists(frontier_tsv), \
            f"{frontier_tsv} exists — remove it to rerun (append-unsafe)"
        h7.ensure_tsv(frontier_tsv, FRONTIER_COLUMNS)
        stage_frontier(args, frontier_tsv)
    print(f"\n[done] {args.stage} total {(time.time()-t0)/60:.1f} min",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
