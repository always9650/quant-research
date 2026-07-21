"""BTC 1MIN x {HGB hyperparameter x v5 feature-set} interaction probe —
gbdt series round 8.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_hgbparam_v5/design.md
(FROZEN 2026-07-18 — search space, the S31-S36 supplement list, selection
protocol, gates, decision tree and anchor-swap rules must NOT change here
without re-registration).

The ONLY untested cell after rounds 3 (L-3C03: v5-139 loses to v3-94 at the
frozen hyperparameter point) and 7 (L-HP01: the frozen point sits on a flat
plateau of v3-94) is their interaction: was the v5 verdict partly a
working-point mismatch artifact? This round redoes the round-7 HGB selection
protocol on the v5-139 carrier (and, fully symmetrically, on the junk-139
control carrier) and consumes the result as a 2x2:
{v3-94, v5-139} x {frozen C00, per-pv tuned winner}.

The v3 side costs ZERO fits — C00 and the round-7 winner H22 test numbers
are cited from ../btcusdt_1min_gbdt_hgbparam/results_test.tsv (smoke
asserts the citations against literals below).

Search space (design section 2):
  * H01-H30: the round-7 frozen list, reused verbatim (h7.CONFIGS literal;
    seed-42 sampler reproduction re-asserted in smoke). Per-config
    interaction pairing is restricted to this shared subset.
  * S31-S36: v5-specialised supplement arms densifying the high-l2 x
    low-leaf x high-min-leaf quadrant (l2 extended to 200, beyond the main
    list's 50 cap). RandomState(43), sampling order mirrors the round-7
    sampler; frozen as a literal below with a smoke reproduction assert.
  * Selection (per pv in {v5, junk}, independently): Stage A fits all 37
    configs (C00 + 30 + 6) on fold-0 inner, top-8 by inner-val score_ic
    (h60) advance; Stage B fits top-8 + C00 on folds 1-3 inner; global
    winner = argmax median(4 inner-fold score_ic). The junk arm runs the
    FULL protocol because the object under test is the selection process
    itself: junk-tuned gain = the apparent gain the protocol can
    manufacture out of 45 zero-information dimensions (GO condition 4).
  * gate null = paired cross-carrier delta-null: 20 label-roll offsets,
    fold 0, h60, cap 120k; per offset one fit of (v5 X, v5-winner kwargs)
    and one of (v3 X, C00 kwargs) — aligned with what GT-V2 compares.
  * fold-0 MTF dead-zone caveat (round-3 design section 3) is inherited:
    Stage A ranks on fold-0 inner where the MTF 1D columns are partially
    zero-filled; Stage B logs fold-0 vs folds-1-3 rank stability.
  * qdiag wing (record-only, GT-Q): v5-winner kwargs on the tte_reg
    tau_plus/W60 quantile pair, folds {0,1}, on the v5 carrier (a cell no
    prior campaign has run) + C00-on-v5 fold-0 as the same-carrier
    reference; the v3 anchor 0.9528 is printed for cross-reference only.

Stages (run sequentially; later stages read earlier stages' TSVs):
  --stage smoke               sampler double-reproduction + v5 calendar +
                              cross-pv inner-boundary asserts + prior-TSV
                              citation asserts + v5/junk C00 fold-0
                              bit-identical fits + 50k dry-run + posctrl.
  --stage a --pv v5|junk      Stage A: 37 configs x fold-0 inner (h60).
  --stage b --pv v5|junk      Stage B: top-8 + C00 x folds 1-3 inner;
                              winner; posctrl (v5 arm only).
  --stage test --pv v5|junk   winner + C00 x 4 folds x h{30,60} (junk C00
                              folds 1-3 cited from the round-3 TSV, only
                              fold 0 refit as the regeneration anchor).
  --stage null                paired cross-carrier delta-null.
  --stage qdiag               GT-Q wing on the v5 carrier.

Outputs under autoresearch/btcusdt_1min_gbdt_hgbparam_v5/:
  results_inner.tsv, results_test.tsv, results_null.tsv, results_qdiag.tsv

Usage:
    uv run python tools/feature_diagnostics/gbdt_hgbparam_v5_probe.py --stage smoke
    uv run python tools/feature_diagnostics/gbdt_hgbparam_v5_probe.py --stage a --pv v5
    ...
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
from scipy.stats import spearmanr
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3    # frozen: load_dev(v5/junk), folds, labels
import gbdt_hgbparam_probe as h7  # frozen: CONFIGS, sampler, inner split
import gbdt_tte_reg_probe as t6   # frozen: tau labels, c_filter (qdiag)

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_hgbparam_v5")
PRIOR_R7_TEST = os.path.join("autoresearch", "btcusdt_1min_gbdt_hgbparam",
                             "results_test.tsv")

PVS = ("v5", "junk")
SUPP_SEED = 43
N_SUPP = 6
N_ALL = h7.N_CONF + N_SUPP        # 36 sampled configs per pv (+ C00)
V3_WINNER = "H22"                 # round-7 winner, cited (0 fits)

# frozen supplement configs (design section 2 table, full precision; the
# seeded sampler below must regenerate this list exactly — smoke assert).
# fields: (id, max_depth, max_leaf_nodes, max_iter, lr, l2, min_samples_leaf)
SUPP_CONFIGS = [
    ("S31", 3, 14, 133, 0.01658652300298702, 29.727785399841213, 540),
    ("S32", 3, 17, 448, 0.011037149793717414, 108.3373708745917, 227),
    ("S33", 4, 8, 366, 0.25719884646104074, 71.91318610286017, 386),
    ("S34", 3, 11, 124, 0.17601315123294398, 141.24371874988037, 754),
    ("S35", 3, 21, 466, 0.04300846224415698, 27.588133424361658, 161),
    ("S36", 3, 11, 207, 0.010175996898797494, 69.86063211967131, 269),
]
SUPP_BY_ID = {c[0]: c for c in SUPP_CONFIGS}
ALL_IDS = [c[0] for c in h7.CONFIGS] + [c[0] for c in SUPP_CONFIGS]

# frozen prior-TSV anchors (5-decimal printed strings).
# v5 C00 test face: round-3 results.tsv V5 arm, c10 (design section 4).
FROZEN_V5_C00_TEST = {
    (30, 0): "+0.13400", (30, 1): "+0.14358",
    (30, 2): "+0.12233", (30, 3): "+0.04723",
    (60, 0): "+0.12425", (60, 1): "+0.12589",
    (60, 2): "+0.10010", (60, 3): "+0.03982",
}
# junk C00 test face: round-3 results.tsv JUNK arm, c10. Only fold 0 is
# refit (regeneration anchor); folds 1-3 are cited from these literals.
FROZEN_JUNK_C00_TEST = {
    (30, 0): "+0.14117", (30, 1): "+0.14179",
    (30, 2): "+0.11139", (30, 3): "+0.05556",
    (60, 0): "+0.14488", (60, 1): "+0.13406",
    (60, 2): "+0.08812", (60, 3): "+0.04528",
}
# v3 tuned winner H22 test face: round-7 results_test.tsv (cited, 0 fits;
# v3 C00 lives in h7.FROZEN_C00_TEST).
FROZEN_V3_H22_TEST = {
    (30, 0): "+0.13626", (30, 1): "+0.13478",
    (30, 2): "+0.11099", (30, 3): "+0.05471",
    (60, 0): "+0.14197", (60, 1): "+0.13525",
    (60, 2): "+0.09194", (60, 3): "+0.04159",
}
V3_QDIAG_RATIO_ANCHOR = 0.9528    # rounds 6/7 C00-on-v3 ratio_p50 (印參照)

# symbol-generalization override (see g3; default symbol = no-op). The
# FROZEN_* v5/junk anchors above stay BTC-only — a non-default symbol runs
# the v3-carrier minimal chain (design: 最小集), so they are never asserted.
if g3.ps.SPEC is not None:
    OUT_DIR = g3.ps.SPEC.out_dir("hgbparam_v5")

INNER_COLUMNS = ["pv"] + h7.INNER_COLUMNS
TEST_COLUMNS = ["pv"] + h7.TEST_COLUMNS
NULL_COLUMNS = ["offset", "ic_v5_winner", "ic_v3_c00", "delta"]
QDIAG_COLUMNS = ["pv"] + h7.QDIAG_COLUMNS


# ---------------------------------------------------------------- sampler
def sample_supp():
    """Regenerate the frozen supplement list (design section 2:
    RandomState(43), high-l2/low-leaf/high-min-leaf quadrant, l2 up to 200,
    reject-resample above the 8x cost guard). Smoke assert only — fits
    always read the SUPP_CONFIGS literal."""
    rng = np.random.RandomState(SUPP_SEED)
    out = []
    while len(out) < N_SUPP:
        depth = [3, 4][rng.randint(2)]
        ln_ = int(round(2 ** rng.uniform(3, np.log2(24))))
        it = int(round(2 ** rng.uniform(np.log2(100), np.log2(1600))))
        lr = float(2 ** rng.uniform(np.log2(0.01), np.log2(0.3)))
        l2 = float(2 ** rng.uniform(np.log2(20), np.log2(200)))
        msl = int(round(2 ** rng.uniform(np.log2(100), np.log2(800))))
        cfg = (f"S{len(out)+31}", depth, ln_, it, lr, l2, msl)
        if h7.cost_mult(cfg) > h7.COST_CAP:
            continue
        out.append(cfg)
    return out


def cfg_kwargs(cid: str, random_state: int = g3.SEED) -> dict:
    if cid in SUPP_BY_ID:
        _, d, ln_, it, lr, l2, msl = SUPP_BY_ID[cid]
        return dict(max_depth=d, max_leaf_nodes=ln_, max_iter=it,
                    learning_rate=lr, l2_regularization=l2,
                    min_samples_leaf=msl, early_stopping=False,
                    random_state=random_state)
    return h7.cfg_kwargs(cid, random_state)


def cfg_cost(cid: str) -> float:
    if cid in SUPP_BY_ID:
        return h7.cost_mult(SUPP_BY_ID[cid])
    return h7.cfg_cost(cid)


# ---------------------------------------------------------------- geometry
def pv_head_drop(pv: str) -> int:
    return g3.PV_CFG[pv]["head_drop"]


def fold_rows(k: int, pv: str):
    return g3.fold_rows(k, pv_head_drop(pv))


def inner_rows(k: int, pv: str):
    """Round-7 inner split (343,560 / 1440 / 115,000) on the pv's fold rows
    (junk shares the v3 geometry; v5 is the Date-realigned offset)."""
    tr, _ = fold_rows(k, pv)
    itr = tr[:h7.INNER_TRAIN]
    ival = tr[h7.INNER_TRAIN + g3.PURGE:]
    assert len(ival) == h7.INNER_VAL and ival[-1] == tr[-1]
    return itr, ival


# ---------------------------------------------------------------- selection
def read_inner(inner_tsv) -> pd.DataFrame:
    return pd.read_csv(inner_tsv, sep="\t")


def top8(inner_tsv, pv):
    df = read_inner(inner_tsv)
    a = df[(df.pv == pv) & (df.stage == "a") & (df.config != "C00")
           & (df.fold == 0)]
    assert len(a) == N_ALL, f"{pv} stage a incomplete: {len(a)}/{N_ALL}"
    return list(a.sort_values("score_ic", ascending=False)
                 .head(h7.TOP_K)["config"])


def select_winner(inner_tsv, pv):
    df = read_inner(inner_tsv)
    adv = top8(inner_tsv, pv)
    med = {}
    for cid in adv + ["C00"]:
        v = df[(df.pv == pv) & (df.config == cid)] \
            .groupby("fold")["score_ic"].first()
        assert len(v) == 4, f"{pv}/{cid}: {len(v)}/4 inner folds"
        med[cid] = float(v.median())
    winner = max(adv, key=lambda c: med[c])
    return winner, med


# ---------------------------------------------------------------- stages
def _assert_prior_tsv(path, config, frozen, label, h_col="horizon"):
    """Citation guard: the frozen literals above must match the prior TSV
    on disk (protects the 0-fit v3/junk citations against TSV drift)."""
    df = pd.read_csv(path, sep="\t")
    for (h, k), ref in frozen.items():
        sub = df[(df.config == config) & (df[h_col] == h) & (df.fold == k)]
        assert len(sub) == 1, (label, h, k)
        got = g3._f(float(sub.iloc[0]["score_ic"]), 5)
        assert got == ref, f"{label} h{h} f{k}: TSV {got} != literal {ref}"
    print(f"    OK {label}: {len(frozen)} cells match literals")


def _assert_round3_tsv(arm, frozen):
    df = pd.read_csv(g3.PRIOR_V5_TSV, sep="\t")
    for (h, k), ref in frozen.items():
        sub = df[(df.arm == arm) & (df.horizon == h)
                 & (df.threshold_bps == 10) & (df.fold == k)]
        assert len(sub) == 1, (arm, h, k)
        got = g3._f(float(sub.iloc[0]["score_ic"]), 5)
        assert got == ref, f"{arm} h{h} f{k}: TSV {got} != literal {ref}"
    print(f"    OK round-3 {arm}: {len(frozen)} cells match literals")


def stage_smoke(args):
    print("[smoke 1] sampler double reproduction (seed 42 + seed 43)",
          flush=True)
    assert h7.sample_configs() == h7.CONFIGS, "H01-H30 reproduction FAIL"
    regen = sample_supp()
    assert regen == SUPP_CONFIGS, "S31-S36 reproduction FAIL"
    assert all(h7.cost_mult(c) <= h7.COST_CAP for c in SUPP_CONFIGS)
    print(f"    OK (30 + {N_SUPP} configs; supplement cost_mult "
          f"{[f'{h7.cost_mult(c):.2f}' for c in SUPP_CONFIGS]})")

    print("[smoke 2] prior-TSV citation asserts (0-fit sides)", flush=True)
    _assert_prior_tsv(PRIOR_R7_TEST, "C00", h7.FROZEN_C00_TEST, "v3 C00")
    _assert_prior_tsv(PRIOR_R7_TEST, V3_WINNER, FROZEN_V3_H22_TEST,
                      f"v3 {V3_WINNER}")
    _assert_round3_tsv("V5", FROZEN_V5_C00_TEST)
    _assert_round3_tsv("JUNK", FROZEN_JUNK_C00_TEST)

    print("[smoke 3] v5 load (round-3 calendar asserts) + cross-pv inner "
          "boundary asserts", flush=True)
    feat_names, close5, feats5 = g3.load_dev("v5")
    arr5 = np.load(g3.PV_CFG["v5"]["npy"], mmap_mode="r")
    arr3 = np.load(g3.PV_CFG["v3"]["npy"], mmap_mode="r")
    for k in g3.FOLDS:
        i5, v5_ = inner_rows(k, "v5")
        i3, v3_ = inner_rows(k, "v3")
        for a, b in ((i5[0], i3[0]), (v5_[0], v3_[0]), (v5_[-1], v3_[-1])):
            assert float(arr5[a, 0]) == float(arr3[b, 0]), (k, a, b)
    del arr5, arr3
    print(f"    OK v5 dev {feats5.shape}; 4 folds inner boundaries "
          f"calendar-aligned across pv")

    print("[smoke 4] v5 C00 fold-0 test bit-identical fits vs round-3 TSV",
          flush=True)
    tr, te = fold_rows(0, "v5")
    base_sec = None
    for h in h7.TEST_HS:
        r = g3.forward_return(close5, h)
        ret = h7.fit_score(feats5, r, tr, te, cfg_kwargs("C00"))
        sic, secs = ret[0], ret[3]
        ref = FROZEN_V5_C00_TEST[(h, 0)]
        assert g3._f(sic, 5) == ref, \
            f"v5 C00 h{h} f0: {g3._f(sic, 5)} != {ref}"
        print(f"    OK h{h} score_ic={g3._f(sic, 5)} == frozen {ref} "
              f"({secs:.0f}s)")
        if h == h7.TUNE_H:
            base_sec = secs

    heavy = max(ALL_IDS, key=cfg_cost)
    print(f"[smoke 5] heaviest config ({heavy}) 50k dry-run cost "
          f"calibration on v5 X", flush=True)
    r60 = g3.forward_return(close5, h7.TUNE_H)
    itr, ival = inner_rows(0, "v5")
    sub = itr[:50_000 + h7.TUNE_H + 1]
    t1 = time.time()
    h7.fit_score(feats5, r60, sub, ival[:20_000], cfg_kwargs(heavy))
    dry = time.time() - t1
    proj_fit = dry * (h7.INNER_TRAIN / 50_000)
    model = base_sec * cfg_cost(heavy) * (h7.INNER_TRAIN / g3.TRAIN_LEN)
    ratio = proj_fit / model
    print(f"    dry {dry:.0f}s -> projected inner fit {proj_fit:.0f}s; "
          f"cost-mult model {model:.0f}s; ratio {ratio:.2f}"
          + ("  ** >2x off — re-estimate the budget before stage a **"
             if ratio > 2 or ratio < 0.5 else ""))
    del feats5, close5

    print("[smoke 6] junk regeneration fold-0 h60 bit-identical fit",
          flush=True)
    _, close_j, feats_j = g3.load_dev("junk")
    r60j = g3.forward_return(close_j, h7.TUNE_H)
    trj, tej = fold_rows(0, "junk")
    sicj, *_rest = h7.fit_score(feats_j, r60j, trj, tej, cfg_kwargs("C00"))
    refj = FROZEN_JUNK_C00_TEST[(h7.TUNE_H, 0)]
    assert g3._f(sicj, 5) == refj, \
        f"junk C00 h60 f0: {g3._f(sicj, 5)} != {refj}"
    print(f"    OK score_ic={g3._f(sicj, 5)} == frozen {refj}")
    del feats_j, close_j

    print("[smoke 7] synthetic posctrl power check (heaviest config)",
          flush=True)
    rng = np.random.default_rng(g3.SEED)
    Xtr = rng.standard_normal((60_000, 20)).astype(np.float32)
    Xte = rng.standard_normal((30_000, 20)).astype(np.float32)
    mi = h7.posctrl_cfg(Xtr, Xte, rng, cfg_kwargs(heavy),
                        tag=f"smoke {heavy}")
    assert mi > 0.5 * np.log(3), f"posctrl underpowered: {mi}"
    print("\n[smoke] ALL PASS", flush=True)


def stage_a(args, feats, close, pv, inner_tsv):
    """Stage A: C00 + all 36 configs on the pv's fold-0 inner (h60)."""
    r = g3.forward_return(close, h7.TUNE_H)
    itr, ival = inner_rows(0, pv)
    done = set()
    if args.resume and os.path.exists(inner_tsv):
        df = read_inner(inner_tsv)
        done = {(p, s, c, f) for p, s, c, f in
                zip(df.pv, df.stage, df.config, df.fold)}
    for cid in ["C00"] + ALL_IDS:
        if (pv, "a", cid, 0) in done:
            continue
        sic, n_tr, n_va, secs, _ = h7.fit_score(feats, r, itr, ival,
                                                cfg_kwargs(cid))
        h7.write_row(inner_tsv, [pv, "a", cid, 0, n_tr, n_va,
                                 g3._f(sic, 5), f"{cfg_cost(cid):.2f}",
                                 f"{secs:.0f}"])
        print(f"    [{pv} a {cid} f0] sic={sic:+.5f} ({secs:.0f}s)",
              flush=True)
    df = read_inner(inner_tsv)
    a = df[(df.pv == pv) & (df.stage == "a") & (df.fold == 0)] \
        .sort_values("score_ic", ascending=False)
    print(f"\n[{pv} stage a] fold-0 inner ranking:")
    for _, row in a.iterrows():
        print(f"    {row.config}  sic={row.score_ic:+.5f}"
              + ("  <- frozen point" if row.config == "C00" else ""))
    print(f"    top-{h7.TOP_K} advancing: {top8(inner_tsv, pv)}", flush=True)


def stage_b(args, feats, close, pv, inner_tsv):
    """Stage B: top-8 + C00 on folds 1-3 inner; winner; fold-0 vs 1-3 rank
    stability log (MTF dead-zone caveat); posctrl on the v5 arm only."""
    r = g3.forward_return(close, h7.TUNE_H)
    adv = top8(inner_tsv, pv)
    done = set()
    if args.resume and os.path.exists(inner_tsv):
        df = read_inner(inner_tsv)
        done = {(p, s, c, f) for p, s, c, f in
                zip(df.pv, df.stage, df.config, df.fold)}
    for k in (1, 2, 3):
        itr, ival = inner_rows(k, pv)
        for cid in adv + ["C00"]:
            if (pv, "b", cid, k) in done:
                continue
            sic, n_tr, n_va, secs, _ = h7.fit_score(feats, r, itr, ival,
                                                    cfg_kwargs(cid))
            h7.write_row(inner_tsv, [pv, "b", cid, k, n_tr, n_va,
                                     g3._f(sic, 5), f"{cfg_cost(cid):.2f}",
                                     f"{secs:.0f}"])
            print(f"    [{pv} b {cid} f{k}] sic={sic:+.5f} ({secs:.0f}s)",
                  flush=True)
    winner, med = select_winner(inner_tsv, pv)
    print(f"\n[{pv} stage b] inner medians (4 folds):")
    for cid in sorted(med, key=med.get, reverse=True):
        print(f"    {cid}  med={med[cid]:+.5f}"
              + ("  <- WINNER" if cid == winner else "")
              + ("  <- frozen point" if cid == "C00" else ""))
    print(f"    winner {winner} inner delta vs C00: "
          f"{med[winner] - med['C00']:+.5f}", flush=True)
    # fold-0 MTF dead-zone caveat readout: rank stability of the top-8
    df = read_inner(inner_tsv)
    sub = df[(df.pv == pv) & (df.config.isin(adv))]
    r0 = sub[sub.fold == 0].set_index("config")["score_ic"] \
        .rank(ascending=False)
    r123 = sub[sub.fold > 0].groupby("config")["score_ic"].median() \
        .rank(ascending=False)
    print(f"    fold-0 vs folds-1-3 top-8 rank (Spearman): "
          f"{spearmanr(r0[adv], r123[adv])[0]:+.3f}  "
          f"(MTF dead-zone caveat readout)", flush=True)
    if pv == "v5":
        heavy = max(adv, key=cfg_cost)
        print(f"\n[{pv} stage b] posctrl on heaviest advanced config "
              f"({heavy})", flush=True)
        itr, ival = inner_rows(0, pv)
        rng = np.random.default_rng(g3.SEED)
        sub_i = rng.choice(len(itr), size=g3.NULL_CAP, replace=False)
        sub_i.sort()
        mi = h7.posctrl_cfg(feats[itr[sub_i]], feats[ival], rng,
                            cfg_kwargs(heavy), tag=heavy)
        assert np.isfinite(mi) and mi > 0.5 * np.log(3), \
            f"posctrl POWER FAIL under {heavy}: {mi}"


def stage_test(args, feats, close, pv, inner_tsv, test_tsv, out_dir):
    """Winner + C00 on the pv carrier, full TRAIN -> TEST, h in {30, 60}.
    v5: all 8 C00 cells refit and asserted bit-identical vs the round-3 TSV
    (they double as the GT-V1 / junk-condition v5_C00 numbers). junk: only
    fold 0 refit (regeneration anchor); folds 1-3 cited from the literals.
    v5 pred streams persisted for the GO-major E2 contingency."""
    winner, med = select_winner(inner_tsv, pv)
    if med[winner] <= med["C00"]:
        print(f"[{pv} stage test] NOTE: no sampled config beats C00 on "
              f"inner (train-side flat already settled); running {winner} "
              f"for the record (design section 3).", flush=True)
    anchors = FROZEN_V5_C00_TEST if pv == "v5" else FROZEN_JUNK_C00_TEST
    c00_folds = list(g3.FOLDS) if pv == "v5" else [0]
    pred_dir = os.path.join(out_dir, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    done = set()
    if args.resume and os.path.exists(test_tsv):
        df = pd.read_csv(test_tsv, sep="\t")
        done = {(p, c, int(h), int(f)) for p, c, h, f in
                zip(df.pv, df.config, df.horizon, df.fold)}
    for h in h7.TEST_HS:
        r = g3.forward_return(close, h)
        for k in g3.FOLDS:
            tr, te = fold_rows(k, pv)
            for cid in ("C00", winner):
                if cid == "C00" and k not in c00_folds:
                    continue
                if (pv, cid, h, k) in done:
                    continue
                sic, n_tr, n_te, secs, score = h7.fit_score(
                    feats, r, tr, te, cfg_kwargs(cid))
                ref = anchors[(h, k)] if cid == "C00" else "nan"
                if cid == "C00":
                    assert g3._f(sic, 5) == ref, \
                        (f"bit-identical FAIL {pv} h{h} f{k}: "
                         f"{g3._f(sic, 5)} != {ref}")
                if pv == "v5":
                    np.save(os.path.join(
                        pred_dir, f"score_{pv}_{cid}_h{h}_f{k}.npy"), score)
                h7.write_row(test_tsv, [pv, cid, h, k, n_tr, n_te,
                                        g3._f(sic, 5), ref, f"{secs:.0f}"])
                print(f"    [{pv} test {cid} h{h} f{k}] sic={sic:+.5f}"
                      + (f" == frozen {ref} OK" if cid == "C00" else "")
                      + f" ({secs:.0f}s)", flush=True)
    df = pd.read_csv(test_tsv, sep="\t")
    df = df[df.pv == pv]
    print(f"\n[{pv} stage test] per-h medians (C00 folds 1-3 cited from "
          f"literals where not refit):")
    for h in h7.TEST_HS:
        w = df[(df.config == winner) & (df.horizon == h)]["score_ic"] \
            .median()
        c00 = float(np.median([float(anchors[(h, k)]) for k in g3.FOLDS]))
        print(f"    h{h}: winner med={w:+.5f} C00 med={c00:+.5f} "
              f"tuned-vs-C00 delta={w - c00:+.5f}")
    w60 = df[(df.config == winner) & (df.horizon == 60)]["score_ic"].median()
    print(f"    inner->test shrinkage (h60): winner {med[winner]:+.5f} -> "
          f"{w60:+.5f}", flush=True)


def stage_null(args, null_tsv, inner_tsv):
    """Paired cross-carrier delta-null (design section 4): 20 label-roll
    offsets, fold 0, h60, cap 120k; per offset fit (v5 X, v5-winner kwargs)
    and (v3 X, C00 kwargs) on the SAME rolled labels / same bars, score
    both against the same test returns. Band = p95 of the signed delta."""
    winner, _ = select_winner(inner_tsv, "v5")
    slc = {}
    for pv in ("v5", "v3"):
        _, close, feats = g3.load_dev(pv)
        tr, te = fold_rows(0, pv)
        r = g3.forward_return(close, h7.TUNE_H)
        slc[pv] = dict(rtr=r[tr], rte=r[te], Xtr=feats[tr], Xte=feats[te])
        del feats, close
    assert np.allclose(slc["v5"]["rtr"], slc["v3"]["rtr"], equal_nan=True)
    assert np.allclose(slc["v5"]["rte"], slc["v3"]["rte"], equal_nan=True)
    rtr, rte = slc["v3"]["rtr"], slc["v3"]["rte"]
    vtr, vte = np.isfinite(rtr), np.isfinite(rte)
    ytr = g3.label_3class(rtr[vtr], h7.ENTRY_C)
    rte_v = rte[vte]
    rng = np.random.default_rng(g3.SEED)
    n = int(vtr.sum())
    str_ = rng.choice(n, size=min(n, g3.NULL_CAP), replace=False)
    str_.sort()
    m = int(vte.sum())
    ste = rng.choice(m, size=min(m, g3.NULL_CAP), replace=False)
    ste.sort()
    X5tr = slc["v5"]["Xtr"][vtr][str_]
    X3tr = slc["v3"]["Xtr"][vtr][str_]
    X5te = slc["v5"]["Xte"][vte][ste]
    X3te = slc["v3"]["Xte"][vte][ste]
    ytr_s, rte_s = ytr[str_], rte_v[ste]
    del slc
    n = len(ytr_s)
    kw_by = {"v5w": (cfg_kwargs(winner), X5tr, X5te),
             "c00": (cfg_kwargs("C00"), X3tr, X3te)}
    deltas = []
    for j in range(g3.NULL_OFFSETS):
        off = (j + 1) * n // (g3.NULL_OFFSETS + 1)
        yroll = np.roll(ytr_s, off)
        if len(np.unique(yroll)) < 2:
            continue
        ics = {}
        for tag, (kw, Xtr, Xte) in kw_by.items():
            kw = dict(kw)
            kw["random_state"] = j
            clf = HistGradientBoostingClassifier(**kw)
            clf.fit(Xtr, yroll)
            p = g3.proba_full(clf, Xte)
            sc = p[:, -1] - p[:, 0]
            ics[tag] = (float(spearmanr(sc, rte_s)[0])
                        if np.std(sc) > 0 else 0.0)
        d = ics["v5w"] - ics["c00"]
        deltas.append(d)
        h7.write_row(null_tsv, [off, g3._f(ics["v5w"], 5),
                                g3._f(ics["c00"], 5), g3._f(d, 5)])
        print(f"    [null off={off}] v5_{winner}={ics['v5w']:+.5f} "
              f"v3_C00={ics['c00']:+.5f} delta={d:+.5f}", flush=True)
    p95 = float(np.percentile(deltas, 95))
    p5 = float(np.percentile(deltas, 5))
    print(f"\n[stage null] n={len(deltas)} delta p5={p5:+.5f} "
          f"p95={p95:+.5f}", flush=True)


def stage_qdiag(args, qdiag_tsv, inner_tsv):
    """GT-Q wing (record-only): tau_plus/W60 quantile pair on the v5
    carrier — a cell no prior campaign has run, so there is no
    bit-identical anchor; the v3 C00 ratio 0.9528 is a cross-carrier
    reference only. Plan: C00-on-v5 fold 0 (same-carrier reference) +
    v5-winner folds {0, 1}."""
    winner, _ = select_winner(inner_tsv, "v5")
    _, close, feats = g3.load_dev("v5")
    W = h7.QDIAG_W
    labs = t6.all_labels(close, W)
    rW = g3.forward_return(close, W)
    filt = t6.c_filter(rW)
    tau = labs["tau_plus"]
    plan = [("C00", 0), (winner, 0), (winner, 1)]
    for cid, k in plan:
        tr, te = fold_rows(k, "v5")
        vtr = (tau[tr] > 0) & filt[tr]
        vte = (tau[te] > 0) & filt[te]
        preds = {}
        for q in h7.QDIAG_QS:
            kw = cfg_kwargs(cid)
            reg = HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                                **kw)
            t1 = time.time()
            reg.fit(feats[tr][vtr], tau[tr][vtr] / W)
            preds[q] = reg.predict(feats[te][vte])
            print(f"    [qdiag {cid} f{k} q{q}] fit {time.time()-t1:.0f}s",
                  flush=True)
        iqr_p = np.maximum(preds[0.75] - preds[0.25], 0.0)
        y_te = tau[te][vte] / W
        iqr_m = float(np.percentile(y_te, 75) - np.percentile(y_te, 25))
        frac = float((iqr_p < 0.5 * iqr_m).mean())
        p50 = float(np.percentile(iqr_p, 50))
        ratio = p50 / iqr_m if iqr_m > 0 else float("nan")
        h7.write_row(qdiag_tsv, ["v5", cid, W, "tau_plus", k,
                                 g3._f(iqr_m),
                                 g3._f(np.percentile(iqr_p, 5)),
                                 g3._f(p50),
                                 g3._f(np.percentile(iqr_p, 95)),
                                 g3._f(frac), g3._f(ratio)])
        print(f"    [qdiag {cid} f{k}] marg={iqr_m:.4f} p50={p50:.4f} "
              f"ratio={ratio:.4f} frac<half={frac:.3f}  "
              f"(v3 C00 anchor {V3_QDIAG_RATIO_ANCHOR})", flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "a", "b", "test", "null", "qdiag"])
    ap.add_argument("--pv", default="v5", choices=list(PVS),
                    help="carrier for stages a/b/test (null/qdiag are "
                         "v5-winner stages and ignore this flag)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--symbol", default=g3.ps.PROBE_SYMBOL,
                    help="probe symbol (resolved at import; see g3)")
    ap.add_argument("--resume", action="store_true",
                    help="skip rows already present in the stage's TSV")
    args = ap.parse_args()

    inner_tsv = os.path.join(args.out_dir, "results_inner.tsv")
    test_tsv = os.path.join(args.out_dir, "results_test.tsv")
    null_tsv = os.path.join(args.out_dir, "results_null.tsv")
    qdiag_tsv = os.path.join(args.out_dir, "results_qdiag.tsv")

    t0 = time.time()
    if args.stage == "smoke":
        stage_smoke(args)
    elif args.stage == "null":
        h7.ensure_tsv(null_tsv, NULL_COLUMNS)
        stage_null(args, null_tsv, inner_tsv)
    elif args.stage == "qdiag":
        h7.ensure_tsv(qdiag_tsv, QDIAG_COLUMNS)
        stage_qdiag(args, qdiag_tsv, inner_tsv)
    else:
        feat_names, close, feats = g3.load_dev(args.pv)
        print(f"[load] {args.pv} dev feats {feats.shape} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if args.stage == "a":
            h7.ensure_tsv(inner_tsv, INNER_COLUMNS)
            stage_a(args, feats, close, args.pv, inner_tsv)
        elif args.stage == "b":
            stage_b(args, feats, close, args.pv, inner_tsv)
        elif args.stage == "test":
            h7.ensure_tsv(test_tsv, TEST_COLUMNS)
            stage_test(args, feats, close, args.pv, inner_tsv, test_tsv,
                       args.out_dir)
    print(f"\n[done] {args.stage} total {(time.time()-t0)/60:.1f} min",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
