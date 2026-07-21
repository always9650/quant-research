"""BTC 1MIN x HGB hyperparameter-axis probe — gbdt series round 7.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_hgbparam/design.md
(FROZEN 2026-07-18 — search space, the H01-H30 config list, selection
protocol, gates, decision tree and anchor-swap rules must NOT change here
without re-registration).

The ONLY axis this round opens is the HGB hyperparameter point that has been
frozen since round 1 (gbdt_wf). Labels, features (v3-94), fold geometry and
every other frozen artifact are imported/reused from gbdt_3class_probe /
gbdt_tte_reg_probe — those tools are NOT modified.

Protocol (design sections 2-3):
  * random search N=30, seeded sampler (RandomState(42)), cost guard 8x;
    the sampled list is FROZEN as a literal below and the sampler must
    reproduce it bit-identically (smoke assert).
  * strict train-side selection: per-fold TRAIN 460k is split into
    inner-train 343,560 / purge 1440 / inner-val 115,000 (tail). Stage A
    fits all 31 configs (C00 frozen point + H01-H30) on fold-0 inner;
    top-8 advance to folds 1-3 inner; global winner = argmax median
    (4 inner-fold score_ic, h60). Test folds stay untouched until the
    single pre-registered winner-vs-C00 comparison.
  * gate null = paired delta-null (20 label-roll offsets x {winner, C00}
    true kwargs, cap 120k, fold 0, h60) — NOT null-of-max: the test-side
    claim is a single train-side pre-fixed config, so the inner-val max
    only shrinks the winner on test (conservative direction). The
    inner->test shrinkage is itself a reported readout.
  * GT-H2 qdiag wing: winner kwargs transplanted onto the tte_reg
    tau_plus/W60 quantile pair (folds 0-1); C00 fold-0 rerun must
    reproduce the round-6 results_qdiag.tsv row bit-identically.
  * economics: none this round (GO-major triggers a numpy E2 post-pass on
    the persisted pred streams; the pre-registered IC->bps arithmetic in
    design section 6 guards the prior econ NoGo conclusions).

Stages (run sequentially; later stages read earlier stages' TSVs):
  --stage smoke   sampler reproduction + inner-split asserts + synthetic
                  posctrl power check + C00 fold-0 h60 bit-identical fit
                  vs the round-3 results.tsv + heaviest-config 50k dry-run
                  cost calibration. Aborts loudly on any mismatch.
  --stage a       Stage A: 31 configs x fold-0 inner (h60).
  --stage b       Stage B: top-8 + C00 x folds 1-3 inner; prints the
                  global winner + posctrl (strict, heaviest advanced
                  config kwargs).
  --stage test    winner + C00 x 4 folds x h{30,60}, full TRAIN -> TEST;
                  C00 rows asserted bit-identical vs the frozen prior TSV
                  (L-3C05); pred streams persisted under preds/.
  --stage null    paired delta-null (winner vs C00), fold 0, h60.
  --stage qdiag   GT-H2 wing: winner quantile pair folds {0,1} + C00
                  fold-0 bit-identical reproduction.

Outputs under autoresearch/btcusdt_1min_gbdt_hgbparam/:
  results_inner.tsv, results_test.tsv, results_null.tsv, results_qdiag.tsv

Usage:
    uv run python tools/feature_diagnostics/gbdt_hgbparam_probe.py --stage smoke
    uv run python tools/feature_diagnostics/gbdt_hgbparam_probe.py --stage a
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
import gbdt_3class_probe as g3   # frozen: load_dev, fold_rows, labels, HGB_KW
import gbdt_tte_reg_probe as t6  # frozen: tau labels, c_filter (qdiag wing)

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_gbdt_hgbparam")

TUNE_H = 60                     # selection target (design section 1)
TEST_HS = [30, 60]              # winner evaluated on both (h30 = transfer)
ENTRY_C = 10
INNER_TRAIN = 343_560           # + PURGE 1440 + INNER_VAL 115000 = 460000
INNER_VAL = 115_000
TOP_K = 8
BASE_UNIT = 400 * 16            # frozen point: 400 iters x depth-4 (16 lv)
COST_CAP = 8.0
N_CONF = 30
QDIAG_W = 60
QDIAG_QS = (0.25, 0.75)

# frozen sampled configs (design section 2 table, full precision; the
# seeded sampler below must regenerate this list exactly — smoke assert).
# fields: (id, max_depth, max_leaf_nodes, max_iter, lr, l2, min_samples_leaf)
CONFIGS = [
    ("H01", 6, 29, 252, 0.016256670876862687, 5.7112144091326815, 24),
    ("H02", 8, 108, 100, 0.29215732765498575, 4.640492474558352, 143),
    ("H03", None, 26, 224, 0.08012737503998539, 0.23795221163877261, 51),
    ("H04", 6, 23, 1527, 0.04891762805131219, 20.938875917105513, 179),
    ("H05", 3, 10, 1389, 0.2669043182436252, 15.199881220083967, 53),
    ("H06", None, 15, 195, 0.10215580871496352, 4.429581351182641, 292),
    ("H07", 6, 100, 205, 0.09519754482692676, 0.6939031266619745, 107),
    ("H08", 4, 39, 109, 0.175451361660668, 1.6363376207560503, 71),
    ("H09", None, 24, 212, 0.16755052359850298, 0.9180504074572426, 49),
    ("H10", 8, 17, 227, 0.017543623900932427, 0.11020522682546355, 78),
    ("H11", 3, 14, 102, 0.160153121713612, 8.086987436021252, 209),
    ("H12", 3, 43, 1304, 0.09156293658754565, 29.474654258705016, 309),
    ("H13", 8, 20, 119, 0.028797752657070328, 0.7545013689052604, 209),
    ("H14", 6, 38, 289, 0.2724812290637394, 19.55207920850583, 204),
    ("H15", 6, 34, 327, 0.010903028125370987, 0.19552204240237683, 22),
    ("H16", 3, 19, 410, 0.21907142272152816, 0.47079544114528354, 75),
    ("H17", 6, 14, 1366, 0.07666495926746601, 7.502460088335451, 340),
    ("H18", 4, 75, 579, 0.19375501864120415, 14.760016020610804, 36),
    ("H19", 6, 20, 140, 0.033596583053223196, 28.022234482540437, 48),
    ("H20", 6, 26, 966, 0.18681142751959698, 0.10441516804561304, 104),
    ("H21", 3, 31, 682, 0.02500084482499593, 0.4559187590120284, 34),
    ("H22", 3, 25, 120, 0.02371722397132427, 0.46377900916067, 188),
    ("H23", 6, 18, 220, 0.01133669581784054, 4.417696266176474, 101),
    ("H24", None, 21, 581, 0.1012708582831996, 2.710045076697649, 85),
    ("H25", 8, 10, 279, 0.02278765269959275, 14.71126815309858, 91),
    ("H26", 4, 46, 442, 0.013594678406051506, 17.9662062134957, 56),
    ("H27", None, 86, 247, 0.021150601975979927, 8.305604687628705, 271),
    ("H28", 8, 48, 162, 0.10485733570643783, 1.1060814255793905, 408),
    ("H29", 3, 52, 768, 0.020362173553029772, 2.893022692882355, 188),
    ("H30", 8, 13, 1523, 0.057960731239867974, 0.5057898608136145, 494),
]
CONFIG_BY_ID = {c[0]: c for c in CONFIGS}

# frozen C00 test-face anchors (round-3 results.tsv W0 v3 c10, printed
# 5-decimal strings; stage test must reproduce them exactly — L-3C05).
FROZEN_C00_TEST = {
    (30, 0): "+0.14321", (30, 1): "+0.14452",
    (30, 2): "+0.10930", (30, 3): "+0.05592",
    (60, 0): "+0.14627", (60, 1): "+0.13528",
    (60, 2): "+0.08888", (60, 3): "+0.04598",
}
# frozen C00 qdiag anchor (round-6 results_qdiag.tsv, printed strings)
FROZEN_C00_QDIAG = {"iqr_marg": "+0.7000", "iqrp_p50": "+0.6670",
                    "frac_lt_half": "+0.0020"}

# symbol-generalization override (see g3; default symbol = no-op). Anchors
# for a non-default symbol come from its anchor round via gen_anchors.py.
if g3.ps.SPEC is not None:
    OUT_DIR = g3.ps.SPEC.out_dir("hgbparam")
    INNER_TRAIN = g3.ps.SPEC.inner_train
    INNER_VAL = g3.ps.SPEC.inner_val
    if g3.ps.ANCHORS is not None \
            and hasattr(g3.ps.ANCHORS, "FROZEN_C00_TEST"):
        FROZEN_C00_TEST = g3.ps.ANCHORS.FROZEN_C00_TEST

INNER_COLUMNS = ["stage", "config", "fold", "n_train", "n_val",
                 "score_ic", "cost_mult", "fit_s"]
TEST_COLUMNS = ["config", "horizon", "fold", "n_train", "n_test",
                "score_ic", "frozen_ref", "fit_s"]
NULL_COLUMNS = ["offset", "ic_winner", "ic_c00", "delta"]
QDIAG_COLUMNS = ["config", "W", "label", "fold", "iqr_marg", "iqrp_p5",
                 "iqrp_p50", "iqrp_p95", "frac_lt_half", "ratio_p50"]


# ---------------------------------------------------------------- sampler
def leaves_eff(depth, leaf_nodes):
    cap = 2 ** depth if depth is not None else 10 ** 9
    return min(leaf_nodes, cap)


def cost_mult(cfg) -> float:
    _, d, ln_, it, _, _, _ = cfg
    return (it * leaves_eff(d, ln_)) / BASE_UNIT


def sample_configs():
    """Regenerate the frozen list (design section 2: RandomState(42),
    reject-resample above the 8x cost guard). Used only by the smoke
    reproduction assert — fits always read the CONFIGS literal."""
    rng = np.random.RandomState(g3.SEED)
    out = []
    while len(out) < N_CONF:
        depth = [3, 4, 6, 8, None][rng.randint(5)]
        ln_ = int(round(2 ** rng.uniform(3, 7)))
        it = int(round(2 ** rng.uniform(np.log2(100), np.log2(1600))))
        lr = float(2 ** rng.uniform(np.log2(0.01), np.log2(0.3)))
        l2 = float(2 ** rng.uniform(np.log2(0.1), np.log2(50)))
        msl = int(round(2 ** rng.uniform(np.log2(20), np.log2(500))))
        cfg = (f"H{len(out)+1:02d}", depth, ln_, it, lr, l2, msl)
        if cost_mult(cfg) > COST_CAP:
            continue
        out.append(cfg)
    return out


def cfg_kwargs(cid: str, random_state: int = g3.SEED) -> dict:
    """Classifier kwargs for one config. C00 = the frozen HGB_KW verbatim
    (max_leaf_nodes stays at the sklearn default 31, exactly as every prior
    round fit it — required for the bit-identical checks)."""
    if cid == "C00":
        kw = dict(g3.HGB_KW)
        kw["random_state"] = random_state
        return kw
    _, d, ln_, it, lr, l2, msl = CONFIG_BY_ID[cid]
    return dict(max_depth=d, max_leaf_nodes=ln_, max_iter=it,
                learning_rate=lr, l2_regularization=l2,
                min_samples_leaf=msl, early_stopping=False,
                random_state=random_state)


def cfg_cost(cid: str) -> float:
    return 1.0 if cid == "C00" else cost_mult(CONFIG_BY_ID[cid])


# ---------------------------------------------------------------- fits
def inner_rows(k: int):
    """Train-side inner split of fold k (design section 3): the fold's
    TRAIN block minus a purged tail slice used as inner-val."""
    tr, _ = g3.fold_rows(k)
    itr = tr[:INNER_TRAIN]
    ival = tr[INNER_TRAIN + g3.PURGE:]
    assert len(ival) == INNER_VAL and ival[-1] == tr[-1]
    return itr, ival


def fit_score(feats, r, rows_tr, rows_te, kw):
    """One W0-natural fit + corrected-score rank IC, replicating the
    round-3 phase-2 code path exactly (fit_arm/proba_full reuse) so C00
    full-fold fits stay bit-identical with the prior TSVs."""
    rtr, rte = r[rows_tr], r[rows_te]
    vtr, vte = np.isfinite(rtr), np.isfinite(rte)
    y_rte = rte[vte]
    ytr = g3.label_3class(rtr[vtr], ENTRY_C)
    t1 = time.time()
    clf, _ = g3.fit_arm("W0", feats[rows_tr][vtr], ytr, kw,
                        np.random.default_rng(g3.SEED))
    p = g3.proba_full(clf, feats[rows_te][vte])
    score = p[:, -1] - p[:, 0]
    sic = float(spearmanr(score, y_rte)[0])
    return sic, int(vtr.sum()), int(vte.sum()), time.time() - t1, score


def write_row(path, vals):
    with open(path, "a") as fh:
        fh.write("\t".join(map(str, vals)) + "\n")


def ensure_tsv(path, cols):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write("\t".join(cols) + "\n")


# ---------------------------------------------------------------- selection
def read_inner(inner_tsv) -> pd.DataFrame:
    return pd.read_csv(inner_tsv, sep="\t")


def top8(inner_tsv):
    """Stage-A ranking: fold-0 inner score_ic over H01-H30 (C00 advances
    automatically as the reference arm, not consuming a slot)."""
    df = read_inner(inner_tsv)
    a = df[(df.stage == "a") & (df.config != "C00") & (df.fold == 0)]
    assert len(a) == N_CONF, f"stage a incomplete: {len(a)}/{N_CONF}"
    return list(a.sort_values("score_ic", ascending=False)
                 .head(TOP_K)["config"])


def select_winner(inner_tsv):
    """Global winner = argmax median(4 inner-fold score_ic) among top-8
    (train-side data only; deterministic re-derivation from the TSV)."""
    df = read_inner(inner_tsv)
    adv = top8(inner_tsv)
    med = {}
    for cid in adv + ["C00"]:
        v = df[df.config == cid].groupby("fold")["score_ic"].first()
        assert len(v) == 4, f"{cid}: {len(v)}/4 inner folds"
        med[cid] = float(v.median())
    winner = max(adv, key=lambda c: med[c])
    return winner, med


# ---------------------------------------------------------------- stages
def stage_smoke(args):
    print("[smoke 1] sampler reproduction (seed 42 -> frozen H01-H30)",
          flush=True)
    regen = sample_configs()
    assert regen == CONFIGS, "sampler does NOT reproduce the frozen list"
    assert all(cost_mult(c) <= COST_CAP for c in CONFIGS)
    print(f"    OK ({N_CONF} configs, total cost_mult "
          f"{sum(map(cost_mult, CONFIGS)):.1f})")

    print("[smoke 2] inner-split geometry asserts", flush=True)
    for k in g3.FOLDS:
        tr, te = g3.fold_rows(k)
        itr, ival = inner_rows(k)
        assert len(itr) == INNER_TRAIN
        assert ival[0] - itr[-1] - 1 == g3.PURGE          # inner purge gap
        assert te[0] - ival[-1] - 1 == g3.PURGE           # outer purge gap
        assert len(np.intersect1d(ival, te)) == 0
    print(f"    OK (4 folds: {INNER_TRAIN}/{g3.PURGE}/{INNER_VAL}, "
          f"inner-val flush with train end)")

    print("[smoke 3] synthetic posctrl power check (heaviest config)",
          flush=True)
    heavy = max(CONFIGS, key=cost_mult)[0]
    rng = np.random.default_rng(g3.SEED)
    Xtr = rng.standard_normal((60_000, 20)).astype(np.float32)
    Xte = rng.standard_normal((30_000, 20)).astype(np.float32)
    mi = posctrl_cfg(Xtr, Xte, rng, cfg_kwargs(heavy), tag=f"smoke {heavy}")
    assert mi > 0.5 * np.log(3), f"posctrl underpowered: {mi}"

    print("[smoke 4] C00 fold-0 h60 bit-identical fit vs round-3 TSV",
          flush=True)
    feat_names, close, feats = g3.load_dev("v3")
    r60 = g3.forward_return(close, TUNE_H)
    tr, te = g3.fold_rows(0)
    sic, n_tr, n_te, secs, _ = fit_score(feats, r60, tr, te,
                                         cfg_kwargs("C00"))
    ref = FROZEN_C00_TEST[(TUNE_H, 0)]
    assert g3._f(sic, 5) == ref, f"C00 mismatch: {g3._f(sic, 5)} != {ref}"
    print(f"    OK score_ic={g3._f(sic, 5)} == frozen {ref} ({secs:.0f}s)")
    base_sec = secs

    print(f"[smoke 5] heaviest config ({heavy}) 50k dry-run cost "
          f"calibration", flush=True)
    itr, ival = inner_rows(0)
    sub = itr[:50_000 + TUNE_H + 1]
    t1 = time.time()
    sicd, *_ = fit_score(feats, r60, sub, ival[:20_000], cfg_kwargs(heavy))
    dry = time.time() - t1
    proj_fit = dry * (INNER_TRAIN / 50_000)
    model = base_sec * cfg_cost(heavy) * (INNER_TRAIN / g3.TRAIN_LEN)
    ratio = proj_fit / model
    print(f"    dry {dry:.0f}s -> projected inner fit {proj_fit:.0f}s; "
          f"cost-mult model {model:.0f}s; ratio {ratio:.2f}"
          + ("  ** >2x off — re-estimate the budget before stage a **"
             if ratio > 2 or ratio < 0.5 else ""))
    print("\n[smoke] ALL PASS", flush=True)


def posctrl_cfg(Xtr, Xte, rng, kw, tag=""):
    """Strict tercile-leak positive control under arbitrary config kwargs
    (local variant of g3.posctrl_mi, which hardwires the frozen HGB_KW):
    a random column is leaked as a balanced 3-class label; the config must
    recover MI_LB well above 0 (~ln3 when fully powered). Column draw
    retries until the tercile cuts are non-degenerate on BOTH sides
    (heavily tied columns collapse the cuts — the round-3/round-4 strict
    fix, g3.posctrl_mi)."""
    def lab(X, j, cuts):
        y = np.zeros(len(X), dtype=np.int64)
        y[X[:, j] > cuts[1]] = 1
        y[X[:, j] <= cuts[0]] = -1
        return y
    j, cuts = -1, None
    for _ in range(30):
        j = int(rng.integers(Xtr.shape[1]))
        cuts = np.quantile(Xtr[:, j], [1 / 3, 2 / 3])
        if np.std(Xtr[:, j]) > 0 and np.all(np.diff(cuts) > 0) \
                and len(np.unique(lab(Xte, j, cuts))) == 3:
            break
    ytr, yte = lab(Xtr, j, cuts), lab(Xte, j, cuts)
    if len(np.unique(ytr)) < 3 or len(np.unique(yte)) < 3:
        return float("nan")
    clf = HistGradientBoostingClassifier(**kw)
    clf.fit(Xtr, ytr)
    mi = g3.mi_lb_3class(yte, g3.proba_full(clf, Xte))
    print(f"    posctrl[{tag}] col={j} MI_LB={mi:+.4f} "
          f"(ln3={np.log(3):.4f})", flush=True)
    return mi


def stage_a(args, feats, close, inner_tsv):
    """Stage A: all 31 configs on fold-0 inner (h60)."""
    r = g3.forward_return(close, TUNE_H)
    itr, ival = inner_rows(0)
    done = set()
    if args.resume and os.path.exists(inner_tsv):
        df = read_inner(inner_tsv)
        done = {(s, c, f) for s, c, f in
                zip(df.stage, df.config, df.fold)}
    for cid in ["C00"] + [c[0] for c in CONFIGS]:
        if ("a", cid, 0) in done:
            continue
        sic, n_tr, n_va, secs, _ = fit_score(feats, r, itr, ival,
                                             cfg_kwargs(cid))
        write_row(inner_tsv, ["a", cid, 0, n_tr, n_va, g3._f(sic, 5),
                              f"{cfg_cost(cid):.2f}", f"{secs:.0f}"])
        print(f"    [a {cid} f0] sic={sic:+.5f} ({secs:.0f}s)", flush=True)
    a = read_inner(inner_tsv)
    a = a[(a.stage == "a") & (a.fold == 0)].sort_values(
        "score_ic", ascending=False)
    print("\n[stage a] fold-0 inner ranking:")
    for _, row in a.iterrows():
        print(f"    {row.config}  sic={row.score_ic:+.5f}"
              + ("  <- frozen point" if row.config == "C00" else ""))
    print(f"    top-{TOP_K} advancing: {top8(inner_tsv)}", flush=True)


def stage_b(args, feats, close, inner_tsv):
    """Stage B: top-8 + C00 on folds 1-3 inner; winner + posctrl."""
    r = g3.forward_return(close, TUNE_H)
    adv = top8(inner_tsv)
    done = set()
    if args.resume and os.path.exists(inner_tsv):
        df = read_inner(inner_tsv)
        done = {(s, c, f) for s, c, f in
                zip(df.stage, df.config, df.fold)}
    for k in (1, 2, 3):
        itr, ival = inner_rows(k)
        for cid in adv + ["C00"]:
            if ("b", cid, k) in done:
                continue
            sic, n_tr, n_va, secs, _ = fit_score(feats, r, itr, ival,
                                                 cfg_kwargs(cid))
            write_row(inner_tsv, ["b", cid, k, n_tr, n_va, g3._f(sic, 5),
                                  f"{cfg_cost(cid):.2f}", f"{secs:.0f}"])
            print(f"    [b {cid} f{k}] sic={sic:+.5f} ({secs:.0f}s)",
                  flush=True)
    winner, med = select_winner(inner_tsv)
    print("\n[stage b] inner medians (4 folds):")
    for cid in sorted(med, key=med.get, reverse=True):
        print(f"    {cid}  med={med[cid]:+.5f}"
              + ("  <- WINNER" if cid == winner else "")
              + ("  <- frozen point" if cid == "C00" else ""))
    print(f"    winner {winner} inner delta vs C00: "
          f"{med[winner] - med['C00']:+.5f}", flush=True)
    heavy = max(adv, key=cfg_cost)
    print(f"\n[stage b] posctrl on heaviest advanced config ({heavy})",
          flush=True)
    itr, ival = inner_rows(0)
    rng = np.random.default_rng(g3.SEED)
    sub = rng.choice(len(itr), size=g3.NULL_CAP, replace=False)
    sub.sort()
    mi = posctrl_cfg(feats[itr[sub]], feats[ival], rng, cfg_kwargs(heavy),
                     tag=heavy)
    assert np.isfinite(mi) and mi > 0.5 * np.log(3), \
        f"posctrl POWER FAIL under {heavy}: {mi}"


def stage_test(args, feats, close, inner_tsv, test_tsv, out_dir):
    """Winner + C00, full TRAIN -> TEST, h in {30, 60}; C00 rows asserted
    bit-identical vs the frozen round-3 TSV; pred streams persisted."""
    winner, med = select_winner(inner_tsv)
    if med[winner] <= med["C00"]:
        print(f"[stage test] NOTE: no sampled config beats C00 on inner "
              f"(K-R already settled train-side); running {winner} for "
              f"the record (design section 3).", flush=True)
    pred_dir = os.path.join(out_dir, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    done = set()
    if args.resume and os.path.exists(test_tsv):
        df = pd.read_csv(test_tsv, sep="\t")
        done = {(c, int(h), int(f)) for c, h, f in
                zip(df.config, df.horizon, df.fold)}
    for h in TEST_HS:
        r = g3.forward_return(close, h)
        for k in g3.FOLDS:
            tr, te = g3.fold_rows(k)
            for cid in ("C00", winner):
                if (cid, h, k) in done:
                    continue
                sic, n_tr, n_te, secs, score = fit_score(
                    feats, r, tr, te, cfg_kwargs(cid))
                ref = FROZEN_C00_TEST[(h, k)] if cid == "C00" else "nan"
                if cid == "C00":
                    assert g3._f(sic, 5) == ref, \
                        (f"L-3C05 bit-identical FAIL h{h} f{k}: "
                         f"{g3._f(sic, 5)} != {ref}")
                np.save(os.path.join(pred_dir,
                                     f"score_{cid}_h{h}_f{k}.npy"), score)
                write_row(test_tsv, [cid, h, k, n_tr, n_te,
                                     g3._f(sic, 5), ref, f"{secs:.0f}"])
                print(f"    [test {cid} h{h} f{k}] sic={sic:+.5f}"
                      + (f" == frozen {ref} OK" if cid == "C00" else "")
                      + f" ({secs:.0f}s)", flush=True)
    df = pd.read_csv(test_tsv, sep="\t")
    print("\n[stage test] per-h medians + shrinkage readout:")
    for h in TEST_HS:
        sub = df[df.horizon == h]
        w = sub[sub.config == winner]["score_ic"].median()
        c = sub[sub.config == "C00"]["score_ic"].median()
        print(f"    h{h}: winner med={w:+.5f} C00 med={c:+.5f} "
              f"delta={w - c:+.5f}")
    print(f"    inner->test shrinkage (h60): winner "
          f"{med[winner]:+.5f} -> "
          f"{df[(df.config == winner) & (df.horizon == 60)]['score_ic'].median():+.5f}; "
          f"C00 {med['C00']:+.5f} -> "
          f"{df[(df.config == 'C00') & (df.horizon == 60)]['score_ic'].median():+.5f}",
          flush=True)


def stage_null(args, feats, close, inner_tsv, null_tsv):
    """Paired delta-null (design section 4): 20 label-roll offsets, fold 0,
    h60, cap 120k, each offset fit under BOTH true kwargs (random_state=j
    per the null convention); band = p95 of the signed delta."""
    winner, _ = select_winner(inner_tsv)
    r = g3.forward_return(close, TUNE_H)
    tr, te = g3.fold_rows(0)
    rtr, rte = r[tr], r[te]
    vtr, vte = np.isfinite(rtr), np.isfinite(rte)
    Xtr, ytr = feats[tr][vtr], g3.label_3class(rtr[vtr], ENTRY_C)
    Xte, y_rte = feats[te][vte], rte[vte]
    rng = np.random.default_rng(g3.SEED)
    def sub(X, y):
        if len(X) > g3.NULL_CAP:
            s = rng.choice(len(X), size=g3.NULL_CAP, replace=False)
            s.sort()
            return X[s], y[s]
        return X, y
    Xtr_s, ytr_s = sub(Xtr, ytr)
    Xte_s, rte_s = sub(Xte, y_rte)
    n = len(ytr_s)
    deltas = []
    for j in range(g3.NULL_OFFSETS):
        off = (j + 1) * n // (g3.NULL_OFFSETS + 1)
        yroll = np.roll(ytr_s, off)
        if len(np.unique(yroll)) < 2:
            continue
        ics = {}
        for cid in ("C00", winner):
            clf = HistGradientBoostingClassifier(
                **cfg_kwargs(cid, random_state=j))
            clf.fit(Xtr_s, yroll)
            p = g3.proba_full(clf, Xte_s)
            sc = p[:, -1] - p[:, 0]
            ics[cid] = (float(spearmanr(sc, rte_s)[0])
                        if np.std(sc) > 0 else 0.0)
        d = ics[winner] - ics["C00"]
        deltas.append(d)
        write_row(null_tsv, [off, g3._f(ics[winner], 5),
                             g3._f(ics["C00"], 5), g3._f(d, 5)])
        print(f"    [null off={off}] winner={ics[winner]:+.5f} "
              f"C00={ics['C00']:+.5f} delta={d:+.5f}", flush=True)
    p95 = float(np.percentile(deltas, 95))
    p5 = float(np.percentile(deltas, 5))
    print(f"\n[stage null] n={len(deltas)} delta p5={p5:+.5f} "
          f"p95={p95:+.5f}", flush=True)


def stage_qdiag(args, feats, close, inner_tsv, qdiag_tsv):
    """GT-H2 wing: quantile pair (q25/q75) on tau_plus/W60 filtered bars
    (round-6 code shape reused verbatim); C00 fold-0 row must reproduce
    the round-6 results_qdiag.tsv anchor; winner runs folds {0, 1}."""
    winner, _ = select_winner(inner_tsv)
    W = QDIAG_W
    labs = t6.all_labels(close, W)
    rW = g3.forward_return(close, W)
    filt = t6.c_filter(rW)
    tau = labs["tau_plus"]
    plan = [("C00", 0), (winner, 0), (winner, 1)]
    for cid, k in plan:
        tr, te = g3.fold_rows(k)
        vtr = (tau[tr] > 0) & filt[tr]
        vte = (tau[te] > 0) & filt[te]
        preds = {}
        for q in QDIAG_QS:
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
        if cid == "C00" and k == 0:
            got = {"iqr_marg": g3._f(iqr_m), "iqrp_p50": g3._f(p50),
                   "frac_lt_half": g3._f(frac)}
            assert got == FROZEN_C00_QDIAG, \
                f"qdiag bit-identical FAIL: {got} != {FROZEN_C00_QDIAG}"
            print("    C00 fold-0 anchor reproduced OK", flush=True)
        write_row(qdiag_tsv, [cid, W, "tau_plus", k, g3._f(iqr_m),
                              g3._f(np.percentile(iqr_p, 5)), g3._f(p50),
                              g3._f(np.percentile(iqr_p, 95)),
                              g3._f(frac), g3._f(ratio)])
        print(f"    [qdiag {cid} f{k}] marg={iqr_m:.4f} p50={p50:.4f} "
              f"ratio={ratio:.4f} frac<half={frac:.3f}", flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "a", "b", "test", "null", "qdiag"])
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

    if args.stage == "smoke":
        stage_smoke(args)
        return

    t0 = time.time()
    feat_names, close, feats = g3.load_dev("v3")
    print(f"[load] v3 dev feats {feats.shape} ({time.time()-t0:.0f}s)",
          flush=True)
    if args.stage == "a":
        ensure_tsv(inner_tsv, INNER_COLUMNS)
        stage_a(args, feats, close, inner_tsv)
    elif args.stage == "b":
        stage_b(args, feats, close, inner_tsv)
    elif args.stage == "test":
        ensure_tsv(test_tsv, TEST_COLUMNS)
        stage_test(args, feats, close, inner_tsv, test_tsv, args.out_dir)
    elif args.stage == "null":
        ensure_tsv(null_tsv, NULL_COLUMNS)
        stage_null(args, feats, close, inner_tsv, null_tsv)
    elif args.stage == "qdiag":
        ensure_tsv(qdiag_tsv, QDIAG_COLUMNS)
        stage_qdiag(args, feats, close, inner_tsv, qdiag_tsv)
    print(f"\n[done] {args.stage} total {(time.time()-t0)/60:.1f} min",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
