"""TWD-DAT-005 S3 (T2, ML refit) -- group `xsec`: L-TWX05, L-TWX06, L-TWX07 seed sweep.

Each lesson's reading is recomputed on its ORIGINAL code path, once per (pool arm, seed)
(design.md §0 S3, §7.5-§7.6; HH-830 seed method):

  L-TWX05  tools/tw_xsec/g2_probe.py::main, the window K_label=10 cell at N=100 (inner-val
           4-fold AUC median), fitted twice per seed: A' (aprime, pinned s1 inputs) and A(408)
           (legacy, Study-A 408 sample). decisive = AUC_A - AUC_A' (registry delta_def).
  L-TWX06  tools/tw_xsec/g2_aprime_axes.py section L (window, board, xboard100 in that order,
           one rng = default_rng(42), --draws 200 -- the original stream); decisive = xboard100
           inner-val hit@1 multiple (median hit@1 / mean pool positive rate).
  L-TWX07  tools/tw_xsec/g2_aprime_hedge.py::run (N_GRID x K_GRID x 4 folds, --draws 100,
           seed 42) + `criteria` at the preregistered cell N=60 k=5 f=0; decisive = ΔQ1 of
           hedge-intraday/b-hat vs unhedged. Rank-ize aux: g2_aprime_overfit.fit_predict(
           "rank") + evaluate on the same stacks, per-fold Δhold vs base at N=60 and N=100.

Seed: s enters ONLY as the HGB `random_state=s`. The HGB constructor of each script is
replaced by a copy whose sole difference is random_state (plus a timing/predict_proba log
on a subclass that does not alter the fit): g2_probe's inline `fit` (re-stated here), the
`HistGradientBoostingClassifier(...)` call inside g2_aprime_axes.run_cell (sklearn.ensemble
attribute rebound for the call, kwargs asserted == the original), g2_meta.hgb (fit_s1) and
g2_aprime_overfit.make_hgb. numpy rngs and everything else are as in the original.

Pool arms (K4: nothing under tools/ or modules/ is edited; fixes are injected here):
  old   fixes=()                                   (asserted bit-equal to the original pool)
  full  aprime: common.POOL_FIXES; A(408) legacy: ("turnover_raw", "floor_raw_prev")
        L-TWX06 also passes same_track=True to the label-side locked_at_1300 (axes :153);
        the label-side p_full.hygiene_mask() (axes :147) is NOT fixed (registry: n/a).
  `pool_mask` is rebound by name in g2_probe / g2_aprime_axes (functools.partial with
  fixes=); g2_aprime_hedge.load_all_x is re-stated with the pool passed in (never `--cache`).
  DEV / folds are pinned to the OLD pool's geometry (registry N4) under both arms.

Inputs: A' = `s1_census.load_inputs` (tw_daily end 2026-09-04 + content sha, exec 9b6f5b19,
px_last from the exec frame); L-TWX06's full tw_daily panel (xboard100 board) is the same
pinned read before alignment. A(408) = the S2 G0-sample rebuild (`s2_xsec`: studyA exec
8bff4730 minus backfill batch 1, tw_daily via the 7191bf7 norm_symbol), with every exec
column the Phase-0 g2_probe read. US features = pinned `Datas/us_daily.pkl` (ebadd242,
pre-HH-670 Alpaca cache), as every original run read it.

Outputs: t0/s3_<lesson>_<arm>_s<NN>.json per seed (skipped if present unless --force);
fold-1 inner-val predict_proba of the decisive model -> ~/.cache/twd_dat005/s3/.

    uv run --with requests python autoresearch/tw_pool_fix_triage/tools/s3_xsec.py run \\
        --lesson L-TWX06 --arm old --seeds 0-19
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import functools
import hashlib
import io
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from modules.input_pin import verify_file  # noqa: E402
import tools.tw_xsec.common as common  # noqa: E402
import tools.tw_xsec.g2_aprime_axes as axes  # noqa: E402
import tools.tw_xsec.g2_aprime_hedge as hedge  # noqa: E402
import tools.tw_xsec.g2_aprime_overfit as ovf  # noqa: E402
import tools.tw_xsec.g2_meta as g2m  # noqa: E402
import tools.tw_xsec.g2_probe as g2p  # noqa: E402
from tools.tw_xsec.build_exec import to_panels  # noqa: E402
from tools.tw_xsec.folds import dev_index, folds  # noqa: E402
from tools.tw_xsec.g0_census import align  # noqa: E402
from tools.tw_xsec.g1_baselines import flags  # noqa: E402
import s1_census as s1  # noqa: E402
import s2_xsec as s2x  # noqa: E402

CAMPAIGN = s1.CAMPAIGN
OUT_DIR = s1.OUT_DIR
S3_SCRATCH = os.path.join(s1.SCRATCH, "s3")
US_PKL = os.path.join(ROOT, "Datas", "us_daily.pkl")
LESSONS = ("L-TWX05", "L-TWX06", "L-TWX07")
ARMS = ("old", "full")
FIXES = {"aprime": {"old": (), "full": tuple(common.POOL_FIXES)},
         "legacy": {"old": (), "full": tuple(s1.VARIANTS["legacy"]["full"])}}
# the one HGB recipe all three scripts use (g2_probe:198, axes:287, g2_meta.hgb, ovf.make_hgb)
HGB_KW = dict(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=100,
              l2_regularization=1.0)
N_PROBE, K_LABEL = 100, 10
AXES_SEED, AXES_DRAWS = 42, 200            # g2_aprime_axes --seed / --draws (registry recipe)
HEDGE_SEED, HEDGE_DRAWS = 42, 100          # g2_aprime_hedge --seed / --draws
MED_ALLOWED = -15.6                        # registry L-TWX07 signal: Δmed >= -15.6 pp
PUB = {
    "L-TWX05": {"auc_Ap": 0.6793, "auc_A": 0.7332, "prec": 1e-4,
                "auc_A_folds_4dp": [0.7465, 0.7328, 0.7336, 0.7231],   # g2_arm3_phase2.md:206
                "auc_Ap_folds_3dp": [0.685, 0.702, 0.674, 0.671]},     # study_a_prime.md:118
    "L-TWX06": {"hit1_mult": 1.12, "prec": 0.01, "auc_med": 0.5942},  # study_a_prime.md:214
    "L-TWX07": {"dq1_intraday_bhat": -0.8, "prec": 0.1,                # study_a_prime.md:318-322
                "arms": {"hedge-intraday/b=1": (-2.5, -1.0), "hedge-intraday/b-hat": (-1.6, -0.8),
                         "hedge-24h/b=1": (-21.9, -3.5), "hedge-24h/b-hat": (-17.1, -4.7)},
                "unhedged_folds_N60k5": [153.0, -52.4, 3.4, 56.6],
                "rank_minus_base": {60: [-66.8, 51.3, 62.3, -26.7], 100: [14.6, 19.1, -22.6, 40.7]}},
}
SCRIPTS = {k: f"tools/tw_xsec/{k}.py" for k in
           ("g2_probe", "g2_aprime_axes", "g2_aprime_hedge", "g2_aprime_overfit", "g2_meta",
            "common", "folds", "g0_census", "g1_baselines", "build_exec", "us_probe")}
SCRIPTS["s1_census"] = "autoresearch/tw_pool_fix_triage/tools/s1_census.py"
SCRIPTS["s2_xsec"] = "autoresearch/tw_pool_fix_triage/tools/s2_xsec.py"


# ── seeded, instrumented HGB ─────────────────────────────────────────────────
FIT_LOG: list[dict] = []        # one entry per .fit: rows, wall seconds, realised n_iter_
PROBA_LOG: list[np.ndarray] = []  # positive-class predict_proba of every call outside fit


def _timed_cls():
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB

    class TimedHGB(HGB):
        """HistGradientBoostingClassifier with a wall-clock / predict_proba log; the fit
        itself is the parent's (inherited __init__, so get_params / validation unchanged)."""

        def fit(self, X, y, sample_weight=None):
            t = time.perf_counter()
            self._s3_in_fit = True
            try:
                out = super().fit(X, y, sample_weight=sample_weight)
            finally:
                self._s3_in_fit = False
            FIT_LOG.append({"rows": int(len(y)), "s": round(time.perf_counter() - t, 3),
                            "n_iter": int(self.n_iter_)})
            return out

        def predict_proba(self, X):
            pr = super().predict_proba(X)
            if not getattr(self, "_s3_in_fit", False):
                PROBA_LOG.append(np.asarray(pr[:, 1]).copy())
            return pr
    return TimedHGB


TimedHGB = _timed_cls()


def probe_fit(seed: int):
    """g2_probe.py:198-200 `fit`, random_state=seed."""
    return lambda Xtr, ytr: TimedHGB(**HGB_KW, random_state=seed).fit(Xtr, ytr)  # noqa: E731


def axes_ctor(seed: int):
    """Stand-in for `HistGradientBoostingClassifier` inside axes.run_cell (axes:287-289):
    asserts the call is the original recipe with random_state=0, swaps in `seed`."""
    def ctor(**kw):
        assert kw == {**HGB_KW, "random_state": 0}, f"unexpected HGB call {kw}"
        return TimedHGB(**{**kw, "random_state": seed})
    return ctor


def meta_hgb(seed: int):
    """g2_meta.hgb verbatim except random_state=seed (reached via fit_s1)."""
    def hgb(leaf: int, iters: int = 200):
        return TimedHGB(max_depth=3, max_iter=iters, learning_rate=0.05, min_samples_leaf=leaf,
                        l2_regularization=1.0, random_state=seed)
    return hgb


def ovf_make_hgb(seed: int):
    """g2_aprime_overfit.make_hgb verbatim except random_state=seed (HH-830 research_hgb)."""
    def make_hgb(leaf: int = 100, iters: int = 200, **kw):
        return TimedHGB(max_depth=3, max_iter=iters, learning_rate=0.05, min_samples_leaf=leaf,
                        l2_regularization=1.0, random_state=seed, **kw)
    return make_hgb


@contextlib.contextmanager
def bind(module, name: str, obj):
    """Rebind module.<name> for the duration of the block (runtime only; files untouched)."""
    orig = getattr(module, name)
    setattr(module, name, obj)
    try:
        yield
    finally:
        setattr(module, name, orig)


def pool_fn(fixes) -> functools.partial:
    return common.pin_kw(common.pool_mask, fixes=tuple(fixes))


# ── provenance ───────────────────────────────────────────────────────────────
def code_hash() -> dict:
    w = s1.sha256_file(os.path.abspath(__file__))
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w}:{head}".encode()).hexdigest(),
            "wrapper_sha256": w, "git_head": head,
            "script_sha256": {k: s1.sha256_file(os.path.join(ROOT, v)) for k, v in SCRIPTS.items()}}


def _default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, dt.date)):
        return str(o)
    return str(o)


def out_path(lesson: str, arm: str, seed: int) -> str:
    return os.path.join(OUT_DIR, f"s3_{lesson}_{arm}_s{seed:02d}.json")


def proba_path(lesson: str, arm: str, seed: int, tag: str = "") -> str:
    return os.path.join(S3_SCRATCH, f"{lesson}_{arm}_s{seed:02d}_proba{tag}.npy")


def write_json(rec: dict, path: str, ch: dict, manifest: dict, t0: float) -> None:
    rec = {"campaign_id": CAMPAIGN, "stage": "S3", **rec, **ch, "data_manifest_hash": manifest,
           "platform_version": open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip(),
           "runtime_s": round(time.time() - t0, 1),
           "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False, default=_default)


def k1(value: float, published: float, prec: float) -> dict:
    diff = value - published
    return {"value": value, "published": published, "diff": diff, "tol": prec / 2,
            "reproduced": bool(abs(diff) <= prec / 2 + 1e-12)}


# ── inputs ───────────────────────────────────────────────────────────────────
def us_frame(manifest: dict) -> pd.DataFrame:
    """Pinned pre-HH-670 US cache; g2_probe.build reads it through fetch_us_daily."""
    manifest["us_daily.pkl"] = verify_file(US_PKL, "frozen")
    us_cache = pd.read_pickle(US_PKL)
    g2p.fetch_us_daily = lambda syms, *a_, **k_: us_cache[list(syms)]  # noqa: E731
    return us_cache


def load_aprime() -> tuple:
    p, ex, manifest = s1.load_inputs()
    return p, ex, dict(manifest)


def load_p_full(manifest: dict):
    """Full (pre-align) tw_daily panel of the pinned s1 read; xboard100 board (axes:146-150)."""
    os.makedirs(S3_SCRATCH, exist_ok=True)
    cache = os.path.join(S3_SCRATCH, "p_full.pkl")
    if os.path.exists(cache):
        p_full = pd.read_pickle(cache)
        if p_full.meta.get("content_sha256") == s1.TW_DAILY_SHA:
            manifest["tw_daily.bars(p_full)"] = p_full.meta["content_sha256"]
            return p_full
    p_full = common.load_daily_panels(s1.START, engine=common.get_engine(), end=s1.END,
                                      expect_content_sha256=s1.TW_DAILY_SHA)
    pd.to_pickle(p_full, cache)
    manifest["tw_daily.bars(p_full)"] = p_full.meta["content_sha256"]
    return p_full


def _nan_snapshot(ex: dict) -> dict:
    """The studyA cache predates the 13:00 snapshot; like hedge.to_panels_x, fill p1300 /
    hi1300 / lo1300 with NaN so today's flags() (whose `locked_1300` entry did not exist at
    Phase 0) evaluates. Neither `unbuyable` nor the legacy pool reads them."""
    out = dict(ex)
    for c in ("p1300", "hi1300", "lo1300"):
        out[c] = ex["vwpc"] * np.nan
    return out


def load_a408() -> tuple:
    """Study A(408) sample as S2 rebuilt it (s2_xsec.load_g0), but with every exec column
    g2_probe.build / flags read (to_panels' set, minus the 13:00 snapshot the studyA cache
    lacks -- the legacy pool never reads it) and px_last for the fixes."""
    os.makedirs(S3_SCRATCH, exist_ok=True)
    cache = os.path.join(S3_SCRATCH, "a408_inputs.pkl")
    manifest = {"tw_xsec_exec_20260904_studyA.pkl": verify_file(s2x.STUDYA_PKL, s2x.STUDYA_SHA),
                "tw_xsec_backfill_symbols_batch1.json": verify_file(s2x.BATCH1_JSON, s2x.BATCH1_SHA)}
    if os.path.exists(cache):
        d = pd.read_pickle(cache)
        if all(d["manifest"].get(k) == v for k, v in manifest.items()):
            return d["p"], _nan_snapshot(d["ex"]), d["manifest"]
    orig_norm = common.norm_symbol
    common.norm_symbol = s2x.norm_symbol_7191bf7
    try:
        p = common.load_daily_panels(s2x.G0_START, engine=common.get_engine(), end=s2x.G0_DAILY_END)
    finally:
        common.norm_symbol = orig_norm
    manifest[f"tw_daily.bars[{s2x.G0_START}..{s2x.G0_DAILY_END}]"] = p.meta["content_sha256"]
    batch1 = {x["symbol"] for x in json.load(open(s2x.BATCH1_JSON))["symbols"]}
    exec_df = pd.read_pickle(s2x.STUDYA_PKL)
    exec_df = exec_df[~exec_df["sym"].isin(batch1)]
    want = ("vw30", "vw15", "vwpc", "p30_a", "p15_a", "ppc_a", "rs30", "rs15", "rspc", "v_day",
            "v30", "nb30", "ppc", "p15", "vpc", "v15", "fac", "pmid", "pmid_a", "vmid")
    ex = {c: exec_df.pivot_table(index="d", columns="sym", values=c) for c in want}
    p, ex = align(p, ex)
    ex = common.attach_px_last(ex, p, source=exec_df)
    del exec_df
    pd.to_pickle({"p": p, "ex": ex, "manifest": manifest}, cache)
    return p, _nan_snapshot(ex), manifest


# ── L-TWX05: g2_probe window K=10 cell, A' and A(408) ────────────────────────
def probe_side(p, ex, pool_def: str, fixes, dev_pin=None) -> dict:
    """g2_probe.main :188-195 with the pool injected; DEV pinned to `dev_pin` if given."""
    with bind(g2p, "pool_mask", pool_fn(fixes)):
        V, G, M, f = g2p.build(p, ex, N_PROBE, pool_def)
    unb = flags(p, ex)["unbuyable"]
    keep = M.sum(axis=1).ge(20) & V.notna().any(axis=1)
    dev_own = dev_index(V.index[keep])
    dev = dev_own if dev_pin is None else dev_pin
    F = folds(len(dev))
    cols = list(f)
    st = [(g2p.stack(V, G, M, f, dev[fd.inner_train], N_PROBE, K_LABEL, "window", unb),
           g2p.stack(V, G, M, f, dev[fd.inner_val], N_PROBE, K_LABEL, "window", unb)) for fd in F]
    return {"dev": dev, "dev_own": dev_own, "cols": cols, "stacks": st,
            "rows": [[len(a), len(b)] for a, b in st]}


def probe_cell(side: dict, seed: int) -> dict:
    """g2_probe.main :207-228 for (ylab="window", kl=10), plus both hit@k variants."""
    from sklearn.metrics import roc_auc_score
    fit = probe_fit(seed)
    cols = side["cols"]
    r = {"auc": [], "hit_buyable": {k: [] for k in (1, 3, 5, 10)},
         "hit_unfiltered": {k: [] for k in (1, 3, 5, 10)}, "econ_ann": {k: [] for k in (1, 3, 5)},
         "n_iter": []}
    nulls, proba_f1 = [], None
    for i, (tr, iv) in enumerate(side["stacks"]):
        m = fit(tr[cols], tr.y.astype(int))
        r["n_iter"].append(int(m.n_iter_))
        s = pd.Series(m.predict_proba(iv[cols])[:, 1], index=iv.index)
        if i == 0:
            proba_f1 = s.to_numpy()
        r["auc"].append(float(roc_auc_score(iv.y.astype(int), s)))
        for k in (1, 3, 5, 10):
            r["hit_buyable"][k].append(g2p.hit_at(iv, s, k, K_LABEL, True))
            r["hit_unfiltered"][k].append(g2p.hit_at(iv, s, k, K_LABEL, False))
        for k in (1, 3, 5):
            r["econ_ann"][k].append(float(g2p.econ(iv, s, k, True)["ann"]))
        for o in [x for x in range(-50, 51, 5) if x]:
            nulls.append(roc_auc_score(iv.y.astype(int), np.roll(s.to_numpy(), o)))
    a = np.asarray(r["auc"])
    r.update(auc_med=float(np.median(a)), auc_q1=float(np.percentile(a, 25)),
             auc_iqr=float(np.percentile(a, 75) - np.percentile(a, 25)),
             null_p95=float(np.percentile(nulls, 95)))
    return r, proba_f1


def twx05_prepare(arm: str) -> tuple:
    manifest: dict = {}
    us_frame(manifest)
    pa, exa, ma = load_aprime()
    pl, exl, ml = load_a408()
    manifest.update({f"aprime:{k}": v for k, v in ma.items()})
    manifest.update({f"A408:{k}": v for k, v in ml.items()})
    # old pools == the original scripts' pool lines (g2_probe:63 on these inputs)
    assert pool_fn(())(pa, exa, "aprime").equals(common.pool_mask(pa, exa, "aprime", fixes=common.LEGACY_POOL))
    assert pool_fn(())(pl, exl, "legacy").equals(common.pool_mask(pl, exl, "legacy", fixes=common.LEGACY_POOL))
    sides = {}
    for tag, (p, ex, pdef) in {"Ap": (pa, exa, "aprime"), "A": (pl, exl, "legacy")}.items():
        old = probe_side(p, ex, pdef, ())
        if arm == "old":
            sides[tag] = old
        else:
            sides[tag] = probe_side(p, ex, pdef, FIXES[pdef]["full"], dev_pin=old["dev"])
            del old
    info = {t: {"dev": [str(s["dev"][0].date()), str(s["dev"][-1].date()), len(s["dev"])],
                "dev_own_equals_pinned": bool(s["dev_own"].equals(s["dev"])),
                "rows_train_val": s["rows"]} for t, s in sides.items()}
    info["samples"] = {"Ap": [len(pa.raw_close), pa.raw_close.shape[1]],
                       "A": [len(pl.raw_close), pl.raw_close.shape[1]]}
    return (sides, info), manifest


def twx05_seed(ctx: tuple, arm: str, seed: int) -> dict:
    sides, info = ctx
    res, prob = {}, {}
    for tag in ("Ap", "A"):
        res[tag], prob[tag] = probe_cell(sides[tag], seed)
    gap = res["A"]["auc_med"] - res["Ap"]["auc_med"]
    rec = {"lesson": "L-TWX05", "tier": "T2", "arm": arm, "seed": seed,
           "fixes": {"Ap": list(FIXES["aprime"][arm]), "A": list(FIXES["legacy"][arm])},
           "decisive_def": "auc_gap = AUC_A(408) - AUC_A' (window K=10, N=100, inner-val 4-fold "
                           "AUC median); Δ_s = auc_gap(full) - auc_gap(old)",
           "decisive": gap,
           "reading": {"auc_Ap_med": res["Ap"]["auc_med"], "auc_A_med": res["A"]["auc_med"]},
           "signal": {"auc_gap": gap, "threshold": 0.0068, "holds": bool(gap > 0.0068),
                      "rule": "holds iff AUC_A - AUC_A' > 0.0068 (A(408) published 4-fold IQR); "
                              "<= 0.0068 or sign change = flip"},
           "per_fold": {"auc_Ap": res["Ap"]["auc"], "auc_A": res["A"]["auc"]},
           "aux": {t: {k: v for k, v in res[t].items() if k != "auc"} for t in res},
           "geometry": info}
    np.save(proba_path("L-TWX05", arm, seed), prob["Ap"])
    np.save(proba_path("L-TWX05", arm, seed, "_A408"), prob["A"])
    if arm == "old" and seed == 0:      # K1: the published single-seed reading
        P = PUB["L-TWX05"]
        rec["k1"] = {"auc_Ap": k1(res["Ap"]["auc_med"], P["auc_Ap"], P["prec"]),
                     "auc_A": k1(res["A"]["auc_med"], P["auc_A"], P["prec"]),
                     "auc_A_folds_4dp": [round(x, 4) for x in res["A"]["auc"]],
                     "auc_A_folds_published": P["auc_A_folds_4dp"],
                     "auc_Ap_folds_3dp": [round(x, 3) for x in res["Ap"]["auc"]],
                     "auc_Ap_folds_published": P["auc_Ap_folds_3dp"]}
        rec["k1"]["reproduced"] = bool(rec["k1"]["auc_Ap"]["reproduced"]
                                       and rec["k1"]["auc_A"]["reproduced"])
    rec["summary"] = (f"AUC A' {res['Ap']['auc_med']:.4f} A(408) {res['A']['auc_med']:.4f} "
                      f"gap {gap:+.4f}")
    return rec


# ── L-TWX06: g2_aprime_axes section L ────────────────────────────────────────
def twx06_prepare(arm: str) -> tuple:
    manifest: dict = {}
    us_cache = us_frame(manifest)
    us = np.log(us_cache[list(g2p.US_SYMS)]).diff()       # axes main :416
    p, ex, m = load_aprime()
    manifest.update(m)
    p_full = load_p_full(manifest)
    ref = p_full.raw_close.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    assert ref.equals(p.raw_close), "aligned panel != pinned full panel on the aligned grid"
    assert "p1300" in ex

    def cell_for(fixes):
        with bind(axes, "pool_mask", pool_fn(fixes)):
            cell = axes.build_axes(p, ex, N_PROBE, "V", "turnover", "aprime", us=us, p_hist=p_full)
        lock = common.pin_kw(common.locked_at_1300,
                                 same_track="lock_same_track" in tuple(fixes))
        with bind(axes, "locked_at_1300", lock):
            Yx = axes.xboard100_label(p_full, p, ex, cell["unb"])
        return cell, Yx

    cell_old, Y_old = cell_for(())
    assert cell_old["ok"].equals(common.pool_mask(p, ex, "aprime", fixes=common.LEGACY_POOL)), "old pool != axes:173"
    assert Y_old.equals(axes.xboard100_label(p_full, p, ex, cell_old["unb"])), "old label != :136"
    dev, F = axes.common_dev([cell_old])
    info = {"dev": [str(dev[0].date()), str(dev[-1].date()), len(dev)],
            "inner_val_starts": [str(dev[fd.inner_val][0].date()) for fd in F],
            "universe": int(p.raw_close.shape[1])}
    if arm == "old":
        cell, Y = cell_old, Y_old
    else:
        cell, Y = cell_for(FIXES["aprime"]["full"])
        dev_own, _ = axes.common_dev([cell])
        info["dev_own_equals_pinned"] = bool(dev_own.equals(dev))
        info["label_pos_cells_old_vs_full_dev"] = [int(Y_old.loc[dev].values.sum()),
                                                   int(Y.loc[dev].values.sum())]
        del cell_old, Y_old
    return (cell, Y, dev, F, info), manifest


def twx06_seed(ctx: tuple, arm: str, seed: int) -> dict:
    cell, Y, dev, F, info = ctx
    rng = np.random.default_rng(AXES_SEED)
    out, proba = {}, None
    import sklearn.ensemble as ske
    with bind(ske, "HistGradientBoostingClassifier", axes_ctor(seed)):
        for ylab in ("window", "board", "xboard100"):          # axes main :432, rng order kept
            PROBA_LOG.clear()
            r = axes.run_cell(cell, dev, F, K_LABEL, ylab, rng, AXES_DRAWS,
                              Y=Y if ylab == "xboard100" else None)
            if ylab == "xboard100":
                proba = PROBA_LOG[0]                         # fold 1, model arm (junk is [1])
            base = float(np.mean(r["pos_rate"])) if ylab == "xboard100" else K_LABEL / N_PROBE
            out[ylab] = {
                "auc": r["auc"], "auc_med": float(np.median(r["auc"])),
                "auc_q1": float(np.percentile(r["auc"], 25)),
                "junk_auc_med": float(np.median(r["junk_auc"])),
                "roll_p95": float(np.percentile(r["roll"], 95)), "rand_base": base,
                "pos_rate": r["pos_rate"], "rows": r["rows"], "npool": r["npool"],
                **{f"hit{k}": r[f"hit{k}"] for k in axes.KS},
                **{f"hit{k}_mult": float(np.median(r[f"hit{k}"]) / base) for k in axes.KS},
                **{f"junk_hit{k}_mult": float(np.median(r[f"junk_hit{k}"]) / base) for k in axes.KS},
                **{f"ann{k}": r[f"ann{k}"] for k in axes.KS},
                **{f"null_p95_{k}": r[f"null_p95{k}"] for k in axes.KS}}
    xb = out["xboard100"]
    mult = xb["hit1_mult"]
    np.save(proba_path("L-TWX06", arm, seed), proba)
    rec = {"lesson": "L-TWX06", "tier": "T2", "arm": arm, "seed": seed,
           "fixes": {"pool_mask": list(FIXES["aprime"][arm]),
                     "xboard100_locked_at_1300_same_track": arm == "full",
                     "xboard100_hygiene_mask": "n/a (not fixed, registry)"},
           "decisive_def": "xboard100 inner-val hit@1 multiple = median_f(hit@1 buyable) / "
                           "mean_f(pool positive rate) (axes print_cell); Δ_s = full - old",
           "decisive": mult,
           "reading": {"hit1_mult": mult, "hit1_med": float(np.median(xb["hit1"])),
                       "pos_rate_mean": xb["rand_base"], "auc_med": xb["auc_med"]},
           "signal": {"hit1_mult": mult, "threshold": 1.30, "holds": bool(mult < 1.30),
                      "rule": "holds iff xboard100 hit@1 multiple < 1.30x; >= 1.30x = flip"},
           "per_fold": {"hit1": xb["hit1"], "pos_rate": xb["pos_rate"], "auc": xb["auc"]},
           "aux": {"xboard100_auc_med": xb["auc_med"], "xboard100_auc_q1": xb["auc_q1"],
                   "xboard100_roll_p95": xb["roll_p95"],
                   "xboard100_junk_hit1_mult": xb["junk_hit1_mult"],
                   "window_hit1_mult": out["window"]["hit1_mult"],
                   "window_minus_xboard_hit1_mult": out["window"]["hit1_mult"] - mult,
                   "window_auc_med": out["window"]["auc_med"], "cells": out},
           "geometry": info}
    if arm == "old" and seed == 0:
        P = PUB["L-TWX06"]
        rec["k1"] = {"hit1_mult": k1(mult, P["hit1_mult"], P["prec"]),
                     "auc_med": k1(xb["auc_med"], P["auc_med"], 1e-4)}
        rec["k1"]["reproduced"] = rec["k1"]["hit1_mult"]["reproduced"]
    rec["summary"] = (f"xboard100 hit@1 x{mult:.4f} (AUC {xb['auc_med']:.4f}) | window "
                      f"x{out['window']['hit1_mult']:.3f}")
    return rec


# ── L-TWX07: g2_aprime_hedge run + criteria, rank-ize aux ────────────────────
def hedge_data(p, ex, fixes, dev_pin: dict | None = None) -> dict:
    """g2_aprime_hedge.load_all_x :131-153 on the pinned (p, ex), pool injected (no cache)."""
    mkt = hedge.MKT
    assert mkt in p.adj_close.columns and mkt in ex["vwpc"].columns
    unb = flags(p, ex)["unbuyable"]
    ok = pool_fn(fixes)(p, ex, "aprime")
    W_all = (ex["vwpc"] / ex["vw15"] - 1.0).where(ok)
    V_raw = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0
    W_raw = ex["vwpc"] / ex["vw15"] - 1.0
    out = {"pool_def": "aprime", "adj_close": p.adj_close,
           "leg0050": pd.DataFrame({"W": W_raw[mkt], "V": V_raw[mkt]}), "_ok": ok}
    for N in g2m.N_GRID:
        with bind(g2p, "pool_mask", pool_fn(fixes)):
            V, G, M, f = g2p.build(p, ex, N, "aprime")
        keep = M.sum(axis=1).ge(20) & V.notna().any(axis=1)
        dev_own = dev_index(V.index[keep])
        dev = dev_own if dev_pin is None else dev_pin[N]
        Vd = V.loc[dev].copy()
        Wd = W_all.reindex(index=dev, columns=V.columns).copy()
        if mkt in Vd.columns:
            Vd[mkt] = V_raw[mkt].reindex(dev)
            Wd[mkt] = W_raw[mkt].reindex(dev)
        out[N] = {"dev": dev, "dev_own": dev_own, "cols": list(f), "V": Vd, "W": Wd,
                  "long": g2p.stack(V, G, M, f, dev, N, g2m.K_LABEL, "window", unb)}
    return out


def twx07_prepare(arm: str) -> tuple:
    manifest: dict = {}
    us_frame(manifest)
    p, ex, m = load_aprime()
    manifest.update(m)
    old = hedge_data(p, ex, ())
    assert old["_ok"].equals(common.pool_mask(p, ex, "aprime", fixes=common.LEGACY_POOL)), "old pool != hedge:136"
    if arm == "old":
        data = old
    else:
        data = hedge_data(p, ex, FIXES["aprime"]["full"],
                          dev_pin={N: old[N]["dev"] for N in g2m.N_GRID})
        assert data["leg0050"].equals(old["leg0050"]), "K2: 0050 leg moved with the pool"
        del old
    info = {N: {"dev": [str(data[N]["dev"][0].date()), str(data[N]["dev"][-1].date()),
                        len(data[N]["dev"])],
                "dev_own_equals_pinned": bool(data[N]["dev_own"].equals(data[N]["dev"])),
                "rows_long": int(len(data[N]["long"]))} for N in g2m.N_GRID}
    leg = data["leg0050"]
    info["leg0050_sha256"] = hashlib.sha256(leg.to_numpy().tobytes()
                                            + leg.index.asi8.tobytes()).hexdigest()
    return (data, info), manifest


def hedge_criteria(t: pd.DataFrame) -> dict:
    """g2_aprime_hedge.criteria :391-413 quantities at N=60 k=5, full precision."""
    g = t[(t.N == 60) & (t.k == 5)].sort_values("fold")
    base_med, base_q1 = float(g.unhedged.median()), float(g.unhedged.quantile(0.25))
    prem = float(g.b_on.median())
    arms = {}
    for a in hedge.ARMS:
        for b in hedge.BETAS:
            lab = f"{a}/{b}"
            med, q1 = float(g[lab].median()), float(g[lab].quantile(0.25))
            cost = float(g[f"cost:{lab}"].median())
            floor = -(cost + max(prem, 0.0))
            arms[lab] = {"median": med, "q1": q1, "dmed": med - base_med, "dq1": q1 - base_q1,
                         "cost_med": cost, "criteria_floor": floor,
                         "folds": [float(x) for x in g[lab]],
                         "q1_up": bool(q1 > base_q1),
                         "med_ok_registry": bool(med - base_med >= MED_ALLOWED),
                         "med_ok_criteria_floor": bool(med - base_med >= floor)}
            arms[lab]["flips"] = bool(arms[lab]["q1_up"] and arms[lab]["med_ok_registry"])
    return {"unhedged": {"median": base_med, "q1": base_q1,
                         "folds": [float(x) for x in g.unhedged]},
            "prem_0050_on_median": prem, "arms": arms}


def twx07_seed(ctx: tuple, arm: str, seed: int) -> dict:
    data, info = ctx
    buf = io.StringIO()
    PROBA_LOG.clear()
    with bind(g2m, "hgb", meta_hgb(seed)), contextlib.redirect_stdout(buf):
        t = hedge.run(data, HEDGE_SEED, HEDGE_DRAWS, g2m.N_GRID, g2m.K_GRID, (1, 2, 3, 4),
                      hedge.BETA_WINDOW)
        hedge.criteria(t)
    p1_log = list(PROBA_LOG)          # one predict_proba per (N, fold): N60 f1..f4, N100 f1..f4
    assert len(p1_log) == len(g2m.N_GRID) * 4
    crit = hedge_criteria(t)
    # rank-ize aux: g2_aprime_overfit cfg=rank vs base (= unhedged hold f=0 k=5, same fit)
    rank = {}
    dummy = np.random.default_rng(0)  # fit_predict("rank") never draws from it
    with bind(ovf, "make_hgb", ovf_make_hgb(seed)):
        for j, N in enumerate(g2m.N_GRID):
            d = data[N]
            F = folds(len(d["dev"]))
            base_h, rank_h = [], []
            for i, fd in enumerate(F):
                tr = g2m.sub(d["long"], d["dev"][fd.inner_train])
                iv = g2m.sub(d["long"], d["dev"][fd.inner_val])
                Vw, Ww = d["V"].loc[d["dev"][fd.inner_val]], d["W"].loc[d["dev"][fd.inner_val]]
                p1 = pd.Series(p1_log[4 * j + i], index=iv.index)
                nom = g2m.nominate(iv, p1, g2m.M_NOMINATE)
                bh = g2m.ann(g2m.simulate(nom, pd.Series(True, index=nom.index), ovf.K_TRADE,
                                          Vw, Ww)[0])
                ref = float(t[(t.N == N) & (t.k == ovf.K_TRADE) & (t.fold == fd.k)].unhedged.iloc[0])
                assert bh == ref, f"base hold {bh} != hedge unhedged {ref} (N={N} fold {fd.k})"
                s_tr, s_iv, _ = ovf.fit_predict("rank", tr[d["cols"]], tr.y, iv[d["cols"]], dummy)
                rank_h.append(float(ovf.evaluate(tr, iv, s_tr, s_iv, Vw, Ww)["hold"]))
                base_h.append(bh)
            dlt = [r - b for r, b in zip(rank_h, base_h)]
            rank[N] = {"base_hold": base_h, "rank_hold": rank_h, "rank_minus_base": dlt,
                       "all_ge_0": bool(all(x >= 0 for x in dlt))}
    # K2: 0050 leg per fold (unmasked by construction) -- must match across arms
    k2 = {"leg0050_sha256": info["leg0050_sha256"], "per_fold": {}}
    for N in g2m.N_GRID:
        d = data[N]
        for fd in folds(len(d["dev"])):
            l0 = data["leg0050"].reindex(d["V"].loc[d["dev"][fd.inner_val]].index)
            row = t[(t.N == N) & (t.fold == fd.k)].iloc[0]
            k2["per_fold"][f"N{N}_f{fd.k}"] = {
                "b_on": float(row.b_on), "b24": float(row.b24), "n0050_na": int(row.n0050_na),
                "raw_on_ann": float(g2m.ann(l0["V"])),
                "raw_24h_ann": float(g2m.ann((1 + l0["W"]) * (1 + l0["V"]) - 1))}
    dec_arm = "hedge-intraday/b-hat"
    dq1 = crit["arms"][dec_arm]["dq1"]
    flip_hedge = any(a["flips"] for a in crit["arms"].values())
    flip_rank = any(rank[N]["all_ge_0"] for N in rank)
    np.save(proba_path("L-TWX07", arm, seed), p1_log[0])
    rec = {"lesson": "L-TWX07", "tier": "T2", "arm": arm, "seed": seed,
           "fixes": list(FIXES["aprime"][arm]),
           "decisive_def": "ΔQ1 = Q1_4fold(hedge-intraday/b-hat) - Q1_4fold(unhedged), N=60 k=5 "
                           "f=0, ann pp (hedge criteria); Δ_s = full - old",
           "decisive": dq1,
           "reading": {"dq1_intraday_bhat": dq1, "dmed_intraday_bhat": crit["arms"][dec_arm]["dmed"]},
           "signal": {"hedge_arms": {k: {"dq1": v["dq1"], "dmed": v["dmed"], "flips": v["flips"]}
                                     for k, v in crit["arms"].items()},
                      "rank_minus_base": {str(N): rank[N]["rank_minus_base"] for N in rank},
                      "rank_all_ge_0": {str(N): rank[N]["all_ge_0"] for N in rank},
                      "med_allowed": MED_ALLOWED, "flip_hedge": flip_hedge, "flip_rank": flip_rank,
                      "holds": bool(not (flip_hedge or flip_rank)),
                      "rule": "flip iff any hedge arm (intraday/24h x b=1/b-hat) has ΔQ1 > 0 AND "
                              "Δmed >= -15.6, or rank-ize Δhold vs base >= 0 in all 4 folds at "
                              "N=60 or N=100"},
           "per_fold": {"N60_k5": {"unhedged": crit["unhedged"]["folds"],
                                   **{k: v["folds"] for k, v in crit["arms"].items()}},
                        "rank": {str(N): rank[N] for N in rank}},
           "aux": {"criteria": crit, "criteria_printed": buf.getvalue().split("=== §5.10.8")[-1],
                   "rows": t.to_dict(orient="records")},
           "k2": k2, "geometry": {str(k): v for k, v in info.items()}}
    if arm == "old" and seed == 0:
        P = PUB["L-TWX07"]
        rec["k1"] = {"dq1_intraday_bhat": k1(dq1, P["dq1_intraday_bhat"], P["prec"]),
                     "arms": {k: {"dmed": k1(crit["arms"][k]["dmed"], v[0], 0.1),
                                  "dq1": k1(crit["arms"][k]["dq1"], v[1], 0.1)}
                              for k, v in P["arms"].items()},
                     "unhedged_folds_1dp": [round(x, 1) for x in crit["unhedged"]["folds"]],
                     "unhedged_folds_published": P["unhedged_folds_N60k5"],
                     "rank_minus_base_1dp": {str(N): [round(x, 1) for x in rank[N]["rank_minus_base"]]
                                             for N in rank},
                     "rank_minus_base_published": {str(k): v for k, v in P["rank_minus_base"].items()}}
        rec["k1"]["reproduced"] = rec["k1"]["dq1_intraday_bhat"]["reproduced"]
    rec["summary"] = ("ΔQ1 " + " ".join(f"{k.replace('hedge-', '')} {v['dq1']:+.2f}/{v['dmed']:+.1f}"
                                         for k, v in crit["arms"].items())
                      + f" | rank Δ N60 {np.round(rank[60]['rank_minus_base'], 1).tolist()}"
                      + f" N100 {np.round(rank[100]['rank_minus_base'], 1).tolist()}")
    return rec


# ── D1 operands for s3_report.py (same shape as its SPEC) ────────────────────
def _twx07_holds(X: float, recs: list[dict]) -> bool:
    """Registry L-TWX07 signal on the seed-median of each component: flip iff any hedge arm
    has median ΔQ1 > 0 and median Δmed >= -15.6, or the per-fold seed-median rank-ize Δhold
    is >= 0 in all four folds at N=60 or N=100. `X` (intraday/b-hat ΔQ1) is one component."""
    arms = recs[0]["signal"]["hedge_arms"]
    for a in arms:
        dq1 = float(np.median([r["signal"]["hedge_arms"][a]["dq1"] for r in recs]))
        dmed = float(np.median([r["signal"]["hedge_arms"][a]["dmed"] for r in recs]))
        if dq1 > 0 and dmed >= MED_ALLOWED:
            return False
    for N in recs[0]["signal"]["rank_minus_base"]:
        per_fold = np.median([r["signal"]["rank_minus_base"][N] for r in recs], axis=0)
        if bool(np.all(per_fold >= 0)):
            return False
    return True


SPEC = {
    "L-TWX05": dict(
        m=0.0471, unit="AUC", proba="L-TWX05",
        X=lambda r: r["decisive"],                     # AUC_A(408) - AUC_A'
        k1=lambda r: [(r["reading"]["auc_Ap_med"], PUB["L-TWX05"]["auc_Ap"], 1e-4),
                      (r["reading"]["auc_A_med"], PUB["L-TWX05"]["auc_A"], 1e-4)],
        signal="AUC_A(408) - AUC_A' > 0.0068 (A four-fold IQR); <= 0.0068 or sign change flips",
        holds=lambda X, recs: X > 0.0068),
    "L-TWX06": dict(
        m=0.18, unit="× (hit@1 multiple)", proba="L-TWX06",
        X=lambda r: r["decisive"],                     # xboard100 hit@1 multiple
        k1=lambda r: [(r["reading"]["hit1_mult"], PUB["L-TWX06"]["hit1_mult"], 0.01)],
        signal="xboard100 inner-val hit@1 multiple < 1.30x; >= 1.30x flips",
        holds=lambda X, recs: X < 1.30),
    "L-TWX07": dict(
        m=0.8, unit="pp (ann %)", proba="L-TWX07",
        X=lambda r: r["decisive"],                     # ΔQ1 hedge-intraday/b-hat vs unhedged
        k1=lambda r: [(r["reading"]["dq1_intraday_bhat"], PUB["L-TWX07"]["dq1_intraday_bhat"], 0.1)],
        signal="flip iff any hedge arm ΔQ1 > 0 and Δmed >= -15.6, or rank-ize Δhold >= 0 in all "
               "4 folds at N=60 or N=100 (seed-median per component)",
        holds=_twx07_holds),
}


# ── driver ───────────────────────────────────────────────────────────────────
PREPARE = {"L-TWX05": twx05_prepare, "L-TWX06": twx06_prepare, "L-TWX07": twx07_prepare}
SEED_FN = {"L-TWX05": twx05_seed, "L-TWX06": twx06_seed, "L-TWX07": twx07_seed}


def parse_seeds(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    assert all(0 <= x <= 19 for x in out), "seeds are capped at 0-19 (K4)"
    return out


def run(lesson: str, arm: str, seeds: list[int], force: bool) -> None:
    todo = [s for s in seeds if force or not os.path.exists(out_path(lesson, arm, s))]
    for s in sorted(set(seeds) - set(todo)):
        print(f"{lesson} {arm} s{s:02d} exists, skipped (--force to redo)", flush=True)
    if not todo:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(S3_SCRATCH, exist_ok=True)
    ch = code_hash()
    t0 = time.time()
    ctx, manifest = PREPARE[lesson](arm)
    prep_s = round(time.time() - t0, 1)
    print(f"{lesson} {arm}: inputs + stacks {prep_s}s", flush=True)
    for s in todo:
        ts = time.time()
        FIT_LOG.clear()
        rec = SEED_FN[lesson](ctx, arm, s)
        fits = list(FIT_LOG)
        rec["fit_seconds"] = [f["s"] for f in fits]
        rec["fit_log"] = fits
        rec["fit_seconds_max"] = max(f["s"] for f in fits)
        rec["seed_wall_s"] = round(time.time() - ts, 1)
        rec["prepare_s"] = prep_s
        rec["seed_semantics"] = "HGB random_state=seed only; numpy rngs as original"
        write_json(rec, out_path(lesson, arm, s), ch, manifest, ts)
        k1s = ""
        if "k1" in rec:
            k1s = f" | K1 {'OK' if rec['k1']['reproduced'] else 'FAIL'}"
        print(f"{lesson} {arm} s{s:02d} decisive {rec['decisive']:+.6f} holds "
              f"{rec['signal']['holds']} | {rec['summary']} | {len(fits)} fits, max "
              f"{rec['fit_seconds_max']:.1f}s, seed {rec['seed_wall_s']:.0f}s{k1s}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--lesson", choices=LESSONS, required=True)
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--seeds", default="0-19")
    r.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run(a.lesson, a.arm, parse_seeds(a.seeds), a.force)


if __name__ == "__main__":
    main()
