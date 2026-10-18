"""TWD-DAT-005 S2 (T1), group bp: L-BP01 / L-BP02 / L-BP03 / L-BP06 under old vs fixed aprime.

Each lesson is re-read through its ORIGINAL script's `main()` (recipe in registry.yaml),
run in-process with the pool swapped from inside this wrapper (K4: nothing under
tools/ or modules/ is edited):

  * `pool_mask` -> `functools.partial(common.pool_mask, fixes=F)`, patched both on the
    script module (recon / g1_chips import it at module level) and on
    `tools.tw_xsec.common` (g0_chips imports it inside main()). A call counter proves
    the patched mask was the one used; F=() is asserted bit-equal to the original call.
  * `load_panels` -> the recipe cache `Datas/tw_strong_move_panels.pkl` loaded once, with
    `ex['px_last']` attached from the exec frame (same source as s1_census.load_inputs);
    the cache's ex lacks px_last and every fix needs it.
  * DB reads are memoised per process (identical frames for every variant) and hashed
    for the manifest: `load_published` (recon), `load_chips` (g0), `chips_panel` (g1).
  * the script's module-level `round` is shadowed by identity so its tsv carries full
    precision (the published tsv is rounded to the print precision; K1 compares to that).

Variants: old=() and s1_census.VARIANTS['aprime'] (full, turnover_raw, floor_raw_prev,
lock_same_track). Seeds/draws are the recipe defaults (R8: rng streams untouched).

    uv run python autoresearch/tw_pool_fix_triage/tools/s2_bp.py --script recon|g0|g1
    uv run python autoresearch/tw_pool_fix_triage/tools/s2_bp.py --assemble
Raw per-run outputs go to ~/.cache/twd_dat005/s2_bp/ (keyed by wrapper sha + fixes);
--assemble writes t0/s2_L-BP0{1,2,3,6}.json.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import functools
import hashlib
import io
import json
import math
import os
import re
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
import tools.tw_strong_move.common as smc  # noqa: E402
from s1_census import VARIANTS, sha256_file  # noqa: E402

CAMPAIGN = "TWD-DAT-005"
CDIR = os.path.join(ROOT, "autoresearch", "tw_pool_fix_triage")
OUT_DIR = os.path.join(CDIR, "t0")
SCRATCH = os.path.expanduser("~/.cache/twd_dat005/s2_bp")
PANEL_CACHE = os.path.join(ROOT, "Datas", "tw_strong_move_panels.pkl")
EXEC_PATH = os.path.join(ROOT, "Datas", "tw_xsec_exec.pkl")
RUNS = {"old": ()} | {k: tuple(v) for k, v in VARIANTS["aprime"].items()}
ORIG_POOL_MASK = common.pool_mask
ORIG_LOAD_PANELS = smc.load_panels

SCRIPTS = {
    "recon": ("tools.tw_board_pool.recon",
              ["--cache", PANEL_CACHE, "--tripwire"]),          # defaults n-top 100, draws 200, seed 0
    "g0": ("tools.tw_board_pool.g0_chips", ["--cache", PANEL_CACHE]),
    "g1": ("tools.tw_board_pool.g1_chips", ["--cache", PANEL_CACHE]),  # draws 200, seed 0
}


def wrapper_hash() -> dict:
    w = sha256_file(os.path.abspath(__file__))
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w}:{head}".encode()).hexdigest(),
            "wrapper_sha256": w, "git_head": head}


def frame_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()


def load_recipe_inputs() -> tuple:
    """(p, ex_cache, ex_px, manifest): the recipe's panel cache; px_last from the exec frame."""
    os.makedirs(SCRATCH, exist_ok=True)
    manifest = {"tw_strong_move_panels.pkl": verify_file(PANEL_CACHE, None),
                "tw_xsec_exec.pkl(px_last)": verify_file(EXEC_PATH, "frozen")}
    p, ex = pd.read_pickle(PANEL_CACHE)
    pxc = os.path.join(SCRATCH, "px_last.pkl")
    key = (manifest["tw_strong_move_panels.pkl"], manifest["tw_xsec_exec.pkl(px_last)"])
    last = None
    if os.path.exists(pxc):
        d = pd.read_pickle(pxc)
        if d["key"] == key:
            last = d["px_last"]
    if last is None:
        exec_df = pd.read_pickle(EXEC_PATH)
        assert "px_last" in exec_df.columns, "exec frame lacks px_last"
        src = exec_df[["d", "sym", "px_last"]]
        del exec_df
        last = common.attach_px_last({}, p, source=src)["px_last"]
        del src
        pd.to_pickle({"key": key, "px_last": last}, pxc)
    ex_px = dict(ex)
    ex_px["px_last"] = last.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    manifest["px_last_nonnull_cells"] = int(ex_px["px_last"].notna().values.sum())
    return p, ex, ex_px, manifest


class Memo:
    """Per-process memo for the DB reads + their content hashes (manifest)."""

    def __init__(self):
        self.store, self.hashes = {}, {}

    def wrap(self, name, fn, copy=False):
        @functools.wraps(fn)
        def inner(*a, **k):
            key = (name,) + tuple(x for x in a if isinstance(x, str))
            if key not in self.store:
                v = fn(*a, **k)
                self.store[key] = v
                h = {"sha": frame_hash(v), "shape": list(v.shape)}
                for c in ("date",):
                    if c in getattr(v, "columns", []):
                        h["range"] = [str(v[c].min().date()), str(v[c].max().date())]
                if isinstance(v, pd.DataFrame) and isinstance(v.index, pd.DatetimeIndex):
                    h["nonnull"] = int(v.notna().values.sum())
                self.hashes["/".join(key)] = h
            v = self.store[key]
            return v.copy() if copy else v
        return inner


class Tee(io.TextIOBase):
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for s in self.s:
            s.write(x)
        return len(x)

    def flush(self):
        for s in self.s:
            s.flush()


def run_script(name: str, P, EX_PX, memo: Memo, fixes: tuple, tsv: str) -> dict:
    import importlib
    modname, argv = SCRIPTS[name]
    mod = importlib.import_module(modname)
    calls = {"n": 0}

    def pm(p, ex, pool_def="legacy", fixes_=None, **kw):
        calls["n"] += 1
        assert pool_def == "aprime", pool_def
        return ORIG_POOL_MASK(p, ex, pool_def, fixes=fixes)

    patches = [(common, "pool_mask", pm), (smc, "load_panels", lambda *a, **k: (P, EX_PX))]
    if hasattr(mod, "pool_mask"):
        patches.append((mod, "pool_mask", pm))
    if hasattr(mod, "load_panels"):
        patches.append((mod, "load_panels", lambda *a, **k: (P, EX_PX)))
    for fn in ("load_published", "load_chips", "chips_panel"):
        if hasattr(mod, fn):
            patches.append((mod, fn, memo.wrap(fn, getattr(mod, fn), copy=(fn == "load_chips"))))
    saved = [(o, a, o.__dict__.get(a, None), a in o.__dict__) for o, a, _ in patches]
    for o, a, v in patches:
        setattr(o, a, v)
    mod.round = lambda x, *a: x            # full precision in the tsv (module global shadows builtin)
    buf = io.StringIO()
    old_argv = sys.argv
    sys.argv = [modname] + argv + ["--out", tsv]
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(Tee(buf, sys.__stdout__)):
            mod.main()
    finally:
        sys.argv = old_argv
        del mod.round
        for o, a, v, had in saved:
            if had:
                setattr(o, a, v)
            else:
                delattr(o, a)
    assert calls["n"] >= 1, f"{name}: patched pool_mask never called"
    return {"fixes": list(fixes), "pool_mask_calls": calls["n"], "runtime_s": time.time() - t0,
            "tsv": pd.read_csv(tsv, sep="\t").to_dict(orient="records"),
            "stdout": buf.getvalue()}


def cmd_script(name: str) -> None:
    os.makedirs(SCRATCH, exist_ok=True)
    t0 = time.time()
    P, EX, EX_PX, manifest = load_recipe_inputs()
    print(f"inputs {P.raw_close.shape} {P.raw_close.index[0].date()}..{P.raw_close.index[-1].date()}"
          f" {time.time() - t0:.0f}s", flush=True)
    # old pool through the wrapper == the original call on the original (cache) ex
    assert ORIG_POOL_MASK(P, EX, "aprime", fixes=common.LEGACY_POOL).equals(
        functools.partial(ORIG_POOL_MASK, fixes=())(P, EX_PX, "aprime")), "old pool != original"
    memo = Memo()
    out = {"script": name, "module": SCRIPTS[name][0], "argv": SCRIPTS[name][1],
           "manifest": manifest, **wrapper_hash(), "runs": {}}
    for v, fx in RUNS.items():
        print(f"\n===== {name} :: {v} fixes={fx} =====", flush=True)
        out["runs"][v] = run_script(name, P, EX_PX, memo, fx,
                                    os.path.join(SCRATCH, f"{name}_{v}.tsv"))
    out["db_reads"] = memo.hashes
    out["runtime_s"] = time.time() - t0
    with open(os.path.join(SCRATCH, f"{name}.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"\n{name} done {out['runtime_s']:.0f}s", flush=True)


# ── assemble ────────────────────────────────────────────────────────────────
BOARDS6 = ["pub_turnover", "pub_gain", "pub_pricediff", "pub_price", "pub_volume", "pub_loss"]


def grade(delta, m, flipped):
    if delta is None:
        return "無法重現"
    if flipped:
        return "翻"
    if m == "號誌":
        return "穩"
    a = abs(delta)
    return "穩" if a < 0.25 * m else ("動搖" if a < m else "翻")


def k1(old, pub, prec):
    tol = prec / 2
    d = old - pub
    return {"reproduced": bool(abs(d) <= tol + 1e-12), "diff": d, "tol": tol}


def bp01(R):
    def get(v):
        return {r["pool"]: r for r in R["runs"][v]["tsv"]}

    def sig(t):
        a = t["aprime"]
        conds = {b: {"null_up": t[b]["null_p95"] > a["null_p95"],
                     "car_down": t[b]["car_med"] < a["car_med"],
                     "gap_shrinks": t[b]["car_med"] - t[b]["null_p95"] < a["car_med"] - a["null_p95"]}
                 for b in BOARDS6}
        return all(all(c.values()) for c in conds.values()), conds
    rd = lambda t: t["pub_volume"]["null_p95"]                               # noqa: E731
    cmp_ = lambda t: t["pub_volume"]["null_p95"] - t["aprime"]["null_p95"]   # noqa: E731
    T = {v: get(v) for v in R["runs"]}
    o = T["old"]
    k = k1(rd(o), 12.3, 0.1)
    ka = k1(o["aprime"]["null_p95"], 10.2, 0.1)
    s_old, c_old = sig(o)
    s_full, c_full = sig(T["full"])
    ok = k["reproduced"] and ka["reproduced"] and s_old
    var = {v: ({"null_p95_pub_volume": rd(T[v]), "null_p95_aprime": T[v]["aprime"]["null_p95"],
                "comparison": cmp_(T[v]),
                "per_pool": {b: {c: T[v][b][c] for c in ("days", "n_day", "car_med", "null_p95")}
                             for b in ["aprime"] + BOARDS6 + ["LEAK_gain_shift0", "pub_union4"]}}
               if v in T else None) for v in RUNS if v != "old"}
    delta = {v: (cmp_(T[v]) - cmp_(o) if ok else None) for v in RUNS if v != "old"}
    # MC-scale probe (report only): pools whose dev_ok day count / null moved per variant
    probe = {v: {b: {"days": [o[b]["days"], T[v][b]["days"]],
                     "n_day": [o[b]["n_day"], T[v][b]["n_day"]],
                     "d_null_p95": T[v][b]["null_p95"] - o[b]["null_p95"]}
                 for b in ["aprime"] + BOARDS6 + ["LEAK_gain_shift0", "pub_union4"]}
             for v in RUNS if v != "old"}
    fl = probe["floor_raw_prev"]
    mc = ", ".join(f"{b} days {x['days'][0]}→{x['days'][1]} n_day {x['n_day'][0]:.2f}→{x['n_day'][1]:.2f} "
                   f"Δnull {x['d_null_p95']:+.2f}" for b, x in fl.items() if abs(x["d_null_p95"]) > 0.05)
    return {
        "mc_probe": probe,
        "reading_def": "null_p95[pub_volume] (recon.py random-k null, k=10, 200 draws, seed 0; median over 4 DEV folds of the "
                       "per-fold p95), comparison = null_p95[pub_volume] − null_p95[aprime]",
        "published": 12.3, "published_comparator": {"null_p95_aprime": 10.2, "comparison": 2.1},
        "print_precision": 0.1,
        "old": {"null_p95_pub_volume": rd(o), "null_p95_aprime": o["aprime"]["null_p95"],
                "comparison": cmp_(o),
                "per_pool": {b: {c: o[b][c] for c in ("days", "n_day", "car_med", "null_p95")}
                             for b in ["aprime"] + BOARDS6 + ["LEAK_gain_shift0", "pub_union4"]}},
        "k1": {**k, "reproduced": bool(ok), "pub_volume": k, "aprime_null": ka,
               "signal_old_matches_published": s_old},
        "variants": var, "delta": delta,
        "signal_old": {"holds": s_old, "conds": c_old},
        "signal_full": {"holds": s_full, "conds": c_full},
        "flipped": bool(s_old and not s_full),
        "_ok": ok, "_dfull": delta["full"],
        "notes_extra": ["R8: rng=default_rng(0) shared across pools in order aprime→pub_turnover→…→pub_volume→pub_loss→"
                        "LEAK_gain_shift0→pub_union4; under a fixed pool every pool's dev_ok day count and pool size "
                        "change, so pub_volume's null draws come from a shifted rng stream: Δ includes Monte Carlo "
                        "resampling, not only the pool effect. The aprime null is drawn first (stream start identical) "
                        "but its pool changes, so it moves too; delta_def subtracts both legs as written.",
                        "MC scale (report only, no extra seeds per K4): floor_raw_prev barely moves any pool, yet "
                        f"null p95 moved for: {mc or 'none'} -- a ±1-day dev_ok change shifts the shared rng stream "
                        "for every later pool, so the null legs' MC component is of order 1 pp/yr (cf. m = 2.1); "
                        "the 穩 grade rests on one draw of that noise. Per-variant pool day counts in mc_probe."],
    }


def g0_val(run, check):
    return next(r["value"] for r in run["tsv"] if r["check"] == check)


def g0_cov(run):
    m = re.search(r"coverage of the aprime pool: ([\d,]+)/([\d,]+) = ", run["stdout"])
    hit, tot = (int(x.replace(",", "")) for x in m.groups())
    yrs = dict(re.findall(r"(\d{4}):(\d\.\d{4})", run["stdout"].split("by year:")[1].split("\n")[0]))
    return hit / tot, {y: float(v) for y, v in yrs.items()}


def bp02(R):
    leg_i = "ic_t1_open(t+1)->close(t+1) intraday"
    leg_p = "ic_t1_pmVWAP(t+1)->pmVWAP(t+2)"
    runs = R["runs"]
    o = g0_val(runs["old"], leg_i)
    k = k1(o, -0.0043, 0.0001)
    sig = lambda r: bool(g0_val(r, leg_i) < 0 and g0_val(r, leg_p) < 0)  # noqa: E731
    s_old, s_full = sig(runs["old"]), sig(runs["full"])
    ok = k["reproduced"] and s_old
    var = {v: {"ic_intraday": g0_val(runs[v], leg_i), "ic_pm": g0_val(runs[v], leg_p),
               "ic_close_close": g0_val(runs[v], "ic_t1_close(t)->close(t+1)"),
               "ic_overnight": g0_val(runs[v], "ic_t1_close(t)->open(t+1) overnight")}
           for v in RUNS}
    delta = {v: (var[v]["ic_intraday"] - o if ok else None) for v in RUNS if v != "old"}
    return {
        "reading_def": "mean daily Spearman IC of foreign_net(t)/median20(volume) vs open(t+1)→close(t+1), on aprime&~ETF "
                       "cells (g0_chips.py §4); threshold 0",
        "published": -0.0043, "published_full_precision": -0.004256492605349221, "print_precision": 0.0001,
        "old": var["old"], "k1": {**k, "reproduced": bool(ok), "old_vs_full_precision_tsv":
                                  o - (-0.004256492605349221)},
        "variants": {v: var[v] for v in RUNS if v != "old"}, "delta": delta,
        "signal_old": s_old, "signal_full": s_full, "flipped": bool(s_old and not s_full),
        "_ok": ok, "_dfull": delta["full"], "notes_extra": [],
    }


def bp03(R):
    runs = R["runs"]
    o = g0_val(runs["old"], "coverage_aprime_min_year")
    k = k1(o, 0.9872, 0.0001)

    def full_of(r):
        cov, yrs = g0_cov(r)
        return {"min_year": g0_val(r, "coverage_aprime_min_year"), "all_period": cov, "by_year": yrs}
    var = {v: full_of(runs[v]) for v in RUNS}
    sig = lambda x: bool(x["all_period"] >= 0.95 and x["min_year"] >= 0.95)  # noqa: E731
    s_old, s_full = sig(var["old"]), sig(var["full"])
    ok = k["reproduced"] and s_old
    delta = {v: (var[v]["min_year"] - o if ok else None) for v in RUNS if v != "old"}
    return {
        "reading_def": "min over calendar years of aprime&~ETF chips coverage (g0_chips.py §2, G0 gate value) vs 0.95",
        "published": 0.9872, "published_full_precision": 0.9871514315669484, "print_precision": 0.0001,
        "old": var["old"], "k1": {**k, "reproduced": bool(ok),
                                  "old_vs_full_precision_tsv": o - 0.9871514315669484,
                                  "aux_all_period_published": 0.9950},
        "variants": {v: var[v] for v in RUNS if v != "old"}, "delta": delta,
        "signal_old": s_old, "signal_full": s_full, "flipped": bool(s_old and not s_full),
        "_ok": ok, "_dfull": delta["full"], "notes_extra": [],
    }


def bp06(R):
    runs = R["runs"]
    get = lambda v: {r["arm"]: r for r in runs[v]["tsv"]}  # noqa: E731
    T = {v: get(v) for v in RUNS}
    cmp_ = lambda t: t["mom20"]["med"] - t["mom20_x_foreign"]["med"]  # noqa: E731
    o = T["old"]
    km = k1(o["mom20"]["med"], 34.4, 0.1)
    kx = k1(o["mom20_x_foreign"]["med"], 16.6, 0.1)
    kf = k1(o["foreign"]["med"], 10.0, 0.1)
    sig = lambda t: bool(t["mom20"]["med"] > t["mom20_x_foreign"]["med"]  # noqa: E731
                         and t["mom20"]["med"] > t["foreign"]["med"])
    s_old, s_full = sig(o), sig(T["full"])
    ok = km["reproduced"] and kx["reproduced"] and s_old
    var = {v: {"med": {a: T[v][a]["med"] for a in T[v]}, "q1": {a: T[v][a]["q1"] for a in T[v]},
               "folds": {a: T[v][a]["folds"] for a in T[v]}, "comparison": cmp_(T[v]),
               "random_p95": T[v]["mom20"]["random_p95"]} for v in RUNS}
    delta = {v: (cmp_(T[v]) - cmp_(o) if ok else None) for v in RUNS if v != "old"}
    return {
        "reading_def": "fold-median (4 DEV folds) %/yr net of mom20 minus mom20_x_foreign (g1_chips.py, k=10, H=20, "
                       "58.5 bps, sticky+slippage); Δ = (mom20_new − mxf_new) − (mom20_old − mxf_old)",
        "published": 34.4, "published_comparator": {"mom20_x_foreign": 16.6, "foreign": 10.0, "comparison": 17.8},
        "print_precision": 0.1,
        "old": var["old"], "k1": {**km, "reproduced": bool(ok), "mom20": km, "mom20_x_foreign": kx,
                                  "foreign_aux": kf},
        "variants": {v: var[v] for v in RUNS if v != "old"}, "delta": delta,
        "signal_old": s_old, "signal_full": s_full, "flipped": bool(s_old and not s_full),
        "_ok": ok, "_dfull": delta["full"],
        "notes_extra": ["Three arm medians are deterministic (fold_stats boot=False; rng only feeds roll/random nulls, "
                        "not the compared medians)."],
    }


LESSONS = {"L-BP01": ("recon", bp01), "L-BP02": ("g0", bp02), "L-BP03": ("g0", bp03), "L-BP06": ("g1", bp06)}


def cmd_assemble() -> None:
    import yaml
    reg = {e["lesson"]: e for e in yaml.safe_load(open(os.path.join(CDIR, "registry.yaml")))["lessons"]}
    wh = wrapper_hash()
    pv = open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip()
    raw = {}
    for s in ("recon", "g0", "g1"):
        with open(os.path.join(SCRATCH, f"{s}.json")) as fh:
            raw[s] = json.load(fh)
        assert raw[s]["wrapper_sha256"] == wh["wrapper_sha256"], f"{s}: stale run (wrapper changed)"
        for v, fx in RUNS.items():
            assert tuple(raw[s]["runs"][v]["fixes"]) == fx, f"{s}/{v}: fixes mismatch"
    for les, (s, fn) in LESSONS.items():
        e = reg[les]
        R = raw[s]
        r = fn(R)
        m = e["m"]
        flipped = r.pop("flipped")
        ok, dfull = r.pop("_ok"), r.pop("_dfull")
        g = grade(dfull if ok else None, m, flipped)
        notes = r.pop("notes_extra") + [
            "Run through the recipe's original main() in-process; pool injected via functools.partial(common.pool_mask, "
            "fixes=F) on the script module and tools.tw_xsec.common (call count recorded); F=() asserted bit-equal to "
            "the original pool_mask(p, ex, 'aprime'); & ~ETF is the script's own.",
            "Inputs: recipe panel cache Datas/tw_strong_move_panels.pkl (not s1_census.load_inputs' DB rebuild) so K1 "
            "follows the original path; ex['px_last'] attached from tw_xsec_exec.pkl (s1 pattern). DB tables read live "
            "(no pin exists); content hashes in data_manifest_hash.",
            "Script-level round() shadowed by identity so tsv values are full precision; K1 compares to the printed value.",
            "Singles reported only, not graded (design §7.6).",
        ]
        rec = {"campaign_id": CAMPAIGN, "stage": "S2", "lesson": les, "tier": e["tier"],
               "pool_def": e["pool_def"], **{k: v for k, v in r.items()},
               "m": m, "m_unit": e["m_unit"], "signal_def": e["signal"], "delta_def": e["delta_def"],
               "grade": g, "flipped": flipped, "k2": None,
               "notes": notes + ["K2: no 0050 leg in this reading → k2 null."],
               "recipe": {"script": e["recipe"]["script"], "cli": e["recipe"]["cli"],
                          "wrapper_argv": R["argv"], "pool_mask_calls": {v: R["runs"][v]["pool_mask_calls"]
                                                                        for v in RUNS}},
               **wh, "data_manifest_hash": {**R["manifest"], "db": R["db_reads"]},
               "platform_version": pv, "runtime_s": R["runtime_s"],
               "runtime_s_per_variant": {v: R["runs"][v]["runtime_s"] for v in RUNS},
               "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        rec["delta"] = r["delta"]
        with open(os.path.join(OUT_DIR, f"s2_{les}.json"), "w") as fh:
            json.dump(rec, fh, indent=1, ensure_ascii=False, default=lambda x: None if (
                isinstance(x, float) and math.isnan(x)) else str(x))
        d = r["delta"]
        f = lambda x: "—" if x is None else f"{x:+.4g}"  # noqa: E731
        print(f"{les} | pub {r['published']} | k1 {r['k1']['reproduced']} diff {r['k1']['diff']:+.4g} | "
              f"Δfull {f(d['full'])} | turn {f(d['turnover_raw'])} floor {f(d['floor_raw_prev'])} "
              f"lock {f(d['lock_same_track'])} | m {m} | flipped {flipped} | {g}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", choices=list(SCRIPTS))
    ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.script:
        cmd_script(a.script)
    if a.assemble:
        cmd_assemble()


if __name__ == "__main__":
    main()
