"""TWD-DAT-005 S2 (T1, zero-parameter) -- group `xsec`: L-TWX01, L-TWX02, L-TWX03, L-TWX04.

Runs each lesson's ORIGINAL code path with only the pool swapped (design.md §0 S2, §7.5-§7.6):

  L-TWX01  tools/tw_xsec/g0_census.py::section_a  turnover@c(t-1) x W (and V) base, N=100
  L-TWX04  tools/tw_xsec/g0_census.py::section_e  [proxy fidelity] per-day rank corr median
  L-TWX02  tools/tw_xsec/g1_baselines.py::universe/rule_series/stats  chg x V rank#1 net@58.5
  L-TWX03  no generating script (registry R7) -> one time-boxed reconstruction probe, K1 graded

Pool injection (K4: nothing under tools/ or modules/ is edited):
  * g0 sections call `p.hygiene_mask()` (legacy hygiene). The wrapper computes the pool with
    `s1_census.hygiene_pool(p, ex, F)` and binds it onto a copy of the Panels INSTANCE, then calls
    the original section function, whose `summarize_daily` is wrapped only to record full precision.
  * g1 imports `pool_mask` by name; the wrapper rebinds `g1_baselines.pool_mask` to
    `functools.partial(common.pool_mask, fixes=F)`.
  Old pools are asserted bit-equal to the original functions' pools.

G0 sample (s1_census §6.1): the published G0 numbers are the 408-symbol sample ending 2026-08-27.
Rebuilt here from (a) `Datas/tw_xsec_exec_20260904_studyA.pkl` (research-datas share, sha 8bff4730..,
the Study A(408) exec cache named by study_a_prime.md:380) and (b) tw_daily with end=2026-08-27 read
through the norm_symbol of report commit 7191bf7 (`.TW` stripped before `.TWO`, so OTC names fail
to align -- the bug f33da26 fixed, which is what made the universe 408), minus the 1min
backfill batch-1 symbols (generated 2026-09-01, after G0; 22 TSE names -> 430 - 22 = 408). px_last for the fixes is
taken from the same studyA frame via `attach_px_last`.

    uv run python autoresearch/tw_pool_fix_triage/tools/s2_xsec.py --part g0   # L-TWX01/03/04
    uv run python autoresearch/tw_pool_fix_triage/tools/s2_xsec.py --part g1   # L-TWX02
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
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
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from modules.input_pin import verify_file  # noqa: E402
import tools.tw_xsec.common as common  # noqa: E402
import tools.tw_xsec.g0_census as g0  # noqa: E402
import s1_census as s1  # noqa: E402

CAMPAIGN = "TWD-DAT-005"
CDIR = s1.CDIR
OUT_DIR = s1.OUT_DIR
STUDYA_PKL = "/mnt/research-datas/Datas/tw_xsec_exec_20260904_studyA.pkl"
STUDYA_SHA = "8bff4730657272170e35a2d826badbd441a2ea8577e8d47775102152ef35d051"  # MANIFEST.yaml
# 1min backfill batch 1 (generated 2026-09-01, i.e. AFTER the G0 run of 2026-08-31): its 22 TSE
# names are in the studyA cache but were not in tw_min when G0 ran -> dropped to recover 408.
BATCH1_JSON = "/mnt/research-datas/Datas/tw_xsec_backfill_symbols_batch1.json"
BATCH1_SHA = "972bbd8c6790575315402c8f176d7b3e2f4fde971536acdb4afe652e35bb6a47"
G0_DAILY_END = "2026-08-27"     # g0_census.md:9 tw_daily coverage at G0 run time (2026-08-31)
G0_START = "2015-01-01"         # g0_census.py --start default
N_TOP = 100
EX_COLS = ("vw30", "vw15", "vwpc", "ppc_a")   # what sections A/E read (to_panels needs p1300..)
FIX_SETS = {"legacy": s1.VARIANTS["legacy"]}  # hygiene: no lock term
K1_DRIFT = (" K1 diagnosis (G0 sample): days 1852 / symbols 408 / section-E rows 180,007 all equal "
            "the report, but every section-A cell sits 0.01-0.05 bps off the published table "
            "(e.g. turnover U 8.86 vs 8.91, V 34.17 vs 34.21, W -25.46 vs -25.45, X 9.23 vs 9.28; "
            "t-stats equal to print precision) -- systematic input drift, not a recipe difference: "
            "tw_daily (2015..2026-08-27) now has 1,470 symbols / 3,258,340 rows vs 1,443 / "
            "3,204,608 at G0, ingested_at is NULL so the G0-time state cannot be selected, and the "
            "G0-time exec cache (built 2026-08-31) no longer exists; the studyA cache is a later "
            "rebuild (to 2026-09-03, after 1min backfill batch 1).")


def norm_symbol_7191bf7(s) -> str:
    """norm_symbol as of report commit 7191bf7 (pre-f33da26): '.TW' stripped before '.TWO'."""
    return str(s).upper().replace(".TW", "").replace(".TWO", "")


def wrapper_hash() -> dict:
    w = s1.sha256_file(os.path.abspath(__file__))
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w}:{head}".encode()).hexdigest(),
            "wrapper_sha256": w, "git_head": head}


def registry() -> dict:
    return {e["lesson"]: e for e in
            yaml.safe_load(open(os.path.join(CDIR, "registry.yaml")))["lessons"]}


def with_pool(p: common.Panels, ok: pd.DataFrame) -> common.Panels:
    """Copy of `p` whose `hygiene_mask()` returns `ok` (instance-level bind; class untouched)."""
    q = dataclasses.replace(p)
    q.hygiene_mask = lambda *a, **k: ok  # noqa: E731
    return q


@contextlib.contextmanager
def record_summaries():
    """Wrap g0.summarize_daily to keep full-precision results (original fn still computes)."""
    rec, orig = [], g0.summarize_daily

    def spy(x, *a, **k):
        s = orig(x, *a, **k)
        rec.append(s)
        return s
    g0.summarize_daily = spy
    try:
        yield rec
    finally:
        g0.summarize_daily = orig


def run_section(fn, *args) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue()


# ── G0 sample (408, end 2026-08-27) ───────────────────────────────────────
def load_g0() -> tuple:
    manifest = {"tw_xsec_exec_20260904_studyA.pkl": verify_file(STUDYA_PKL, STUDYA_SHA)}
    orig_norm = common.norm_symbol
    common.norm_symbol = norm_symbol_7191bf7
    try:
        p = common.load_daily_panels(G0_START, engine=common.get_engine(), end=G0_DAILY_END)
    finally:
        common.norm_symbol = orig_norm
    manifest[f"tw_daily.bars[{G0_START}..{G0_DAILY_END}]"] = p.meta["content_sha256"]
    manifest["tw_xsec_backfill_symbols_batch1.json"] = verify_file(BATCH1_JSON, BATCH1_SHA)
    batch1 = {x["symbol"] for x in json.load(open(BATCH1_JSON))["symbols"]}
    exec_df = pd.read_pickle(STUDYA_PKL)
    exec_df = exec_df[~exec_df["sym"].isin(batch1)]
    ex = {c: exec_df.pivot_table(index="d", columns="sym", values=c) for c in EX_COLS}
    p_daily = p
    p, ex = g0.align(p, ex)
    ex = common.attach_px_last(ex, p, source=exec_df)
    del exec_df
    return p, ex, manifest, p_daily


def g0_readings(p, ex, ok) -> dict:
    """Original section_a / section_e on pool `ok`; returns full-precision readings."""
    q = with_pool(p, ok)
    with record_summaries() as rec:
        out_a = run_section(g0.section_a, q, ex, N_TOP)
    # section_a summarize order: turnover board {U, V, W, X}, chg board {U,V,W,X}, chg@13 {V,X}
    conv = [c for c in g0.conventions(ex)]
    tv = {conv[i][:1]: rec[i] for i in range(4)}
    W, V = tv["W"], tv["V"]
    # cross-check vs printed line (7.2f) of the original function
    line_w = [ln for ln in out_a.splitlines() if ln.strip().startswith("W ")][0]
    assert f"base={W['mean_bps']:7.2f}" in line_w, (line_w, W["mean_bps"])
    out_e = run_section(g0.section_e, q, ex, N_TOP)
    # section_e [proxy fidelity] verbatim (g0_census.py:153-157), kept at full precision
    okv = ok & ex["vwpc"].notna() & ex["vw15"].notna()
    mem = common.top_n_members(common.board_turnover_prev(p), okv, N_TOP, "pm")
    Y = (ex["vw15"].shift(-1) / ex["vwpc"] - 1.0).where(mem)
    Yp = (p.adj_open.shift(-1) / p.adj_close - 1.0).where(mem)
    keep = Y.notna().sum(axis=1).ge(20)
    Y, Yp = Y[keep], Yp[keep]
    both = Y.stack().to_frame("y").join(Yp.stack().rename("yp"), how="inner").dropna()
    rk = both.groupby(level=0).apply(lambda g: g.y.corr(g.yp, method="spearman"))
    pf = [ln for ln in out_e.splitlines() if "[proxy fidelity]" in ln][0]
    assert f"median={rk.median():.3f}" in pf, (pf, rk.median())
    samp = [ln for ln in out_e.splitlines() if "sample:" in ln][0].strip()
    return {
        "L-TWX01": {"W_mean_bps": W["mean_bps"], "W_t": W["t"], "W_days": W["days"],
                    "V_mean_bps": V["mean_bps"], "V_t": V["t"], "V_days": V["days"],
                    "printed_W": line_w.strip()},
        "L-TWX04": {"rank_corr_median": float(rk.median()), "p10": float(rk.quantile(.1)),
                    "pearson": float(both.y.corr(both.yp)), "n": int(len(both)),
                    "mean_bias_bps": float((both.y - both.yp).mean() * 1e4),
                    "printed": pf.strip(), "sample": samp},
    }


def twx03_probe(p) -> dict:
    """Time-boxed reconstruction of G0 §4.2 (no script exists, R7). Daily track only.
    Candidate recipe: chg@c(t-1)? / chg@c(t) board top-100 in hygiene_mask, GAP=adj c(t)->o(t+1),
    OO=adj o(t+1)->o(t+2). Graded only if n (20.6萬) AND P(>0)/mean/median all match."""
    tgt = {"n_10k": 20.6, "OO_P>0": 43.7, "OO_mean": -2.70, "OO_median": -22.81,
           "GAP_P>0": 56.6, "GAP_mean": 32.89, "GAP_median": 26.63}
    ok = p.hygiene_mask(fixes=common.LEGACY_POOL)
    GAP = p.adj_open.shift(-1) / p.adj_close - 1.0
    OO = p.adj_open.shift(-2) / p.adj_open.shift(-1) - 1.0
    cands = {}
    for bname, sig in (("chg_close_t", p.raw_return), ("chg_close_t-1", common.board_change_prev(p))):
        for lock in (False, True):
            m = ok & (~common.locked_limit_up(p) if lock else True)
            rk = sig.where(m).rank(axis=1, ascending=False, method="first")
            mem = rk.le(N_TOP)
            r = {}
            for tag, R in (("GAP", GAP), ("OO", OO)):
                v = R.where(mem).stack().dropna()
                r[f"{tag}_n"] = int(len(v))
                r[f"{tag}_P>0"] = round(100 * float((v > 0).mean()), 2)
                r[f"{tag}_mean"] = round(float(v.mean() * 1e4), 2)
                r[f"{tag}_median"] = round(float(v.median() * 1e4), 2)
                r[f"{tag}_skew"] = round(float(v.skew()), 2)
            cands[f"{bname}|lockdrop={lock}"] = r
    hit = {k: v for k, v in cands.items()
           if abs(v["OO_n"] / 1e4 - tgt["n_10k"]) <= 0.05 and abs(v["OO_P>0"] - 43.7) <= 0.05
           and abs(v["OO_mean"] - tgt["OO_mean"]) <= 0.005
           and abs(v["OO_median"] - tgt["OO_median"]) <= 0.005}
    return {"targets": tgt, "candidates": cands, "matches": sorted(hit)}


# ── G1 (L-TWX02) ───────────────────────────────────────────────────────────
def g1_reading(p, ex, fixes) -> dict:
    import tools.tw_xsec.g1_baselines as g1
    orig = g1.pool_mask
    g1.pool_mask = common.pin_kw(common.pool_mask, fixes=tuple(fixes))
    try:
        Y, rk = g1.universe(p, ex, g1.boards(p)["chg"], "V", N_TOP, pool_def="aprime")
        g = g1.rule_series(Y, rk, 1, N_TOP)
        s = g1.stats(g, g1.PRIMARY_COST_BPS)
        fl = g1.flags(p, ex)
        rk_ok = rk.where(g1.sel(rk, None, N_TOP)).where(~fl["unbuyable"])
        sb = g1.stats(g1.basket(Y, g1.sel(rk_ok, 1, N_TOP)), g1.PRIMARY_COST_BPS)
        pick = g1.sel(rk, 1, N_TOP)
        unb = float(100 * (pick & fl["unbuyable"]).sum().sum() / pick.sum().sum())
    finally:
        g1.pool_mask = orig
    return {"net_bps": s["net_bps"], "gross_bps": s["gross_bps"], "t": s["t"],
            "days": s["days"], "keep_days": int(len(Y)), "buyable_only_net_bps": sb["net_bps"],
            "unbuyable_pct": unb}


def rec_dir_note(res: dict) -> bool:
    d = res["full"]["net_bps"] - res["old"]["net_bps"]
    return bool(abs(d) >= 2.28 and res["full"]["net_bps"] <= 0 and d < 0)


# ── grading ────────────────────────────────────────────────────────────────
def grade(delta: float, m: float, flipped: bool) -> str:
    if flipped or abs(delta) >= m:
        return "翻"
    return "穩" if abs(delta) < 0.25 * m else "動搖"


def write(lesson: str, rec: dict) -> None:
    path = os.path.join(OUT_DIR, f"s2_{lesson}.json")
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False, default=str)
    print(f"wrote {path}: grade={rec['grade']} old={rec['old']} delta_full="
          f"{(rec['delta'] or {}).get('full')}", flush=True)


def base_rec(e: dict, reading_def: str, pool_def: str) -> dict:
    return {"campaign_id": CAMPAIGN, "stage": "S2", "lesson": e["lesson"], "tier": "T1",
            "pool_def": pool_def, "reading_def": reading_def,
            "published": e["reading"]["value"], "print_precision": e["reading"]["print_precision"],
            "m": e["m"], "m_unit": e["m_unit"], "signal_def": e["signal"]}


def finish(rec, old, variants, signal_fn, prov, k1_extra=None, notes=""):
    pub, pp = rec["published"], rec["print_precision"]
    tol = pp / 2
    diff = old - pub
    rep = abs(diff) <= tol + 1e-12
    rec.update({"old": old, "k1": {"reproduced": bool(rep), "diff": diff, "tol": tol,
                                   **(k1_extra or {})}})
    rec["variants"] = variants
    s_old = signal_fn("old")
    rec["signal_old"] = s_old
    if rep:
        rec["delta"] = {k: (v - old if v is not None else None) for k, v in variants.items()}
        s_full = signal_fn("full")
        rec["signal_full"] = s_full
        rec["flipped"] = bool(s_full != s_old)
        rec["grade"] = grade(rec["delta"]["full"], rec["m"], rec["flipped"])
    else:
        rec.update({"delta": None, "signal_full": signal_fn("full"), "flipped": None,
                    "grade": "無法重現"})
    rec["k2"] = None
    rec["notes"] = notes
    rec.update(prov)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("g0", "g1"), required=True)
    a = ap.parse_args()
    t0 = time.time()
    R = registry()
    pv = open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip()
    stamp = lambda: dt.datetime.now(dt.timezone.utc).isoformat()  # noqa: E731

    if a.part == "g0":
        p, ex, manifest, p_daily = load_g0()
        shape = [len(p.raw_close), p.raw_close.shape[1],
                 str(p.raw_close.index.min().date()), str(p.raw_close.index.max().date())]
        print(f"g0 sample {shape} {time.time() - t0:.0f}s", flush=True)
        pools = {"old": s1.hygiene_pool(p, ex, ())}
        assert pools["old"].equals(common.Panels.hygiene_mask(p, fixes=common.LEGACY_POOL)), "old pool != hygiene_mask()"
        for v, fx in FIX_SETS["legacy"].items():
            pools[v] = s1.hygiene_pool(p, ex, fx)
        res = {k: g0_readings(p, ex, ok) for k, ok in pools.items()}
        print(f"g0 readings {time.time() - t0:.0f}s", flush=True)
        probe = twx03_probe(p_daily)
        del p_daily
        print("TWX03 probe", json.dumps(probe["candidates"], ensure_ascii=False), flush=True)
        prov = {**wrapper_hash(), "data_manifest_hash": manifest, "platform_version": pv,
                "runtime_s": round(time.time() - t0, 1), "generated_at": stamp()}
        k1x = {"sample": shape, "sample_published": "1852 days 2019-01-29..2026-08-26, 408 symbols"}
        varkeys = ("full", "turnover_raw", "floor_raw_prev")

        # L-TWX01
        e = R["L-TWX01"]
        rec = base_rec(e, "g0_census.section_a: turnover@close(t-1) top-100 (hygiene ∩ vw30/vw15/vwpc) "
                       "EW, W convention (buy 09:01-30, sell 13:00-25 same day) gross mean bps/day",
                       "legacy (hygiene_mask inline, g0_census.py:55)")
        sig = lambda k: bool(res[k]["L-TWX01"]["W_mean_bps"] < 0  # noqa: E731
                             and res[k]["L-TWX01"]["V_mean_bps"] > 0)
        rec = finish(rec, res["old"]["L-TWX01"]["W_mean_bps"],
                     {**{v: res[v]["L-TWX01"]["W_mean_bps"] for v in varkeys},
                      "lock_same_track": None},
                     sig, prov, k1x,
                     notes="lock_same_track n/a (hygiene pool has no lock term). signal value = "
                           "(W<0 and V>0). aux V-leg per pool: "
                           + json.dumps({k: round(res[k]["L-TWX01"]["V_mean_bps"], 4)
                                         for k in res}) +
                           ". G0 sample rebuilt: studyA exec (8bff4730) + tw_daily end 2026-08-27 + "
                           "7191bf7 norm_symbol; px_last from the studyA frame." + K1_DRIFT)
        if not rec["k1"]["reproduced"]:
            rec["notes"] += (" K1 fails by |diff| just above tol; variants are recorded for "
                             "information only -- no Δ, no grade (brief §2).")
        rec["readings_detail"] = {k: res[k]["L-TWX01"] for k in res}
        write("L-TWX01", rec)

        # L-TWX04
        e = R["L-TWX04"]
        rec = base_rec(e, "g0_census.section_e [proxy fidelity]: median over days of Spearman("
                       "V label, adj_open(t+1)/adj_close(t)-1) on turnover@c(t-1) top-100 "
                       "(hygiene ∩ vwpc/vw15), days with >=20 names",
                       "legacy (hygiene_mask inline without vw30, g0_census.py:121)")
        sig = lambda k: bool(res[k]["L-TWX04"]["rank_corr_median"] <= 2 / 3)  # noqa: E731
        rec = finish(rec, res["old"]["L-TWX04"]["rank_corr_median"],
                     {**{v: res[v]["L-TWX04"]["rank_corr_median"] for v in varkeys},
                      "lock_same_track": None},
                     sig, prov, k1x,
                     notes="lock_same_track n/a. signal value = (median <= 2/3). Same G0 sample "
                           "rebuild as L-TWX01 (sample rows 180,007 = published exactly; pearson "
                           "0.786 and p10 0.493 match; mean_bias +3.67 vs published +3.68)."
                           + K1_DRIFT)
        rec["readings_detail"] = {k: res[k]["L-TWX04"] for k in res}
        write("L-TWX04", rec)

        # L-TWX03
        e = R["L-TWX03"]
        rec = base_rec(e, "G0 §4.2 pooled gainer-board OO (o->o) P(>0) %, 2015-2026 -- no "
                       "generating script (R7)", "hygiene-only (presumed; unverified)")
        rec.update({"old": None, "k1": {"reproduced": False, "diff": None,
                                        "tol": e["reading"]["print_precision"] / 2,
                                        "probe": probe},
                    "variants": {"full": None, "turnover_raw": None, "floor_raw_prev": None,
                                 "lock_same_track": None},
                    "delta": None, "signal_old": None, "signal_full": None, "flipped": None,
                    "grade": "無法重現", "k2": None})
        if probe["matches"]:
            rec["notes"] = ("probe matched candidate(s) " + ", ".join(probe["matches"])
                            + " -- recipe is a reconstruction, not the original code path; "
                              "per R7 still graded 無法重現 (no Δ).")
        else:
            rec["notes"] = ("R7: no generating script (g0_census.py::section_d computes a different "
                            "reading). Time-boxed probe of 4 plausible daily-track recipes did "
                            "not reproduce n/P(>0)/mean/median to print precision; no Δ.")
        rec.update(prov)
        write("L-TWX03", rec)

    else:
        p, ex, manifest = s1.load_inputs()
        shape = [len(p.raw_close), p.raw_close.shape[1],
                 str(p.raw_close.index.min().date()), str(p.raw_close.index.max().date())]
        print(f"g1 inputs {shape} {time.time() - t0:.0f}s", flush=True)
        old_pool = functools.partial(common.pool_mask, fixes=())(p, ex, "aprime")
        assert old_pool.equals(common.pool_mask(p, ex, "aprime", fixes=common.LEGACY_POOL)), "old pool != pool_mask(aprime)"
        res = {"old": g1_reading(p, ex, ())}
        for v, fx in s1.VARIANTS["aprime"].items():
            res[v] = g1_reading(p, ex, fx)
            print(v, res[v], flush=True)
        print("old", res["old"], flush=True)
        prov = {**wrapper_hash(), "data_manifest_hash": manifest, "platform_version": pv,
                "runtime_s": round(time.time() - t0, 1), "generated_at": stamp()}
        e = R["L-TWX02"]
        rec = base_rec(e, "g1_baselines section_a: chg@close(t-1) x V, rank#1, as-quoted, net "
                       "bps/day @58.5 (stats(rule_series(universe(..., 'aprime'), k=1)))",
                       "aprime (g1_baselines.py:82 pool_mask)")
        sig = lambda k: bool(res[k]["net_bps"] <= 0)  # noqa: E731
        rec = finish(rec, res["old"]["net_bps"],
                     {v: res[v]["net_bps"] for v in s1.VARIANTS["aprime"]},
                     sig, prov, {"sample": shape,
                                 "sample_published": "1857 days x 1189, 2019-01-02..2026-09-03"},
                     notes="signal value = (net <= 0). Inputs = s1_census.load_inputs "
                           "(tw_daily end 2026-09-04 pinned, exec 9b6f5b19). aux per pool: "
                           "buyable-only net / unbuyable % / keep days in readings_detail. "
                           "universe() keep (>=20 pool names) recomputed per pool, as the "
                           "original does." + (
                               " Grade is by magnitude only (|Δ| >= m): the signal does not "
                               "flip -- full moves rank#1 net further BELOW zero, i.e. in the "
                               "direction that strengthens the claim; S4 should say so."
                               if rec_dir_note(res) else ""))
        rec["readings_detail"] = res
        write("L-TWX02", rec)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
