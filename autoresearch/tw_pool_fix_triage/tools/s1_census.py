"""TWD-DAT-005 S1: pool-membership / selection-membership displacement + K3 (design.md §7.3-§7.5).

Zero readings: nothing here recomputes a lesson's number under the corrected pool.
It only measures how much the pool (and, for small-k carriers, the daily pick set)
moves when `pool_mask(fixes=)` switches from `()` to `POOL_FIXES` / single fixes.

Outputs (T0):
  t0/s1_k3_lockflags.json   K3: aprime 2019 locked_at_1300 flags, old vs lock_same_track
  t0/s1_pool_change.json    §7.3: global aprime/legacy per year + per-lesson surfaces
  t0/s1_select_change.json  §7.4: small-k carriers, (day, pick) sym-diff / old picks, R

Method = `hh775_pool_fix_displacement/tools/e1_aprime_displacement.py::change`.
Inputs pinned exactly like HH-790: tw_daily end=2026-09-04 with content sha,
`tw_xsec_exec.pkl` 9b6f5b19.., px_last from the exec frame. Shared code defaults are
untouched (K4): every corrected mask is built here via `pool_mask(..., fixes=)`.

    uv run python autoresearch/tw_pool_fix_triage/tools/s1_census.py [--only k3|pool|select]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.input_pin import verify_file  # noqa: E402
import tools.tw_xsec.common as common  # noqa: E402
from tools.tw_xsec.build_exec import to_panels  # noqa: E402
from tools.tw_xsec.folds import FROZEN_START, dev_index, folds  # noqa: E402
from tools.tw_xsec.g0_census import align  # noqa: E402

CAMPAIGN = "TWD-DAT-005"
CDIR = os.path.join(ROOT, "autoresearch", "tw_pool_fix_triage")
OUT_DIR = os.path.join(CDIR, "t0")
SCRATCH = os.path.expanduser("~/.cache/twd_dat005")
START = "2015-01-01"
END = "2026-09-04"
TW_DAILY_SHA = "a1248da703ad1854fe16eb26be890e20b38b38623b8ff90c391bddc501f21581"  # HH-790 E1
FROZEN_END = "2026-08-31"
DEV_START = "2019-01-29"
VARIANTS = {
    "aprime": {"full": tuple(common.POOL_FIXES), "turnover_raw": ("turnover_raw",),
               "floor_raw_prev": ("floor_raw_prev",), "lock_same_track": ("lock_same_track",)},
    "legacy": {"full": ("turnover_raw", "floor_raw_prev"), "turnover_raw": ("turnover_raw",),
               "floor_raw_prev": ("floor_raw_prev",)},
}
# hygiene-only (common.hygiene_mask) and g3's inline am_pool: no lock term (registry R2/R7)
VARIANTS["hygiene"] = VARIANTS["legacy"]
VARIANTS["am_pool"] = VARIANTS["legacy"]


def hygiene_pool(p, ex, fixes=()) -> pd.DataFrame:
    """`Panels.hygiene_mask` with the same px_last re-sourcing `pool_mask(fixes=)` does."""
    px = common.px_last_aligned(p, ex) if fixes else None
    return p.hygiene_mask(px_turn=px if "turnover_raw" in fixes else None,
                          px_floor=px.shift(1) if "floor_raw_prev" in fixes else None)


def am_pool(p, ex, fixes=()) -> pd.DataFrame:
    """`tools/tw_strong_move/g3_intraday_census.py::am_pool` rebuilt with fixes threaded in.
    fixes=() is that function verbatim (asserted bit-equal in `masks`)."""
    from tools.tw_strong_move.g3_intraday_census import LIMIT_UP, am_move
    px = common.px_last_aligned(p, ex) if fixes else None
    turn = p.volume * px if "turnover_raw" in fixes else p.turnover
    floor = px.shift(1) if "floor_raw_prev" in fixes else p.raw_close
    liq = turn.rolling(common.LIQ_WINDOW).median()
    hyg = (p.volume.gt(0) & floor.ge(common.MIN_PRICE) & liq.ge(common.MIN_LIQ_TWD))
    return (hyg & ex["vw30"].notna() & ex["vwpc"].notna() & ex["pmid_a"].notna()
            & common.bar_complete_mask(ex) & am_move(ex).lt(LIMIT_UP))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def code_hash() -> dict:
    w = sha256_file(os.path.abspath(__file__))
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w}:{head}".encode()).hexdigest(),
            "wrapper_sha256": w, "git_head": head}


def load_inputs() -> tuple:
    """(p, ex, manifest), pinned. Cached to SCRATCH (the DB read is the slow part)."""
    os.makedirs(SCRATCH, exist_ok=True)
    cache = os.path.join(SCRATCH, "inputs.pkl")
    exec_path = os.path.join(ROOT, "Datas", "tw_xsec_exec.pkl")
    manifest = {"tw_xsec_exec.pkl": verify_file(exec_path, "frozen")}
    if os.path.exists(cache):
        d = pd.read_pickle(cache)
        if d["manifest"]["tw_xsec_exec.pkl"] == manifest["tw_xsec_exec.pkl"]:
            return d["p"], d["ex"], d["manifest"]
    p = common.load_daily_panels(START, engine=common.get_engine(), end=END,
                                 expect_content_sha256=TW_DAILY_SHA)
    manifest["tw_daily.bars"] = p.meta["content_sha256"]
    exec_df = pd.read_pickle(exec_path)
    assert "px_last" in exec_df.columns, "exec frame lacks px_last"
    p, ex = align(p, to_panels(exec_df))
    ex = common.attach_px_last(ex, p, source=exec_df)
    del exec_df
    pd.to_pickle({"p": p, "ex": ex, "manifest": manifest}, cache)
    return p, ex, manifest


def masks(p, ex) -> dict:
    """{pool_def: {"old": mask, variant: mask}} -- every corrected pool via fixes=."""
    from tools.tw_strong_move.g3_intraday_census import am_pool as g3_am_pool
    build = {"aprime": lambda fx: common.pool_mask(p, ex, "aprime", fixes=fx),
             "legacy": lambda fx: common.pool_mask(p, ex, "legacy", fixes=fx),
             "hygiene": lambda fx: hygiene_pool(p, ex, fx),
             "am_pool": lambda fx: am_pool(p, ex, fx)}
    out = {}
    for pd_, vs in VARIANTS.items():
        out[pd_] = {"old": build[pd_](())}
        for v, fx in vs.items():
            out[pd_][v] = build[pd_](fx)
    assert out["hygiene"]["old"].equals(p.hygiene_mask()), "hygiene rebuild != hygiene_mask()"
    assert out["am_pool"]["old"].equals(g3_am_pool(p, ex)), "am_pool rebuild != g3 am_pool"
    return out


def change(new: pd.DataFrame, old: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    """Verbatim `e1_aprime_displacement.change` (sym-diff / old sym-days, per year)."""
    a = old.reindex(index=days).fillna(False).astype(bool)
    b = new.reindex(index=days, columns=a.columns).fillna(False).astype(bool)
    sd = (a ^ b)
    yr = days.year
    per_year = {}
    for y in sorted(set(yr)):
        m = yr == y
        per_year[str(y)] = {"old_symdays": int(a[m].values.sum()),
                            "symdiff": int(sd[m].values.sum()),
                            "ratio": float(sd[m].values.sum() / max(a[m].values.sum(), 1))}
    return {"old_symdays": int(a.values.sum()), "new_symdays": int(b.values.sum()),
            "only_old": int((a & ~b).values.sum()), "only_new": int((b & ~a).values.sum()),
            "symdiff": int(sd.values.sum()),
            "ratio": float(sd.values.sum() / max(a.values.sum(), 1)), "per_year": per_year}


def surface_days(spec: str, idx: pd.DatetimeIndex, dev: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """`inner_train` / `inner_val` / `test` (union over the 4 DEV folds), `dev`, `frozen`,
    or an explicit `YYYY-MM-DD..YYYY-MM-DD` (inclusive) on the panel's trading days."""
    if spec in ("inner_train", "inner_val", "test"):
        return pd.DatetimeIndex(np.unique(np.concatenate(
            [dev[getattr(fd, spec)] for fd in folds(len(dev))])))
    if spec == "dev":
        return dev
    if spec == "frozen":
        return idx[(idx >= FROZEN_START) & (idx <= FROZEN_END)]
    a, b = spec.split("..")
    return idx[(idx >= a) & (idx <= b)]


def dev_days(ok_old: pd.DataFrame) -> pd.DatetimeIndex:
    """DEV grid: aprime-old days with >= 20 names from DEV_START (`folds.dev_index`).
    Calendar proxy for the per-script DEV index; the pool sym-diff is a per-cell count,
    so a few days of grid disagreement move the ratio only marginally."""
    idx = ok_old.index[(ok_old.sum(axis=1) >= 20) & (ok_old.index >= DEV_START)]
    return dev_index(idx)


def run_k3(p, ex, M) -> dict:
    y = p.raw_close.index.year == 2019
    old = common.locked_at_1300(p, ex, same_track=False)[y]
    new = common.locked_at_1300(p, ex, same_track=True)[y]
    # flags on the cells the lock term actually filters: legacy & bar-complete (aprime pre-lock)
    pre = (M["legacy"]["old"] & common.bar_complete_mask(ex))[y]
    rec = {"criterion": "aprime 2019 locked_at_1300 flags old/new >= 2 (design.md §7.5 K3)",
           "reference": {"old": 21337, "false_pos": 20284, "source": "L-TWX10 / TWD-LBL-005"},
           "all_cells": {"old": int(old.values.sum()), "new": int(new.values.sum())},
           "aprime_prelock_cells": {"old": int((old & pre).values.sum()),
                                    "new": int((new & pre).values.sum())}}
    for k in ("all_cells", "aprime_prelock_cells"):
        o, n = rec[k]["old"], rec[k]["new"]
        rec[k]["ratio_old_over_new"] = float(o / max(n, 1))
    rec["pass"] = bool(rec["all_cells"]["ratio_old_over_new"] >= 2
                       and rec["aprime_prelock_cells"]["ratio_old_over_new"] >= 2)
    return rec


def run_pool(p, M, registry: list) -> dict:
    idx = p.raw_close.index
    dev = dev_days(M["aprime"]["old"])
    out = {"dev_grid": [str(dev[0].date()), str(dev[-1].date()), len(dev)],
           "folds": [{k: [str(a), str(b)] for k, (a, b) in fd.dates(dev).items()}
                     for fd in folds(len(dev))],
           "global": {}, "lessons": {}}
    years = idx[idx >= "2015-01-01"]
    for pd_ in VARIANTS:
        g = {}
        for v in VARIANTS[pd_]:
            g[v] = {"all_years": change(M[pd_][v], M[pd_]["old"], years),
                    "frozen": change(M[pd_][v], M[pd_]["old"], surface_days("frozen", idx, dev))}
        out["global"][pd_] = g
    for e in registry:
        if e["tier"] == "T0":
            continue
        pd_ = e["pool_def_s1"]
        key = e["lesson"] + (f":{e['leg']}" if e.get("leg") else "")
        spec = dict(e["surface_spec"])
        if e["tier"] == "T2":
            assert "inner_train" in spec, f"{key}: ML arm must measure inner-train (§7.3)"
        rec = {"pool_def": pd_, "tier": e["tier"], "priority": e.get("priority"),
               "k": e.get("k"), "surfaces": {}}
        pools = [pd_] + (["legacy"] if e["lesson"] == "L-TWX05" else [])  # A(408) comparator
        for lab, rng_ in spec.items():
            days = surface_days(rng_, idx, dev)
            for q in pools:
                rec["surfaces"][lab if q == pd_ else f"{lab}:cmp_{q}"] = {
                    "range": rng_, "days": [str(days[0].date()), str(days[-1].date()), len(days)],
                    **{v: change(M[q][v], M[q]["old"], days) for v in VARIANTS[q]}}
        out["lessons"][key] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="k3,pool,select")
    a = ap.parse_args()
    parts = a.only.split(",")
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    p, ex, manifest = load_inputs()
    print(f"inputs {p.raw_close.shape} {time.time() - t0:.0f}s", flush=True)
    M = masks(p, ex)
    base = {"campaign_id": CAMPAIGN, "stage": "S1", "data_manifest_hash": manifest,
            "platform_version": open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip(),
            "assumptions": {"tw_daily_start": START, "tw_daily_end": END,
                            "px_last_source": "exec frame (attach_px_last)"},
            **code_hash()}
    stamp = lambda: dt.datetime.now(dt.timezone.utc).isoformat()  # noqa: E731

    def dump(name, rec):
        with open(os.path.join(OUT_DIR, name), "w") as fh:
            json.dump({**base, **rec, "timestamp": stamp()}, fh, indent=1,
                      ensure_ascii=False, default=str)

    if "k3" in parts:
        k3 = run_k3(p, ex, M)
        dump("s1_k3_lockflags.json", {"trial": "K3", **k3})
        print(f"K3 {k3['all_cells']} {k3['aprime_prelock_cells']} pass={k3['pass']}", flush=True)
        if not k3["pass"]:
            print("STOP: K3 failed -- lock fix not wired; S2/S3 must not open", flush=True)
            sys.exit(3)
    if not {"pool", "select"} & set(parts):
        print(f"total {time.time() - t0:.0f}s")
        return
    registry = yaml.safe_load(open(os.path.join(CDIR, "registry.yaml")))["lessons"]
    if "pool" in parts:
        pc = run_pool(p, M, registry)
        dump("s1_pool_change.json", {"trial": "pool_change", **pc})
        for pd_, g in pc["global"].items():
            f = g["full"]["all_years"]["per_year"]
            print(pd_, " ".join(f"{y}:{f[y]['ratio']:.4f}" for y in f),
                  f"FROZEN:{g['full']['frozen']['ratio']:.4f}", flush=True)
    if "select" in parts:
        from s1_select import run_select  # noqa: E402  (campaign-local selectors)
        sc = run_select(p, ex, M, registry, base)
        dump("s1_select_change.json", {"trial": "select_change", **sc})
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
