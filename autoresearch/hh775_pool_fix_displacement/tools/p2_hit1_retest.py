"""HH-790: re-test TWD-LBL-005 frozen prediction P2 (`xboard100` hit@1 1.12x -> >= 1.30x).

Frozen wording (autoresearch/tw_xsec_gainer_track/design.md §5, row P2):

    P2 成立 | L-TWX06 可預測性 | `xboard100` hit@1 比值由 **1.12× 上修到 ≥ 1.30×**

It was never measured: the selector needs the prior-US-session features, and in
2026-10 `Datas/us_daily.pkl` was unreadable on host-mac-a (t2_report §2, §7 #1).

This is a THIN WRAPPER around the code path that produced the 1.12x anchor
(`tools/tw_xsec/g2_aprime_axes.py` section L, label=xboard100, N=100, K_label=10,
conv=V, pool=turnover, pool_def=aprime, HGB seed 0, 4 folds, inner-val only),
with two arms that differ on ONE axis, exactly design.md §4 / §0.1:

  cross  = published code: `locked_at_1300` over tw_daily raw_close(t-1)
           (both in the aprime pool gate and in xboard100's `buyable` term).
           This is the L-TWX06 anchor reproduction (frozen value 1.12x).
  same   = TWD-LBL-005 §4 fix: `locked_at_1300` over px_last(t-1) in both
           places, i.e. `pool_mask(..., "aprime", fixes=("lock_same_track",))`
           and `locked_at_1300(..., same_track=True)`. Pool = design §0.1's
           `orig` aprime pool; the TWD-DAT-002 fixT/fixB fixes are NOT applied.

Inputs (pinned before read, modules.input_pin FROZEN_E_GROUP_SHA256):
  tw_xsec_exec.pkl (the 2026-09-07 A' cache L-TWX06 ran on), us_daily.pkl
  (the Alpaca cache the original `fetch_alpaca_daily` read; the module function
  now reads the DB, so the pinned pickle is passed in as `us=` instead).
  tw_daily via load_daily_panels(start=2015-01-01, end=--db-end) -- content sha recorded.

`--db-end` defaults to 2026-09-04, the exec cache's last day: the cache's `fac`
(p15_a, vw15, vwpc ...) was taken against the tw_daily back-adjust anchor of its
2026-09-07 build, while `gap_open = p15_a / adj_close(t-1)` re-reads adj_close
from the DB. Reading tw_daily "to now" moves that anchor for every name with a
corporate action after 2026-09-04 and changes the features (CLAUDE.md: re-runs
that must match an old reading fix `end` on both sides). With end=2026-09-04
the cross arm reproduces the L-TWX06 anchor to the published digits
(AUC 0.5942 (Q1 0.5918), hit@1 .237, 1.12x). `--db-end none` = read to now.

    uv run python autoresearch/hh775_pool_fix_displacement/tools/p2_hit1_retest.py
    uv run python autoresearch/hh775_pool_fix_displacement/tools/p2_hit1_retest.py \
        --db-end none --out autoresearch/hh775_pool_fix_displacement/t0/sensitivity/dbend_none
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.input_pin import file_sha256, verify_file  # noqa: E402
from tools.tw_xsec import common as twc  # noqa: E402
from tools.tw_xsec import g2_aprime_axes as AX  # noqa: E402
from tools.tw_xsec.g0_census import align  # noqa: E402
from tools.tw_xsec.g2_probe import US_SYMS  # noqa: E402

CAMPAIGN = "hh775_pool_fix_displacement"
SHARE = "/mnt/research-datas/Datas"
N, KL = 100, 10                       # g2_aprime_axes defaults for section L
THRESH, ANCHOR = 1.30, 1.12
FROZEN_TEXT = ("P2 成立 | L-TWX06 可預測性 | `xboard100` hit@1 比值由 **1.12× 上修到 ≥ 1.30×** "
               "(autoresearch/tw_xsec_gainer_track/design.md §5)")


@contextlib.contextmanager
def same_track():
    """Swap the two call sites g2_aprime_axes imported by name (pool gate, buyable)."""
    old = AX.pool_mask, AX.locked_at_1300
    AX.pool_mask = functools.partial(twc.pool_mask, fixes=("lock_same_track",))
    AX.locked_at_1300 = functools.partial(twc.locked_at_1300, same_track=True)
    try:
        yield
    finally:
        AX.pool_mask, AX.locked_at_1300 = old


def run_arm(arm: str, p, ex, p_full, us, seed: int) -> dict:
    ctx = same_track() if arm == "same" else contextlib.nullcontext()
    with ctx:
        cell = AX.build_axes(p, ex, N, "V", "turnover", "aprime", us=us, p_hist=p_full)
        dev, F = AX.common_dev([cell])
        Yx = AX.xboard100_label(p_full, p, ex, cell["unb"])
        rng = np.random.default_rng(seed)
        r = AX.run_cell(cell, dev, F, KL, "xboard100", rng, 0, Y=Yx, with_rand_null=False)
        pool_w = float(cell["ok"].loc[dev].sum(axis=1).mean())
    AX.print_cell(f"arm={arm} label=xboard100", r, KL, N, None)
    base = float(np.mean(r["pos_rate"]))
    mult = {k: float(np.median(r[f"hit{k}"]) / base) for k in AX.KS}
    jmult = {k: float(np.median(r[f"junk_hit{k}"]) / base) for k in AX.KS}
    return {
        "dev": [str(dev[0].date()), str(dev[-1].date()), int(len(dev))],
        "inner_val": [[str(dev[fd.inner_val][0].date()), str(dev[fd.inner_val][-1].date())]
                      for fd in F],
        "hit1_mult": mult[1], "hit_mult": mult, "junk_hit_mult": jmult,
        "hit1_per_fold": [float(x) for x in r["hit1"]],
        "pos_rate_mean": base, "pos_rate_per_fold": [float(x) for x in r["pos_rate"]],
        "auc_per_fold": [float(x) for x in r["auc"]], "auc_med": float(np.median(r["auc"])),
        "roll_auc_p95": float(np.percentile(r["roll"], 95)),
        "rows_per_fold": [int(x) for x in r["rows"]],
        "aprime_pool_width_dev_mean": pool_w,
        "lock_rate_in_pool": float(np.mean(r["lock_rate"])),
    }


def git_head() -> str:
    return subprocess.check_output(["git", "-C", PROJECT_ROOT, "rev-parse", "HEAD"],
                                   text=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", default=SHARE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--db-end", default="2026-09-04",
                    help="inclusive tw_daily end; fixes the back-adjust anchor that the "
                         "exec cache's `fac` (built 2026-09-07) was taken against")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "autoresearch", CAMPAIGN, "t0"))
    a = ap.parse_args()
    if str(a.db_end).lower() == "none":
        a.db_end = None
    t0 = time.time()

    exec_pkl = os.path.join(a.share, "tw_xsec_exec.pkl")
    us_pkl = os.path.join(a.share, "us_daily.pkl")
    manifest = {os.path.basename(exec_pkl): verify_file(exec_pkl, "frozen"),
                os.path.basename(us_pkl): verify_file(us_pkl, "frozen")}
    print(f"pins OK: {manifest}")

    us_raw = pd.read_pickle(us_pkl)
    us = np.log(us_raw[US_SYMS]).diff()            # = original fetch_alpaca_daily(US_SYMS) path

    p_full = twc.load_daily_panels("2015-01-01", engine=twc.get_engine(), end=a.db_end)
    db_sha = p_full.meta["content_sha256"]
    manifest[f"tw_daily.bars(load_daily_panels start=2015-01-01 end={a.db_end}).content_sha256"] = db_sha

    raw = pd.read_pickle(exec_pkl)
    exd = {k: raw.pivot_table(index="d", columns="sym", values=k)
           for k in AX.EXEC_KEYS if k in raw.columns}
    assert "p1300" in exd and "px_last" in raw.columns, "exec cache lacks p1300/px_last"
    p, ex = align(p_full, exd)
    ex = twc.attach_px_last(ex, p, source=raw)
    del raw, exd
    print(f"load {time.time()-t0:.0f}s  universe={p.raw_close.shape[1]}  "
          f"days={p.raw_close.shape[0]} {p.raw_close.index[0].date()}.."
          f"{p.raw_close.index[-1].date()}  db_sha={db_sha[:16]}")

    script_sha = file_sha256(os.path.abspath(__file__))
    head = git_head()
    code_hash = {"script_sha256": script_sha, "git_head": head,
                 "combined": hashlib.sha256(f"{script_sha}:{head}".encode()).hexdigest()}
    pv = open(os.path.join(PROJECT_ROOT, "PLATFORM_VERSION")).read().strip()

    os.makedirs(a.out, exist_ok=True)
    for arm in ("cross", "same"):
        ts = time.time()
        res = run_arm(arm, p, ex, p_full, us, a.seed)
        v = res["hit1_mult"]
        rec = {
            "campaign_id": CAMPAIGN,
            "source_campaign": "TWD-LBL-005 (autoresearch/tw_xsec_gainer_track)",
            "issue": "HH-790",
            "trial": f"lbl005_p2_{arm}",
            "arm": arm,
            "role": ("anchor reproduction of L-TWX06 1.12x (published cross-track lock)"
                     if arm == "cross" else
                     "P2 measurement: locked_at_1300 on px_last(t-1) in pool gate + buyable"),
            "metric": "xboard100 hit@1 multiple = median_fold(hit@1, buyable) / mean_fold(pool positive rate)",
            "value": round(v, 4),
            "value_2dp": round(v, 2),
            "frozen_prediction": {"text": FROZEN_TEXT, "threshold": f">= {THRESH}",
                                  "anchor": ANCHOR},
            "verdict": "hit" if v >= THRESH else "miss",
            "verdict_note": ("P2 is judged on arm=same; arm=cross verdict is the same "
                             "mechanical threshold test, reported for symmetry only"),
            "anchor_reproduced_2dp": (round(v, 2) == ANCHOR) if arm == "cross" else None,
            "period": {"split": "DEV inner-val, 4 folds (tools/tw_xsec/folds.py)",
                       "dev": res["dev"], "inner_val": res["inner_val"]},
            "spec": {"script": "tools/tw_xsec/g2_aprime_axes.py section L",
                     "N": N, "K_label": KL, "conv": "V", "pool_kind": "turnover",
                     "pool_def": "aprime", "pool_fixes": ["lock_same_track"] if arm == "same" else [],
                     "selector": "HGB depth3/200it/lr.05/leaf100/l2 1.0 seed0",
                     "seed": a.seed, "tw_daily_end": a.db_end, "random_null": "skipped (not part of P2)"},
            "details": res,
            "code_hash": code_hash,
            "data_manifest_hash": manifest,
            "platform_version": pv,
            "timestamp": pd.Timestamp.now(tz="Asia/Taipei").isoformat(),
            "runtime_s": round(time.time() - ts, 1),
        }
        path = os.path.join(a.out, f"lbl005_p2_{arm}.json")
        with open(path, "w") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        print(f"[{arm}] hit@1 x{v:.4f} -> {rec['verdict']}  wrote {path}")
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
