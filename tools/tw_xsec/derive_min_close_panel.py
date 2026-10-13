#!/usr/bin/env python
"""Re-derive `Datas/tw_min_close_panel.pkl` from the exec cache (HH-775 finding #5).

The panel (sha256 a0f70b2e...) first appears in 2b3e341 (2026-09-11, L-OP07) as
"the 1min track's previous close = exec cache `px_last`", but no tracked code ever
wrote it: it was exported by hand from `Datas/tw_xsec_exec.pkl`. This is that
export, written down:

    {"last":  pivot_table(px_last,  index="d", columns="sym"),
     "first": pivot_table(px_first, index="d", columns="sym")}

Read-only by default: it builds the panel in memory, hashes the pickled bytes and
compares (a) the sha256 against the frozen pin and (b) the values against an
existing panel if `--compare` is given. `--out` writes the file (never into the
`Datas/` mirror -- that is `sync_mirror.py`'s job).

Note: `px_last`/`px_first` carry no `volume > 0` filter (build_exec.py:64,68),
unlike tristate's checkpoints; this script reproduces the panel, not a fix.

    uv run python tools/tw_xsec/derive_min_close_panel.py \\
        --exec Datas/tw_xsec_exec.pkl --compare Datas/tw_min_close_panel.pkl
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.input_pin import FROZEN_E_GROUP_SHA256, verify_file  # noqa: E402

KEYS = (("last", "px_last"), ("first", "px_first"))


def derive(exec_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {k: exec_df.pivot_table(index="d", columns="sym", values=c) for k, c in KEYS}


def pickled_sha256(obj, protocol: int) -> str:
    buf = io.BytesIO()
    pd.to_pickle(obj, buf, protocol=protocol)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def compare(new: dict, old: dict) -> dict:
    out = {}
    for k, _ in KEYS:
        a, b = new[k], old[k]
        same_grid = a.index.equals(b.index) and a.columns.equals(b.columns)
        b2 = b.reindex(index=a.index, columns=a.columns)
        both = a.notna() & b2.notna()
        out[k] = {"shape_new": list(a.shape), "shape_old": list(b.shape),
                  "same_grid": bool(same_grid),
                  "nan_pattern_equal": bool(a.isna().equals(b2.isna())),
                  "max_abs_diff": float(np.nanmax((a - b2).abs().where(both).to_numpy(),
                                                  initial=0.0)),
                  "frame_equal": bool(a.equals(b))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", default=os.path.join(PROJECT_ROOT, "Datas", "tw_xsec_exec.pkl"))
    ap.add_argument("--exec-sha256", default="frozen",
                    help='pin for the exec cache ("frozen" = E-group value, "none" = skip)')
    ap.add_argument("--compare", default=None, help="existing tw_min_close_panel.pkl")
    ap.add_argument("--out", default=None, help="write the derived panel here")
    a = ap.parse_args()
    if a.out:
        datas = os.path.realpath(os.path.join(PROJECT_ROOT, "Datas"))
        if os.path.commonpath([os.path.realpath(a.out), datas]) == datas:
            ap.error(f"--out must not point into the Datas/ mirror ({datas}); that is sync_mirror.py's job")

    exec_pin = None if a.exec_sha256 == "none" else a.exec_sha256
    exec_sha = verify_file(a.exec, exec_pin)
    new = derive(pd.read_pickle(a.exec))
    target = FROZEN_E_GROUP_SHA256["tw_min_close_panel.pkl"]
    shas = {f"protocol_{p}": pickled_sha256(new, p)
            for p in sorted({pickle.DEFAULT_PROTOCOL, pickle.HIGHEST_PROTOCOL})}
    rep = {"exec": a.exec, "exec_sha256": exec_sha,
           "pickled_sha256": shas, "frozen_sha256": target,
           "sha_match": any(v == target for v in shas.values())}
    if a.compare:
        rep["compare_sha256"] = verify_file(a.compare, None)
        rep["values"] = compare(new, pd.read_pickle(a.compare))
    if a.out:
        pd.to_pickle(new, a.out)
        rep["out"] = a.out
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
