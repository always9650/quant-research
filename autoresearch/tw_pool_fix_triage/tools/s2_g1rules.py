"""TWD-DAT-005 S2 (T1), group g4 helper: the DEV leg of L-TSM14 under the corrected pool.

Runs `tools/tw_strong_move/g1_rules.py::main` (commit af43f6f) verbatim, once per pool
variant, inside this process, with these names swapped in the g1_rules module only:

  * `g1.load_panels` -> the (p, ex) already loaded by `s2_g4.load` (the recipe's own
                        `load_panels()` cache Datas/tw_strong_move_panels.pkl, sha-pinned),
                        `ex` + px_last (exec frame, `attach_px_last`) for the fixes;
  * `g1.pool_mask`   -> `functools.partial(common.pool_mask, fixes=F)`;
  * `g1.HS`, `g1.KS` -> (20,), (10,): only the main cell k=10 / H=20 is run. The reading
                        (fold-3 sticky+slip 58.5 net and the per-fold circular-roll p95)
                        is deterministic: the roll null uses no rng and the fold means use
                        none either (rng only feeds the bootstrap CIs and the random-k null,
                        which this reading does not use). The off-cell grid is ~9x the cost
                        (1089 s/variant published) and cannot touch these numbers;
  * `g1.np`          -> a pass-through proxy of numpy whose `percentile` records its
                        (offsets x folds) input so roll95 per fold is read at full precision
                        (the TSV keeps only roll95_med). Return values are numpy's own.

Nothing under tools/ or modules/ is edited (K4). Imported by `s2_g4.py`.
"""
from __future__ import annotations

import contextlib
import functools
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

import tools.tw_strong_move.g1_rules as g1  # noqa: E402
import tools.tw_xsec.common as common  # noqa: E402


class _NpProxy:
    """numpy, except `percentile` also records (input, result) for the roll null."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return getattr(np, name)

    def percentile(self, a, q, *args, **kw):
        r = np.percentile(a, q, *args, **kw)
        arr = np.asarray(a)
        if arr.ndim == 2 and arr.shape[0] == len(g1.ROLL_OFFSETS) and kw.get("axis") == 0:
            self.calls.append({"roll_vals": arr.copy(), "roll95": np.asarray(r).copy()})
        return r


@contextlib.contextmanager
def _patched(mod, **names):
    old = {k: getattr(mod, k) for k in names}
    for k, v in names.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def run_g1(p, ex, fixes: tuple, cache: str, out_tsv: str, log_path: str) -> dict:
    """g1_rules.main on the main cell under pool fixes `fixes`; returns full-precision reads."""
    captured = {}
    orig_to_csv = pd.DataFrame.to_csv

    def to_csv(self, *a, **k):
        captured["df"] = self.copy()
        return orig_to_csv(self, *a, **k)

    npx = _NpProxy()
    argv = ["g1_rules", "--cache", cache, "--draws", "200", "--seed", "0", "--out", out_tsv]
    buf = io.StringIO()
    pm = functools.partial(common.pool_mask, fixes=tuple(fixes))
    with _patched(g1, load_panels=lambda **kw: (p, ex), pool_mask=pm, HS=(20,), KS=(10,), np=npx), \
            _patched(pd.DataFrame, to_csv=to_csv), _patched(sys, argv=argv), \
            contextlib.redirect_stdout(buf):
        g1.main()
    with open(log_path, "w") as fh:
        fh.write(buf.getvalue())
    df = captured["df"]
    r = df[(df.carrier == "mom20") & df.main].iloc[0]
    # signals() dict order is mom20 then mom60 -> the first roll-null record is mom20
    assert len(npx.calls) == 2, f"expected 2 main-cell roll nulls, got {len(npx.calls)}"
    roll95 = npx.calls[0]["roll95"]
    folds = np.array([r.ss58_f1, r.ss58_f2, r.ss58_f3, r.ss58_f4], dtype=float)
    assert int((folds > roll95).sum()) == int(r.folds_gt_roll), "roll95 capture mismatch"
    return {"folds": folds.tolist(), "roll95": roll95.tolist(),
            "margin": (folds - roll95).tolist(),
            "f3_net": float(folds[2]), "f3_roll95": float(roll95[2]),
            "f3_margin": float(folds[2] - roll95[2]),
            "folds_gt_roll": int(r.folds_gt_roll), "ss58_med": float(r.ss58_med),
            "roll95_med": float(r.roll95_med), "b0050_med": float(r.b0050_med),
            "mom60_folds_gt_roll": int(df[(df.carrier == "mom60") & df.main].iloc[0].folds_gt_roll),
            "log": log_path}
