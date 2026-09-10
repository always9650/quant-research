"""label_hygiene1 — shared layer for the label-hygiene (kappa) diagnostic well.

spec: autoresearch/label_hygiene1/PROMPT_label_hygiene1.md

WHAT THIS MEASURES.  well_cap1's closure names, but never measured, the reason the 6b demo
family sits an order of magnitude above the S5 cost curve ("kappa filtering + active-0 lift the
whole curve").  Nothing has ever separated the two, so this layer rebuilds the 6b teaching
labels WITH their per-trigger geometry attached (R, MAE, span, wall-clock) so that the two
sides can be weighed against each other.

RED LINES (spec).  Zero training / zero RL / zero frozen read (dev < 2022-01-01 for the 6b
side).  Never overwrite an existing cache: every artefact this campaign writes is `*_lh1_*`.
This is instrumentation on FROZEN labels, not a new arm -- PROMPT_stage6b.md section 9.5 is
not touched.

Everything below re-derives the frozen construction from `s5_costmult_labels` /
`s6b_labels` primitives rather than reading the cached parquet, so that the P0 gate
(`lh1_p0_audit.py`) is an independent reconciliation and not a tautology.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR                       # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts                   # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import (                           # noqa: E402
    COST_RT, block_reduce, greedy_path, scan_exits)
from tools.mcts_oracle.s5_g2_mi_probe import runs_of                         # noqa: E402
from tools.mcts_oracle.s6b_labels import (                                   # noqa: E402
    ACT0, DW, L_MIN, RULE_SOURCES, RULE_TF, classify, rule_entries, snap_grid)

OUTD = ROOT / "autoresearch" / "label_hygiene1"
REP = OUTD / "reports"
REP.mkdir(parents=True, exist_ok=True)
S6B_REP = ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
STATS_FROZEN = S6B_REP / "stage6b_label_stats.tsv"
STATS_EXT = S6B_REP / "stage6b_label_stats_ext.tsv"

FOLDS = ("F1", "F2", "F3", "F4")
SPLITS = ("train", "valid")
KAPPAS = (30, 40, 50)              # integer tags; kappa = tag / 100
N_LIST = (2, 3, 5, 8)              # 6b grid {2,3,5} + well_cap1 Track I point n=8
SRCS = ("donch", "zz", "engulf", "demo")
DELTA, W, DW_NAME, W5 = 1, DW[1][0], DW[1][1], DW[1][2]   # d1W60 (the 6b/Track I coordinate)
EXIT = "he"                        # he: R = v*(S[e]-S[s]), span = [s, s+W)
SEED = 20260910
NY = "America/New_York"

_FOLD_CACHE: dict = {}


# ─────────────────────────── fold plumbing ───────────────────────────
def load_fold(fold: str, split: str):
    """(ts, r, S) on the d1 decision grid -- the frozen 6b coordinate (gap-zeroed universe)."""
    key = (fold, split)
    if key not in _FOLD_CACHE:
        ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
        ts_g, r_g = block_reduce(r, ts, DELTA)
        S = np.concatenate([[0.0], np.cumsum(r_g)])
        _FOLD_CACHE[key] = (ts_g, r_g, S)
    return _FOLD_CACHE[key]


def barrier(n_mult: int) -> float:
    return n_mult * COST_RT


def s5_base(r_g: np.ndarray, n_mult: int, exit_name: str = EXIT, w: int = W) -> np.ndarray:
    """S5 greedy bar-level path {-1,0,+1}: the demo source's trigger set (kappa-free)."""
    return greedy_path(*scan_exits(r_g, w, barrier(n_mult))[exit_name])


# ─────────────────────────── trigger geometry ───────────────────────────
def demo_geometry(base: np.ndarray, S: np.ndarray) -> pd.DataFrame:
    """Per-S5-segment geometry for the demo arm -- kappa-INDEPENDENT.

    Mirrors `s6b_labels.build_demo_arm`: span = the original S5 run [s, e); R = v*(S[e]-S[s]);
    MAE = max(0, -min_{u in (s,e]} v*(S[u]-S[s])).  Because the span comes from S5 the greedy
    claim structure does not depend on kappa, so the geometry is computed once per (fold, n).
    """
    rows = []
    for s, e, v in runs_of(base.astype(float)):
        vD = v * (S[s + 1:e + 1] - S[s])
        rows.append((s, e, int(v), float(vD[-1]), max(0.0, -float(vD.min()))))
    return pd.DataFrame(rows, columns=["s", "e", "v", "R", "mae"])


def rule_geometry(trigs, S, n_grid, B, kappa, mfe=False, w=W, mae_ref="R") -> pd.DataFrame:
    """Per-trigger geometry for a rule source.  Mirrors `s6b_labels.build_rule_arm`.

    Unlike the demo arm the greedy claim depends on the verdict (good -> claim to e, bad ->
    claim to s+W), so the sweep must be re-run per (kappa, mae_ref).
    """
    rows, claim = [], 0
    for s, v in trigs:
        if s < claim or s + w > n_grid:
            continue
        vD = v * (S[s + 1:s + w + 1] - S[s])
        if mfe:
            j = int(np.argmax(vD))
            R, e = float(vD[j]), s + 1 + j
        else:
            R, e = float(vD[-1]), s + w
        mae = max(0.0, -float(vD[:e - s].min()))
        vio = classify(R, e, s, mae, B, kappa, mae_ref)
        claim = e if vio == 0 else s + w
        rows.append((s, e, int(v), R, mae, vio))
    return pd.DataFrame(rows, columns=["s", "e", "v", "R", "mae", "vio"])


def label_array(geo: pd.DataFrame, n_grid: int, w: int = W, demo: bool = True) -> np.ndarray:
    """Materialise the int8 {-1,0,+1,3} teaching path from a classified geometry table."""
    out = np.zeros(n_grid, dtype=np.int8)
    for s, e, v, vio in zip(geo.s, geo.e, geo.v, geo.vio):
        if vio == 0:
            out[s:e] = np.int8(v)
        else:
            out[s:e if demo else s + w] = ACT0
    return out


def classify_geo(geo: pd.DataFrame, B: float, kappa: float, mae_ref: str = "R") -> pd.DataFrame:
    """Attach the three-condition verdict to a kappa-independent geometry table (demo arm)."""
    vio = [classify(R, e, s, m, B, kappa, mae_ref)
           for R, e, s, m in zip(geo.R, geo.e, geo.s, geo.mae)]
    return geo.assign(vio=np.asarray(vio, dtype=np.int8))


def stat_row(geo: pd.DataFrame, **keys) -> dict:
    """The five frozen 6b count fields (`stage6b_label_stats.tsv` schema)."""
    v = geo.vio.to_numpy()
    return dict(**keys, n_trig=len(v), n_good=int((v == 0).sum()),
                n_bad_cost=int((v == 1).sum()), n_bad_mae=int((v == 2).sum()),
                n_bad_short=int((v == 3).sum()))


def arm_name(src: str, n_mult: int, ktag: int, exit_name: str = EXIT) -> str:
    return f"s6b_{src}_{exit_name}_{DW_NAME}_n{n_mult}_c{ktag}"


_ENT_CACHE: dict = {}


def rule_trigs(ts: np.ndarray, r: np.ndarray, src: str, n_grid: int, key=None):
    """Canonical rule entries snapped to the decision grid, de-duplicated (6b section 2)."""
    if key is not None and key in _ENT_CACHE:
        ent = _ENT_CACHE[key]
    else:
        ent = rule_entries(ts, r)
        if key is not None:
            _ENT_CACHE[key] = ent
    e0s, dirs, _ = ent[src]
    sg = snap_grid(e0s, DELTA)
    keep = sg < n_grid
    seen, out = set(), []
    for s, v in zip(sg[keep].tolist(), dirs[keep].tolist()):
        if s not in seen:
            seen.add(s)
            out.append((s, v))
    return out


# ─────────────────────────── clocks ───────────────────────────
def hour_index(ts, tz=None):
    """hour-of-day of a tz-naive UTC array, optionally converted to `tz` first."""
    idx = pd.DatetimeIndex(ts)
    return idx.hour.to_numpy() if tz is None else \
        idx.tz_localize("UTC").tz_convert(tz).hour.to_numpy()


def is_dst(ts, tz=NY):
    idx = pd.DatetimeIndex(ts).tz_localize("UTC").tz_convert(tz)
    return np.asarray([t.dst() != pd.Timedelta(0) for t in idx])


# ─────────────────────────── report helpers ───────────────────────────
def md(df: pd.DataFrame, nd: int = 4) -> str:
    """markdown table without the optional `tabulate` dependency (ws1_common convention)."""
    d = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = list(map(str, d.columns))
    def f(v):
        return f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(f(v) for v in r) + " |"
                        for r in d.itertuples(index=False)])


def write_tsv(df: pd.DataFrame, path: Path):
    df.to_csv(path, sep="\t", index=False)
    print(f"  -> {path.relative_to(ROOT)}  ({len(df)} rows)", flush=True)


def write_md(lines, path: Path):
    path.write_text("\n".join(lines) + "\n")
    print(f"  -> {path.relative_to(ROOT)}", flush=True)


def load_frozen_stats() -> pd.DataFrame:
    """Both frozen stats TSVs, tagged by source file (keep_default_na per L-S6B-01)."""
    out = []
    for tag, p in (("frozen", STATS_FROZEN), ("ext", STATS_EXT)):
        if p.exists():
            d = pd.read_csv(p, sep="\t", keep_default_na=False)
            out.append(d.assign(src_tsv=tag))
    return pd.concat(out, ignore_index=True)
