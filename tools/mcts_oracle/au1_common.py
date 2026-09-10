"""audit1 — shared layer for the 22-arm density/economics re-audit and the clock power audit.

spec: autoresearch/audit1/PROMPT_audit1.md

WHY THIS EXISTS.  label_hygiene1 P4 drew the "density -> economics" line through THREE S5 G3 arms
because `stage5_g3.md`'s prose only narrates three.  The frozen results TSV actually carries
SEVENTEEN (`ft/mfe/he` x `d1W{60,300}` x `n{2,3,5}`, minus `ft_d1W60_n2`), each with a full
18-checkpoint x 4-executor ladder, and `stage5_g3.md`'s closing "continuation queue" section
already tabulates all 17.  So L-LH1-01's "four arms are collinear (CV 0.08), only the Track I
n=8 arm is a 2.1x outlier" rests on a 3-point sample.  This layer puts all 22 arms
(17 S5 + 4 6b + 1 g3b) into one coordinate system so that claim can be refuted or reproduced.

RED LINES (spec).  Zero training / zero RL / zero model inference / zero frozen read.  `main.py`
is never invoked and nothing under `saved_models/` is ever loaded -- the economics come from the
frozen results TSVs and the label layer from the frozen parquet caches.  Every artefact this
campaign writes is `*_au1_*`; nothing existing is overwritten.

TWO CONVENTION AXES, both of which have silently varied across published claims:

  SELECTION (which row of the ladder is "the" reading; all selected on valid)
    best_artifact  the checkpoint the trainer itself saved as best (label `*_best`)
    ladder_argmax  max over the full ckpt x executor ladder (74 valid rows)  <- spec's definition
    ladder_median  median over the same 74 rows                             <- primary reading
    ck_argmax / ck_median   the same two over the argmax-executor rows only (20 rows)
                            -- this is the variant lh1 P4 reported as "median_argmax"

  SCALE (what "net" is divided by)
    bps_day     net_bps_day, i.e. per SURVIVING day                  (the current convention)
    total_bps   net_bps_day * cover_days, i.e. total P&L over valid
    cover_norm  total_bps / 180.4, i.e. restated on the fixed full valid window, treating the
                days after bankruptcy as zero exposure
  NOTE `cover_norm == total_bps / VALID_DAYS` exactly, so those two are the same coordinate up to
  a constant and can never re-rank each other.  Both are reported because the spec asks for both;
  the only genuine re-ranking is bps_day vs the other two.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.mcts_oracle.s5_g2_mi_probe import runs_of                    # noqa: E402

OUTD = ROOT / "autoresearch" / "audit1"
REP = OUTD / "reports"
REP.mkdir(parents=True, exist_ok=True)
S6B_REP = ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
DATAS = ROOT / "Datas"

RES = {"s5": S6B_REP / "stage5_g3_results.tsv",
       "6b": S6B_REP / "stage6b_g3_results.tsv",
       "6bx": S6B_REP / "stage6b_g3b_results.tsv"}
AGREE = {"s5": S6B_REP / "stage5_g3_agreement.tsv",
         "6b": S6B_REP / "stage6b_g3_agreement.tsv",
         "6bx": S6B_REP / "stage6b_g3b_agreement.tsv"}

FOLDS = ("F1", "F2", "F3", "F4")
VALID_DAYS = 180.4          # F3 valid window length (2021-01-01 .. 2021-06-30)
SEED = 20260910

SEL = ("best_artifact", "ladder_argmax", "ladder_median", "ck_argmax", "ck_median")
SCALE = ("bps_day", "total_bps", "cover_norm")

# ─────────────────────────── the 22-arm registry ───────────────────────────
# (arm, family, results key, label prefix in results TSV, label parquet stem, column, exit, W, n)
def _s5_arms():
    out = []
    for ex in ("ft", "mfe", "he"):
        for w in (60, 300):
            for n in (2, 3, 5):
                if ex == "ft" and w == 60 and n == 2:
                    continue                     # queued last, never trained (stage5_g3.md)
                out.append((f"S5 {ex}_d1W{w}_n{n}", "S5", "s5", f"{ex}_d1W{w}_n{n}",
                            "s5_labels", f"{ex}_W{w}_n{n}", ex, w, n))
    return out


ARMS = _s5_arms() + [
    ("6b donch_he_n3_c40", "6b", "6b", "donch_he_n3_c40", "s6b_labels", "donch_he_n3_c40", "he", 60, 3),
    ("6b zz_he_n3_c40", "6b", "6b", "zz_he_n3_c40", "s6b_labels", "zz_he_n3_c40", "he", 60, 3),
    ("6b engulf_he_n3_c40", "6b", "6b", "engulf_he_n3_c40", "s6b_labels", "engulf_he_n3_c40", "he", 60, 3),
    ("6b demo_he_n3_c40", "6b", "6b", "demo_he_n3_c40", "s6b_labels", "demo_he_n3_c40", "he", 60, 3),
    ("6b demo_he_n8_c40", "6b", "6bx", "demo_he_n8_c40", "s6b_labels_ext", "demo_he_n8_c40", "he", 60, 8),
]
ARM_COLS = ("arm", "family", "resfile", "prefix", "stem", "col", "exit", "W", "n")


def arm_table() -> pd.DataFrame:
    return pd.DataFrame(ARMS, columns=list(ARM_COLS))


# ─────────────────────────── frozen results ───────────────────────────
_RES_CACHE: dict = {}
NUMCOL = ("net_bps_day", "gross_bps_day", "always_long_bps_day", "n_trades", "long_share",
          "flat_share", "chg_gap_med_bars", "chg_gap_mean_bars", "steps_rolled", "cover_days")


def load_results(key: str) -> pd.DataFrame:
    """One frozen G3 results TSV, numerics coerced.  keep_default_na per L-S6B-01."""
    if key not in _RES_CACHE:
        d = pd.read_csv(RES[key], sep="\t", keep_default_na=False)
        for c in NUMCOL:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d["label"] = d.label.astype(str)
        _RES_CACHE[key] = d
    return _RES_CACHE[key]


def arm_rows(resfile: str, prefix: str, segment: str = "valid") -> pd.DataFrame:
    """The ladder of one arm: every (ckpt x executor) row on `segment`.

    Prefix matching is anchored with the frozen `_F` fold separator so that e.g. `he_d1W60_n3`
    can never swallow `he_d1W60_n30` (no such arm today, but the guard is free).
    """
    d = load_results(resfile)
    m = d.label.str.startswith(prefix + "_F") & (d.segment == segment)
    return d[m].copy()


def econ(resfile: str, prefix: str) -> dict:
    """Every (selection x scale) reading for one arm, plus the ladder shape.

    ladder_*  = over the full ckpt x executor valid ladder (spec's definition)
    ck_*      = over the argmax-executor rows only (lh1 P4's "median_argmax" variant)
    """
    d = arm_rows(resfile, prefix)
    ck = d[d.executor == "argmax"]
    b = d[d.label.str.endswith("_best") & (d.executor == "argmax")]
    out = dict(n_rows=len(d), n_ck_rows=len(ck), n_ckpt=d.model_path.nunique(),
               executors="|".join(sorted(d.executor.unique())),
               n_early_stop=int((d.early_stop.astype(str) == "True").sum()),
               cover_min=float(d.cover_days.min()), cover_max=float(d.cover_days.max()),
               cover_med=float(d.cover_days.median()),
               n_econ_gate=int((d.econ_gate.astype(str) == "True").sum()),
               n_pos=int((d.net_bps_day > 0).sum()))

    def pack(tag, row_or_val, sub):
        """Store net + the cover_days that goes with it (needed for the scale conventions)."""
        if isinstance(row_or_val, pd.Series):
            out[f"{tag}_net"] = float(row_or_val.net_bps_day)
            out[f"{tag}_cover"] = float(row_or_val.cover_days)
            out[f"{tag}_stop"] = str(row_or_val.early_stop)
            out[f"{tag}_label"] = str(row_or_val.label)
            out[f"{tag}_exec"] = str(row_or_val.executor)
        else:                                    # a median: pair it with the median cover
            out[f"{tag}_net"] = float(row_or_val)
            out[f"{tag}_cover"] = float(sub.cover_days.median())
            out[f"{tag}_stop"] = ""
            out[f"{tag}_label"] = ""
            out[f"{tag}_exec"] = ""

    pack("ladder_argmax", d.loc[d.net_bps_day.idxmax()], d)
    pack("ladder_median", d.net_bps_day.median(), d)
    pack("ck_argmax", ck.loc[ck.net_bps_day.idxmax()], ck)
    pack("ck_median", ck.net_bps_day.median(), ck)
    if len(b):
        pack("best_artifact", b.iloc[0], b)
    else:
        for suf, v in (("net", np.nan), ("cover", np.nan), ("stop", ""), ("label", ""), ("exec", "")):
            out[f"best_artifact_{suf}"] = v
    for s in SEL:
        net, cov = out[f"{s}_net"], out[f"{s}_cover"]
        out[f"{s}__bps_day"] = net
        out[f"{s}__total_bps"] = net * cov
        out[f"{s}__cover_norm"] = net * cov / VALID_DAYS
    return out


# ─────────────────────────── label layer ───────────────────────────
_LAB_CACHE: dict = {}


def label_coords(stem: str, col: str) -> dict:
    """lh1 P1/P4 label-layer coordinates, verbatim machinery (`runs_of` on the +-1 path)."""
    key = (stem, col)
    if key in _LAB_CACHE:
        return _LAB_CACHE[key]
    tot = teach = act0 = nrun = 0
    lens: list[int] = []
    for fold in FOLDS:
        a = pd.read_parquet(DATAS / f"{stem}_{fold}_valid_d1.parquet",
                            columns=[col])[col].to_numpy(np.int8)
        tot += len(a)
        teach += int((np.abs(a) == 1).sum())
        act0 += int((a == 3).sum())
        r = runs_of(np.where(np.abs(a) == 1, a, 0).astype(float))
        nrun += len(r)
        lens += [e - s for s, e, _ in r]
    out = dict(bars=tot, span_teach=teach / tot, span_act0=act0 / tot,
               span_flat=1 - (teach + act0) / tot, density_runs=nrun / len(FOLDS),
               seg_len_mean=float(np.mean(lens)), seg_len_med=float(np.median(lens)))
    out["density_x_seglen"] = out["density_runs"] * out["seg_len_mean"]
    _LAB_CACHE[key] = out
    return out


# ─────────────────────────── report helpers ───────────────────────────
def md(df: pd.DataFrame, nd: int = 4) -> str:
    """markdown table without the optional `tabulate` dependency (lh1/ws1 convention)."""
    d = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = list(map(str, d.columns))

    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else f"{v:.{nd}f}"
        return str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(f(v) for v in r) + " |"
                        for r in d.itertuples(index=False)])


def write_tsv(df: pd.DataFrame, path: Path):
    df.to_csv(path, sep="\t", index=False)
    print(f"  -> {path.relative_to(ROOT)}  ({len(df)} rows)", flush=True)


def write_md(lines, path: Path):
    path.write_text("\n".join(lines) + "\n")
    print(f"  -> {path.relative_to(ROOT)}", flush=True)
