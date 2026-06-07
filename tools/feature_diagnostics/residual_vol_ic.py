"""Residual-as-volatility IC/MI probe — Experiment (1).

Question
--------
Every prior Layer-1 study scored features against the SIGNED forward return
(`compute_log_returns`) and concluded the filter residual = "noise" (no_power).
But the residual was only ever tested for DIRECTION. This probe re-scores the
*discarded* filter residual and the existing V4 residual features against a
VOLATILITY target (`compute_realized_vol`) — the magnitude channel the
directional studies are blind to.

It builds two residual families and scores each against BOTH targets so the
"flat on direction, alive on vol" contrast is visible in one table:

  Block A — DISCARDED prefilter residuals (the actual gap):
      resid = Close - causal_filter(Close)   for ema / kalman / hp / butter / supersmoother
      → Resid_{f}_Std_{w}   rolling std of resid      (vol candidate)
        Resid_{f}_Abs       |resid|                   (instantaneous magnitude)
        Resid_{f}_Mom_{w}   rolling mean of resid      (SIGNED — direction control)
  Block B — EXISTING V4 residual features (already computed, never vol-tested):
      Wavelet_D{j}, Wavelet_D{j}_Energy, Ehlers_SS_Dist, Ehlers_Roofing
  Block S — SANITY benchmark (must light up on vol or the pipeline is broken):
      Trailing_RV_{w}   trailing realized vol (vol persistence / GARCH anchor)

Targets per horizon h ∈ {5,15,30,60}:
  dir = log(close_{t+h}/close_t)        (signed — control)
  vol = sqrt(Σ_{i=1..h} r_{t+i}^2)      (realized vol — the thesis)

Run:
  uv run --active python tools/feature_diagnostics/residual_vol_ic.py \
    --config configs/btcusdt_1min.yaml --data.processor_version v4
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.arg_parser import parse_args  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402
from modules.load_data import (  # noqa: E402
    DataLoader,
    split_df_by_date,
    split_df_by_rate,
)
from modules.processors.core.prefilter import apply_causal_filter  # noqa: E402
from modules.processors.core.ehlers_features import EhlersFeatures  # noqa: E402
from modules.processors.core.wavelet_features import WaveletFeatures  # noqa: E402
from tools.feature_diagnostics._lib import (  # noqa: E402
    compute_log_returns,
    compute_realized_vol,
    mutual_information,
    spearman_ic,
)

HORIZONS = [5, 15, 30, 60]
RESID_WINS = [30, 240]
# (label, method, window, param) — one representative per filter family
FILTERS = [
    ("ema60", "ema", 60, 0.0),
    ("kalman", "kalman", 20, 0.01),
    ("hp", "hp", 20, 1600.0),
    ("butter", "butter", 20, 0.05),
    ("ssmoother", "supersmoother", 20, 0.0),
]


def _build_features(df: pd.DataFrame, hp: Hyperparameters) -> tuple[pd.DataFrame, dict, dict]:
    """Return (features_df aligned to df.index, family_map, kind_map).

    kind ∈ {'vol', 'mom', 'signal'}: 'vol' = magnitude candidate, 'mom' = signed
    direction control, 'signal' = existing V4 signed/band feature.
    """
    close = pd.to_numeric(df["Close"], errors="coerce")
    feats: dict[str, pd.Series] = {}
    family: dict[str, str] = {}
    kind: dict[str, str] = {}

    # ── Block A: discarded prefilter residuals ──────────────────────────────
    cvals = close.to_numpy(dtype=float)
    for label, method, win, param in FILTERS:
        filt = pd.Series(apply_causal_filter(cvals, method, win, param), index=df.index)
        resid = close - filt
        feats[f"Resid_{label}_Abs"] = resid.abs()
        family[f"Resid_{label}_Abs"] = f"prefilter:{label}"
        kind[f"Resid_{label}_Abs"] = "vol"
        for w in RESID_WINS:
            mp = max(2, w // 4)
            std_col = f"Resid_{label}_Std_{w}"
            mom_col = f"Resid_{label}_Mom_{w}"
            feats[std_col] = resid.rolling(window=w, min_periods=mp).std()
            family[std_col] = f"prefilter:{label}"
            kind[std_col] = "vol"
            feats[mom_col] = resid.rolling(window=w, min_periods=mp).mean()
            family[mom_col] = f"prefilter:{label}"
            kind[mom_col] = "mom"

    # ── Block B: existing V4 residual features ─────────────────────────────
    work = df.copy()
    for c in ("Open", "High", "Low", "Close"):
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")
    for grp in (WaveletFeatures(), EhlersFeatures()):
        work = grp.compute(work, hp)
        for col in grp.get_feature_definitions(hp):
            if col in work.columns:
                feats[col] = work[col]
                family[col] = "v4_existing"
                kind[col] = "vol" if "Energy" in col else "signal"

    # ── Block S: sanity benchmark — trailing realized vol ───────────────────
    r = np.log(close / close.shift()).replace([np.inf, -np.inf], np.nan)
    r2 = r.pow(2)
    for w in RESID_WINS:
        col = f"Trailing_RV_{w}"
        feats[col] = np.sqrt(r2.rolling(window=w, min_periods=max(2, w // 4)).sum())
        family[col] = "sanity"
        kind[col] = "vol"

    out = pd.DataFrame(feats, index=df.index)
    out["Close"] = close.values
    return out, family, kind


def _score(splits: dict[str, pd.DataFrame], family: dict, kind: dict) -> pd.DataFrame:
    # targets per split per horizon
    tgt_dir = {n: {h: compute_log_returns(d["Close"], h) for h in HORIZONS}
               for n, d in splits.items()}
    tgt_vol = {n: {h: compute_realized_vol(d["Close"], h) for h in HORIZONS}
               for n, d in splits.items()}
    feat_cols = [c for c in splits["Test"].columns if c != "Close"]
    rows = []
    for col in feat_cols:
        for h in HORIZONS:
            rec = {"feature": col, "family": family.get(col, "?"),
                   "kind": kind.get(col, "?"), "horizon": h}
            for sp in ("Train", "Validation", "Test"):
                rec[f"ic_dir_{sp[:2].lower()}"] = spearman_ic(splits[sp][col], tgt_dir[sp][h])
                rec[f"ic_vol_{sp[:2].lower()}"] = spearman_ic(splits[sp][col], tgt_vol[sp][h])
            # MI on test split for both targets
            dd = pd.concat([splits["Test"][col], tgt_dir["Test"][h]], axis=1).dropna()
            rec["mi_dir_te"] = (mutual_information(dd.iloc[:, 0].values, dd.iloc[:, 1].values)
                                if len(dd) > 30 else 0.0)
            dv = pd.concat([splits["Test"][col], tgt_vol["Test"][h]], axis=1).dropna()
            rec["mi_vol_te"] = (mutual_information(dv.iloc[:, 0].values, dv.iloc[:, 1].values)
                                if len(dv) > 30 else 0.0)
            rows.append(rec)
    return pd.DataFrame(rows)


def _flag_vol(ic_vol_te: float) -> str:
    a = abs(ic_vol_te)
    if a >= 0.05:
        return "vol_strong"
    if a >= 0.02:
        return "vol_ok"
    return "vol_weak"


def _load_splits(hp: Hyperparameters, max_rows: int):
    loader = DataLoader(hp)
    symbol = hp.symbols[0]
    raw_df = None
    for df, sym in loader.load_stocks([symbol], force_raw=True):
        if sym == symbol and not df.empty:
            raw_df = df
            break
    if raw_df is None:
        raise SystemExit("no raw data")
    print(f"[residual_vol_ic] raw rows={len(raw_df)}")
    train_part = split_df_by_date(raw_df, end=hp.train_end_date, column_name="Date")
    train_df, valid_df = split_df_by_rate(train_part, hp.train_valid_split_rate)
    test_df = split_df_by_date(raw_df, start=hp.test_start_date, column_name="Date")

    out = {}
    for name, d in (("Train", train_df), ("Validation", valid_df), ("Test", test_df)):
        if max_rows and len(d) > max_rows:
            d = d.iloc[-max_rows:].copy()  # most-recent tail keeps splits representative
        print(f"[residual_vol_ic] building {name} ({len(d)} rows)...", flush=True)
        feats, fam, knd = _build_features(d, hp)
        out[name] = feats
        _load_splits.family, _load_splits.kind = fam, knd
    return out, _load_splits.family, _load_splits.kind


def main() -> int:
    args = parse_args()
    hp = Hyperparameters.from_args(args)
    max_rows = int(os.environ.get("RESID_MAX_ROWS", "600000"))
    print(f"[residual_vol_ic] symbol={hp.symbols[0]} horizons={HORIZONS} max_rows/split={max_rows}")

    splits, family, kind = _load_splits(hp, max_rows)
    tab = _score(splits, family, kind)
    tab["abs_vol_te"] = tab["ic_vol_te"].abs()
    tab["abs_dir_te"] = tab["ic_dir_te"].abs()
    tab["flag"] = tab["ic_vol_te"].apply(_flag_vol)

    out_dir = os.path.join(PROJECT_ROOT, "autoresearch/feature_diag/btcusdt_1min")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.environ.get("RESID_VOL_OUTPUT", os.path.join(out_dir, "residual_vol_ic.tsv"))
    tab.to_csv(out_path, sep="\t", index=False, float_format="%.4f")
    print(f"\n[residual_vol_ic] wrote {out_path}")

    h30 = tab[tab["horizon"] == 30].sort_values("abs_vol_te", ascending=False)
    cols = ["feature", "family", "kind", "ic_dir_te", "ic_vol_te", "mi_dir_te", "mi_vol_te", "flag"]
    print("\n=== Residual features @ h=30 — IC_dir vs IC_vol (descending |IC_vol|) ===")
    print(h30[cols].to_string(index=False))

    # Headline contrast: mean |IC| dir vs vol, by kind
    print("\n=== Headline: mean |IC_test| by kind (all horizons) ===")
    g = tab.groupby("kind").agg(
        n=("feature", "size"),
        mean_abs_ic_dir=("abs_dir_te", "mean"),
        mean_abs_ic_vol=("abs_vol_te", "mean"),
        mean_mi_dir=("mi_dir_te", "mean"),
        mean_mi_vol=("mi_vol_te", "mean"),
    )
    print(g.to_string())

    print("\n=== flag summary @ h=30 ===")
    print(h30["flag"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
