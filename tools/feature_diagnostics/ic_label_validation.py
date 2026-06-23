"""Cross-market validation of the parameterized IC label (`compute_label`).

Question being tested
---------------------
Does swapping the raw signed forward log return (`compute_log_returns`) for a
cost-aware / risk-normalized / bounded label (`compute_label`) materially change
how features rank across US equities, TW equities, and crypto — and does it do
so in a coherent, per-market way?

Method
------
For each market we POOL several symbols (raw OHLC → processor V3 features) and
compute one Spearman IC per feature against each label variant. Pooling is the
relevant test for the cross-asset-comparability claim: the raw label mixes
incompatible per-symbol scales, while the vol-normalized label should let the
pool rank features fairly. We then compare, per (market × horizon × variant):

  * mean_abs_ic / n_strong (|IC| ≥ 0.02)  — aggregate ranking *power*
  * rank_corr_vs_baseline                 — did the feature *ordering* move?

Label variants (the "parameterization" the review proposed):
  L0_baseline   raw signed forward log return                  (== compute_log_returns)
  L1_cost       + round-trip cost deadband                     (economic relevance)
  L2_userspec   + fixed daily %-bound + 1-week vol window      (user's literal spec)
  L3_principled + long vol window + vol-relative clip          (+ TW hard limit only)

This is an IN-SAMPLE label-design diagnostic (we compare label definitions, not
generalization), so no train/test split is applied.

Run:
  uv run python tools/feature_diagnostics/ic_label_validation.py
  uv run python tools/feature_diagnostics/ic_label_validation.py --markets us crypto
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.load_data import DataLoader  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402
from modules.processors.realtime_dataprocessor_v3 import (  # noqa: E402
    RealTimeDataProcessorV3,
)

from tools.feature_diagnostics._lib import (  # noqa: E402
    compute_label,
    feature_columns_of,
    spearman_ic_and_n,
    write_report_section,
)

UNIVERSAL = os.path.join(PROJECT_ROOT, "Datas", "universal")

# 12 TW daily symbols confirmed present in tw_daily.bars (~3500 daily bars each).
TW_SYMBOLS = [
    "9933.tw", "4104.tw", "6024.tw", "1218.tw", "2607.tw", "2812.tw",
    "2015.tw", "8131.tw", "1506.tw", "1227.tw", "1103.tw", "3052.tw",
]

# Per-market parameterization. cost / hard_limit are RETURN fractions.
#   bars_per_week = trading bars in one calendar week (the user's vol-window tier
#   for >=1h bars); vol_long = a statistically-stable quarter-ish window.
MARKET_PARAMS = {
    "us":     dict(cost=0.0010, hard_limit=0.20, bars_per_week=5,  vol_long=60),
    "tw":     dict(cost=0.0060, hard_limit=0.10, bars_per_week=5,  vol_long=60),
    "crypto": dict(cost=0.0010, hard_limit=0.0,  bars_per_week=7,  vol_long=60),
}

HORIZONS = [5, 20]          # daily bars: ~1 week, ~1 month
STRONG_IC = 0.02            # |IC| threshold matching ic_analyzer's HIGHPOWER gate


def variants_for(market: str) -> Dict[str, dict]:
    p = MARKET_PARAMS[market]
    return {
        "L0_baseline": {},
        "L1_cost": dict(cost=p["cost"]),
        # user's literal spec: fixed daily %-bound + one-week vol window + cost
        "L2_userspec": dict(
            cost=p["cost"], hard_limit=p["hard_limit"], vol_window=p["bars_per_week"]
        ),
        # principled: cost + long vol window + vol-relative winsorize; hard limit
        # ONLY where a real exchange rule exists (TW). clip_k in vol units.
        "L3_principled": dict(
            cost=p["cost"],
            vol_window=p["vol_long"],
            clip_k=4.0,
            hard_limit=(p["hard_limit"] if market == "tw" else 0.0),
        ),
    }


def load_raw_npy(path: str) -> pd.DataFrame:
    cols = open(path[:-4] + ".txt").read().split()
    arr = np.load(path, allow_pickle=True)
    df = pd.DataFrame(arr, columns=cols)
    df["Date"] = pd.to_datetime(df["Date"], unit="s")
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def market_symbols(market: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(UNIVERSAL, "*_1day.npy")))
    if market == "crypto":
        return [f for f in files if os.path.basename(f).endswith("USDT_1day.npy")]
    if market == "us":
        return [f for f in files if not os.path.basename(f).endswith("USDT_1day.npy")]
    return TW_SYMBOLS  # tw → loaded via SQL, not files


def build_processor():
    hp = Hyperparameters()
    hp.data.processor_version = "v3"
    hp.data.enable_data_volume = True
    hp.data.kline_freq = "1DAY"
    return RealTimeDataProcessorV3(hp=hp)


def load_tw_raw(symbol: str) -> Optional[pd.DataFrame]:
    hp = Hyperparameters()
    hp.data.kline_freq = "1DAY"
    hp.data.data_from = "SQL"
    hp.data.symbols = [symbol]
    loader = DataLoader(hp)
    for df, sym in loader.load_stocks([symbol], force_raw=True):
        if df is not None and not df.empty:
            df = df.copy()
            df["Date"] = pd.to_datetime(df["Date"])
            for c in ("Open", "High", "Low", "Close", "Volume"):
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            return df
    return None


def process_market(market: str) -> Tuple[List[pd.DataFrame], List[str]]:
    """Return per-symbol processed DataFrames + the common feature column list."""
    proc = build_processor()
    frames, feat_sets = [], []
    if market == "tw":
        for sym in TW_SYMBOLS:
            raw = load_tw_raw(sym)
            if raw is None or len(raw) < 300:
                print(f"  [skip] {sym}: no/short data")
                continue
            pr = proc.process(raw.copy())
            frames.append(pr)
            feat_sets.append(set(feature_columns_of(pr)))
            print(f"  loaded tw {sym}: {len(pr)} bars")
    else:
        for path in market_symbols(market):
            sym = os.path.basename(path).replace("_1day.npy", "")
            raw = load_raw_npy(path)
            if len(raw) < 300:
                print(f"  [skip] {sym}: short ({len(raw)})")
                continue
            pr = proc.process(raw.copy())
            frames.append(pr)
            feat_sets.append(set(feature_columns_of(pr)))
            print(f"  loaded {market} {sym}: {len(pr)} bars")
    if not frames:
        return [], []
    common = sorted(set.intersection(*feat_sets))
    return frames, common


def pooled_ic(frames: List[pd.DataFrame], feats: List[str], market: str,
              horizon: int, variant_kwargs: dict) -> Dict[str, float]:
    """Pool all symbols, one Spearman IC per feature vs the variant's label."""
    feat_pool: Dict[str, List[pd.Series]] = {f: [] for f in feats}
    label_pool: List[pd.Series] = []
    for df in frames:
        close = df["Close"].reset_index(drop=True)
        label = compute_label(close, horizon, **variant_kwargs)
        label_pool.append(label)
        for f in feats:
            feat_pool[f].append(df[f].reset_index(drop=True))
    label_all = pd.concat(label_pool, ignore_index=True)
    out = {}
    for f in feats:
        fa = pd.concat(feat_pool[f], ignore_index=True)
        ic, _ = spearman_ic_and_n(fa, label_all)
        out[f] = ic
    return out


def summarize(ic_map: Dict[str, float], baseline_map: Optional[Dict[str, float]]) -> dict:
    feats = sorted(ic_map.keys())
    vals = np.array([ic_map[f] for f in feats], dtype=float)
    absv = np.abs(vals)
    finite = absv[np.isfinite(absv)]
    s = {
        "n_features": len(feats),
        "mean_abs_ic": float(np.nanmean(absv)) if len(finite) else float("nan"),
        "median_abs_ic": float(np.nanmedian(absv)) if len(finite) else float("nan"),
        "max_abs_ic": float(np.nanmax(absv)) if len(finite) else float("nan"),
        "n_strong": int(np.nansum(absv >= STRONG_IC)),
        "top_feature": feats[int(np.nanargmax(absv))] if len(finite) else "",
        "top_ic": float(vals[int(np.nanargmax(absv))]) if len(finite) else float("nan"),
    }
    if baseline_map is not None:
        common = [f for f in feats if f in baseline_map]
        a = np.array([ic_map[f] for f in common], dtype=float)
        b = np.array([baseline_map[f] for f in common], dtype=float)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 5 and a[m].std() > 0 and b[m].std() > 0:
            ra = pd.Series(a[m]).rank().values
            rb = pd.Series(b[m]).rank().values
            s["rank_corr_vs_baseline"] = float(np.corrcoef(ra, rb)[0, 1])
        else:
            s["rank_corr_vs_baseline"] = float("nan")
        base_mean = np.nanmean(np.abs(b))
        s["mean_abs_ic_ratio"] = (
            s["mean_abs_ic"] / base_mean if base_mean > 0 else float("nan")
        )
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", nargs="+", default=["us", "tw", "crypto"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_path = args.out or os.path.join(
        PROJECT_ROOT, "autoresearch", "feature_diag", "ic_label_validation",
        "ic_label_validation.md",
    )
    tsv_path = out_path.replace(".md", ".tsv")

    rows = []
    md = ["## IC Label Validation — cost-aware / vol-normalized / bounded\n\n"]
    md.append(
        "Pooled Spearman IC per feature (processor V3), per market × horizon × "
        f"label variant. `n_strong` = #features with |IC| ≥ {STRONG_IC}. "
        "`rank_corr` = Spearman corr of the per-feature IC vector vs L0_baseline "
        "(1.0 ⇒ ordering unchanged). `ratio` = mean_abs_ic / baseline.\n\n"
    )

    for market in args.markets:
        print(f"=== processing market: {market} ===")
        frames, feats = process_market(market)
        if not frames:
            print(f"  no data for {market}; skipping")
            continue
        n_sym = len(frames)
        n_rows = sum(len(f) for f in frames)
        p = MARKET_PARAMS[market]
        md.append(
            f"### {market.upper()}  ({n_sym} symbols, {n_rows} pooled bars, "
            f"{len(feats)} features)\n"
        )
        md.append(
            f"params: cost={p['cost']:.4f}, hard_limit={p['hard_limit']:.2f}, "
            f"vol_week={p['bars_per_week']}, vol_long={p['vol_long']}\n\n"
        )
        variants = variants_for(market)
        for h in HORIZONS:
            baseline_map = None
            md.append(f"**horizon = {h} bars**\n\n")
            md.append(
                "| variant | mean\\|IC\\| | median | max | n_strong | top feature (IC) | rank_corr | ratio |\n"
                "|---|---:|---:|---:|---:|---|---:|---:|\n"
            )
            for vname, vkw in variants.items():
                ic_map = pooled_ic(frames, feats, market, h, vkw)
                if vname == "L0_baseline":
                    baseline_map = ic_map
                s = summarize(ic_map, None if vname == "L0_baseline" else baseline_map)
                rc = s.get("rank_corr_vs_baseline", float("nan"))
                rr = s.get("mean_abs_ic_ratio", float("nan"))
                md.append(
                    f"| {vname} | {s['mean_abs_ic']:.4f} | {s['median_abs_ic']:.4f} | "
                    f"{s['max_abs_ic']:.4f} | {s['n_strong']} | "
                    f"{s['top_feature']} ({s['top_ic']:.3f}) | "
                    f"{rc:.3f} | {rr:.3f} |\n"
                )
                rows.append({
                    "market": market, "horizon": h, "variant": vname,
                    "n_symbols": n_sym, "n_features": s["n_features"],
                    "mean_abs_ic": s["mean_abs_ic"], "median_abs_ic": s["median_abs_ic"],
                    "max_abs_ic": s["max_abs_ic"], "n_strong": s["n_strong"],
                    "top_feature": s["top_feature"], "top_ic": s["top_ic"],
                    "rank_corr_vs_baseline": rc, "mean_abs_ic_ratio": rr,
                })
            md.append("\n")

    write_report_section(out_path, "".join(md), append=False)
    os.makedirs(os.path.dirname(tsv_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False)
    print(f"\nwrote report → {out_path}")
    print(f"wrote tsv    → {tsv_path}")


if __name__ == "__main__":
    main()
