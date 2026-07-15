"""Shared helpers for Layer 1 feature diagnostics."""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure project root is on the import path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.load_data import (  # noqa: E402
    DataLoader,
    split_df_by_date,
    split_df_by_rate,
)
from modules.params import Hyperparameters  # noqa: E402
from modules.processors.realtime_dataprocessor import RealTimeDataProcessor  # noqa: E402
from modules.processors.realtime_dataprocessor_v2 import (  # noqa: E402
    RealTimeDataProcessorV2,
)
from modules.processors.realtime_dataprocessor_v3 import (  # noqa: E402
    RealTimeDataProcessorV3,
)
from modules.processors.realtime_dataprocessor_v3_mtf import (  # noqa: E402
    RealTimeDataProcessorV3MTF,
)
from modules.processors.realtime_dataprocessor_v4 import (  # noqa: E402
    RealTimeDataProcessorV4,
)
from modules.processors.realtime_dataprocessor_v5 import (  # noqa: E402
    RealTimeDataProcessorV5,
)


SplitKey = str  # 'Train' | 'Validation' | 'Test'


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def items(self) -> Iterable[Tuple[SplitKey, pd.DataFrame]]:
        yield "Train", self.train
        yield "Validation", self.validation
        yield "Test", self.test


def build_processor(hp: Hyperparameters):
    """Instantiate processor based on hp.data.processor_version."""
    version = getattr(hp.data, "processor_version", "v1")
    if version == "v5":
        return RealTimeDataProcessorV5(hp)
    if version == "v4":
        return RealTimeDataProcessorV4(hp)
    if version == "v3_mtf":
        return RealTimeDataProcessorV3MTF(hp)
    if version == "v3":
        return RealTimeDataProcessorV3(hp)
    if version == "v2":
        return RealTimeDataProcessorV2(hp)
    return RealTimeDataProcessor(hp)


def load_and_process_symbol(
    hp: Hyperparameters, symbol: str
) -> Optional[Splits]:
    """Load RAW data for a single symbol, split, then run the configured processor.

    `force_raw=True` is mandatory here — diagnostics must run on raw OHLC
    so the processor can compute features cleanly. Without this, when
    `enable_data_process=False` is set in the config (default for btcusdt_1min),
    the loader would return already-processed cache and `processor.process()`
    would double-process / crash on the wrong column schema.

    Returns None if no raw data found.
    """
    loader = DataLoader(hp)
    processor = build_processor(hp)

    raw_df: Optional[pd.DataFrame] = None
    for df, sym in loader.load_stocks([symbol], force_raw=True):
        if sym == symbol and not df.empty:
            raw_df = df
            break
    if raw_df is None:
        return None

    train_part = split_df_by_date(
        raw_df, end=hp.train_end_date, column_name="Date"
    )
    train_df, valid_df = split_df_by_rate(train_part, hp.train_valid_split_rate)
    test_df = split_df_by_date(
        raw_df, start=hp.test_start_date, column_name="Date"
    )

    train_proc = processor.process(train_df.copy())
    valid_proc = processor.process(valid_df.copy())
    test_proc = processor.process(test_df.copy())

    return Splits(train=train_proc, validation=valid_proc, test=test_proc)


def feature_columns_of(df: pd.DataFrame) -> List[str]:
    """Identify feature columns: drop OHLCV + Date."""
    skip = {"Date", "Open", "High", "Low", "Close", "Volume"}
    return [c for c in df.columns if c not in skip]


def compute_log_returns(close: pd.Series, horizon: int) -> pd.Series:
    """Future log return horizon bars ahead — log(close_{t+h} / close_t)."""
    future = close.shift(-horizon)
    ratio = future / close.replace(0, np.nan)
    return np.log(ratio).replace([np.inf, -np.inf], np.nan)


def compute_label(
    close: pd.Series,
    horizon: int,
    *,
    cost: float = 0.0,
    vol_window: int = 0,
    vol_min_periods: Optional[int] = None,
    clip_k: float = 0.0,
    hard_limit: float = 0.0,
) -> pd.Series:
    """Cost-aware, risk-normalized, bounded forward log-return label.

    A drop-in, parameterized generalization of :func:`compute_log_returns`.
    With all knobs at their defaults it returns exactly the raw signed forward
    log return (``log(close_{t+h} / close_t)``), so the baseline is recoverable.

    The four transforms are applied in this order, each guarding a distinct
    failure mode discussed in the IC-label design review:

    1. ``hard_limit`` — STRUCTURAL clip (data hygiene). Exchange daily price
       limits (TW ±10%) make moves beyond the limit physically impossible on a
       1-bar daily label; anything larger is a split/bad-tick artifact. Pass the
       per-day limit as a fraction (e.g. ``0.10``); it is compounded over the
       horizon (``cap = horizon * log1p(hard_limit)``). Only justified where a
       real exchange rule exists — NOT a free winsorizer for US/crypto.
    2. ``cost`` — ECONOMIC deadband (round-trip cost as a return fraction, e.g.
       ``0.006`` for TW incl. tax). A move you cannot clear after round-trip cost
       is economically zero, so ``r → sign(r)·max(|r|−cost, 0)``. This kills the
       "sub-cost noise counts as a win" optimism bias. It mutates the LABEL for
       all rows (no sample is dropped) → no look-ahead selection on the target.
    3. ``vol_window`` — RISK normalization. Divide by the horizon-scaled per-bar
       volatility ``σ·√h`` (σ = rolling std of 1-bar log returns over the past
       ``vol_window`` bars, strictly backward-looking → no leakage). Makes the
       label comparable across assets and regimes; this is the term that lets a
       cross-asset pool rank features fairly. ``0`` disables it.
    4. ``clip_k`` — winsorize the (vol-normalized, if enabled) label at ±clip_k.
       The vol-relative alternative to a fixed-% bound for markets with no
       exchange limit. ``0`` disables it.

    Spearman IC is invariant to global monotone maps but NOT to the row-wise
    vol division (σ varies in time) nor to the deadband (ties at 0) — so unlike
    a pure clip, transforms 2-3 genuinely re-rank the target and can move IC.
    """
    future = close.shift(-horizon)
    r = np.log(future / close.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

    if hard_limit and hard_limit > 0:
        cap = horizon * math.log1p(hard_limit)
        r = r.clip(lower=-cap, upper=cap)

    if cost and cost > 0:
        c = math.log1p(cost)  # express round-trip cost in log-return units
        r = np.sign(r) * (r.abs() - c).clip(lower=0.0)

    if vol_window and vol_window > 0:
        mp = vol_min_periods if vol_min_periods is not None else max(2, vol_window // 2)
        bar_ret = np.log(close / close.shift()).replace([np.inf, -np.inf], np.nan)
        sigma = bar_ret.rolling(vol_window, min_periods=mp).std()
        denom = (sigma * math.sqrt(horizon)).replace(0, np.nan)
        r = r / denom

    if clip_k and clip_k > 0:
        r = r.clip(lower=-clip_k, upper=clip_k)

    return r.replace([np.inf, -np.inf], np.nan)


def compute_realized_vol(close: pd.Series, horizon: int) -> pd.Series:
    """Future realized volatility over the next `horizon` bars — the MAGNITUDE target.

        RV_t = sqrt( Σ_{i=1..h} r_{t+i}^2 ),   r = 1-bar log return.

    This is the natural pairing for residual / filter "noise" features. A feature
    can have IC≈0 against the SIGNED forward return (`compute_log_returns`) yet
    rank-correlate strongly with this RV target — that gap is exactly the
    volatility-clustering (GARCH) signal the directional-IC studies are blind to.

    Spearman IC is invariant to the sqrt (monotone), so sum-of-squares vs RV give
    identical IC; the sqrt only spreads the histogram for the MI estimate. The
    target at bar t uses only bars (t, t+h] → forward-looking target, never leaks
    backward into the feature.
    """
    r = np.log(close / close.shift()).replace([np.inf, -np.inf], np.nan)
    r2 = r.pow(2)
    mp = max(2, horizon // 2)
    # reverse-roll = forward sum: at bar t this sums r2[t .. t+h-1]; shift(-1) → r2[t+1 .. t+h]
    fwd_sumsq = r2[::-1].rolling(window=horizon, min_periods=mp).sum()[::-1].shift(-1)
    return np.sqrt(fwd_sumsq).replace([np.inf, -np.inf], np.nan)


def spearman_ic(feature: pd.Series, target: pd.Series) -> float:
    """Spearman rank correlation; NaN-safe; returns 0.0 if degenerate."""
    s = pd.concat([feature, target], axis=1).dropna()
    if len(s) < 30:
        return 0.0
    ranks = s.rank()
    # Pearson on ranks == Spearman
    x = ranks.iloc[:, 0].values
    y = ranks.iloc[:, 1].values
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman_ic_and_n(feature: pd.Series, target: pd.Series) -> Tuple[float, int]:
    """Spearman IC plus the paired (non-NaN) sample count.

    Same computation as :func:`spearman_ic`, but also returns the number of
    overlapping paired observations so callers can apply an overlap correction
    when assessing significance. Returns (0.0, n) on degenerate input.
    """
    s = pd.concat([feature, target], axis=1).dropna()
    n = len(s)
    if n < 30:
        return 0.0, n
    ranks = s.rank()
    x = ranks.iloc[:, 0].values
    y = ranks.iloc[:, 1].values
    if x.std() == 0 or y.std() == 0:
        return 0.0, n
    return float(np.corrcoef(x, y)[0, 1]), n


def _norm_cdf(x: float) -> float:
    """Standard normal CDF via stdlib erf (no scipy dependency)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def ic_pvalue(ic: float, n: int, horizon: int) -> float:
    """Two-sided p-value for a Spearman IC under overlapping forward returns.

    The target is an ``horizon``-bar forward return, so consecutive rows share
    ``horizon - 1`` bars of their look-ahead window → the IC's naive standard
    error is understated and significance overstated. We deflate the sample size
    to the non-overlapping effective count ``n_eff = n / horizon`` and run the
    Fisher z-transform test:

        z = arctanh(ic),  se = 1 / sqrt(n_eff - 3),  stat = |z| / se

    Returns 1.0 (no evidence) when the effective sample is too small or the IC
    is degenerate.
    """
    if not np.isfinite(ic) or n <= 0:
        return 1.0
    n_eff = n / max(1, horizon)
    if n_eff <= 4 or abs(ic) >= 1.0:
        return 1.0
    z = math.atanh(max(-0.999999, min(0.999999, float(ic))))
    se = 1.0 / math.sqrt(n_eff - 3.0)
    stat = abs(z) / se
    p = 2.0 * (1.0 - _norm_cdf(stat))
    return float(min(1.0, max(0.0, p)))


def benjamini_hochberg(pvals: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment → q-values, same order as input.

    NaN p-values pass through as NaN and are excluded from the ranking/count.
    The returned q-values are clipped to [0, 1] and enforced monotone.
    """
    p = np.asarray(list(pvals), dtype=float)
    q = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    pm = p[finite]
    m = len(pm)
    if m == 0:
        return q
    order = np.argsort(pm)
    ranked = pm[order]
    adj = ranked * m / np.arange(1, m + 1)
    # enforce monotonicity scanning from the largest p downwards
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m)
    out[order] = adj
    q[finite] = out
    return q


def rolling_spearman_ic(
    feature: pd.Series, target: pd.Series, window: int = 1000
) -> pd.Series:
    """Rolling Spearman IC, NaN-padded for rows < window."""
    s = pd.concat([feature, target], axis=1)
    s.columns = ["x", "y"]
    out = s["x"].rolling(window).corr(s["y"])
    return out


def mutual_information(
    x: np.ndarray, y: np.ndarray, bins: int = 20
) -> float:
    """Histogram-based MI estimate (no sklearn dependency)."""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 30:
        return 0.0
    if x.std() == 0 or y.std() == 0:
        return 0.0
    hist_xy, _, _ = np.histogram2d(x, y, bins=bins)
    hist_x = hist_xy.sum(axis=1)
    hist_y = hist_xy.sum(axis=0)
    total = hist_xy.sum()
    if total == 0:
        return 0.0
    p_xy = hist_xy / total
    p_x = hist_x / total
    p_y = hist_y / total

    nz = p_xy > 0
    px_py = np.outer(p_x, p_y)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.where(nz & (px_py > 0), np.log(p_xy / px_py), 0.0)
    return float(np.sum(p_xy * log_term))


def write_report_section(
    output_path: str, section_md: str, append: bool = False
) -> None:
    """Write or append a markdown section to the report file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    mode = "a" if append and os.path.exists(output_path) else "w"
    with open(output_path, mode, encoding="utf-8") as f:
        if mode == "w":
            f.write(f"# Feature Diagnostics Report\n\n")
            f.write(f"_Generated at: {datetime.now().isoformat(timespec='seconds')}_\n\n")
        f.write(section_md)
        if not section_md.endswith("\n"):
            f.write("\n")


def default_horizons() -> List[int]:
    """Forecast horizons (in bars) for IC computation."""
    return [1, 5, 30, 60, 240]


def auto_report_path(
    config_name: str, output: Optional[str], default_basename: str
) -> str:
    """Resolve output path. If output is None, auto-pick under autoresearch/."""
    if output:
        return output
    base = os.path.join(
        PROJECT_ROOT, "autoresearch", "feature_diag", config_name
    )
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, default_basename)
