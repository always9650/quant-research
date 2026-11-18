"""V1／V2／V3 processor 的輸出形狀與無未來資料檢查（合成 OHLC，不讀 `Datas/`、不連 DB）。

每個測試的 docstring 寫明它鎖住 `docs/processors.md`「輸出契約」的哪一節。
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor import RealTimeDataProcessor
from modules.processors.realtime_dataprocessor_v2 import RealTimeDataProcessorV2
from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3

N_BARS = 400
CUT = 300
PRICE_COLS = ["Date", "Open", "High", "Low", "Close"]

PROCESSORS = pytest.mark.parametrize(
    "cls", [RealTimeDataProcessor, RealTimeDataProcessorV2, RealTimeDataProcessorV3],
    ids=["v1", "v2", "v3"],
)


def ohlc(n=N_BARS, seed=0):
    """合成 OHLC（無 Volume 欄，避開 V1 的已知欄數限制）。"""
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    return pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=n, freq="1h"),
        "Open": close + rng.normal(0, 0.1, n),
        "High": close + 0.6, "Low": close - 0.6, "Close": close,
    })


def run(cls, df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proc = cls(Hyperparameters())
        return proc, proc.process(df.copy())


def feature_cols(out):
    return [c for c in out.columns if c not in PRICE_COLS]


def values(frame, cols):
    return frame[cols].to_numpy(dtype=np.float64)


@PROCESSORS
def test_output_shape_matches_warmup_and_num_columns(cls):
    """§P1：輸出列數 = 輸入 − warmup_period；特徵欄數 = num_columns；欄名不重複。"""
    proc, out = run(cls, ohlc())
    assert len(out) == N_BARS - proc.warmup_period
    assert len(feature_cols(out)) == proc.num_columns
    assert out.columns.is_unique
    assert all(c in out.columns for c in PRICE_COLS)


@PROCESSORS
def test_output_is_finite_and_deterministic(cls):
    """§P1：輸出不含 NaN／inf；同一輸入兩次輸出逐位相同。"""
    _, a = run(cls, ohlc())
    _, b = run(cls, ohlc())
    assert np.isfinite(values(a, feature_cols(a))).all()
    pd.testing.assert_frame_equal(a, b)


@PROCESSORS
def test_truncating_future_rows_leaves_past_unchanged(cls):
    """§P2：輸入截斷在 CUT 列後再處理，共同日期的每一列、每一欄都與完整資料的結果相同。"""
    df = ohlc()
    _, full = run(cls, df)
    _, part = run(cls, df.iloc[:CUT])
    cols = feature_cols(part)
    common = part["Date"][part["Date"].isin(full["Date"])]
    assert len(common) == len(part)
    np.testing.assert_allclose(
        full.set_index("Date").loc[common, cols].to_numpy(dtype=np.float64),
        part.set_index("Date").loc[common, cols].to_numpy(dtype=np.float64),
        rtol=0, atol=1e-9,
    )


@PROCESSORS
def test_perturbing_future_prices_leaves_past_unchanged(cls):
    """§P2：只改第 CUT 列以後的價格（乘上隨機倍數），CUT 以前的輸出不變。"""
    df = ohlc()
    shocked = df.copy()
    factor = 1.0 + np.random.default_rng(1).normal(0, 0.05, N_BARS - CUT)
    for col in ("Open", "High", "Low", "Close"):
        shocked.loc[CUT:, col] = shocked.loc[CUT:, col].to_numpy() * factor
    _, base = run(cls, df)
    _, alt = run(cls, shocked)
    cols = feature_cols(base)
    past = (base["Date"] < df["Date"].iloc[CUT]).to_numpy()
    np.testing.assert_allclose(
        values(base[past], cols), values(alt[past], cols), rtol=0, atol=1e-9,
    )
    # 健全性：未來段的特徵確實因擾動而改變（否則上面的比較沒有意義）
    assert not np.allclose(values(base[~past], cols), values(alt[~past], cols))
