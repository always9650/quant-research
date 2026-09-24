#!/usr/bin/env python
"""run.random_episode_start / run.min_episode_len 的平台測試（合成資料，不讀 Datas/、不連 DB）。

涵蓋 HH-37 / HH-44 審查要求的三件事：
  1. min_episode_len 大到抽樣區間為空 → ValueError（訊息帶 n / slide_window / min_episode_len）
  2. multi_* env_mode 且旗標為 True → NotImplementedError（MultiTargetEnv 未實作隨機起點）
  3. 旗標預設 False → reset() 後 current_step == _episode_start == slide_window（既有行為）
另加：旗標開啟且區間合法時起點確實落在 [slide_window, n − min_episode_len] 且可由 seed 重現。

執行：uv run python tests/test_random_episode_start.py
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # tests/ 位於 repo 根下一層
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

from modules.account import AccountManager               # noqa: E402
from modules.broker import Broker                        # noqa: E402
from modules.env import MultiTargetEnv, SingleTargetEnv  # noqa: E402
from modules.expert_feedback import make_expert_feedback  # noqa: E402
from modules.params import Hyperparameters               # noqa: E402
from modules.trading_rules import TradingRules           # noqa: E402

N_BARS = 600
SLIDE_WINDOW = 20
N_FEATURES = 3


def make_hp(**run_overrides):
    hp = Hyperparameters()
    hp.data.slide_window = SLIDE_WINDOW
    hp.data.enable_data_process = False
    hp.data.enable_data_augmentation = False
    hp.trade.settlement_times = []
    for k, v in run_overrides.items():
        setattr(hp.run, k, v)
    return hp


def synthetic_frame(n=N_BARS, seed=0):
    """已處理過的 DataFrame：價格欄 + N_FEATURES 個特徵欄（env 會剝掉價格欄）。"""
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=n, freq="1min"),
        "Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close,
    })
    for i in range(N_FEATURES):
        df[f"feat_{i}"] = rng.normal(0, 1, n)
    return df


def build_single_env(hp):
    account = AccountManager(
        initial_cash=hp.initial_balance, leverage=hp.leverage,
        margin_ratio=hp.margin_ratio, trading_cost_rate=hp.trading_cost, verbose=False,
    )
    broker = Broker(
        account=account, trading_rules=TradingRules(hyperparameters=hp), hyperparameters=hp,
        datetime_series=pd.Series([], dtype="datetime64[ns]"),
        Sell=0, Buy=1, Hold=2, Fail=0, Success=1,
    )
    return SingleTargetEnv(
        account=account, broker_module=broker,
        expert_feedback_module=make_expert_feedback(hp),
        total_feature_dim=N_FEATURES, buy=1, sell=0, hold=2, hp=hp,
        slide_window=SLIDE_WINDOW, mode="train", datas={"SYN": synthetic_frame()},
    )


def build_multi_env(hp):
    hp.network.env_mode = "multi_long"
    hp.network.m_target = 2
    account = AccountManager(
        initial_cash=hp.initial_balance, leverage=hp.leverage,
        margin_ratio=hp.margin_ratio, trading_cost_rate=hp.trading_cost, verbose=False,
    )
    broker = Broker(
        account=account, trading_rules=TradingRules(hyperparameters=hp), hyperparameters=hp,
        datetime_series=pd.Series([], dtype="datetime64[ns]"),
        Sell=0, Buy=1, Hold=2, Fail=0, Success=1,
    )
    return MultiTargetEnv(
        account=account, broker_module=broker,
        expert_feedback_module=make_expert_feedback(hp),
        total_feature_dim=N_FEATURES, buy=1, sell=0, hold=2, hp=hp,
        slide_window=SLIDE_WINDOW, mode="train",
        npy_array=np.zeros((2, N_BARS, N_FEATURES), dtype=np.float32),
        symbols=["A", "B"],
    )


# ── 測試 ──────────────────────────────────────────────────────────────────────

def test_default_off_keeps_fixed_start():
    """旗標預設 False：起點固定在 slide_window（既有行為不變）。"""
    hp = make_hp()
    assert hp.run.random_episode_start is False, "random_episode_start 的預設值必須是 False"
    env = build_single_env(hp)
    env.reset(seed=42)
    assert env.current_step == SLIDE_WINDOW, env.current_step
    assert env._episode_start == SLIDE_WINDOW, env._episode_start
    print("[ok] 預設關 → current_step == _episode_start == slide_window")


def test_min_episode_len_too_large_raises():
    """min_episode_len 大到 hi <= slide_window：raise ValueError，不靜默退回固定起點。"""
    hp = make_hp(random_episode_start=True, min_episode_len=N_BARS)
    env = build_single_env(hp)
    try:
        env.reset(seed=42)
    except ValueError as e:
        msg = str(e)
        for token in (str(N_BARS), str(SLIDE_WINDOW), "min_episode_len"):
            assert token in msg, f"錯誤訊息缺少 {token!r}：{msg}"
        print("[ok] min_episode_len 過大 → ValueError（訊息帶 n / slide_window / min_episode_len）")
        return
    raise AssertionError(f"預期 ValueError，但 reset() 正常返回（current_step={env.current_step}）")


def test_multi_target_env_raises():
    """multi_* env_mode 不走 base reset：旗標為 True 時明確 raise，不靜默無效。"""
    hp = make_hp(random_episode_start=True)
    env = build_multi_env(hp)
    try:
        env.reset(seed=42)
    except NotImplementedError as e:
        assert "single" in str(e), str(e)
        print("[ok] multi_* + 旗標開啟 → NotImplementedError")
        return
    raise AssertionError("預期 NotImplementedError，但 MultiTargetEnv.reset() 正常返回")


def test_multi_target_env_unaffected_when_off():
    """旗標關閉時 multi_* 既有行為不變（不因新檢查而誤擋）。"""
    env = build_multi_env(make_hp())
    env.reset(seed=42)
    assert env.current_step == SLIDE_WINDOW, env.current_step
    print("[ok] multi_* + 旗標關閉 → reset() 正常，起點仍為 slide_window")


def test_random_start_in_range_and_reproducible():
    """旗標開啟且區間合法：起點落在 [slide_window, n − min_episode_len] 且同 seed 可重現。"""
    min_len = 100
    hi = N_BARS - min_len
    starts = []
    for _ in range(2):
        env = build_single_env(make_hp(random_episode_start=True, min_episode_len=min_len))
        env.reset(seed=7)
        run = [env.current_step]
        for _ in range(9):
            env.reset()
            run.append(env.current_step)
        starts.append(run)
    for t0 in starts[0]:
        assert SLIDE_WINDOW <= t0 <= hi, f"起點 {t0} 超出 [{SLIDE_WINDOW}, {hi}]"
    assert starts[0] == starts[1], f"同 seed 起點不可重現：{starts[0]} vs {starts[1]}"
    assert len(set(starts[0])) > 1, f"起點未隨機化：{starts[0]}"
    print(f"[ok] 隨機起點落在 [{SLIDE_WINDOW}, {hi}]、同 seed 可重現：{starts[0]}")


def test_obs_buffer_aligned_to_start():
    """obs buffer 填 [t0 − slide_window, t0)，position 維度為 0。"""
    env = build_single_env(make_hp(random_episode_start=True, min_episode_len=100))
    obs, _ = env.reset(seed=7)
    t0 = env.current_step
    fd = env._data_array.shape[1]
    assert np.array_equal(obs[:, :fd], env._data_array[t0 - SLIDE_WINDOW:t0]), "obs buffer 未對齊 t0"
    assert (obs[:, fd:] == 0).all(), "position 維度應為 0"
    print(f"[ok] obs buffer == _data_array[t0−{SLIDE_WINDOW}:t0]（t0={t0}）")


if __name__ == "__main__":
    tests = [
        test_default_off_keeps_fixed_start,
        test_min_episode_len_too_large_raises,
        test_multi_target_env_raises,
        test_multi_target_env_unaffected_when_off,
        test_random_start_in_range_and_reproducible,
        test_obs_buffer_aligned_to_start,
    ]
    for t in tests:
        t()
    print(f"\n{len(tests)} passed")
