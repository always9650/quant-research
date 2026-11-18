"""`SingleTargetEnv` 的 reset／step 不變量、動作遮罩與 episode 結束條件（合成資料，不讀 `Datas/`、不連 DB）。

每個測試的 docstring 寫明它鎖住 `docs/action_space.md`「Episode 生命週期」的哪一節。
"""
import numpy as np
import pandas as pd
import pytest

from modules.account import AccountManager
from modules.broker import Broker
from modules.env import SingleTargetEnv
from modules.expert_feedback import make_expert_feedback
from modules.params import Hyperparameters
from modules.trading_rules import TradingRules

N_BARS = 60
SLIDE_WINDOW = 5
N_FEATURES = 3
SELL, BUY, HOLD = 0, 1, 2


def make_hp(*, direction="long_short", env_mode="single_longShort", bankruptcy_threshold=0.0):
    hp = Hyperparameters()
    hp.data.slide_window = SLIDE_WINDOW
    hp.data.enable_data_process = False
    hp.data.enable_data_augmentation = False
    hp.trade.settlement_times = []
    hp.data.train_segment_ratio = 1.0          # 不切段：episode 走完整份資料
    hp.trade.allow_day_trading = True
    hp.trade.trading_direction = direction
    hp.trade.bankruptcy_threshold = bankruptcy_threshold
    hp.trade.position_ratio = 0.5
    hp.network.env_mode = env_mode
    return hp


def synthetic_frame(n=N_BARS, seed=0):
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=n, freq="1h"),
        "Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close,
    })
    for i in range(N_FEATURES):
        df[f"feat_{i}"] = rng.normal(0, 1, n)
    return df


def make_env(hp=None, n=N_BARS, action_masks=None):
    hp = hp or make_hp()
    account = AccountManager(
        initial_cash=hp.initial_balance, leverage=hp.leverage,
        margin_ratio=hp.margin_ratio, trading_cost_rate=hp.trading_cost,
    )
    broker = Broker(
        account=account, trading_rules=TradingRules(hyperparameters=hp), hyperparameters=hp,
        datetime_series=pd.Series([], dtype="datetime64[ns]"),
        Sell=SELL, Buy=BUY, Hold=HOLD, Fail=0, Success=1,
    )
    return SingleTargetEnv(
        account=account, broker_module=broker,
        expert_feedback_module=make_expert_feedback(hp),
        total_feature_dim=N_FEATURES, buy=BUY, sell=SELL, hold=HOLD, hp=hp,
        initial_balance=hp.initial_balance, slide_window=SLIDE_WINDOW, mode="train",
        datas={"SYN": synthetic_frame(n)},
        action_masks=action_masks,
    )


def valid(env):
    mask = env.action_masks()
    return {a for a in (SELL, BUY, HOLD) if mask[a]}


# ── §E1 reset ─────────────────────────────────────────────────────────────────

def test_reset_observation_shape_and_initial_state():
    """§E1：obs 形狀 = observation_space；current_step 從 slide_window 起；帳戶與紀錄清空。"""
    env = make_env()
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (SLIDE_WINDOW, N_FEATURES + 2)
    assert obs.dtype == np.float32
    assert info["active_data_symbol"] == "SYN"
    assert env.current_step == SLIDE_WINDOW
    assert env.account.position == 0.0
    assert env.account.cash == env.account.initial_cash
    assert env.trade_log == [] and env.portfolio_value_history == []
    assert np.all(obs[:, -2:] == 0.0)


def test_reset_clears_previous_episode():
    """§E1：第二次 reset 會清掉上一個 episode 的持倉、交易紀錄與淨值歷史。"""
    env = make_env()
    env.reset(seed=0)
    env.step(np.array([BUY]))
    assert env.account.position != 0.0
    env.reset(seed=0)
    assert env.account.position == 0.0
    assert env.account.cash == env.account.initial_cash
    assert env.trade_log == [] and env.portfolio_value_history == []
    assert env.current_step == SLIDE_WINDOW


def test_reset_rejects_data_shorter_than_window():
    """§E1：資料長度 < slide_window → ValueError。"""
    env = make_env(n=SLIDE_WINDOW - 1)
    with pytest.raises(ValueError):
        env.reset(seed=0)


def test_step_before_reset_raises():
    """§E1：未 reset 就 step → ValueError。"""
    env = make_env()
    with pytest.raises(ValueError):
        env.step(np.array([HOLD]))


# ── §E2 動作遮罩 ───────────────────────────────────────────────────────────────

def test_mask_long_short_follows_position():
    """§E2：long_short 無倉可買可賣；持多只能 sell；持空只能 buy；hold 永遠合法。"""
    env = make_env()
    env.reset(seed=0)
    assert valid(env) == {SELL, BUY, HOLD}
    env.step(np.array([BUY]))
    assert env.account.position > 0
    assert valid(env) == {SELL, HOLD}
    env.step(np.array([SELL]))
    assert env.account.position == 0.0
    env.step(np.array([SELL]))
    assert env.account.position < 0
    assert valid(env) == {BUY, HOLD}


def test_mask_long_only():
    """§E2：long 模式無倉只能 buy；持多只能 sell；不會開空。"""
    env = make_env(make_hp(direction="long", env_mode="single_long"))
    env.reset(seed=0)
    assert valid(env) == {BUY, HOLD}
    env.step(np.array([BUY]))
    assert valid(env) == {SELL, HOLD}


def test_mask_length_with_leverage_dimension():
    """§E2：*_leverage 模式的 mask = 3 ＋ 槓桿檔數，槓桿維度全為 True。"""
    hp = make_hp(env_mode="single_longShort_leverage")
    env = make_env(hp)
    env.reset(seed=0)
    n_lev = len(hp.trade.leverage_levels)
    mask = env.action_masks()
    assert len(mask) == 3 + n_lev
    assert all(mask[3:])
    assert len(make_env().action_masks()) == 3


class SpyMasks:
    """記錄 env 傳給遮罩的 entry_dt；不禁止任何動作。"""

    def __init__(self):
        self.seen_entry_dt = []

    def get_forbidden_actions(self, current_dt, entry_dt, position):
        self.seen_entry_dt.append(entry_dt)
        return []


def test_mask_receives_broker_entry_datetime():
    """§E2：當沖／隔夜遮罩拿到的 entry_dt 就是 broker 的進場時間——
    無倉時為 None，持倉後等於 `Broker.entry_datetime`（防止屬性改名後靜默退回 None、遮罩失效）。"""
    spy = SpyMasks()
    env = make_env(action_masks=spy)
    env.reset(seed=0)
    env.action_masks()
    assert spy.seen_entry_dt[-1] is None
    env.step(np.array([BUY]))
    assert env.account.position > 0
    env.action_masks()
    entry = env.broker_module.entry_datetime
    assert entry is not None
    assert spy.seen_entry_dt[-1] == entry


# ── §E3 step ──────────────────────────────────────────────────────────────────

def test_step_advances_and_records_one_row():
    """§E3：每步 current_step +1、trade_log 與淨值歷史各 +1；淨值 = 以當根 Close 計的 portfolio_value。"""
    env = make_env()
    env.reset(seed=0)
    for k, action in enumerate([BUY, HOLD, SELL, HOLD], start=1):
        t = env.current_step
        close = float(env.current_data.iloc[t]["Close"])
        obs, reward, terminated, truncated, info = env.step(np.array([action]))
        assert env.current_step == t + 1
        assert len(env.trade_log) == len(env.portfolio_value_history) == k
        assert env.portfolio_value_history[-1] == pytest.approx(env.broker_module.portfolio_value(close))
        assert env.trade_log[-1]["current_price"] == close
        assert obs.shape == env.observation_space.shape
        assert not terminated and not truncated


def test_observation_position_flag_tracks_sign():
    """§E3：obs 最後一列的 position_flag = 持倉正負號。"""
    env = make_env()
    env.reset(seed=0)
    obs, *_ = env.step(np.array([BUY]))
    assert obs[-1, N_FEATURES] == 1.0
    obs, *_ = env.step(np.array([SELL]))
    assert obs[-1, N_FEATURES] == 0.0
    obs, *_ = env.step(np.array([SELL]))
    assert obs[-1, N_FEATURES] == -1.0


# ── §E4 結束條件 ───────────────────────────────────────────────────────────────

def test_truncated_at_end_of_data_then_frozen():
    """§E4：走到資料尾端 truncated；之後再 step 不推進、reward 0、terminated=True。"""
    env = make_env()
    env.reset(seed=0)
    steps = 0
    truncated = False
    while not truncated:
        _, _, terminated, truncated, info = env.step(np.array([HOLD]))
        assert not terminated
        steps += 1
    assert steps == len(env.current_data) - SLIDE_WINDOW == N_BARS - SLIDE_WINDOW
    assert "final_trade_log" in info
    t = env.current_step
    _, reward, terminated, truncated, _ = env.step(np.array([BUY]))
    assert (reward, terminated, truncated) == (0.0, True, False)
    assert env.current_step == t
    assert env.account.position == 0.0


def test_terminated_on_bankruptcy_with_penalty():
    """§E4／accounting §3：淨值低於門檻即 terminated，reward 加 bankruptcy_penalty + 比例損失。"""
    hp = make_hp(bankruptcy_threshold=1.5)       # 初始淨值即低於 1.5 倍初始現金
    env = make_env(hp)
    env.reset(seed=0)
    _, _, terminated, truncated, info = env.step(np.array([HOLD]))
    assert terminated and not truncated
    assert env.done
    assert info["expert_rewards"]["bankruptcy_penalty"] == pytest.approx(hp.feedback.bankruptcy_penalty)
