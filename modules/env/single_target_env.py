"""single_target_env.py

SingleTargetEnv — 單標的物環境。

支援模式：single_long / single_longShort / single_long_leverage / single_longShort_leverage

資料選取策略由 hp.data flags 決定：
  enable_data_augmentation or enable_data_process == True
    → _select_with_processing()   訓練時增強＋處理，評估時快取處理（適合 1DAY 少量資料）
  兩個 flag 皆為 False
    → _select_without_processing() 直接讀取，可依 segment_ratio 隨機切段（適合 1MIN 大量資料）
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List, Tuple

from gymnasium import spaces

from modules.env.base_trading_env import BaseTradingEnv, _LOG_KEYS, LIQUIDATION_ACTION_TYPE


# ══════════════════════════════════════════════════════════════════════════════
# SingleTargetEnv
# ══════════════════════════════════════════════════════════════════════════════

class SingleTargetEnv(BaseTradingEnv):
    """單標的物環境，支援 single_long / single_longShort / *_leverage 模式。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        has_leverage = 'leverage' in self.env_mode
        if has_leverage:
            n_lev = len(self.leverage_levels)
            self.action_space = spaces.MultiDiscrete([3, n_lev])
        else:
            self.action_space = spaces.MultiDiscrete([3])

    # ── 資料選取 ──────────────────────────────────────────────────────────────

    def _select_data(self) -> Tuple[pd.DataFrame, str]:
        if self._active_key:
            symbol = self._active_key
        else:
            symbol = self.np_random.choice(list(self.datas.keys()))

        needs_processing = (
            getattr(self.hp, 'enable_data_augmentation', False)
            or getattr(self.hp, 'enable_data_process', False)
        )
        if needs_processing:
            return self._select_with_processing(symbol)
        return self._select_without_processing(symbol)

    def _select_with_processing(self, symbol: str) -> Tuple[pd.DataFrame, str]:
        """訓練時增強＋處理，評估時快取處理（1DAY 少量資料適用）。"""
        if self.mode == "train" and self.hp.enable_data_augmentation:
            df = self.data_augmentation.augment_data(self.datas[symbol])
            df = self.data_processor.process(df)
        elif not self.hp.enable_data_process:
            df = self.datas[symbol].copy()
            df.reset_index(drop=True, inplace=True)
        else:
            if symbol in self._processed_data_cache:
                df = self._processed_data_cache[symbol]
            else:
                df = self.data_processor.process(self.datas[symbol])
                self._processed_data_cache[symbol] = df

        return self._apply_drop_columns(df), symbol

    def _select_without_processing(self, symbol: str) -> Tuple[pd.DataFrame, str]:
        """直接讀取，train/valid 依 segment_ratio 隨機切段（1MIN 大量資料適用）。"""
        # C6: 不在此處對整張 (數百萬列) frame 做 .copy()；只在實際取用的片段上
        # 由 .reset_index(drop=True) 產生一次副本，省去每次 reset 的全量 deep-copy。
        base = self.datas[symbol]

        if self.mode == "valid":
            ratio = getattr(self.hp.data, 'valid_segment_ratio', 1 / 12)
        elif self.mode == "train":
            ratio = getattr(self.hp.data, 'train_segment_ratio', 1.0)
        else:
            return self._apply_drop_columns(base.reset_index(drop=True)), symbol

        if ratio < 1.0:
            total = len(base)
            seg = int(total * ratio)
            if seg < self.slide_window:
                raise ValueError(f"數據片段長度 ({seg}) < 滑動窗口 ({self.slide_window})。")
            max_start = total - seg
            # C4b: 使用 Gymnasium seeded RNG（self.np_random）而非全域 np.random，
            # 確保相同 hp.seed 可重現 segment 選取。
            start = int(self.np_random.integers(0, max_start + 1))
            df = base.iloc[start:start + seg].reset_index(drop=True)
        else:
            df = base.reset_index(drop=True)

        return self._apply_drop_columns(df), symbol

    # ── action 解析 ───────────────────────────────────────────────────────────

    def _parse_action(self, action) -> Tuple[int, int]:
        if hasattr(action, '__len__') and len(action) >= 2:
            return int(action[0]), int(action[1])
        return int(action[0]) if hasattr(action, '__len__') else int(action), 0

    # ── step ─────────────────────────────────────────────────────────────────

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        if self.done:
            obs = self._get_observation().copy()
            return obs, 0.0, True, False, {"message": "已結束，請呼叫 reset()。"}

        if self.current_data is None:
            raise ValueError("current_data 為空，請先呼叫 reset()。")

        current_state = self.current_data.iloc[self.current_step]
        prev_state = self.current_data.iloc[self.current_step - 1] if self.current_step > 0 else None
        prev_prev_state = self.current_data.iloc[self.current_step - 2] if self.current_step > 1 else None

        prev_realized_pnl = self.account.realized_pnl
        prev_position = self.account.position

        action_idx, leverage_idx = self._parse_action(action)
        if 'leverage' in self.env_mode:
            leverage = float(self.leverage_levels[leverage_idx])
        else:
            leverage = float(self.hp.leverage)

        # ── Isolated margin: step 起點先扣 funding fee，再以 bar low/high 判定 intra-bar 強平 ──
        funding_fee = 0.0
        liquidation_triggered = False
        liq_reward_adj = 0.0
        margin_mode = getattr(self.hp.trade, 'margin_mode', 'cross')

        if margin_mode == "isolated":
            # 同步 leverage 給 broker（liq 計算需要）
            self.broker_module.account.leverage = leverage
            current_dt = self.datetime.iloc[self.current_step]

            funding_fee = self.broker_module.apply_funding_fee(
                current_dt, float(current_state['Close']),
            )

            if getattr(self.hp.trade, 'enable_intra_bar_liquidation', True):
                liq_price = self.broker_module.check_intra_bar_liquidation(
                    float(current_state['Low']), float(current_state['High']),
                )
                if liq_price is not None:
                    self.broker_module.force_liquidate(liq_price)
                    liquidation_triggered = True
                    liq_reward_adj = float(self.hp.feedback.liquidation_penalty)

        if self.target_state:
            # target-state 語義（reward_dist v2）：action 直接選目標倉位 {0:SHORT,1:FLAT,2:LONG}
            trade_success, trade_amount, action_type = self.broker_module.execute_target(
                target_idx=action_idx,
                current_price=current_state['Close'],
                current_step=self.current_step,
                leverage=leverage,
            )
        else:
            trade_success, trade_amount, action_type = self.broker_module.execute(
                action_idx=action_idx,
                current_price=current_state['Close'],
                current_step=self.current_step,
                leverage=leverage,
            )

        # 本 step 發生強平時，覆寫 action_type 標記（predict_action 仍保留 RL 原本預測）
        if liquidation_triggered:
            action_type = LIQUIDATION_ACTION_TYPE

        acc = self.broker_module.account_state(current_state['Close'])
        current_position = acc['position']

        step_realized_pnl = self.account.realized_pnl - prev_realized_pnl
        # target-state 語義下翻轉（+X→−Y 同 step）亦視為完成一筆交易（平倉腿已實現損益）
        is_flip = self.target_state and (prev_position * current_position < 0)
        is_complete_trade = (prev_position != 0 and current_position == 0) or is_flip
        per_unit_pnl = step_realized_pnl / abs(prev_position) if is_complete_trade and prev_position != 0 else 0.0

        vol_window = getattr(self.hp, 'profit_factor_volatility_window', 60)
        start = max(0, self.current_step - vol_window)
        hl_window = (
            self.current_data.iloc[start:self.current_step]['High'] -
            self.current_data.iloc[start:self.current_step]['Low']
        )

        total_assets = acc['portfolio_value']
        self.portfolio_value_history.append(total_assets)

        # Trial 008: 追蹤進場 PV，用於 _build_position_state 計算 unrealized_pnl_pct
        # target-state 翻轉（is_flip）視為新倉進場，重設 entry PV
        if (prev_position == 0 and current_position != 0) or is_flip:
            self._position_entry_pv = total_assets
        elif current_position == 0:
            self._position_entry_pv = None

        account_info = {
            'cash': self.account.cash,
            'initial_balance': self.account.initial_cash,
            'total_pnl': acc['total_pnl'],
            'per_unit_pnl': per_unit_pnl,
            'is_complete_trade': is_complete_trade,
            'previous_position': prev_position,
            'current_position': current_position,
            'hl_window': hl_window,
            'portfolio_history': self.portfolio_value_history,
            'current_dt': self.datetime.iloc[self.current_step],
        }

        reward, expert_rewards = 0.0, {}
        if trade_success:
            reward, expert_rewards = self.expert_feedback_module.calculate_reward(
                current_state=current_state,
                action=action_idx,
                account_info=account_info,
                previous_state=prev_state,
                previous_previous_state=prev_prev_state,
            )
            # hold 且無倉時覆寫 reward 為 0，消除無交易期累積干擾
            # 仍呼叫 calculate_reward 以保持 drawdown 內部狀態同步
            # 例外：combined_v2 的 HOLD_FLAT 桶刻意對無倉 hold 給 reward，不覆寫
            feedback_type = getattr(self.hp.feedback, 'feedback_type', '')
            if self.target_state:
                # target 語義的「無倉 hold」= 選 FLAT 且前後皆無倉（FLAT 平倉步不歸零）
                from modules.action_masks import TARGET_FLAT
                is_idle_hold = (action_idx == TARGET_FLAT
                                and prev_position == 0.0 and current_position == 0.0)
            else:
                is_idle_hold = (action_idx == self.hold and current_position == 0.0)
            if is_idle_hold and feedback_type != 'combined_v2':
                reward, expert_rewards = 0.0, {}

        # 兩種模式皆檢查 is_bankrupt — 作為預算底線（budget floor）：
        # 累積虧損超過 bankruptcy_threshold 即提前結束 episode，避免無止盡學習錯誤策略。
        # 分工：liquidation = Binance 交易規定（per-event reward 懲罰，本身不終止 episode）
        #       is_bankrupt = 預算護欄（PV 跌破閾值才終止）。兩者可同步觸發。
        episode_terminated = acc['is_bankrupt'] or acc['is_unable_to_trade']

        if episode_terminated:
            pv = acc['portfolio_value']
            proportional_loss = (pv - self.account.initial_cash) / self.account.initial_cash
            # A4：feedback 的 per-step reward 已累積 realized PnL（如 raw_pnl）時，
            # proportional_loss 會與已累積的 step reward 雙重計虧損 → flag 開時略過，只留 flat penalty。
            if (getattr(self.hp.feedback, 'fix_terminal_pnl_double_count', False)
                    and getattr(self.expert_feedback_module, 'reward_accumulates_pnl', False)):
                proportional_loss = 0.0
            bankruptcy_penalty_value = self.hp.feedback.bankruptcy_penalty + proportional_loss
            reward += bankruptcy_penalty_value
            expert_rewards['bankruptcy_penalty'] = float(bankruptcy_penalty_value)

        # Isolated 強平的 reward 懲罰（強平本身不終止 episode；若同步觸發 is_bankrupt 則疊加）
        reward += liq_reward_adj
        if liquidation_triggered:
            expert_rewards['liquidation_penalty'] = float(liq_reward_adj)

        if abs(reward) < 1e-10:
            reward = 0.0

        new_obs = self._get_observation().copy()

        next_step = self.current_step + 1
        terminated = episode_terminated
        truncated = next_step >= len(self.current_data)
        self.done = terminated or truncated

        step_data = {
            "step": self.current_step,
            "Date": current_state['Date'],
            "predict_action": action_idx,
            "reward": reward,
            "action_type": action_type,
            "trade_success": trade_success,
            "trade_amount": trade_amount,
            "current_cash": acc['cash'],
            "current_position": acc['position'],
            "current_price": current_state['Close'],
            "total_pnl": acc['total_pnl'],
            "total_assets": total_assets,
            "liquidation_triggered": liquidation_triggered,
            "funding_fee": funding_fee,
        }
        log_row = {k: step_data[k] for k in _LOG_KEYS}
        if getattr(self.hp.feedback, 'save_expert_rewards_csv', False) and expert_rewards:
            log_row.update(expert_rewards)
        self.trade_log.append(log_row)

        self.current_step = next_step

        info = {**step_data, "expert_rewards": expert_rewards}
        if self.mode == 'evaluate':
            info["valid_actions"] = self.get_valid_actions()

        if self.done:
            if self.hp.mode == 'evaluate':
                self.save_result()
            info["final_trade_log"] = self.trade_log
            info["final_portfolio_value_history"] = self.portfolio_value_history
            info["final_dates"] = self.datetime

        return new_obs, reward, terminated, truncated, info
