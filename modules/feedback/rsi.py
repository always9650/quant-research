"""rsi.py

RSI Reward Shaping — 以 RSI_20 超買/超賣訊號為唯一依據的方向性 reward shaping。

設計動機（autoresearch/feature_diag/btcusdt_1min/kline_signal_accuracy.md）：
  BTCUSDT 1min 上 RSI 規則（`RSI_20 < 0.30` → buy；`RSI_20 > 0.70` → sell）
  去重配對後 win_rate 約 66–69%、total_pnl 為正；MACD（RSI_Momentum 穿 0）win_rate
  僅 ~43%、total_pnl 為負。故新版 reward shaping 只取 RSI、捨棄 MACD / K 線型態。

與舊 kline.py `_evaluate_rsi_signal` 的差異：
  - 舊版動作碼錯置（把 action==2 當 sell，實際 2 是 HOLD），且未讀 trading_direction。
  - 本檔以 BUY=1 / SELL=0 / HOLD=2 正確動作碼，並依「開倉 / 平倉 / 有倉 hold /
    無倉 hold」四桶 × 部位方向 × trading_direction 給分。

RSI_20 在 V2 processor 屬 `_NORMALIZE_SKIP_PREFIXES`（前綴 "RSI_"），cache 內維持
raw [0,1]，故門檻 0.30 / 0.70 可直接套用，無須自行重算 RSI。

輸出 score ∈ [-1, 1]：方向正確 → +strength；方向錯誤 → -strength；中性區 → 0。
strength 為連續值（RSI 偏離門檻越深越大），提供平滑梯度。
"""

import math

from modules.params import Hyperparameters


# 動作碼（對齊 modules/action_masks.py:138）
BUY, SELL, HOLD = 1, 0, 2


class RSIRewardShaping:
    """RSI 超買/超賣訊號的方向性 reward shaping（無內部狀態，stateless）。"""

    def __init__(self, hyperparameters: Hyperparameters):
        self.oversold = float(getattr(hyperparameters, 'combined_v2_rsi_oversold', 0.30))
        self.overbought = float(getattr(hyperparameters, 'combined_v2_rsi_overbought', 0.70))
        self.invert = bool(getattr(hyperparameters, 'combined_v2_rsi_invert', False))

    def reset(self):
        """無狀態，保留介面一致性。"""
        pass

    def _signal(self, rsi: float):
        """回傳 (zone, strength)。zone ∈ {'buy','sell','neutral'}，strength ∈ [0,1]。"""
        if rsi is None or not math.isfinite(rsi):
            return 'neutral', 0.0
        if rsi < self.oversold:
            denom = self.oversold if self.oversold > 0 else 1.0
            return 'buy', min(max((self.oversold - rsi) / denom, 0.0), 1.0)
        if rsi > self.overbought:
            denom = (1.0 - self.overbought) if self.overbought < 1.0 else 1.0
            return 'sell', min(max((rsi - self.overbought) / denom, 0.0), 1.0)
        return 'neutral', 0.0

    def shaping_score(
        self,
        rsi: float,
        bucket: str,
        pos_sign: int,
        trading_direction: str,
    ) -> float:
        """依「桶 × 部位方向 × trading_direction」計算 RSI shaping 分數。

        Args:
            rsi: 當前 raw RSI_20（[0,1]）。
            bucket: 'open' / 'close' / 'hold_pos' / 'hold_flat'。
            pos_sign: 部位方向；open/hold_pos 用 current_position 號，close 用
                previous_position 號；hold_flat 不使用（傳 0）。
            trading_direction: 'long' / 'long_short'。

        Returns:
            score ∈ [-1, 1]。
        """
        zone, strength = self._signal(rsi)
        if zone == 'neutral':
            return 0.0

        # buy-zone（超賣）利多單；sell-zone（超買）利空單。
        # invert=True：bug_001 T04 trend-follow 反向（超賣利空 / 超買利多）。
        if bucket == 'open':
            # 開多（pos_sign>0）：超賣為對；開空（pos_sign<0）：超買為對。
            correct = (zone == 'buy') if pos_sign > 0 else (zone == 'sell')
            if self.invert:
                correct = not correct
            return strength if correct else -strength

        if bucket == 'hold_pos':
            # 持多：超賣續抱為對；持空：超買續抱為對。
            correct = (zone == 'buy') if pos_sign > 0 else (zone == 'sell')
            if self.invert:
                correct = not correct
            return strength if correct else -strength

        if bucket == 'close':
            # 平多（pos_sign>0）：超買時平為對；平空（pos_sign<0）：超賣時平為對。
            correct = (zone == 'sell') if pos_sign > 0 else (zone == 'buy')
            if self.invert:
                correct = not correct
            return strength if correct else -strength

        if bucket == 'hold_flat':
            # 無倉：超賣有 buy 訊號卻 hold → 漏接，懲罰。
            # invert=True：反向定義「漏接」—— 超賣應觀望、超買應觀望。
            if zone == 'buy':
                return strength if self.invert else -strength
            # 超買有 sell 訊號：long_short 可開空 → 漏接懲罰；long-only 無合法動作 → 0。
            if trading_direction == 'long_short':
                return strength if self.invert else -strength
            return 0.0

        return 0.0
