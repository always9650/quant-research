"""TradeConfig, NetworkConfig and PPOConfig (moved out of modules/params.py)."""
import datetime
from dataclasses import dataclass, field
from typing import Literal, List, Tuple


@dataclass
class TradeConfig:
    trading_direction: Literal["long", "long_short"] = field(
        default="long",
        metadata={"說明": "交易方向：'long' 做多，'long_short' 多空皆可。"})
    leverage: float = field(
        default=1.0,
        metadata={"說明": "槓桿倍數。"})
    leverage_levels: Tuple[int, ...] = field(
        default=(1, 5, 10, 20, 50, 100),
        metadata={"說明": "離散化的槓桿等級。"})
    position_ratio: float = field(
        default=0.85,
        metadata={"說明": "開倉時使用的倉位比例。"})
    trading_cost: float = field(
        default=0.0005,
        metadata={"說明": "每次交易的成本百分比。"})
    slippage_rate: float = field(
        default=0.0002,
        metadata={"說明": "滑點百分比。"})
    initial_balance: float = field(
        default=10000.0,
        metadata={"說明": "初始資金。"})
    margin_ratio: float = field(
        default=0.004,
        metadata={"說明": "維持保證金率（MMR）。0.0 = 不啟用爆倉機制（現貨模擬）；"
                  "期貨模擬建議設為 0.004（Binance BTCUSDT 最低層 0.4%）。"})
    bankruptcy_threshold: float = field(
        default=0.2,
        metadata={"說明": "提前終止閾值。portfolio_value < initial_cash * bankruptcy_threshold 時視為破產。"
                  "0.0 = 不啟用（維持現行 cash<0 邏輯）；預設 0.2 = 淨值低於初始資金 20% 時提前終止。"})
    annual_risk_free_rate: float = field(
        default=0.005,
        metadata={"說明": "年化無風險利率。"})
    periods_per_year: int = field(
        default=0,
        metadata={"說明": "年化因子（Sharpe/Sortino 用每日報酬年化的週期數）。"
                  "0 = 自動：symbol 含 'USDT'（虛擬貨幣，全年無休）→ 365；其餘（台股等）→ 252。"
                  ">0 = 顯式指定，覆寫自動判斷。注意 CAGR 仍用日曆年 365.25，不受此參數影響。"})
    min_trade_size: float = field(
        default=0.001,
        metadata={"說明": "最小交易量。"})
    max_trade_volume: int = field(
        default=int(1e8),
        metadata={"說明": "最大名義價值。"})
    allow_day_trading: bool = field(
        default=False,
        metadata={"說明": "是否允許當日沖銷。True=當沖/crypto（觸發Rule A）；False=波段/長線（觸發Rule C）。"})
    min_holding_period: int = field(
        default=0,
        metadata={"說明": "最少持倉步數（cooldown，bug_001 T08 / H-B3）。"
                  "開倉後 N 步內 mask 平倉動作；預設 0 = 停用（向後相容）。"
                  "對 1MIN k 線 = 分鐘數。"})
    allow_short_selling: bool = field(
        default=False,
        metadata={"說明": "是否做空。"})
    settlement_times: List[str] = field(
        default_factory=lambda: ['00:00', '08:00', '16:00'],
        metadata={"說明": "特定結算時間列表，格式為 HH:MM。"})
    funding_rate_window_minutes: int = field(
        default=15,
        metadata={"說明": "距離資金費率結算時間多少分鐘內視為接近結算，預設 15 分鐘。"})
    force_close_window_minutes: int = field(
        default=1,
        metadata={"說明": "[A類業務規則|單位:分鐘] Rule A 結算前「強制平倉」觸發視窗（T-此值內有倉→mask hold+同向加碼）。"
                  "預設來源：action_masks.py 原 hardcoded window_minutes=1（T-1min）。"
                  "非 1MIN K 線（如 2MIN bar）應放大此值，否則強平觸發視窗會落在 bar 之間而失效。"})
    margin_mode: Literal["cross", "isolated"] = field(
        default="isolated",
        metadata={"說明": "保證金模式。isolated=逐倉（強平該倉，cash 保留，episode 續行）；"
                  "cross=全倉（沿用 is_bankrupt → episode terminate 舊行為）。"})
    enable_intra_bar_liquidation: bool = field(
        default=True,
        metadata={"說明": "isolated 模式下，是否用 bar low/high 即時判定強平（True 仿 Binance mark price）。"
                  "False = 僅以 step 收盤價判定。"})
    funding_rate: float = field(
        default=0.0001,
        metadata={"說明": "永續合約 funding rate。每命中 settlement_times 時點，"
                  "扣 abs(position)*price*funding_rate 至 realized_pnl。"})
    enable_funding_rate: bool = field(
        default=True,
        metadata={"說明": "是否啟用 funding rate 扣費（非永續合約如台股應設 False）。"})
    num_action_space: int = field(
        default=3,
        metadata={"說明": "動作空間數量（2 或 3）。"})

    def __post_init__(self):
        if not (1.0 <= self.leverage <= 100.0):
            raise ValueError("leverage 必須在 1.0 到 100.0 之間。")
        if not (0.0 < self.position_ratio <= 1.0):
            raise ValueError("position_ratio 必須在 0.0 到 1.0 之間。")
        if not (1 <= self.funding_rate_window_minutes <= 120):
            raise ValueError("funding_rate_window_minutes 必須在 1 到 120 分鐘之間。")
        if self.margin_mode not in ("cross", "isolated"):
            raise ValueError("margin_mode 必須為 'cross' 或 'isolated'。")
        if self.funding_rate < 0:
            raise ValueError("funding_rate 不可為負。")
        if self.settlement_times:
            for time_str in self.settlement_times:
                try:
                    datetime.datetime.strptime(time_str, "%H:%M")
                except ValueError:
                    raise ValueError(f"結算時間 '{time_str}' 格式不正確，應為 HH:MM。")


@dataclass
class NetworkConfig:
    env_mode: Literal[
        "single_long", "single_longShort",
        "single_long_leverage", "single_longShort_leverage",
        "multi_long", "multi_longShort",
        "multi_long_leverage", "multi_longShort_leverage",
    ] = field(
        default="single_long",
        metadata={"說明": "環境模式，決定 action space 與網路架構。"})
    m_target: int = field(
        default=1,
        metadata={"說明": "Multi 系列同時考慮的標的物數量。"})
    nn_model_type: Literal["Transformer", "LSTM"] = field(
        default="Transformer",
        metadata={"說明": "神經網路模型類型。"})
    mlp_head_layers: int = field(
        default=2,
        metadata={"說明": "Actor-Critic MLP head 層數。"})
    mlp_head_hidden_dim: int = field(
        default=128,
        metadata={"說明": "Actor-Critic MLP head 每層隱藏單元數。"})
    transformer_hidden_dim: int = field(
        default=128,
        metadata={"說明": "Transformer 隱藏層維度。"})
    transformer_num_heads: int = field(
        default=4,
        metadata={"說明": "Transformer 注意力頭數。"})
    transformer_num_layers: int = field(
        default=2,
        metadata={"說明": "Transformer 編碼器層數。"})
    transformer_dim_feedforward: int = field(
        default=512,
        metadata={"說明": "Transformer 前饋網路維度。"})
    transformer_dropout_rate: float = field(
        default=0.1,
        metadata={"說明": "Transformer Dropout 率。"})
    transformer_num_cross_layers: int = field(
        default=2,
        metadata={"說明": "Transformer3D cross-asset attention 層數（multi_* 模式）。"})
    pooling_mode: Literal["mean", "last", "cls"] = field(
        default="mean",
        metadata={"說明": "Transformer 時序聚合方式：mean=平均池化；last=最後時間步；cls=CLS token。"})
    transformer_norm_first: bool = field(
        default=False,
        metadata={"說明": "True=Pre-LayerNorm（GPT-2 style，深層訓練穩定）；False=Post-LayerNorm（原始 Transformer）。"})
    lstm_hidden_size: int = field(
        default=256,
        metadata={"說明": "LSTM 隱藏層大小。"})
    lstm_num_layers: int = field(
        default=2,
        metadata={"說明": "LSTM 層數。"})
    lstm_dropout_rate: float = field(
        default=0.2,
        metadata={"說明": "LSTM Dropout 率。"})

    target_state_actions: bool = field(
        default=False,
        metadata={"說明": "reward_dist v2：target-state 動作語義。True 時 single 系列 action 直接選"
                  "目標倉位 {0:SHORT, 1:FLAT, 2:LONG}（dp_solver 編碼）；重複選同 target=hold（零成本）；"
                  "多空翻轉一 step 完成（2 legs 成本自動入帳）。預設 OFF 保持事件式 sell/buy/hold 語義。"})
    enable_aux_value_head: bool = field(
        default=False,
        metadata={"說明": "MCTS Oracle Phase 2：啟用 auxiliary V* prediction head。預設 OFF 保持 baseline。"})
    aux_value_target_dim: int = field(
        default=3,
        metadata={"說明": "Aux head 輸出維度。預設 3 對應 Phase 1 V*[SHORT,FLAT,LONG]；可參數化擴展。"})
    aux_value_hidden_layers: int = field(
        default=2,
        metadata={"說明": "Aux head MLP 隱藏層數。"})
    aux_value_hidden_dim: int = field(
        default=64,
        metadata={"說明": "Aux head 每層隱藏單元數。"})
    aux_value_dropout: float = field(
        default=0.0,
        metadata={"說明": "Aux head dropout。"})
    aux_value_loss_weight: float = field(
        default=0.1,
        metadata={"說明": "Aux loss 在總 loss 中的權重（λ_aux）。"})
    aux_value_oracle_signals_path: str = field(
        default="",
        metadata={"說明": "Phase 1 V* parquet 路徑，例如 autoresearch/btcusdt_1min_mcts_oracle/oracle_signals/BTCUSDT_1min_D60_train.parquet。空字串 = 不載入。"})
    aux_value_lookahead_D: int = field(
        default=60,
        metadata={"說明": "選用的 Phase 1 D 參數（30/60/120/240），需與 oracle_signals_path 對齊。"})
    aux_value_normalize: Literal["none", "zscore", "minmax"] = field(
        default="zscore",
        metadata={"說明": "V* targets 正規化方式。zscore 對訓練收斂最穩。"})

    # ── Stage 2 DQfD（PROMPT_stage2_dqfd_cell1515.md §9-3；flag-gated 預設關）──
    enable_dqfd_demo: bool = field(
        default=False,
        metadata={"說明": "Stage 2 DQfD：collect_rollouts 內 demo-action forcing（window 式）。"
                  "True 時 single 系列改用 MaskablePPOWithDemo；學習端仍為 env reward（非模仿 loss）。"
                  "與 enable_aux_value_head 互斥。預設 OFF 保持 baseline。"})
    dqfd_demo_path: str = field(
        default="",
        metadata={"說明": "demo parquet 路徑（tools/mcts_oracle/s2_make_demo.py 產）：欄位 ts（bar Date）、"
                  "demo_action（0/1/2 target-state id；-1=無 demo 覆蓋）。空字串 + enable_dqfd_demo=True → raise。"})
    dqfd_force_window: int = field(
        default=16,
        metadata={"說明": "單次強制窗長度（bars）。§9-3 預登記 16（≈4hr@15min，覆蓋 oracle (15,15) "
                  "med 持有的完整進出場段）。"})
    dqfd_p_start: float = field(
        default=0.02,
        metadata={"說明": "非強制狀態下每 step 進入強制窗的機率（退火前初值）。§9-3 預登記 0.02"
                  "（初始強制佔比 ≈ p·W/(1+p·W) ≈ 24%）。"})
    dqfd_anneal_end_steps: int = field(
        default=1_500_000,
        metadata={"說明": "p_start 線性退火至 0 的 timestep 終點。§9-3 預登記 1.5M（其後純 on-policy）。"})

    # ── Stage 4 BC 輔助損失（PROMPT_stage4 §C；用戶 2026-08-18 解禁 BC/模仿 loss；
    #    flag-gated 預設 0.0 = Stage 2 行為不變）──
    dqfd_bc_coef: float = field(
        default=0.0,
        metadata={"說明": "Stage 4 BC 輔助損失 λ_BC 初值：L = PPO_loss + λ_BC·CE(π(s), a_demo)，"
                  "樣本 = rollout 中 demo 可查表且 mask 合法的 bar。0 = 關（Stage 2 行為）。"
                  "§C 預登記 1.0；需 enable_dqfd_demo=True。"})
    dqfd_bc_coef_end: float = field(
        default=0.1,
        metadata={"說明": "λ_BC 線性退火終值；之後恆此值**不歸零**（保留機制，對照 Stage 2 "
                  "forcing 歸零→零保留教訓 L-S2-01）。§C 預登記 0.1。"})
    dqfd_bc_anneal_end_steps: int = field(
        default=1_500_000,
        metadata={"說明": "λ_BC 由 dqfd_bc_coef 線性退火至 dqfd_bc_coef_end 的 timestep 終點。"
                  "§C 預登記 1.5M（與 forcing 退火同窗）。"})
    dqfd_bc_use_weights: bool = field(
        default=False,
        metadata={"說明": "Stage 5 §8：BC 加權 CE（Σw·nll/Σw）。True 時 demo parquet 必須含 "
                  "bc_weight 欄（s5_make_demo.py 產）；False = Stage 4 行為 bit-for-bit 不變。"})

    # ── Stage 3 distill-then-finetune（PROMPT_stage3 §D；flag-gated 預設關）──
    enable_kl_anchor: bool = field(
        default=False,
        metadata={"說明": "Stage 3：π₀ warm-start + KL(π‖π₀) 錨 fine-tune。True 時 single 系列改用 "
                  "MaskablePPOWithKL（kl_anchor_init_path 的 policy 權重載入 + 凍結副本作錨）。"
                  "與 enable_aux_value_head / enable_dqfd_demo 互斥。預設 OFF 保持 baseline。"})
    kl_anchor_init_path: str = field(
        default="",
        metadata={"說明": "π₀ zip 路徑（tools/mcts_oracle/s3_distill.py 產出的 MaskablePPO 存檔）。"
                  "空字串 + enable_kl_anchor=True → raise。"})
    kl_anchor_beta: float = field(
        default=0.1,
        metadata={"說明": "KL 錨係數 β。§D 預登記 0.1 起、下限 0.02（<0.02 視為錨失效警報，"
                  "_build_model 會 raise）；非調參軸。"})


@dataclass
class PPOConfig:
    learning_rate: float = field(
        default=0.0003,
        metadata={"說明": "學習率。"})
    n_steps: int = field(
        default=2048,
        metadata={"說明": "每次 PPO 更新前收集的步數。"})
    batch_size: int = field(
        default=64,
        metadata={"說明": "Mini-batch 大小。"})
    n_epochs: int = field(
        default=10,
        metadata={"說明": "PPO 更新策略次數。"})
    gamma: float = field(
        default=0.99,
        metadata={"說明": "折扣因子。"})
    gae_lambda: float = field(
        default=0.95,
        metadata={"說明": "GAE lambda 參數。"})
    clip_range: float = field(
        default=0.2,
        metadata={"說明": "PPO 裁剪參數。"})
    ent_coef: float = field(
        default=0.01,
        metadata={"說明": "熵正則化係數。"})
    vf_coef: float = field(
        default=0.5,
        metadata={"說明": "價值損失係數。"})
    max_grad_norm: float = field(
        default=0.5,
        metadata={"說明": "梯度裁剪最大範數。"})
    total_timesteps: float = field(
        default=3e6,
        metadata={"說明": "訓練的總時間步數。"})
