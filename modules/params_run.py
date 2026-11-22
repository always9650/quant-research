"""FeedbackConfig and RunConfig (moved out of modules/params.py)."""
import os
from dataclasses import dataclass, field
from typing import Optional, Literal, List

# tune 的搜尋預設（RunConfig.tune_* 與 modules/tuning.py 共用；依據見各欄位說明）
TUNE_N_TRIALS = 50
TUNE_LEARNING_RATE_RANGE = (1e-4, 1e-3)


@dataclass
class FeedbackConfig:
    feedback_type: Literal[
        "kline", "risk_adjusted", "combined",
        "risk_adjusted_sortino", "combined_sortino", "combined_v2",
        "raw_pnl", "raw_pnl_trade", "raw_pnl_dense",
    ] = field(
        default="kline",
        metadata={"說明": "獎勵函數類型。kline=K線規則；risk_adjusted=Sharpe-based；combined=kline+Sharpe；"
                  "risk_adjusted_sortino=Sortino-based（僅懲罰下行波動）；combined_sortino=kline+Sortino；"
                  "combined_v2=RSI shaping + Sortino 交易品質評估的四桶式組合；"
                  "raw_pnl=純 raw PnL 無 shaping（MCTS Oracle Phase 2，V* aux 啟用時必用，紅線 #4）；"
                  "raw_pnl_trade=trade-level 結算（僅平倉/翻轉步結算該筆 net PnL，Stage 2 §9-5 機制①，"
                  "可選配 enable_pnl_shaping 位勢 shaping 機制②）。"})
    expert_reward_weight_profit_factor: float = field(
        default=1.0,
        metadata={"說明": "盈虧因子獎勵權重。"})
    expert_reward_weight_rsi_signal: float = field(
        default=0.4,
        metadata={"說明": "RSI 信號獎勵權重。"})
    expert_reward_weight_macd_cross_signal: float = field(
        default=0.4,
        metadata={"說明": "MACD 交叉信號獎勵權重。"})
    expert_reward_weight_candlestick_pattern: float = field(
        default=0.3,
        metadata={"說明": "K 線型態獎勵權重。"})
    expert_rules_json_path: Optional[str] = field(
        default=None,
        metadata={"說明": "外部專家規則 JSON 路徑。"})
    expert_reward_hold_incentive: float = field(
        default=0.01,
        metadata={"說明": "持有獎勵值。"})
    expert_reward_hold_volatility_threshold: float = field(
        default=0.02,
        metadata={"說明": "觸發持有獎勵的波動率閾值。"})
    expert_reward_hold_upperbound: int = field(
        default=15,
        metadata={"說明": "連續持有獎勵次數上限。"})
    expert_reward_complete_trade: float = field(
        default=0.1,
        metadata={"說明": "完成交易獎勵。"})
    expert_reward_weight_complete_trade: float = field(
        default=0.2,
        metadata={"說明": "完成交易獎勵權重。"})
    expert_reward_weight_hold_incentive: float = field(
        default=0.1,
        metadata={"說明": "持有激勵獎勵權重。"})
    trade_profit_factor_method: Literal["open_price", "volatility"] = field(
        default='open_price',
        metadata={"說明": "利潤因子計算方法。"})
    profit_factor_volatility_window: int = field(
        default=60,
        metadata={"說明": "利潤因子波動率窗口。"})
    enable_log_expert_rewards: bool = field(
        default=True,
        metadata={"說明": "是否記錄 expert_rewards 分量至 TensorBoard（scalar + histogram）。"})
    save_expert_rewards_csv: bool = field(
        default=True,
        metadata={"說明": "evaluate 模式下，是否將 expert_rewards 分量欄位寫入 trade_log CSV。"})
    bankruptcy_penalty: float = field(
        default=-10.0,
        metadata={"說明": "episode 因破產終止時的一次性懲罰，疊加在最後一步的 reward 上。"})
    fix_terminal_pnl_double_count: bool = field(
        default=False,
        metadata={"說明": "A4：終端 bankruptcy penalty 去重複計。True 且 feedback 的 per-step reward "
                  "已累積 realized PnL（reward_accumulates_pnl=True，如 raw_pnl）時，終端不再加 "
                  "proportional_loss（避免累積虧損被計兩次），只保留 flat bankruptcy_penalty。"
                  "預設 False=既有行為。對 shaping feedback（combined_v2/sortino/kline）無作用（本就不重複）。"})
    liquidation_penalty: float = field(
        default=-2.0,
        metadata={"說明": "isolated 模式下單次強平的 reward 懲罰（episode 不終止，較 bankruptcy 輕）。"
                  "建議探索範圍 [-5.0, -0.5]。"})
    drawdown_penalty_weight: float = field(
        default=0.1,
        metadata={"說明": "每 step 的最大回撤連續懲罰係數。0.0 = 不啟用。"
                  "公式：-drawdown_penalty_weight * (peak - portfolio_value) / peak。"})
    risk_sharpe_weight: float = field(
        default=1.0,
        metadata={"說明": "RiskAdjustedFeedback 中 Sharpe 獎勵的權重。"})
    risk_drawdown_weight: float = field(
        default=1.0,
        metadata={"說明": "RiskAdjustedFeedback 中回撤懲罰的權重。"})
    combined_alpha: float = field(
        default=0.5,
        metadata={"說明": "CombinedFeedback 中 kline 與 risk 混合比例。"})
    enable_risk_reward_only_on_close: bool = field(
        default=False,
        metadata={"說明": "啟用後 RiskAdjustedFeedback 的 realized P&L 部分僅在 is_complete_trade=True 時計算為 "
                  "(close_pv - entry_pv) / entry_pv；其他 step realized 部分為 0。drawdown 部分仍每 step 計算。"})
    risk_daily_sharpe_weight: float = field(
        default=0.0,
        metadata={"說明": "每日收盤時以當日 intraday step returns 計算 Sharpe 並給予獎勵的權重。0.0 = 停用。"})
    # ── Stage 2 §9-5 機制②：potential-based shaping（flag-gated 預設關；僅 raw_pnl_trade 讀取）──
    enable_pnl_shaping: bool = field(
        default=False,
        metadata={"說明": "Stage 2 §9-5：potential-based shaping r_shape = c·(γ·Φ_{t+1} − Φ_t)，"
                  "Φ = 𝟙[有倉]·σ̂/σ̄（σ̂ = B2 同管線 GBDT 幅度回歸，offline 物化）。"
                  "Ng 定理保最優解不變；σ̂ 僅入 reward 不入 obs。預設 OFF。"})
    pnl_shaping_coef: float = field(
        default=0.0003,
        metadata={"說明": "shaping 係數 c。§9-5 預登記 0.0003（≈ 典型 B2 單筆 trade reward ~3e-3 的 10%），"
                  "非調參軸。"})
    pnl_shaping_sigma_path: str = field(
        default="",
        metadata={"說明": "σ̂ parquet 路徑（s2_make_demo.py 產）：欄位 ts、sigma_hat、sigma_bar（train 段 median，"
                  "常數欄）。enable_pnl_shaping=True 且空字串 → raise。"})
    risk_weekly_sharpe_weight: float = field(
        default=0.0,
        metadata={"說明": "每週最後一 bar 時以本週日報酬序列計算 Sharpe 並給予獎勵的權重。0.0 = 停用。"})
    risk_monthly_sharpe_weight: float = field(
        default=0.0,
        metadata={"說明": "每月最後一 bar 時以本月日報酬序列計算 Sharpe 並給予獎勵的權重。0.0 = 停用。"})
    risk_sharpe_min_periods: int = field(
        default=5,
        metadata={"說明": "計算週期性 Sharpe 所需的最少資料點數；不足時該週期返回 0.0。"})
    risk_sortino_weight: float = field(
        default=1.0,
        metadata={"說明": "RiskAdjustedSortinoFeedback 中 per-step return 獎勵的權重（鏡射 risk_sharpe_weight）。"})
    risk_daily_sortino_weight: float = field(
        default=0.0,
        metadata={"說明": "每日收盤計算當日 intraday step returns 的 Sortino 獎勵權重；0.0 = 停用。"})
    risk_weekly_sortino_weight: float = field(
        default=0.0,
        metadata={"說明": "每週最後一 bar 以本週日報酬序列計算 Sortino 獎勵權重；0.0 = 停用。"})
    risk_monthly_sortino_weight: float = field(
        default=0.0,
        metadata={"說明": "每月最後一 bar 以本月日報酬序列計算 Sortino 獎勵權重；0.0 = 停用。"})
    risk_sortino_min_periods: int = field(
        default=5,
        metadata={"說明": "計算週期性 Sortino 所需的最少資料點數；不足時該週期返回 0.0。"})
    risk_hold_decay: float = field(
        default=0.7,
        metadata={"說明": "RiskAdjustedSortinoFeedback hold-streak EMA 的衰減常數 r1（r2 = 1 - r1）。"
                  "持倉中 hold step 用 un_norman(t) = r1·un_norman(t-1) + r2·per_step_return_norm(t)；"
                  "r1↓ 短線 profit-taking；r1↑ 趨勢跟隨。建議探索範圍 [0.5, 0.99]。"})
    risk_return_scale: float = field(
        default=0.05,
        metadata={"說明": "tanh 正規化的 scale 參數，代表「一筆正常好交易的 portfolio 報酬率」。"
                  "BTC 50x 建議 0.05（0.1% BTC 走勢 → 5% PV → tanh(1)≈0.76）；"
                  "TSMC 1x 建議 0.005。固定此參數後 w1/w2 可跨資產使用，不需逐資產調整。"})
    risk_lock_in_bonus: float = field(
        default=0.2,
        metadata={"說明": "RiskAdjustedSortinoFeedback 中平倉獲利時的額外獎勵，"
                  "鼓勵獲利了結；僅在 realized > 0 時加成。0.0 = 停用。"})
    # ── combined_v2（RSI shaping + Sortino 四桶式）專用 ──────────────────────
    combined_v2_w_open: float = field(
        default=0.6,
        metadata={"說明": "combined_v2 OPEN 桶（開多/開空）reward 權重；reward 全由 RSI 提供。"})
    combined_v2_w_hold_pos: float = field(
        default=0.3,
        metadata={"說明": "combined_v2 HOLD_POS 桶（有部位 hold）reward 權重；rsi 與 sortino EMA 疊加。"})
    combined_v2_w_hold_flat: float = field(
        default=0.1,
        metadata={"說明": "combined_v2 HOLD_FLAT 桶（無部位 hold）reward 權重；rsi 與影子多單疊加。"})
    combined_v2_w_close: float = field(
        default=1.0,
        metadata={"說明": "combined_v2 CLOSE 桶（平多/平空）reward 權重；rsi 與整筆 realized 疊加。"
                  "手續費在 sell 結算 → 設計上應為四桶最大。"})
    combined_v2_rsi_ratio: float = field(
        default=0.5,
        metadata={"說明": "combined_v2 混合桶（HOLD_POS/HOLD_FLAT/CLOSE）中 rsi 佔比 ρ；"
                  "sortino 佔比為 (1-ρ)。建議探索範圍 [0.3, 0.7]。"})
    combined_v2_rsi_oversold: float = field(
        default=0.30,
        metadata={"說明": "combined_v2 RSI 超賣門檻（raw RSI_20）；低於此值視為 buy 訊號。"})
    combined_v2_rsi_overbought: float = field(
        default=0.70,
        metadata={"說明": "combined_v2 RSI 超買門檻（raw RSI_20）；高於此值視為 sell 訊號。"})
    combined_v2_rsi_invert: bool = field(
        default=False,
        metadata={"說明": "combined_v2 RSI shaping correct 邏輯反轉旗標。"
                  "False=mean-revert（超賣利多 / 超買利空，預設）；"
                  "True=trend-follow（超賣利空 / 超買利多）。bug_001 T04 假設驗證軸。"})
    combined_v2_use_rsi: bool = field(
        default=True,
        metadata={"說明": "combined_v2 是否啟用 RSI shaping（主開關）。"
                  "True=既有行為（OPEN 由 RSI 提供、HOLD/CLOSE 以 ρ 混入 RSI，HOLD_FLAT 用影子多單）。"
                  "False=移除 RSI：所有桶 rsi_r=0 且 ρ_eff=0（PnL 分量吃滿權重）→ "
                  "OPEN reward=0（開倉時機改交由 MCTS/未來解）、HOLD_POS=per-step return、"
                  "HOLD_FLAT 改用方向感知機會成本（見 _flat_opportunity_cost）、CLOSE=realized（含手續費）。"
                  "依據：rsi_multitimeframe.md 顯示 RSI edge ~1-2bp ≪ round-trip 14bp。"})
    combined_v2_open_realized: bool = field(
        default=False,
        metadata={"說明": "True 時 OPEN bucket reward 改用 realized forward return；"
                  "False=沿用 RSI shaping_score（既有行為）。lookahead 訊號僅用於"
                  "reward shaping、不進 observation。"})
    combined_v2_open_realized_horizon: int = field(
        default=30,
        metadata={"說明": "OPEN realized reward 的 lookahead bar 數；BTC 1MIN A1 horizon "
                  "診斷顯示 h=30 為 IC 甜蜜點。reward 在 t+h 步發放（deferred）。"})
    combined_v2_open_realized_cost: float = field(
        default=0.0014,
        metadata={"說明": "round-trip cost 在 price-return 空間的扣除門檻；預設 0.0014 = "
                  "2 × (trading_cost 0.0005 + slippage 0.0002)。"})
    combined_v2_open_realized_scale: float = field(
        default=0.005,
        metadata={"說明": "tanh 飽和尺度；對齊 BTC 30min 平均價格波幅 ~0.3-0.5%。"})
    combined_v2_open_realized_one_sided: bool = field(
        default=True,
        metadata={"說明": "True=單邊正分（net_edge<=0 → reward=0，避免 L15 anti-trade bias）；"
                  "False=雙邊 tanh（method 1 預設，已知 anti-trade，僅作對照）。"
                  "bug_002 fix：預設 True。"})

    def __post_init__(self):
        if self.expert_rules_json_path is not None and not os.path.exists(self.expert_rules_json_path):
            raise ValueError(f"專家規則 JSON 檔案 '{self.expert_rules_json_path}' 不存在。")


@dataclass
class RunConfig:
    mode: Literal["train", "evaluate", "tune", "retrain"] = field(
        default="train",
        metadata={"說明": "系統運行模式。"})
    seed: Optional[int] = field(
        default=42,
        metadata={"說明": "隨機種子。"})
    evaluate_data: Literal['train', 'validate', 'test'] = field(
        default="test",
        metadata={"說明": "評估階段使用的資料範圍。"})
    save_final_model: bool = field(
        default=False,
        metadata={"說明": "reward_dist v2：train 結束時額外保存最終 checkpoint"
                  "（Final{run}_timesteps_{N}.zip）。預設 OFF 保持既有行為（僅 best-model 落盤）。"})
    wf_final_on_test: bool = field(
        default=False,
        metadata={"說明": "W1 OPEN-1(i)：walk-forward 跑完 K folds 後，是否額外用「全 pre-2022 "
                  "開發集」重訓一個 final model 並對 test 評估一次。預設 False —— routine 特徵迭代"
                  "不應觸碰 test（保持 test 純度）；僅在確認 winner 設定時才設 True。"})
    fit_model: Literal["Tw_Daily", "BTCUSDT"] = field(
        default="Tw_Daily",
        metadata={"說明": "載入的模型設定預設名稱。"})
    project_name: str = field(
        default="training",
        metadata={"說明": "專案名稱，自動組織 log_dir/tensorboard_log_dir/model_dir/checkpoint_dir 路徑。"})
    # ── C1: performance_metrics 診斷常數（C 類 metric；預設＝原 hardcoded → 零行為變化）──
    diagnostic_horizons: List[int] = field(
        default_factory=lambda: [5, 30],
        metadata={"說明": "[C類|單位:step] direction-prediction 診斷的 forward horizons（短期/趨勢）。"
                  "預設來源：performance_metrics.py 原 hardcoded DIAGNOSTIC_HORIZONS=(5,30)。"})
    ratio_cap: float = field(
        default=100.0,
        metadata={"說明": "[C類|單位:無] Sortino/Calmar 無下檔時的有限上限 sentinel（取代 inf，避免污染 best-model "
                  "選擇與跨 episode 聚合）。預設來源：performance_metrics.py 原 hardcoded _RATIO_CAP=100.0。"})
    min_corr_samples: int = field(
        default=30,
        metadata={"說明": "[C類|單位:樣本數] reward-return Spearman 相關所需的最少非零 reward 樣本數，"
                  "低於此回傳 0。預設來源：performance_metrics.py 原 hardcoded 30。"})
    device: Literal["auto", "cuda", "mps", "cpu"] = field(
        default="auto",
        metadata={"說明": "訓練與載入模型的 torch device。auto = cuda → mps → cpu（modules/device.py）；"
                  "指定的後端不存在時 raise，不靜默退回。1.14.10 前 Apple 機器一律 CPU，要逐 bit 重現舊讀數用 cpu；"
                  "MPS 不支援 float64 張量。"})
    tune_n_trials: int = field(
        default=TUNE_N_TRIALS,
        metadata={"說明": "tune 模式的 Optuna 試驗數（1.14.10 前寫死 50）。"})
    tune_learning_rate_min: float = field(
        default=TUNE_LEARNING_RATE_RANGE[0],
        metadata={"說明": "tune 的 learning_rate 搜尋下限（log 尺度）。預設 1e-4：autoresearch/baseline.md "
                  "A-1 記錄 BTC 1 分鐘 Network3 在 5e-5 訓練癱瘓（T012）。1.14.10 前寫死 1e-6～1e-5。"})
    tune_learning_rate_max: float = field(
        default=TUNE_LEARNING_RATE_RANGE[1],
        metadata={"說明": "tune 的 learning_rate 搜尋上限（log 尺度）。預設 1e-3：涵蓋冠軍值 3e-4"
                  "（baseline.md A-1，範圍的幾何中點約 3.2e-4）。"})
    evaluation_interval: int = field(
        default=10,
        metadata={"說明": "評估間隔（單位：n_steps 倍數；eval_freq = evaluation_interval × n_steps）。"})
    random_episode_start: bool = field(
        default=False,
        metadata={"說明": "well_bcretest1 P2：train env 的 episode 起點於 [slide_window, N − min_episode_len] "
                  "均勻抽樣（env np_random，seed 沿 run.seed）。預設 False = reset() 固定從 slide_window 起步"
                  "（既有行為逐 bit 不變）；eval / valid env 不受影響。"
                  "**僅 single_* env_mode（SingleTargetEnv）生效**；multi_* 走 MultiTargetEnv.reset()，"
                  "未實作隨機起點，開啟時會 raise NotImplementedError 而非靜默忽略。"})
    min_episode_len: int = field(
        default=0,
        metadata={"說明": "[單位:bar] random_episode_start=True 時起點距資料尾端的最小長度（0 = 不限，至少 1）。"
                  "必須 < N − slide_window，否則抽樣區間為空、reset() 會 raise ValueError"
                  "（不靜默退回固定起點）。"})
    n_eval_episodes: int = field(
        default=1,
        metadata={"說明": "每次 eval 跑的 episode 數。deterministic + valid_segment_ratio=1.0 時"
                  "多 episode 結果相同（純浪費，維持 1）；valid_segment_ratio<1.0 時每 episode "
                  "reset 抽不同隨機 valid 片段，>1 的 mean 是真實方差縮減。預設 1 = 既有行為。"})
    eval_hysteresis_n: float = field(
        default=0.0,
        metadata={"說明": "[reward_dist v3] >0 時 eval callback 的 valid rollout 改用遲滯門檻執行器"
                  "（進場 p_dir > n、持有至 p_dir < n，mask fallback 沿 modules/hysteresis.py 語義），"
                  "metric 計算在執行後軌跡上；train env 不受影響。僅 target_state_actions + "
                  "MultiDiscrete([3]) 三態 action space 適用。0.0 = 停用（既有 argmax eval 行為）。"})
    wf_evaluation_interval: int = field(
        default=20,
        metadata={"說明": "W1 walk-forward 每 fold 的評估間隔（取代 evaluation_interval）。"
                  "walk-forward 下每次 eval 掃整個 fold-valid 窗（成本高），故預設 20（≈9 evals/fold，"
                  "eval≈1.3×train @ K=3）而非 fixed 的 10。詳見 autoresearch/_common.md §7。"})
    model_path: Optional[str] = field(
        default=None,
        metadata={"說明": "載入模型路徑。"})
    model_dir: Optional[str] = field(
        default=None,
        metadata={"說明": "模型保存根目錄（預設：./saved_models/{project_name}）。"})
    checkpoint_dir: Optional[str] = field(
        default=None,
        metadata={"說明": "檢查點保存目錄（預設：./saved_models/{project_name}/checkpoints）。"})
    checkpoint_interval: int = field(
        default=int(1e4),
        metadata={"說明": "每隔多少 timesteps 保存一次檢查點。"})
    metric_for_best_model: Literal["total_assets", "sharpe_ratio", "sortino_ratio", "calmar_ratio"] = field(
        default="sharpe_ratio",
        metadata={"說明": "判斷最佳模型的指標。sortino_ratio 僅懲罰下行波動，適合搭配 risk_adjusted_sortino feedback；calmar_ratio = CAGR/MaxDD，槓桿策略適用。profit_factor 已於 2026-05-25 移除（訊號弱、與 Win Rate × AvgPnL 衍生關係冗餘）。"})
    best_model_min_trades: int = field(
        default=0,
        metadata={"說明": "best-model selection 的 Total Trades 下限門檻；"
                  "聚合後 Total Trades_mean < 此值的 eval step 不參與 best 比較。"
                  "預設 0 = 停用（向後相容）。bug_001 L-V01-extended：ratio-type "
                  "metric 在 CAGR<0 phase 會挑 0-trade Hold checkpoint，本 gate "
                  "強制 best-model 必須有實際交易行為。"})
    log_dir: Optional[str] = field(
        default=None,
        metadata={"說明": "訓練日誌目錄（預設：logs/{project_name}）。"})
    tensorboard_log_dir: Optional[str] = field(
        default=None,
        metadata={"說明": "TensorBoard 日誌目錄（預設：runs/{project_name}）。"})
    enable_checkpoint: bool = field(
        default=False,
        metadata={"說明": "是否啟用模型檢查點。"})
    enable_eval_on_train_set: bool = field(
        default=False,
        metadata={"說明": "是否在訓練集上執行評估。"})
    enable_tb_log_trainset: bool = field(
        default=False,
        metadata={"說明": "是否將 eval_on_train_set 指標寫入 TensorBoard（包含 recoder）。需搭配 enable_eval_on_train_set=True 使用。"})
    enable_earlystop: bool = field(
        default=True,
        metadata={"說明": "是否啟用 Early Stopping。"})
    earlystop_warmup_rate: float = field(
        default=0.3,
        metadata={"說明": "Early Stopping warmup 比例（佔 total_timesteps）。"
                  "在此比例之前不觸發提前停止；提高此值可延後 earlystop 啟動。"})
    enable_tqdm: bool = field(
        default=False,
        metadata={"說明": "是否啟用 tqdm。"})
    verbose: int = field(
        default=0,
        metadata={"說明": "詳細輸出等級。"})

    def __post_init__(self):
        if self.log_dir is None:
            self.log_dir = f"logs/{self.project_name}"
        if self.tensorboard_log_dir is None:
            self.tensorboard_log_dir = f"runs/{self.project_name}"
        if self.model_dir is None:
            self.model_dir = f"./saved_models/{self.project_name}"
        if self.checkpoint_dir is None:
            self.checkpoint_dir = f"./saved_models/{self.project_name}/checkpoints"
