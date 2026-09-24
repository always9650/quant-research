import argparse
import datetime
import os
import typing
from dataclasses import dataclass, field, fields
from typing import Optional, Literal, List, Tuple


@dataclass
class DataConfig:
    symbols: List[str] = field(
        default_factory=lambda: ['2330.TW'],
        metadata={"說明": "要載入的股票代碼列表。"})
    datapath: str = field(
        default="Datas/",
        metadata={"說明": "資料檔案路徑。"})
    train_end_date: str = field(
        default='2022-01-01',
        metadata={"說明": "訓練數據的結束日期 (格式: YYYY-MM-DD)。"})
    test_start_date: str = field(
        default='2022-01-01',
        metadata={"說明": "測試數據的開始日期 (格式: YYYY-MM-DD)。"})
    train_valid_split_rate: float = field(
        default=0.7,
        metadata={"說明": "訓練/驗證分割比例。"})
    train_single_stock: bool = field(
        default=True,
        metadata={"說明": "是否單股票訓練/評估模式。"})
    enable_data_process: bool = field(
        default=True,
        metadata={"說明": "是否啟用資料處理。"})
    enable_data_augmentation: bool = field(
        default=True,
        metadata={"說明": "是否啟用資料增生。"})
    data_augmentation_config: dict = field(
        default_factory=lambda: {
            "enable_random_noise": True,
            "random_noise_level": 0.01,
            "enable_time_shift": False,
            "time_shift_range": 5,
            "enable_price_flip": False,
            "price_flip_probability": 0.1,
            "enable_random_scale": True,
            "random_scale_range": (0.9, 1.1),
            "enable_time_series_warp": False,
            "time_series_warp_sigma": 0.1,
        },
        metadata={"說明": "資料增生方法的配置字典。"})
    # ── C2: data_augmentation 隨機增生強度（B 類；僅 enable_data_augmentation=True 生效；
    #        預設＝data_augmentation.py 原 hardcoded → 零行為變化。注意：上方 data_augmentation_config
    #        dict 目前未被 augment_data() 讀取，本組 field 才是實際生效來源）──
    augmentation_prob: float = field(
        default=0.5,
        metadata={"說明": "[B類|單位:機率] 各增生操作（噪音/時間平移/價格反轉/縮放）的觸發機率。"
                  "預設來源：data_augmentation.py 原 hardcoded 0.5。"})
    noise_level_range: List[float] = field(
        default_factory=lambda: [0.005, 0.02],
        metadata={"說明": "[B類|單位:相對幅度] 隨機噪音量級的 uniform sample [下,上] 範圍。"
                  "預設來源：原 hardcoded (0.005, 0.02)。"})
    time_shift_range: List[int] = field(
        default_factory=lambda: [3, 8],
        metadata={"說明": "[B類|單位:bar] 時間平移步數的 randint [low, high) 範圍（high 為排他，預設取 3..7）。"
                  "預設來源：原 hardcoded np.random.randint(3, 8)。"})
    scale_down_range: List[float] = field(
        default_factory=lambda: [0.85, 0.95],
        metadata={"說明": "[B類|單位:倍數] 隨機縮放下緣因子的 uniform sample [下,上] 範圍。"
                  "預設來源：原 hardcoded (0.85, 0.95)。"})
    scale_up_range: List[float] = field(
        default_factory=lambda: [1.05, 1.15],
        metadata={"說明": "[B類|單位:倍數] 隨機縮放上緣因子的 uniform sample [下,上] 範圍。"
                  "預設來源：原 hardcoded (1.05, 1.15)。"})
    slide_window: int = field(
        default=20,
        metadata={"說明": "觀察滑動窗口大小。"})
    window_sizes: List[int] = field(
        default_factory=lambda: [20, 50, 100],
        metadata={"說明": "技術指標窗口大小列表。"})
    normalize_method: Literal["zscore", "minmax", "tanh", "percentile_rank"] = field(
        default="zscore",
        metadata={"說明": "數據標準化方法。'percentile_rank' 僅 V2 processor 支援（長視窗 rank scaling）。"})
    enable_hour_minute_features: bool = field(
        default=False,
        metadata={"說明": "是否包含小時和分鐘特徵。"})
    processor_version: Literal["v1", "v2", "v3", "v3_mtf", "v4", "v5"] = field(
        default="v1",
        metadata={"說明": "資料處理器版本。'v1'=RealTimeDataProcessor（穩定基準）；"
                  "'v2'=RealTimeDataProcessorV2（突破特徵表徵瓶頸的實驗版）；"
                  "'v3'=RealTimeDataProcessorV3（V2 + 新增 OHL-augmented 平行通道，"
                  "TechnicalIndicators/Statistical/SMA/BB 增 HLC3 typical price 版，"
                  "新增 MultiScaleRange 通道；需要含 Volume 與 OHL 完整欄位的 raw cache）；"
                  "'v3_mtf'=V3 + 多 TF broadcast；"
                  "'v4'=RealTimeDataProcessorV4（V3_MTF backbone，剪除 HLC3/MS_Range，"
                  "新增 SignedStructure / Ehlers / Spectral / Wavelet 有號+頻域家族）。"})
    clip_strategy: Literal["hard", "soft", "winsorize", "none"] = field(
        default="hard",
        metadata={"說明": "V2 processor 的尾部處理策略。'hard'=np.clip(-3,3) 與 V1 等價；"
                  "'soft'=tanh-based 軟截斷保留排序；'winsorize'=99.5 percentile 截斷；'none'=不處理。"})
    long_window_rank: int = field(
        default=5000,
        metadata={"說明": "V2 percentile_rank normalize 使用的長視窗 bar 數。"
                  "1MIN 5000 ≈ 3.5 天；1DAY 5000 ≈ 20 年；應依資料頻率調整。"})
    normalize_skip_prefixes: str = field(
        default="RSI_,BB_Position_,BB_Width_,Regime_",
        metadata={"說明": "[flag-gated|V3] 正規化豁免的特徵名前綴（逗號分隔）。"
                  "預設＝V3 既有 _NORMALIZE_SKIP_PREFIXES → 行為零變化。"
                  "設空字串 ''＝統一正規化（全特徵走 normalize_method + clip_strategy，"
                  "建議搭配 zscore + soft；勿用 percentile_rank，expanding rank 會注入時間性）。"
                  "移除單一前綴（如去掉 BB_Width_）＝僅該族改走正規化，供 ablation 用。"})
    diag_skip_tail_fill: bool = field(
        default=False,
        metadata={"說明": "[flag-gated|診斷專用|V3] True＝processor 尾端不做 "
                  "ffill().fillna(0)，保留 NaN 缺口（如 MS_BodyRatio 零振幅窗）。"
                  "供離線 L3 診斷工具以正確順序（normalize→fill）事後重現正規化。"
                  "訓練/評估禁用。預設 False → 行為零變化。"})
    long_rank_window: int = field(
        default=252,
        metadata={"說明": "[B類|單位:bar] 特徵 long rolling-rank 回看視窗，用於 Momentum / "
                  "Volatility_Ratio / Momentum_HLC3 的 .rolling(window).rank(pct=True)。"
                  "市場無關（非交易年；1MIN 252 bars ≈ 4.2 小時），故採具名 config 而非綁台股252/虛幣365。"
                  "預設來源：technical_indicators.py 原 hardcoded 252。預設 252 → 行為零變化。"})
    momentum_regime_ma_window: int = field(
        default=200,
        metadata={"說明": "[B類|單位:bar] Momentum_Bull/Bear_Regime 的趨勢 MA 視窗"
                  "（Close 相對此 MA 之上/下判多空 regime）。市場無關長回看窗，採具名 config。"
                  "預設來源：technical_indicators.py 原 hardcoded 200。預設 200 → 行為零變化（audit B10/D3）。"})
    # ── B1: price / statistical 特徵視窗與門檻（B 類；預設＝原 hardcoded → 零行為變化）──
    return_n_periods: List[int] = field(
        default_factory=lambda: [1, 5, 10, 20],
        metadata={"說明": "[B類|單位:bar] PriceFeatures Return_N 的週期列表。"
                  "預設來源：price_features.py 原 hardcoded [1,5,10,20]。"})
    shadow_rank_window: int = field(
        default=50,
        metadata={"說明": "[B類|單位:bar] PriceFeatures HL_Gap/OC_Gap/Upper_Shadow/Lower_Shadow/Body 的 "
                  "rolling-rank 與 Gap_Volatility 的 rolling-std 視窗。"
                  "預設來源：price_features.py 原 hardcoded 50。"})
    bollinger_norm_window: int = field(
        default=20,
        metadata={"說明": "[B類|單位:bar] _bollinger_normalize 的 rolling 視窗（PriceFeatures.MA_Distance / "
                  "VolumeFeatures.VWAP_Distance/Volume_Position）。預設來源：原 hardcoded 20。"})
    bollinger_norm_k: float = field(
        default=2.0,
        metadata={"說明": "[B類|單位:σ倍數] _bollinger_normalize 的標準差帶寬倍數 k。"
                  "預設來源：原 hardcoded 2.0。"})
    volume_vol_window: int = field(
        default=20,
        metadata={"說明": "[B類|單位:bar] VolumeFeatures.Volatility 的 rolling std/mean 視窗。"
                  "預設來源：volume_features.py 原 hardcoded 20。"})
    hurst_window: int = field(
        default=100,
        metadata={"說明": "[B類|單位:bar] StatisticalFeatures Hurst rolling 視窗（特徵名為 Hurst_{此值}）。"
                  "預設來源：statistical_features.py 原 hardcoded 100（特徵名 Hurst_100）。"})
    stat_long_term_window: int = field(
        default=250,
        metadata={"說明": "[B類|單位:bar] Skew/Kurt State 的長期 rolling-quantile 視窗（Close 版與 HLC3 版共用）。"
                  "預設來源：statistical_features(_hlc3).py 原 hardcoded 250。"})
    stat_state_low_q: float = field(
        default=0.2,
        metadata={"說明": "[B類|單位:分位] Skew/Kurt State 判 -1 的下分位門檻（Close 版與 HLC3 版共用）。"
                  "預設來源：原 hardcoded 0.2。"})
    stat_state_high_q: float = field(
        default=0.8,
        metadata={"說明": "[B類|單位:分位] Skew/Kurt State 判 +1 的上分位門檻（Close 版與 HLC3 版共用）。"
                  "預設來源：原 hardcoded 0.8。"})
    autocorr_state_threshold: float = field(
        default=0.1,
        metadata={"說明": "[B類|單位:相關係數] Autocorr State 門檻，>+t→+1、<-t→-1（Close 版與 HLC3 版共用）。"
                  "預設來源：原 hardcoded 0.1 / -0.1。"})
    stat_winsorize_q: List[float] = field(
        default_factory=lambda: [0.05, 0.95],
        metadata={"說明": "[B類|單位:分位] Skew/Kurt 計算前 winsorize 的 [下,上] 兩端分位（Close 版與 HLC3 版共用）。"
                  "預設來源：原 hardcoded [0.05, 0.95]。"})
    # ── B2: microstructure / signed-structure / spectral 殘留視窗（B 類；預設＝原 hardcoded → 零行為變化）──
    micro_ofi_periods: List[int] = field(
        default_factory=lambda: [5, 30],
        metadata={"說明": "[B類|單位:bar] MicrostructureFeatures OFI_Proxy 的週期列表（特徵名 OFI_Proxy_{p}）。"
                  "預設來源：microstructure_features.py 原 hardcoded (5, 30)。需 Volume 欄。"})
    micro_volmom_periods: List[int] = field(
        default_factory=lambda: [5, 30],
        metadata={"說明": "[B類|單位:bar] MicrostructureFeatures VolMomentum 的 [短,長] 視窗（特徵名 VolMomentum_{短}_{長}）。"
                  "預設來源：原 hardcoded 5/30。需 Volume 欄。"})
    signed_volume_z_window: int = field(
        default=240,
        metadata={"說明": "[B類|單位:bar] V4 SignedStructureFeatures VWDirMom 的 Volume Z-score rolling 視窗。"
                  "預設來源：signed_structure_features.py 原 hardcoded 240。僅 v4 + Volume 生效。"})
    signed_volume_z_clip: float = field(
        default=5.0,
        metadata={"說明": "[B類|單位:σ] V4 SignedStructureFeatures Volume Z-score 的 clip 上下界（±此值）。"
                  "預設來源：原 hardcoded 5。僅 v4 + Volume 生效。"})
    spectral_low_band: float = field(
        default=0.10,
        metadata={"說明": "[B類|單位:×Nyquist] V4 SpectralFeatures Band_Power_Ratio 低頻帶上界（freq < 此值）。"
                  "預設來源：spectral_features.py 原 hardcoded 0.10。僅 v4 spectral 生效。"})
    spectral_high_band: float = field(
        default=0.25,
        metadata={"說明": "[B類|單位:×Nyquist] V4 SpectralFeatures Band_Power_Ratio 高頻帶下界（freq >= 此值）。"
                  "預設來源：原 hardcoded 0.25。僅 v4 spectral 生效。"})
    enable_regime_features: bool = field(
        default=True,
        metadata={"說明": "V2 processor 是否啟用 regime tag features（per window 雙軸 4 象限）。"})
    enable_multi_scale_returns: bool = field(
        default=True,
        metadata={"說明": "V2 processor 是否啟用 multi-scale return features (1/5/30/240/1440-bar)。"})
    enable_microstructure_features: bool = field(
        default=True,
        metadata={"說明": "V2 processor 是否啟用 microstructure features（Volume burst、OFI proxy 等；需有 Volume 欄位）。"})
    enable_data_volume: bool = field(
        default=False,
        metadata={"說明": "V2 processor 是否啟用 Volume-gated 特徵群組（VolumeFeatures + MicrostructureFeatures）。"
                  "True 時 num_columns 包含 Volume 群組，obs_space 自動擴充。"
                  "預設 False 與無 Volume 欄的 raw npy 相容，避免 obs_space mismatch 導致 PPO crash。"})
    multi_scale_return_periods: List[int] = field(
        default_factory=lambda: [1, 5, 30, 240, 1440],
        metadata={"說明": "V2 multi-scale return 週期列表（單位：bar 數）。"})
    regime_atr_high_quantile: float = field(
        default=0.66,
        metadata={"說明": "V2 regime split 中將 ATR percentile 視為 high vol 的閾值。"})
    enable_hlc3_indicators: bool = field(
        default=True,
        metadata={"說明": "V3 processor 是否啟用 HLC3 typical price 版的 BB_Width/BB_Position/RSI。"})
    enable_hlc3_statistical: bool = field(
        default=True,
        metadata={"說明": "V3 processor 是否啟用 HLC3 報酬版的 Skew/Kurt/Autocorr 狀態特徵。"})
    enable_hl_range_returns: bool = field(
        default=True,
        metadata={"說明": "V3 processor 是否啟用 MultiScaleRange (HL range / body ratio) 通道。"})
    enable_mtf_broadcast: bool = field(
        default=True,
        metadata={"說明": "V3_MTF processor 是否啟用多 timeframe broadcast features（將 1D/12H/6H 強訊號 broadcast 進 base TF observation）。"
                  "預設 True；僅在 processor_version='v3_mtf' 時生效。"})
    mtf_broadcast_specs: List = field(
        default_factory=lambda: [
            # 2026-07-15: 剔除 2 確認死欄 spec（BB_Width_HLC3_20 / Hurst_100 已
            # 於 B5/B2 audit 自子 V3 退役 → fallback 恆 0），不替換；同步
            # multi_tf_broadcast.DEFAULT_SPECS。
            ["1D", "Open_Position_vH100"],
            ["1D", "Skew_State_20"],
            ["1D", "MS_Range_1440"],
            ["1D", "Regime_VolHigh_20"],
            ["12h", "MS_Range_240"],
            ["12h", "BB_Width_50"],
            ["6h", "Skew_HLC3_State_100"],
        ],
        metadata={"說明": "V3_MTF broadcast 規格清單：每項 [source_TF, feature_name]。"
                  "預設 9 項為 Phase 2'(b) MVP 驗證結果。"})
    # ── Pre-filter（特徵前置去噪層，所有 processor 版本生效；flag-gated 預設關）──
    enable_prefilter: bool = field(
        default=False,
        metadata={"說明": "是否在特徵計算前對價格序列做因果去噪（prefilter_oracle_mi_tf / RL 共用）。"
                  "預設 False：關閉時 processor 輸出與原本逐點相同（無回歸風險）。"
                  "成交價與 forward-return target 永遠用 raw，僅特徵輸入被去噪。"})
    prefilter_method: str = field(
        default="ema",
        metadata={"說明": "因果濾波器：none/sma/ema/zlema/kama/butter/supersmoother/median/kalman/hp/wavelet/fft。"
                  "詳見 modules/processors/core/prefilter.py FILTER_METHODS。"})
    prefilter_window: int = field(
        default=20,
        metadata={"說明": "prefilter 主整數參數：window/span/period/wavelet level/FFT window。"})
    prefilter_param: float = field(
        default=0.0,
        metadata={"說明": "prefilter 次要浮點參數（method-specific）：butter→cutoff；kalman→Q/R；hp→lambda；fft→keep_frac。"})
    prefilter_cols: str = field(
        default="close",
        metadata={"說明": "prefilter 作用欄位：'close'（僅 Close，預設）或 'ohlc'（O/H/L/C 各自濾波後重置 High=max/Low=min）。"})
    # ── V4 signed + frequency-domain feature families（僅 processor_version='v4' 生效）──
    enable_signed_structure: bool = field(
        default=True,
        metadata={"說明": "V4 是否啟用 SignedStructureFeatures（ATR-normalized signed return / "
                  "signed wick asymmetry / volume-weighted directional momentum）。"})
    signed_structure_periods: List[int] = field(
        default_factory=lambda: [5, 30, 240, 1440],
        metadata={"說明": "V4 ATR-normalized return 與 volume-weighted momentum 的週期列表（bar 數）。"})
    enable_residual_features: bool = field(
        default=True,
        metadata={"說明": "V5 是否啟用 ResidualFeatures（prefilter 殘差能量 Resid_*_Std/Abs + Trailing_RV，"
                  "vol 幅度通道）。方向 IC 預期 no_power 屬正常；用途為 vol-aware sizing。"
                  "False 時 v5 行為與接線前完全一致（消融用）。"})
    residual_filters: List[str] = field(
        default_factory=lambda: ["ema60", "kalman", "hp", "butter", "supersmoother"],
        metadata={"說明": "V5 ResidualFeatures 的 causal filter label 列表"
                  "（ema60/kalman/hp/butter/supersmoother，數學複用 residual_vol_ic.py）。"})
    residual_windows: List[int] = field(
        default_factory=lambda: [30, 240],
        metadata={"說明": "V5 ResidualFeatures 的殘差 rolling std 與 Trailing_RV 視窗（bar 數）。"})
    enable_ehlers_features: bool = field(
        default=True,
        metadata={"說明": "V4 是否啟用 EhlersFeatures（因果 IIR SuperSmoother / Roofing band-pass）。"})
    ehlers_ss_period: int = field(
        default=10,
        metadata={"說明": "V4 Ehlers SuperSmoother 的低通週期（bar）。"})
    ehlers_hp_period: int = field(
        default=48,
        metadata={"說明": "V4 Ehlers Roofing 高通週期（bar）；> 此週期的趨勢被濾除。"})
    ehlers_norm_window: int = field(
        default=100,
        metadata={"說明": "V4 Ehlers 特徵正規化用的 rolling-std 視窗（bar）。"})
    enable_spectral_features: bool = field(
        default=True,
        metadata={"說明": "V4 是否啟用 SpectralFeatures（trailing-window rolling FFT 頻譜描述子）。"})
    spectral_windows: List[int] = field(
        default_factory=lambda: [256],
        metadata={"說明": "V4 rolling FFT 的 trailing window 長度列表（bar）；越長頻率解析越細但越慢。"
                  "多尺度週期探針可設 [256,1440,10080]（intraday/daily/weekly）。"})
    enable_spectral_cycle_drift: bool = field(
        default=False,
        metadata={"說明": "V4 是否額外輸出 cycle drift/persistence 特徵（Cycle_Drift_{W} / "
                  "Centroid_Drift_{W} = Dominant_Period / Spectral_Centroid 的 rolling std）。"
                  "預設關（flag-gated，不影響既有 v4 cache）；Layer-1 多尺度週期探針用。"})
    spectral_drift_window: int = field(
        default=240,
        metadata={"說明": "V4 cycle drift 的 rolling-std 視窗（bar）。"})
    enable_wavelet_features: bool = field(
        default=True,
        metadata={"說明": "V4 是否啟用 WaveletFeatures（causal à-trous 小波多解析度分解，需 PyWavelets）。"})
    wavelet_name: str = field(
        default="db4",
        metadata={"說明": "V4 小波母函數名稱（PyWavelets，如 db4 / sym4 / haar）。"})
    wavelet_levels: int = field(
        default=4,
        metadata={"說明": "V4 à-trous 小波分解層數 J。"})
    wavelet_energy_window: int = field(
        default=60,
        metadata={"說明": "V4 小波 per-level detail 能量的 rolling 視窗（bar）。"})
    wavelet_norm_window: int = field(
        default=100,
        metadata={"說明": "V4 小波 signed detail 正規化用的 rolling-std 視窗（bar）。"})
    enable_kronos_features: bool = field(
        default=False,
        metadata={"說明": "V2+ processor 是否啟用 Kronos forecast-as-feature（需先用 process2npy_kronos.py 產生 kronos_npy_path 指定的 npy）。"})
    kronos_npy_path: str = field(
        default="Datas/BTCUSDT_kronos_1h240.npy",
        metadata={"說明": "Kronos 預測特徵的 npy 路徑（由 tools/process2npy_kronos.py 產生）。"})
    kline_freq: Literal["1MIN", "5MIN", "15MIN", "1HOUR", "4HOUR", "6HOUR", "12HOUR", "1DAY", "1WEEK"] = field(
        default="1DAY",
        metadata={"說明": "K 線數據的頻率。加密貨幣支援所有選項；台股僅支援 '1DAY'（日K）與 '1MIN'（分K）。"
                  "'4HOUR'/'6HOUR'/'12HOUR' 為 mcts_oracle Path B（高 TF 取樣）campaign 用："
                  "4HOUR cache 由 tools/make_htf_cache.py 從 1MIN raw 重採樣生成；"
                  "6HOUR/12HOUR npy stem = {symbol}_{freq}_{suffix}。"})
    train_segment_ratio: float = field(
        default=0.3,
        metadata={"說明": "train mode 每 episode 使用的資料比例（0 < ratio ≤ 1.0）。1.0 = 使用全部資料（不切割）。適用於 enable_data_augmentation=False AND enable_data_process=False 的策略。"})
    valid_segment_ratio: float = field(
        default=0.0833,
        metadata={"說明": "valid mode 每 episode 使用的資料比例（0 < ratio ≤ 1.0）。預設 ≈ 1/12。適用於 enable_data_augmentation=False AND enable_data_process=False 的策略。"})
    # ── W1: Rolling walk-forward（僅 train/valid 開發集；test 不動）──
    split_mode: Literal["fixed", "walkforward"] = field(
        default="fixed",
        metadata={"說明": "資料切分模式。'fixed'=現行單一固定時間分割；"
                  "'walkforward'=僅在 pre-train_end_date 開發集上做 Rolling walk-forward "
                  "（每 fold train:valid=train_valid_split_rate），test（≥test_start_date）"
                  "完全不動，最終一次性 OOS。**僅 kline_freq < 1Day（intraday）生效**；"
                  "1Day/1Week 因資料量不足自動 fallback 回 'fixed'。"})
    wf_n_folds: int = field(
        default=3,
        metadata={"說明": "walk-forward fold 數。routine 迭代建議 3（3× 訓練成本）；"
                  "結案/確認建議 5。每 fold 為一次完整訓練（禁止並行 → K× 順序 wall-clock）。"})
    wf_purge_bars: int = field(
        default=-1,
        metadata={"說明": "每 fold 內 train-end↔valid-start 之間挖除的 bar 數（purge gap，"
                  "防 rolling 特徵跨界洩漏）。-1 = 自動 = max(window_sizes)。"})
    fixed_purge_bars: int = field(
        default=0,
        metadata={"說明": "[B9] fixed split 模式下 train 尾端挖除的 bar 數（train-end↔valid-start "
                  "purge gap，與 wf_purge_bars 對 walk-forward 同義）。0 = behavior-preserving "
                  "（現行 fixed 行為不變）；-1 = 自動 = max(window_sizes)；>0 = 指定。"})

    def __post_init__(self):
        if not (0.0 < self.train_valid_split_rate < 1.0):
            raise ValueError("train_valid_split_rate 必須在 0.0 到 1.0 之間。")
        if not self.symbols:
            raise ValueError("symbols 不能為空。")
        if not (1 <= self.slide_window <= 120):
            raise ValueError("slide_window 必須在 1 到 120 之間。")
        if not (0.0 < self.train_segment_ratio <= 1.0):
            raise ValueError("train_segment_ratio 必須在 (0.0, 1.0] 之間。")
        if not (0.0 < self.valid_segment_ratio <= 1.0):
            raise ValueError("valid_segment_ratio 必須在 (0.0, 1.0] 之間。")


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


# ── 各 section 的 (prefix, class) 對應表 ──────────────────────────────────────
SECTION_MAP: List[tuple] = [
    ('data',     DataConfig),
    ('trade',    TradeConfig),
    ('network',  NetworkConfig),
    ('ppo',      PPOConfig),
    ('feedback', FeedbackConfig),
    ('run',      RunConfig),
]


@dataclass
class Hyperparameters:
    """所有超參數的複合容器。

    支援兩種存取方式：
      - 新式：hp.trade.leverage, hp.network.env_mode
      - 舊式（向下相容）：hp.leverage, hp.env_mode（透過 __getattr__ 代理）
    """
    data:     DataConfig     = field(default_factory=DataConfig)
    trade:    TradeConfig    = field(default_factory=TradeConfig)
    network:  NetworkConfig  = field(default_factory=NetworkConfig)
    ppo:      PPOConfig      = field(default_factory=PPOConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    run:      RunConfig      = field(default_factory=RunConfig)

    def __post_init__(self):
        # 從 env_mode 自動推導 trading_direction（longShort 系列 → long_short）
        if "longShort" in self.network.env_mode:
            self.trade.trading_direction = "long_short"
    def __getattr__(self, name: str):
        """向下相容：hp.learning_rate 代理至 hp.ppo.learning_rate。

        只在一般 attribute lookup 找不到時才觸發。
        """
        for attr in ('data', 'trade', 'network', 'ppo', 'feedback', 'run'):
            sub = self.__dict__.get(attr)
            if sub is not None and name in vars(sub):
                return getattr(sub, name)
        raise AttributeError(f"'Hyperparameters' 沒有屬性 '{name}'")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Hyperparameters":
        """從 argparse.Namespace 建構 Hyperparameters。

        arg_parser.py 使用 dest='{section}__{field}' 格式（雙底線）。
        """
        namespace = vars(args)
        built = {}
        for prefix, config_cls in SECTION_MAP:
            type_hints = typing.get_type_hints(config_cls)
            kwargs = {}
            for f in fields(config_cls):
                dest = f"{prefix}__{f.name}"
                if dest not in namespace:
                    continue
                val = namespace[dest]
                if val is None:
                    kwargs[f.name] = val
                    continue
                # list → tuple 轉換（適用 Tuple 型別欄位）
                ftype = type_hints.get(f.name)
                origin = typing.get_origin(ftype) if ftype else None
                if origin is tuple and isinstance(val, list):
                    val = tuple(val)
                kwargs[f.name] = val
            built[prefix] = config_cls(**kwargs)
        return cls(**built)


if __name__ == "__main__":
    hp = Hyperparameters()
    # 新式存取
    print(f"env_mode:  {hp.network.env_mode}")
    print(f"leverage:  {hp.trade.leverage}")
    # 舊式存取（向下相容）
    print(f"env_mode (compat):  {hp.env_mode}")
    print(f"leverage (compat):  {hp.leverage}")
