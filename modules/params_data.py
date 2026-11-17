"""DataConfig: data source, feature and split settings (moved out of modules/params.py)."""
from dataclasses import dataclass, field
from typing import Literal, List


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
