# 魔術數字盤點與參數化計畫

> 範圍：`modules/processors/core/*`、`modules/feedback/*`、`modules/broker.py`、`modules/account.py`、
> `modules/env/*`、`modules/performance_metrics.py`、`modules/network.py`、`modules/data_augmentation.py`、
> `modules/action_masks.py`。
> 分類：**A**=影響 reward 公式/數值；**B**=影響特徵/observation；**C**=infra/metric。
> 硬性護欄：所有新 field 預設值 = 現有 hardcoded 值 → 預設配置行為零變化。

---

## 0. B10（已完成，commit `2c526b4`）

| 檔案:行 | 原值 | 新 field | 分類 |
|---|---|---|---|
| technical_indicators.py:31 / :98、technical_indicators_hlc3.py:31 | `252` | `DataConfig.long_rank_window=252` | B |

---

## 1. 已參數化、無需處理（getattr fallback 已有對應 DataConfig field）

下列「hardcoded fallback」在 `getattr(hp.data, "...", <fallback>)` 中，但**對應 field 已存在於 DataConfig**（line 152-206），早已可 CLI 覆寫。fallback 只是防禦性重複，**不算缺參數**。建議：**不動**（或極低優先做 DRY 清理，非本次目標）。

| 檔案:行 | fallback 值 | 對應既有 field |
|---|---|---|
| ehlers_features.py:67/68/69 | 10 / 48 / 100 | `ehlers_ss_period` / `ehlers_hp_period` / `ehlers_norm_window` |
| wavelet_features.py:64/65/66/67 | db4 / 4 / 60 / 100 | `wavelet_name` / `wavelet_levels` / `wavelet_energy_window` / `wavelet_norm_window` |
| spectral_features.py:40/106 | [256] / 240 | `spectral_windows` / `spectral_drift_window` |
| signed_structure_features.py:35 | [5,30,240,1440] | `signed_structure_periods` |
| kronos_features.py:41 | BTCUSDT_kronos_1h240.npy | `kronos_npy_path` |
| multi_scale_returns.py / multi_scale_range.py | [1,5,30,240,1440] | `multi_scale_return_periods` |
| regime_features.py:33/34 | 5000 / 0.66 | `long_window_rank` / `regime_atr_high_quantile` |

---

## 2. 真常數 / 不建議參數化（no）

| 類型 | 範例 | 理由 |
|---|---|---|
| 數值保護 epsilon | 1e-9 / 1e-8 / 1e-10 / 1e-12（全專案多處） | 純浮點保護，非業務參數 |
| action code 枚舉 | 0=Sell/1=Buy/2=Hold；MultiDiscrete `[3]`；mask 三元布林 | 枚舉常數，改動需改語意 |
| 單位換算 | time_features 6.0/23.0/59.0；perf 86400/365.25；action_masks 60.0 秒/分 | 物理/日曆換算 |
| 濾波器數學係數 | ehlers/prefilter 的 1.414/0.707/0.5/2.0；PE 10000.0；MAD 1.4826 | 濾波器/演算法數學定義 |
| network constructor 預設 | d_model/nhead/layers 等 | 已由 hp.network 經 features_extractor_kwargs 覆寫 |
| reward clamp | single_target_env.py:237 `1e-10` | 浮點精度鉗制，無訓練語意 |
| margin/leverage 邊界驗證 | account.py:121/122 的 1.0/0.0 | 數學/物理下界，驗證用 |
| 已從 hp 讀取 | combined_v2 四桶權重、rsi.py 0.30/0.70、risk_*.py min_periods | 已參數化 |

---

## 3. 建議參數化（YES）— 按組

### 組 B1 — price/statistical 特徵視窗與門檻（B 類，供 IC/MI 單變因實驗）

| 檔案:行 | 值 | 用途 | 建議 field（DataConfig） |
|---|---|---|---|
| price_features.py:13 | `[1,5,10,20]` | Return_N 週期 | `return_n_periods: List[int]` |
| price_features.py:22-27（×6 個 50） | `50` | HL/OC/Shadow/Body/Gap rolling-rank/std 視窗 | `shadow_rank_window: int=50` |
| price_features.py:77、volume_features.py:33 | `window=20, k=2.0` | `_bollinger_normalize` 預設視窗與帶寬倍數 | `bollinger_norm_window: int=20`、`bollinger_k: float=2.0` |
| volume_features.py:11 | `20` | Volatility rolling 視窗 | `volume_vol_window: int=20` |
| statistical_features.py:36 | `100` | Hurst rolling 視窗 | `hurst_window: int=100` |
| statistical_features.py:8/11 | `20` / `range(2,20)` | Hurst min-len / R-S lag 上限 | 連動 `hurst_window`（建議派生，不另設 field） |
| statistical_features.py:78/88、_hlc3:47/48/58/59 | `250` | Skew/Kurt long-term quantile 視窗 | `stat_long_term_window: int=250`（兩檔共用） |
| statistical_features.py:79/80/89/90、_hlc3 同位 | `0.2/0.8` | Skew/Kurt state 分位門檻 | `stat_state_low_q: float=0.2`、`stat_state_high_q: float=0.8`（共用） |
| statistical_features.py:99/100、_hlc3:70/71 | `0.1/-0.1` | Autocorr state 門檻 | `autocorr_state_threshold: float=0.1`（共用，負值取負） |
| statistical_features.py:72、_hlc3:39 | `[0.05,0.95]` | winsorize 兩端分位 | `stat_winsorize_q: List[float]=[0.05,0.95]`（共用） |

> 註：statistical_features 與 _hlc3 兩檔共用同一組 field，避免漂移。`_calc_hurst_state`（未使用方法）內的 100 / 0.1 不處理。

### 組 B2 — microstructure / signed_structure 殘留視窗（B 類）

| 檔案:行 | 值 | 用途 | 建議 field |
|---|---|---|---|
| microstructure_features.py:38/52/53 | `(5,30)` | OFI / VolMomentum 雙視窗（feature name 含此數字，需同步命名邏輯） | `micro_ofi_periods: List[int]=[5,30]` |
| signed_structure_features.py:71 | `240` | Volume Z-score rolling 視窗 | `signed_volume_z_window: int=240` |
| signed_structure_features.py:73 | `5` | Volume Z clip 上下界 | `signed_volume_z_clip: float=5.0` |
| spectral_features.py:59/60 | `0.10/0.25` | band-power 低/高頻截止（× Nyquist） | `spectral_low_band: float=0.10`、`spectral_high_band: float=0.25` |

> 註：`min_periods = w//4` 一類「固定比例 warmup 保護」**不**參數化（純保護）。

### 組 C1 — performance_metrics 診斷常數（C 類，default-preserving）

| 檔案:行 | 值 | 用途 | 建議 field（RunConfig） |
|---|---|---|---|
| performance_metrics.py:22 | `(5,30)` | direction-prediction 診斷 horizons | `diagnostic_horizons: List[int]=[5,30]` |
| performance_metrics.py:53 | `100.0` | Sortino/Calmar 無下檔上限 sentinel | `ratio_cap: float=100.0` |
| performance_metrics.py:237 | `30` | reward-return correlation 最少樣本數 | `min_corr_samples: int=30` |

### 組 C2 — data_augmentation 強度（B 類；僅 `enable_data_augmentation=True` 生效）

| 檔案:行 | 值 | 用途 | 建議 field（DataConfig） |
|---|---|---|---|
| data_augmentation.py:22/26/30/33 | `0.5`×4 | 各增生操作觸發機率 | `augmentation_prob: float=0.5`（共用） |
| data_augmentation.py:23 | `(0.005,0.02)` | 噪音量級範圍 | `noise_level_range: List[float]=[0.005,0.02]` |
| data_augmentation.py:27 | `(3,8)` | 時間平移步數範圍 | `time_shift_range: List[int]=[3,8]` |
| data_augmentation.py:37-38 | `(0.85,0.95)/(1.05,1.15)` | 縮放因子範圍 | `scale_down_range`/`scale_up_range: List[float]` |

> 備選：`augmentation_method_config` dict（line 48）已存在；可改為讀取既有 dict 而非新增多個 field。**列入裁決**。

---

## 4. 需裁決（adjudicate）

### 裁決 1 — kline.py reward 規則字典（A 類，~40 個數值）
- 位置：kline.py:49-61 規則字典 + :164/243/252-309 型態判定門檻。
- 現況：**已可由 `expert_rules_json_path` 外部 JSON 完整覆寫**。
- 取捨：全搬進 params.py 會讓 dataclass 暴增 ~40 個 field、且與既有 JSON 機制重複。
- **建議：不搬入 params.py**，維持 JSON 覆寫；若要 CLI 調，僅暴露最高層 1-2 個（如型態 reward 全域 scale）。請裁決。

### 裁決 2 — action_masks.py 業務規則常數（A 類）
- :44 `window_minutes=1`（T-1min 強制平倉觸發視窗，hardcoded 在呼叫端）。
- :70 `funding_rate_window_minutes=15`、:72 `min_holding_period=0`（`__init__` 預設；由 make_env 傳入）。
- 建議：`window_minutes=1` 暴露為 `trade.force_close_window_minutes: int=1`（與既有 `funding_rate_window_minutes` 對稱，避免非 1min K 線失效）。其餘兩個已由 make_env 傳入，僅補 trade field 預設。請裁決是否納入本批。

### ~~裁決 3 — combined.py:24 `0.5`~~（已解決）
- `combined_alpha` field 已存在於 FeedbackConfig（params.py:545）→ 屬「已參數化」，**不動**。

### 裁決 4 — prefilter.py method fallbacks（B 類）
- :305/311/313/317 各方法 param 未指定時的 fallback（butter 0.1 / kalman 0.01 / hp 1600 / fft 0.1）、:88 KAMA fast=2/slow=30、:277 apply_causal_filter window=20。
- 現況：`prefilter_param`（單一 float）已是 field，但「未指定時走哪個方法 fallback」仍 hardcoded。
- 建議：低優先；多為 sentinel/方法特定預設，參數化收益低。**建議不動**，列入裁決。

---

## 5. 實作分組（commit 分層，便於 cherry-pick）— 全部完成 ✅

| commit | 內容 | 新 field 數 | before/after 驗證 |
|---|---|---|---|
| `refactor(B10)` | long_rank_window | 1 (data) | Momentum bit-identical |
| `feat(B1)` | price/statistical 特徵視窗與門檻 → DataConfig | 11 (data) | 56 欄 max diff 0 |
| `feat(B2)` | microstructure/signed/spectral 殘留視窗 → DataConfig | 6 (data) | micro9+signed12+spectral4 max diff 0 |
| `feat(C1)` | performance_metrics 診斷常數 → RunConfig | 3 (run) | 預設解析 100.0/(5,30)/30 |
| `feat(C2)` | data_augmentation 強度 → DataConfig | 5 (data) | 6 seeds max diff 0 |
| `feat(action_masks)` | force_close_window_minutes → TradeConfig | 1 (trade) | self-test 全 PASS；w=3 行為正確 |

**合計 27 個新 field**，全部預設＝原 hardcoded → 預設配置零行為變化。
端到端：V3 processor 全管線跑通（123 features）；arg_parser 自動產生全部新 CLI flag。

### 裁決結果（用戶 2026-06-05）
- kline reward dict → **不搬入 params.py**（維持 JSON 覆寫）。
- action_masks → **已納入** force_close_window_minutes。
- prefilter method fallbacks → **不動**。
- combined_alpha → 已是 field，**不動**。
- V4 家族 getattr fallback（ehlers/spectral/wavelet/signed periods/kronos）→ 已有 field，**不動**。
