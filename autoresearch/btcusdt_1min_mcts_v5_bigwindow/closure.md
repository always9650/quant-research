# Closure — btcusdt_1min mcts_v5_bigwindow

> **Status: CLOSED（2026-06-09）— OHLCV 衍生 NoGo，但 cross-asset 為第一個真實新訊號源**。
> 13 個子實驗系統性窮盡「單一標的 OHLCV 內」的方向 edge（全 null），最終 **cross-sectional
> 跨標的橫斷面**首次帶來乾淨資訊增益（MI_LB walk-forward 翻倍），augmented+信心門檻達 net −1.2
> （15% coverage）— **史上最接近、距破成本牆僅一哩**。→ 衍生**焦點 cross-asset 新 campaign**。

## 完整弧線（gate 001 → 006c）

| gate | 測什麼 | 結論 |
|---|---|---|
| 001 | v5 全特徵 + window60 序列, D-sweep, 固定分割 | MI_LB<0；事後證實固定分割過度悲觀 |
| 002 | walk-forward × 1min/15min/1h | MI_LB→~0；gross 全正=微弱真 edge；net 深負, **leverage-invariant** |
| 003 | 信心門檻 τ→0.9 | 高把握 net 趨 0 不過；edge≪7bps 成本 |
| 004 | 殘差能量家族 ablation（GBDT+tinyTF, D-sweep） | 方向軸零增量（vol 特徵，方向死） |
| 005 | capacity sweep + regime 分層 | regime-specific **否證**（dir_hit 均勻54%）；capacity 邊際（1min d128>d64 但飽和、net 仍負） |
| 006a | pooled 多標的訓練 | 助泛化（正則化）**不助 edge**；majors 同類型 OHLCV 無新訊號 |
| **006b** | **cross-sectional 橫斷面** | **第一個正向**：MI_LB 0.0136→0.035（WF 翻倍）= 真實新資訊；但增益在校準非方向 |
| **006c** | **信心門檻 × augmented** | **史上最接近**：τ=0.7 net −3.2→**−1.2**（15% cov）；仍未穩健 net>0 |

## 終態結論

1. **單一標的 OHLCV 衍生方向 edge：結構性 NoGo**。窮盡 v5 全特徵（頻域/小波/HLC3/microstructure/
   volume/MTF/殘差能量）× 大窗口 × 序列模型 × 容量 × regime — 方向天花板 ~54% dir_hit，
   **資訊極限非容量/regime/市場多樣性**（root cause A 確認並大幅精緻化）。
2. **成本牆 = edge ≪ 7bps，leverage-invariant**（net Sharpe 對曝險不變 → 降 leverage 不解；
   解釋 mcts_oracle closure 的 spot RL 為何也全損）。
3. **cross-asset 是真實新訊號源**：跨標的橫斷面（相對強弱/領先-落後/廣度/離散度）首次乾淨抬升
   MI_LB（WF 翻倍）+ net（−88→−64），augmented+gate 達 net −1.2（15% cov）。**方向找到、距離量化。**

   > **⚠️ 校正（2026-06-09，cross_asset campaign 對抗驗證 P-METHO-03）**：「距破牆一哩」過度樂觀。
   > augmented τ0.7 net −1.2 仍**負**、IQR 2.22（≈2×|median|，**跨 fold 跨 0**）、sig_pvalue 0.25（方向技能
   > **不顯著**）、balanced_acc lift 僅 +0.003、gross lift 換 horizon 即消失（D60 −0.01）。**實際 = 未過 gate**，
   > 最可能機制是弱共因子（market-beta）、regime-fragile。是否為真 alpha 由後續 A2（beta-adjusted）+
   > time-shuffle null 裁決。見 `../btcusdt_1min_cross_asset/closure.md`。

## 使用者假設的逐一裁決（教學相長）

| 假設 | 裁決 |
|---|---|
| 固定分割不公平 | **對**（WF 把 MI_LB −0.05→~0） |
| 序列/大窗口藏訊號 | 部分（tinyTF MI_LB 略>GBDT，但經濟無關） |
| 模型太小 | 邊際對（1min d128>d64）但飽和、不破牆 |
| 不同 regime 需不同提取器 | **否證**（dir_hit 跨 regime 均勻 54%） |
| 市場太單一 | pooling **否**；**cross-sectional 對**（你直覺的正確版本） |

## 冠軍參數 / 飽和軸

- **無交易冠軍**（net 全負）。但有**方向冠軍**：augmented(BTC v5+CS) + 信心門檻 τ=0.7（net −1.2, 15% cov）。
- RL network 若投入採 **d128 級**（d256 過擬合）。
- 飽和軸：單一標的 OHLCV 一切變體（v5 窮盡）；容量；regime；pooling。
- **未飽和（前進軸）**：cross-asset 深度（更多標的/beta-adj/lead-lag）、cost 結構、order book/on-chain。

## 新增 Lesson（baseline.md §C 候選）

- **L-V5G01~03**（gate 001-003）：OHLCV 衍生 + 大窗口 + 序列 = edge≪成本, leverage-invariant。
- **L-V5G04**：殘差能量方向死、≤ Trailing_RV（vol 軸亦無增量）。
- **L-V5G05**：regime-specific 提取器否證（dir_hit 均勻 54%）；capacity 1min sweet-spot d128 但經濟無關。
- **L-V5G06**：**pooling 助泛化不助 edge；cross-sectional 是第一個真實新訊號（MI_LB WF 翻倍），
  augmented+gate net −1.2 距破牆一哩**。`principle: P-RL-10`（edge 來源 = cross-asset）。

## 可重用資產（flag-gated / 工具）

- `modules/processors/realtime_dataprocessor_v5.py`（全特徵聯集，processor_version='v5'）+ `core/residual_features.py`。
- `tools/mcts_oracle/`：`sequence_joint_probe[_wf]`、`confidence_gate_probe`、`residual_ablation_probe`、
  `regime_stratified_probe`、`capacity_sweep_probe`、`pooled_multisymbol_probe`、`cross_sectional_probe`、
  `confidence_gate_xsec`。**序列聯合 gate 方法學**（Barber–Agakov MI 下界 + 經濟天花板 + 信心門檻）為
  核心可重用資產——任何新特徵/資料先過此 gate 證 edge>成本再投 RL。

## 下一步 → 焦點 cross-asset 新 campaign

`exp/btcusdt_1min-cross_asset`（建議）：
1. **加深 CS**：全 7-10 標的、beta-adjusted RelStr、per-symbol finer lead-lag、橫斷面 flow/vol proxy。
   目標 augmented+gate τ=0.7 的 −1.2 → net>0（穩健、coverage>10%）。
2. **過 gate 後投 RL**：BTC v5+CS observation、d128 network、含「不確定就 HOLD」棄權機制、
   confidence-gated reward。
3. 若 CS 加深仍卡：cost 結構（maker）或更外圈資料（order book L2 / on-chain）。

相關：`../btcusdt_1min_mcts_oracle/closure.md`（root cause A 原始）。
