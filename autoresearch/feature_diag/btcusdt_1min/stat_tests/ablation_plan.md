# BTC 1MIN v3 穩定特徵集 ablation — 預登記協定（訓練開始前凍結）

> 日期：2026-07-07
> 上游：`feature_stability_report.md`（2026-07-06 三層統計 battery）
> 原則：IC/MI 非主導 —— 統計層選集必須以 ablation 訓練為主導判準

## 三臂定義（觀測子集，餵入同一 `Datas/BTCUSDT_1min_v3.npy` cache）

| 臂 | 觀測特徵數 | `Fit_Model.yaml` BTCUSDT `drop_column` | 假說 |
|----|-----------|------------------------------------|------|
| **A**（全集 baseline） | 94 | `[]` | 對照組 |
| **B**（stable-47） | 47 | 下列 47 欄（= 94 − stable core） | 觀測縮減無損且降噪（B ≥ A） |
| **C**（僅剔漂移） | 91 | `BB_Width_{20,50,100}` | 零 trade-off 剔除（C ≥ A） |

> 注意：repo 現行預設 BTCUSDT `drop_column` 即為 C 臂（BB_Width×3，Trial 017 遺留）。
> A 臂反而需要清空 drop_column。標準 baseline（fix_data Trial 002）實際上以 ~C 臂觀測訓練。

### B 臂 drop 清單（47 欄 = 全集 − h5∩h30∩h60 stable core）

```
BB_Width_20, BB_Width_50, BB_Width_100,
RSI_Momentum_20, Momentum_Acceleration,
BB_Position_Momentum_20, BB_Position_Momentum_50, BB_Position_Momentum_100,
Volatility_Ratio, Momentum_Bear_Regime,
Low_Position_vH20, Low_Position_20, MA_Distance_20, MA_Distance_50,
Open_Position_vH100, Low_Position_vH100, Low_Position_100, MA_Distance_100,
HL_Gap, Upper_Shadow, Lower_Shadow, Body, Gap_Volatility,
Skew_State_20, Kurt_State_20, Skew_State_50, Kurt_State_50, Skew_State_100, Kurt_State_100,
HL_Gap_x_Hurst,
Regime_VolHigh_20, Regime_VolHigh_50, Regime_VolHigh_100,
Skew_HLC3_State_20, Kurt_HLC3_State_20, Skew_HLC3_State_50, Kurt_HLC3_State_50,
Skew_HLC3_State_100, Kurt_HLC3_State_100,
MS_Range_1, MS_Range_5, MS_Range_30, MS_Range_240, MS_Range_1440,
weekday, hour, minute
```

（保留的 47 欄 = `relation_stability.tsv` 中 horizon 5/30/60 三者 verdict=stable 的交集，
與 `feature_stability_report.md` §② 所列一致。）

## 訓練協定（全臂統一）

- config：`configs/btcusdt_1min.yaml` + `--data.processor_version v3 --data.enable_data_process false`（cache 已於 2026-07-06 重建，勿再跑 process2npy）
- 冠軍參數（baseline.md §A 補齊 yaml 缺項）：`lr 3e-4 / clip_range 0.10 / vf_coef 0.3 / gae_lambda 0.95 / max_grad_norm 0.5 / dim_feedforward 256 / dropout 0.2`；yaml 已鎖 `n_steps 16384 / batch 2048 / n_epochs 6 / ent_coef 0.05 / sortino feedback + metric`
- timesteps：**2,000,000**（≥2M 下限；三臂統一故相對比較公平；L-V04 短訓紅線之上）
- seeds：**{42, 123}** 每臂 2 seeds，**sequential**（禁止並行訓練）
- 執行順序：A42 → B42 → C42 → A123 → B123 → C123（先完成單 seed 全臂對照）
- project_name：`btcusdt_1min_v3_ablation_{ARM}_s{SEED}`（tfevents 於 `runs/` 各自隔離）
- 特徵過濾機制：每臂啟動前編輯 `modules/Fit_Model.yaml` BTCUSDT `drop_column`
 （main.py 啟動時讀取；sequential 下無競態；**零程式碼修改**，全部 run 結束後還原）

## 判準（訓練前凍結）

1. **主信號**：tfevents `eval_on_valid_set/*` 曲線（Sharpe / Sortino / CAGR / trades）
   ＋ best_model 指標。**禁用 standalone `--mode evaluate` trade_log**（D3 同質性）。
2. B ≥ A（曲線終段與 best 皆不劣）→ 支持「觀測空間縮減無損且降噪」。
3. B < A → 需區分訊號損失（eval 方向指標退化）vs 容量效應（訓練 reward 曲線正常但 eval 更差）。
4. C vs A → 驗證 BB_Width 零 trade-off 剔除假說。
5. seed 間分歧大於臂間差異 → 判定「臂間無可分辨差異」（L-D06 seed sensitivity 前科）。
6. **test（2022-01+）不接觸**：訓練/選模僅用 train/valid（pre-2022 內部 70/30）。
   上輪 frozen readout 已消費一次 test；本輪結束後如需 test 佐證，僅做一次性報告且需另行標註 selection-leakage 風險。
7. 預期管理：本實驗判定的是**觀測子集的相對優劣**，不改變 RL 整體 NoGo（根因 A 缺 edge）。
