# tw_1min_featfilter — Closure（2026-07-03 結案）

**Campaign**：`kline_freq=1MIN` 下 v3 feature family 的分佈漂移歸因與 Train-only 特徵過濾。
40 檔（l4 基底）、train-internal 3 時折（pre-2022）、frozen test 一次（post-2022）。
T001 pilot → T002 全基底+2×2 拆解 → T003 最小砍集+MI 語意分解 → T004 frozen。

## 預登記判定問題的答案

1. **1min drift 主來源**：`MS_BodyRatio_{1,5}`（有號短 period 實體比例）兩個特徵攜帶
   full-AUC 0.917 中的 ~0.17（單特徵 KL 0.372）；機制 = tick 粒度 / zero-return 佔比隨
   活躍度漂移，rolling zscore 救不了分母粒度。殘餘 0.74 = Shadow/Body 擴散（vol-regime），
   與日線殘餘同構。**與日線主源（長視窗+絕對波動水位）不同構。**
2. **長週期 feature 在 1min 非問題**：cap ladder（240→10）AUC 全平、`no_msr_long` 不動；
   `MS_*_1440`（≈5.3 sessions）KL 僅背景水位——日線 *_1440 的病是多年 warmup 假影，
   1min 無此病。日線 stable49 映射到 1min 幾乎無效（AUC 0.943）＝**穩定特徵集不跨頻率**
  （修正 PAPER §5.6「L2 子集頻率不變」——該結論只在 1DAY→5MIN 成立，1MIN 破功）。
3. **filtering vs normalization**：filtering 是強槓桿（−2 特徵 → −0.17 AUC）；L3 未在
   1min 重掃（繼承 PAPER §5.3 日線「zscore 勝、rank 引入聯合結構」先驗，固定 zscore）。
   誠實邊界：normalization 軸在 1min 的重排序未被否證，僅被先驗跳過。
4. **「更穩且資訊不降」的 set 存在**：winner `msr_short_no_stat`（101 特徵；frontier 規則
   = 晚折 MI ≥ full floor 取最低 AUC）。Frozen test：**每個 h 的 OOS MI ≥ full，h5 反轉符號
   （+0.072 vs −0.069，0.141 nat swing；full 顯著低於 null band = 漂移特徵主動誤導）**。
   日線的「免費改善」在 1min 升級為**決定性改善**。
5. **RL 判定：NoGo（不投）**。瓶頸**不是** feature drift（可過濾）、**不是** concept drift
   （signflip=0，1min 符號穩定）、label drift 輕微（activity 佔比漂移）——是 **observation
   edge 的經濟量級不足**：h1 統計 GO 的語意是 bid-ask bounce 方向（saga 定量 11-27bps ≪
   60bps 成本）、h5 約半為 activity（vol clustering，sizing 軸素材而非方向 edge）。
   與 saga 根因 A 家族一致。

## 冠軍（deliverable，非交易 alpha）

- **穩定 1min 觀測集**：`msr_short_no_stat` = full − {MS_Range_1,MS_Range_5,MS_BodyRatio_1,
  MS_BodyRatio_5} − stat family（Skew/Kurt_State_{w}）；清單 `t004_sets.json`。任何未來
  tw 1min 監督/RL 工作的預設觀測；`MS_BodyRatio_1/5` 進拒絕清單（高漂移零增量）。
- 最小砍集等價類：`drop_body15`（−2 特徵）拿走 98% 效果（AUC 0.7513）。
- 工具：`family_sweep.py`（family 歸因 + label-先算-再-subsample pooling + MI 語意分解）、
  `final_mi_probe.py` 1MIN 擴充（multi-set 共 panel、intraday 記憶體護欄）。

## 飽和軸

- family removal（time/regime/abs_vol/hlc3/micro/ms_return）：AUC 全 ~0.91±0.005，無槓桿
- window-cap 軸：1min 全平（240→10），勿再掃
- 12 檔 pilot 的 MI 排序不可靠（T001→T002 反轉）；MI 資格判定必須全基底

## Open threads

- L3 normalization 在 1min 的重掃（被日線先驗跳過）；per-session 特徵（去 overnight 黏合）
- h5 activity 成分（vol clustering）作為 sizing/vol-targeting 素材——需接 [[project_exposure_cost_axes_exhausted]] 的 sizing 軸重開脈絡
- 殘餘 0.74 的 Shadow/Body 擴散漂移未歸因到可移除單位（同日線殘餘，疑似不可達 floor）

## baseline.md diff

§C-5 新增 **L-FF01**（見 baseline.md）。
