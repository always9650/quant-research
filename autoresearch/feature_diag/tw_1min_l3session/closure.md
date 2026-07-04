# tw_1min_l3session — Closure（work-in-progress）

**Campaign**：tw_1min_featfilter 後續——(A) L3 normalization 1min 原生重掃（含「rank 能否
救回 MS_BodyRatio_1/5」）；(B) per-session（去隔夜黏合）對 drift/MI 的效應量測。
40 檔 1min v3 基底、train-internal 3 時折（pre-2022）沿用。

## 預登記判定問題（結案時必答）

1. L3 在 1min 的排序是否與日線一致（zscore 勝 rank on 聯合 AUC）？
2. rank 類變換能否救回 MS_BodyRatio_1/5（單特徵 KL 崩塌 + full-AUC 大降 + 晚折 MI 不損）？
   若能，「移除特徵」vs「換正規化」在同一 frontier 上誰支配？
3. 隔夜黏合佔 1min drift/MI 的多少（per-session label Δ MI per h；時段分層 AUC 結構）？
4. 穩定 101 集（msr_short_no_stat）是否需要修訂？
5. 是否影響 RL NoGo 判定（先驗：否——經濟量級是根因）？

## Frozen 協定（預登記）

- test（post-2022）至多接觸一次，僅當 T001–T003 產生「Train 內部 frontier 支配現任 winner」
  的新組合才跑 T004；否則不碰 test。
- **誠實限制**：同一 test 期已被 tw_1min_featfilter T004 消耗一次。本輪 frozen 定位
  confirmatory（確認新組合不劣於已發表 winner），不得作為新發現的 discovery 證據；
  報告與本檔必須明示第二次使用。
- 判定沿用：20-offset label-roll null + posctrl；每 h real > null95 且 > 0 = GO。

## 答案（結案時填）

（待 campaign 完成）
