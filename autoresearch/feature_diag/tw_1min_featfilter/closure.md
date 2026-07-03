# tw_1min_featfilter — Closure（work-in-progress）

> Campaign 進行中。結案時回答以下預先登記的判定問題（E），不得事後增改問題。

## 預先登記的判定問題
1. 哪些 feature family 是 1min drift 主來源？（vs 日線的長窗 + 絕對波動水位）
2. 1min 下長週期 feature（MS_*_1440 ≈ 5.3 sessions）是否仍是 drift 問題，還是日線特有（warmup 假影）？
3. feature filtering 是否比 normalization 更有效？（先驗：PAPER §5.2 vs §5.3）
4. 是否存在「更穩且資訊量不下降」的 feature set？（frontier 規則：晚折 MI ≥ full floor 中取最低 AUC）
5. 是否值得把贏家 feature set 送進 RL？若 NoGo，瓶頸是 feature drift / label drift / concept drift / observation edge 不足？

## 預先登記的 frozen test 協定
- `final_mi_probe.py --kline-freq 1MIN`，評估 **winner set** 與 **full set** 各一次（比照 PAPER §5.4 stable49 vs full109 對照）
- test = post-2022-01-01；跑完後不得回頭調整任何 selection rule

## 冠軍參數
（待結案）

## 飽和軸
（待結案）

## 新增 Lesson（baseline.md diff）
（待結案）
