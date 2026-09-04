# Closure — ssl_pretrain_probe

> **Status: CLOSED — GateFail at Phase 1（2026-09-04）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10，逐折語料截斷）。
> 價格內「自監督預訓練 → 凍結探針」是 saga 最後一條未開的表徵層方向；4h PIT 語料（333 標的、1.62M bars）三種目標
> （S1 masked recon / S2 contrastive / S3 multi-horizon aux）凍結後於日線 crypto 池 r5/cs5/pool5 全落 null。

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | 語料落地（截斷=dev 決策點、因果性 max|Δ|=0、25 檔下市納入、9 幣 perp/spot 日報酬 corr ≥0.995） |
| P1 | S1/S2/S3/C/A/A+ × r5/cs5/pool5：**15 格點 Go 0、folds_pass 0**；S1/S2 ≈ null ±0.005；S3 於 r5/pool5 深負（−0.14/−0.20）；C ≈ S1/S2 |
| 控制 | P1_flat 六臂 3/3 過；P2 依結構 must-fail 全命中；**P3 植入 regime S1 +0.415 / S2 +0.364 / S3 +0.583 全過** → 管線可學、資料無訊號 |
| P2 | 未進（STOP 規則；三目標 val 於語料 74k→804k 視窗已飽和，語料規模消融預期無效） |

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**自監督預訓練表徵（masked / contrastive / return-aux，4h 語料 → 日線方向類標籤）**。
- 合併 L-XDA01：日線 crypto 方向/橫斷面/池 timing 標籤上，from-scratch、跨標的 attention、自監督預訓練三種序列表徵皆無增量；**價格內表徵層對此標籤家族收口**。

## 新增 Lesson
- **L-SSL01**：4h 大語料自監督預訓練不改變凍結表徵探針結論——S1/S2 ≈ null、C from-scratch 同級；預訓練可學性（P3）成立故死因=觀測無訊號非樣本量/初始化；**S3 方向回歸預訓練轉移時「自信地錯」**（r5/pool5 深負 −0.14/−0.20，cs5 不受影響）= 4h 方向不轉移到 5 日方向，且方向型 aux 目標會把偽方向硬編進嵌入；方法學：凍結探針 campaign 必配植入結構的可學性控制（P3），否則 null 讀數無法區分「工具失效」與「資料無訊號」。

## Open threads
- 價格內表徵層（單標的序列 / 跨標的 token / 自監督）三路皆收口；非價格模態多次 DNS（L-MG01）。剩餘未測方向見北極星：二階/vol 狀態 label、棄權 meta-label 一般化、多尺度一致、path-signature（皆為 label/目標框架軸，非表徵軸）。
- 未做：預訓練嵌入接**非方向**標籤（vol 狀態 / 棄權）——若北極星選 vol 軸，可零成本複用本 encoder 快取（`Datas/external/ssl_pretrain/enc_*.pt`）。

## 工具 / 資料
`tools/ssl_pretrain/{build_corpus,pretrain,probe_ssl}.py`（flag-gated、獨立於訓練 pipeline）；語料 `Datas/external/ssl_pretrain/`（gitignored）；讀出器沿用 `tools/xasset_daily/probe_three_arm.py`。
