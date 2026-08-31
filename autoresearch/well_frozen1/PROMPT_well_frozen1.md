# well_frozen1 — W 家族 frozen 一次性監測讀取（用戶裁決 2026-08-31）

> **授權**：用戶明確裁決「如有 test data 當作監測，施做 W1→W1v2 與 R2 conviction」＋
> 「W1 live-forward 納入 CS 附錄腿」。本 spec 為該裁決的執行件——
> **消費 well_gen 家族 frozen 窗（2024-12-11 → 資料端 2026-06-11，約 18 個月）一次**。
> 此後該窗對本家族（W1/W1v2/R2/CS）任何再調整皆屬 in-sample，不得再作 OOS 宣稱。

## 0. 資料切分事實（回答用戶 Q1，寫入紀錄）

- well_gen 全系列無單一 train/valid/test 三切；設計＝ **dev 窗（<2024-12-11，含內部
  walk-forward 折）＋ frozen hold-out（≥2024-12-11，至今零接觸）**。
- 有擬合的部件（W2 GBDT、meta-abstain HGB）在 dev 內以 walk-forward 折自帶 train/valid；
  純規則臂（sig168、agree、R2 conviction、CS spread）無擬合、frozen 窗即為其純 OOS。
- W1 base 的 OOS 已由 crypto_universal（uni_007）先期消費；**W1v2 / R2 / CS 附錄配方
  從未接觸 2024-12-11+** ——本讀取對它們是真 OOS（配方全部凍結於 wg2/wg4/wg5 commit）。

## 1. 凍結配方（零改動、零掃描；來源 commit）

| 臂 | 配方 | 來源 |
|---|---|---|
| W1 | sig168 × clip(σ*/σ, 0.25, 1.5)（overlay；σ*=dev 中位/sym） | wg2 臂 2（現行） |
| W1v2 | sig168 × 1[agree sig720] × 1[meta-keep] × overlay | wg2 臂 8（818be1a） |
| R2 | alt 反向 sign(r_btc+r_eth)，僅 \|r_btc\|>1.5·EWMAσ 事件段 | wg2 A2（818be1a） |
| CS | crypto9 r_168h CS rank top3-bottom3 dollar-neutral 24h | wg4 Cell B（8b3f2b9） |
| 疊加 | W 勝者＋CS 各 50%（calendar-daily 對齊後平均） | wg5 §6（9db1b6c） |

Frozen 窗擬合紀律（live-forward 語意）：vol_size σ* 固定為 dev 中位（凍結常數）；
meta-keep HGB **年度 walk-forward 續訓**（2025 折 train<2025-01、2026 折 train<2026-01——
預測時點前 label 已實現，合法）；特徵 σ*（sigma_ratio）同步 per-fold train 中位。
會計同 wg2/wg4：4H 段、maker 2bps 主讀＋taker 7bps 副讀、√365；疊加以 calendar-daily
聚合對齊（W1 與 CS 的 4H 段相位不同，日聚合為誠實公分母）、√365。

## 2. 決策規則（分析前凍結——讀數落地即自動裁決，無事後選擇）

- **D1（W1→W1v2 換裝）**：frozen Sharpe(W1v2) > Sharpe(W1) → 換裝 W1v2；
  否則維持 W1、W1v2 記 dev-only 過擬合嫌疑。
- **D2（R2）**：frozen maker Sharpe > 0 → 入觀察清單（小倉 live-forward）；
  ≤ 0 → 衰減確認、僅存記錄件不部署。
- **D3（CS 附錄腿）**：CS frozen maker Sharpe > 0 **且** 疊加(D1 勝者+CS) ≥ 該勝者單臂
  → 納入 50:50 疊加腿；CS > 0 但疊加 < 單臂 → CS 入觀察清單不疊加；CS ≤ 0 → 不納入。

## 3. 凍結預測（P-WF1-1..4，分析前）

- **P-WF1-1**：W1/W1v2 frozen 皆正但低於 dev（衰減家族）；W1v2 > W1（Δ +0.1~+0.4，
  濾網在 chop 段護城）→ D1 換裝分支。
- **P-WF1-2**：R2 frozen ≈ 0 或負（2024≈0 趨勢延續）→ D2 衰減確認分支（不部署）。
- **P-WF1-3**：CS frozen 正但 0.3~1.0（自 dev 1.586 衰減；dynamic-19 的 2024 0.44 為悲觀錨、
  crypto9 的 2024 1.31 為樂觀錨）；疊加 ≥ 單臂 → D3 納入分支。
- **P-WF1-4**：本讀取後 W 家族 live 配置定案（W1 或 W1v2）＋CS 腿裁決落地；
  frozen 窗此後對本家族封存。

## 4. 產出物

`tools/well_gen/wf1_run.py`；`autoresearch/well_frozen1/reports/wf1_read.md` + `wf1.tsv`；
baseline.md（frozen 消費記錄＋live 配置定案）；記憶檔（frozen 已消費 + live 配置）。
commit 分層 spec/code/report。逐年（2025、2026H1）分解必報；讀數對不上預測如實寫。
