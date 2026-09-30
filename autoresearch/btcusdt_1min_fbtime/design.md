# btcusdt_1min_fbtime — design

**狀態：FROZEN 2026-09-30（Stage 1 預測與 kill 條件凍結於本 commit，
早於任何 Stage 1 讀數）。凍結後不可事後改。**

HH-99（H5 縫隙卡）。parent = **BTC1M-EXE-005**（`btcusdt_1min_calib_tape`，
R-CT01）。

## 0. 範圍：使用者 2026-09-30 裁決覆寫原卡

原卡要問「R-CT01 的 maker 成本假設撐不撐得住」。使用者裁決（HH-99 留言
`01a0f05e`）指出**研究結論已由 L-FT01 決定**（`lessons.yaml:599`，
2026-07-29 frozen 終局 NoGo：R-CT01 Sharpe +0.05、@tk10 全滅），因此：

- 本卡**不重新裁決部署**。原卡 K2「BTC 1m 部署線結案」已成立、不再觸發。
- 本卡改作 **tape 成交儀器的回歸基準**：Stage 0 證明儀器在現行
  `origin/main` + 現行資料下仍複現 parent 錨點；Stage 1 讀單軸變動的位移量。
- 原卡「把 maker 費率常數換成逆選擇直測」**不執行**：逆選擇已內含於 E3
  maker-chain 會計（限價成交 = tick 穿越、未成交即不交易、報酬由掛單價
  起算；`results_e3_m1m4.tsv` 成交 vs 未成交 m4_drift 差 4–7 bps）。
  費率常數只剩 MAKER_RT / MIXED_RT 兩個手續費項，不是滑價代理。

**邊界聲明（嚴禁越界）**：不動選點層（τ(π̄) 逐字沿用）、不動 π̄、不動
標籤／母體、不重訓任何模型（零 HGB / 零 RL fit）、不動事件集合
（9,398 events / 264 全事件日逐字沿用 parent 的
`results_e3_events.tsv`）。tape 面零選擇：無網格、無鄰點掃描、無事後排折。

---

## 1. 凍結載體（逐字沿用 parent，零重寫數學）

| 載體 | 值／來源 |
|---|---|
| 事件集 | `autoresearch/btcusdt_1min_calib_tape/results_e3_events.tsv`（9,398 列，committed，一字不動） |
| 邊界註記 | 同目錄 `plan_notes_e3.txt`（`boundary_dropped 442`） |
| tape | `Datas/l2/aggTrades/BTCUSDT-aggTrades-<date>.zip` × 264（share 正本，`data_manifest_hash` 見 campaign.yaml） |
| 會計 | `tools/feature_diagnostics/l2_exec_pilot.py` 之 `stage_metrics2`（frozen，本 campaign **不修改**）；`H=60`、`MAKER_RT=2.0`、`MIXED_RT=6.0` |
| 模型輸出 | `autoresearch/btcusdt_1min_gbdt_topq/preds/v3_C00_h60_f{0..3}.npz`（committed，不重訓） |

## 2. Stage 0 — 基準重測（已完成，見 §6）

以現行 `origin/main`（5c00c80）+ 現行鏡像資料重跑 parent 錨點，與 closure
原數字並列。**不要求逐位一致，也不因不一致而停——位移本身就是讀數。**

兩個層次：

- **Stage 0a**：`gbdt_calibtape_probe.py --stage read` 逐字重跑（沿用既有
  npz，不重訓）。錨點 = closure 的 `chain_med [+14.369, +3.805, +6.668,
  +9.980]`、`chain_med med₄ +8.324`、`chain_mean med₄ +5.385`。
- **Stage 0b**：T1 錨點對**現行資料**重導出（`n_clu [2401, 7024, 117,
  298]`、`net_clu@mk2 ["+7.48","-1.79","+17.40","+5.57"]`）。0a 只消費
  committed 事件表與 tape、**不讀 npy**，若只跑 0a 則「資料更動」這一軸
  根本沒被測到；0b 才是資料漂移的真正探針。0b 以**報告代替 assert**
  （frozen `build_e3_events` 內是 `assert`，不一致會 crash 而非留下讀數）。

## 3. Stage 1 — 唯一變動軸：taker fallback 的計價時點

### 3.1 現況（frozen，`l2_exec_pilot.py:505-514`）

```
ent_ok = 進場限價 @ entry Close 於 [et+60s, et+120s) 穿越成交
xdef   = 出場限價 @ exit Close 於 [xt+60s, xt+360s) 穿越成交
not ent_ok -> chain = nan（未成交 = 不交易）
xdef       -> chain = gross_close - MAKER_RT        (2 bps RT)
else       -> chain = net_tape                     (6 bps RT，taker fallback)
```

`net_tape` 的價格 `p_tape` 取自**出場分鐘**：`base` = `[xt+55s, xt+60s)`
VWAP（空則退回 `[xt, xt+60s)` 整分鐘，`last5_fallback` 記 1），再減
`side × half-spread`，spread 量在同一個出場分鐘。

**問題**：出場 maker 掛 300 s，`xt+360s` 才知道沒成交；但 fallback 的
taker 卻用 `xt+60s` 附近的價格計價。**這是 300 秒的 look-ahead**——用了
「決定要吃單」之前的價格。

### 3.2 變動

fallback 改在「得知未成交」的時點 `t_d = xt + 360s` 計價：

- **B1（字面最小差異）**：`base` 改取 `[t_d, t_d+5s)` VWAP（空則退回
  `[t_d, t_d+60s)`），**spread 仍用出場分鐘的值**。
- **B2（計價時點一致，主讀）**：`base` 同 B1，**spread 也改在決策分鐘
  `[t_d, t_d+60s)` 量**。

B2 為主讀：half-spread 是成交價的一部分，留在另一個分鐘量是時點不一致的
混合體。B1 併報為敏感度（證明位移不是 spread 搬家造成的）。兩者同一個
迴圈算出，無額外自由度。

**不變**：`ent_ok` / `xdef` 判定、MAKER_RT / MIXED_RT、xdef 分支的
`gross_close - MAKER_RT`、事件集合、折切割。變動只作用在 336 個
fallback 事件（3.90% of filled，per-fold 3.3–5.7%，Stage 1 scoping 實測）。

### 3.3 日界處理（明文）

parent 的剔除規則只保證 `xt+300s` 落在進場 UTC 日內（frozen `xdef` 窗
已到 `xt+360s`，本身就有 60 s 溢出）。B1/B2 需要 tape 到 `xt+420s`（最壞
情形）。實測跨日界事件：`xt+365s` 6 筆、`xt+420s` 11 筆，且所需次日檔
**全部已在 264 日集合內**。處理方式：需要時載入次日 tape 併接，
**逐筆計數並在報告列出**；不剔除、不靜默產生 nan。

## 4. 凍結預測（Stage 1，讀數前寫定）

| # | 預測 |
|---|---|
| **P1** | `chain_med` 四折位移 \|Δ\| < 0.5 bps 全部成立，`chain_med med₄` 位移 \|Δ\| < 0.5 bps。理由：中位數對 3.90% 的尾部子集穩健。 |
| **P2** | `chain_mean` 的 \|Δ\| 在 ≥3/4 折大於同折 `chain_med` 的 \|Δ\|。理由：均值全額吃下 fallback 子集的位移。 |
| **P3** | `chain_mean med₄` 位移方向為**負**（Δ < 0）。理由：出場限價 300 s 未成交本身就是「價格沒往有利方向走」的訊號，延後 5 分鐘計價應延續逆向漂移。 |
| **P4** | G1、G2 兩個凍結 gate 的布林結果**不變**（皆 True）。即：這個 look-ahead 不是 R-CT01 當年立案的成因。 |

**先驗信心**：P1 高（中位數穩健性幾乎是算術必然）；P3 最不確定
（延後計價也可能遇到均值回歸而轉正），50/50。

## 5. Kill / gate 條件

| # | 條件 | 後果 |
|---|---|---|
| **K1** | 任一折 exit definite-fill 率 < 60% | 模擬掛單假設太樂觀 ⇒ 停下修儀器，不讀經濟面 |
| **K1b** | 本 campaign 探針重算的 **variant-A（基準）** `net_chain` 欄與 frozen `results_e3_m1m4.tsv` 的 `net_chain` 欄不是全 9,398 列逐列相同 | **STOP**：重算不忠實 ⇒ 修探針，**不准讀 B1/B2** |
| **K2** | 原卡「R-CT01 chain_med med₄ ≤ 0 ⇒ BTC 1m 部署線結案」 | **不再觸發**：結案已由 L-FT01 於 2026-07-29 成立（使用者裁決） |

K1b 是本 campaign 的 T2 等價物：先證明我能逐列複現舊數，才准讀新數。

## 6. Stage 0 讀數（已落地，凍結於本 commit 之前的執行）

| 錨點 | 原值（closure） | 重測值 | Δ | 可能原因 |
|---|---|---|---|---|
| `chain_med` f0 | +14.369 | +14.369 | 0 | — |
| `chain_med` f1 | +3.805 | +3.805 | 0 | — |
| `chain_med` f2 | +6.668 | +6.668 | 0 | — |
| `chain_med` f3 | +9.980 | +9.980 | 0 | — |
| `chain_med med₄` | +8.324 | +8.324 | 0 | — |
| `chain_mean med₄` | +5.385 | +5.385 | 0 | — |
| `n_clu`（0b） | [2401, 7024, 117, 298] | 同 | 0 | — |
| `net_clu@mk2`（0b） | ["+7.48","-1.79","+17.40","+5.57"] | 同 | 0 | — |

`results_e3.tsv` 與 `results_e3_m1m4.tsv` 重跑後與 committed 版
**byte-identical**（`cmp` 實測）。

**Δ 全為 0 的原因（不是運氣）**：E3 鏈消費三個輸入——
`Datas/BTCUSDT_1min_v3.npy`（`gbdt_3class_probe.NPY`）、committed 的
`preds/v3_C00_h60_f{0..3}.npz`、aggTrades tape。HH-108 重產的是
**`BTCUSDT_1min_v5.npy`**，`v3.npy` 未被觸碰（sha256 對 MANIFEST 正本
相符）。因此「資料已有更動」對本鏈為**零暴露**，不是儀器巧合。

## 7. 產出物

| 檔 | 內容 |
|---|---|
| `design.md` | 本檔（FROZEN） |
| `campaign.yaml` | campaign 卡 |
| `tools/fbtime_probe.py` | Stage 0b + Stage 1 探針（scope / stage0b / read） |
| `results_stage0.tsv` | Stage 0 錨點對照表 |
| `results_stage1.tsv` | Stage 1 per-fold summary（A / B1 / B2） |
| `results_stage1_events.tsv` | fallback 子集 per-event 明細 |
| `reports/stage0.md` / `reports/stage1.md` | T1／T2 報告 |
