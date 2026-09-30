# Stage 1 — taker fallback 計價時點（T2 完整報告）

BTC1M-EXE-007 / HH-99。平台 `1.5.0 (5c00c80)`，design FROZEN `80079aa`
（commit 早於第一筆 Stage 1 讀數）。`data_manifest_hash`
`f507be23…9188bc`。零模型 fit，host-mac-a，read 階段 77 s。

## 1. 被攻擊的假設

`l2_exec_pilot.stage_metrics2:505-514` 的 maker-chain 分支：

```
ent_ok = 進場限價 @ entry Close 於 [et+60s, et+120s) 穿越成交
xdef   = 出場限價 @ exit Close 於 [xt+60s, xt+360s) 穿越成交
not ent_ok -> chain = nan            未成交 = 不交易
xdef       -> chain = gross - 2bps   maker round-trip
else       -> chain = net_tape       taker fallback, 6bps round-trip
```

`net_tape` 的價格取自 `[xt+55s, xt+60s)`（**出場分鐘**）VWAP，空則退回
`[xt, xt+60s)` 整分鐘。問題：出場 maker 掛滿 300 秒，`t_d = xt+360s` 才知道
沒成交，卻用 `xt+60s` 附近的價格計價 —— **300 秒 look-ahead**。

## 2. 變動（唯一軸）

| 變體 | 價格窗 | half-spread 量測窗 |
|---|---|---|
| **A** 基準（frozen） | `[xt+55s, xt+60s)`，退回 `[xt, xt+60s)` | 出場分鐘 `[xt, xt+60s)` |
| **B1** 敏感度 | `[t_d, t_d+5s)`，退回 `[t_d, t_d+60s)` | 出場分鐘（不動） |
| **B2** 主讀 | 同 B1 | 決策分鐘 `[t_d, t_d+60s)` |

B2 為主讀：half-spread 是成交價的一部分，留在另一個分鐘量測是時點不一致的
混合體。B1 併報以證明位移不是 spread 搬家造成的。兩者同一迴圈算出，零額外
自由度。**不變**：`ent_ok`/`xdef` 判定、`MAKER_RT=2.0`/`MIXED_RT=6.0`、
xdef 分支、事件集合、折切割。

## 3. Gate（讀經濟面之前）

**K1 — 出場 definite-fill 率 ≥ 60%**（掛單假設可信度）

| fold | f0 | f1 | f2 | f3 |
|---|---|---|---|---|
| `exit_def300_rate` | 0.9427 | 0.9673 | 0.9554 | 0.9570 |

全部 ≫ 0.60 ⇒ **PASS**。（原卡 K1 門檻逐字沿用。）

**K1b — 變體 A 必須逐列複現 frozen `results_e3_m1m4.tsv` 的 `net_chain`**

```
rows 9398; nan-matched 773; value-matched 8625; mismatched 0; max |dev| 0.00e+00
```

**PASS**。這是本 campaign 的 T2 等價物：先證明重算忠實，才准讀 B1/B2。
（開發過程中 K1b 確實擋下過一個真 bug：變體 A 的 VWAP 退路窗一度寫成
`[xt+55s, xt+115s)`，而 frozen 是整個出場分鐘 `[xt, xt+60s)`。）

**K2**（原卡「chain_med med₄ ≤ 0 ⇒ BTC 1m 部署線結案」）**不再觸發**：
結案已由 L-FT01（`lessons.yaml:599`，2026-07-29 frozen 終局 NoGo，
R-CT01 Sharpe +0.05、@tk10 全滅）成立。使用者 2026-09-30 裁決。

## 4. 讀數

### 4.1 逐折（bps）

| fold | n_ev | n_chain | n_fb | fb_rate | `chain_med` A | B1 | B2 | `chain_mean` A | B1 | B2 |
|---|---|---|---|---|---|---|---|---|---|---|
| f0 | 2308 | 2026 | 116 | 0.0573 | 14.369 | 13.538 | **13.805** | 6.242 | 5.337 | **5.346** |
| f1 | 6684 | 6208 | 203 | 0.0327 | 3.805 | 3.401 | **3.385** | −2.112 | −2.672 | **−2.670** |
| f2 | 117 | 112 | 5 | 0.0446 | 6.669 | 5.820 | **5.830** | 18.140 | 17.446 | **17.452** |
| f3 | 289 | 279 | 12 | 0.0430 | 9.980 | 9.883 | **9.883** | 4.528 | 3.720 | **3.711** |

`chain_q1`（B2）：−16.044 / −21.617 / −27.383 / −45.477（A：−14.431 /
−21.108 / −27.383 / −45.075）——肥左尾在 B2 下略再肥一點，L-TM01 原樣。

### 4.2 彙總位移

| 指標 | A | B1 | B2 | Δ(B2−A) |
|---|---|---|---|---|
| `chain_med` med₄ | +8.324 | +7.851 | **+7.856** | **−0.468** |
| `chain_mean` med₄ | +5.385 | +4.529 | **+4.529** | **−0.856** |

逐折 Δ(B2−A)：`chain_med` −0.564 / −0.420 / −0.839 / −0.097；
`chain_mean` −0.896 / −0.558 / −0.688 / −0.817。

### 4.3 稀釋前的位移（關鍵）

336 筆 fallback 事件（filled 的 3.90%）的逐筆 `B2 − A`：

| 統計 | 值（bps） |
|---|---|
| 中位數 | **−12.250** |
| 均值 | −16.617 |
| Q1 | −20.967 |
| q99 | **+2.420** |

q99 僅 +2.42 ⇒ **幾乎所有受影響事件都往負向移動**，不是雜訊對消後的殘差。
彙總層只看到 0.5–0.9 bps，純因它只發生在 3.90% 的事件上。

### 4.4 凍結 gate 在三個變體下的結果（P4）

| 變體 | G1 | G2 |
|---|---|---|
| A | True | True |
| B1 | True | True |
| B2 | True | True |

`G2` = `med₄(chain_med) > +7.481` 且 `med₄(chain_mean) > +2.651`
（R-DC01 E2 基準，label_redesign §7 R1-b 逐字）。B2 的 +7.856 / +4.529
仍雙雙過線 —— **R-CT01 當年立案不是這個 look-ahead 造成的**。
但 `chain_med` 的餘裕從 +0.843 收窄到 **+0.375**，已不到原本的一半。

## 5. 凍結預測逐條對照

| # | 預測 | 結果 | 實測 |
|---|---|---|---|
| **P1** | `chain_med` 四折 \|Δ\| < 0.5 **全部**成立，且 med₄ \|Δ\| < 0.5 | **未命中** | 逐折 0.564 / 0.420 / 0.839 / 0.097 —— f0、f2 超標；med₄ 0.468 成立 |
| **P2** | \|Δmean\| > \|Δmed\| 在 ≥3/4 折 | **命中** | f0 0.896>0.564 ✓、f1 0.558>0.420 ✓、f2 0.688<0.839 ✗、f3 0.817>0.097 ✓ ⇒ 3/4 |
| **P3** | `chain_mean` med₄ 位移方向為負 | **命中** | −0.856 |
| **P4** | G1/G2 布林結果不變 | **命中** | 三變體皆 True/True |

**3 命中、1 未命中。** P1 失準的原因：我把 fallback 子集當成「散在分布尾端」
所以中位數應該紋風不動，但 f0/f2 有一部分 fallback 事件正好坐在中位數附近
（f0 fb_rate 5.73% 是四折最高），把中位數整個推下去。這是對「中位數穩健性」
的過度推論，不是儀器問題。

## 6. 三張標配圖

| 圖 | 檔 | 讀法 |
|---|---|---|
| 累積淨值 vs null 帶 | `fig1_cumnet_vs_null.png` | A（藍）與 B2（紅）的缺口隨事件單調張開 = look-ahead 收益持續累積；灰帶為 sign-flip null 5–95%（n=400, seed 20260930）。B1 以粗虛線畫，因為它與 B2 全程差 < ~5 bps，實線會被完全蓋住 |
| 逐折 bar（Q1／中位） | `fig2_perfold_bars.png` | 左=`chain_med`、右=`chain_q1`，A/B1/B2 並列；f3 幾乎無位移、f0/f2 最明顯 |
| 裁決診斷圖 | `fig3_verdict_diag.png` | 左=336 筆逐筆 `B2−A` 直方圖（一面倒為負，長左尾至 −290 bps）；右=出場分鐘 spread vs 決策分鐘 spread 散點，散落在 y=x 兩側無系統性偏移 ⇒ 解釋 B1≈B2 |

## 7. 誠實邊界

- **不是逆選擇直測**。原卡要求把 maker 費率常數換成逆選擇直測；使用者裁決
  指出逆選擇**已內含**於 E3 maker-chain（限價成交 = tick 穿越、未成交即不
  交易、報酬由掛單價起算；`results_e3_m1m4.tsv` 成交 vs 未成交 `m4_drift`
  差 4–7 bps）。`MAKER_RT`/`MIXED_RT` 只是手續費項，不是滑價代理。
- **Stage 0 的 Δ=0 不可外推**。它只證明本鏈對 HH-108 的 v5 重建零暴露
  （本鏈讀 `BTCUSDT_1min_v3.npy`），不是「儀器對任意資料更動都穩健」。
- **`chain_med` med₄ 的 ±0.001 呈現差異**：本 campaign 對未四捨五入的
  `net_chain` 取中位數再 round，frozen 則先把逐筆 round 到 3dp、寫檔、讀回
  再取中位數。只有 f2 受影響（6.6685 → 6.669 vs 6.668）。逐筆層的 K1b 比對
  是 **max |dev| = 0**，故此為呈現順序差異，不是數值改變。本報告表格 4.2
  的 A 欄一律引 frozen literal（+8.324）。
- **日界**：B1/B2 的窗最遠到 `xt+420s`，超出 parent 剔除規則保證的
  `xt+300s`（frozen `xdef` 本身已溢出到 `xt+360s`）。實測跨日界 6 筆，
  且**與 336 筆 fallback 事件交集為 0**（`n_fallback_and_crosses_day = 0`）
  —— 日界處理對本讀數的影響嚴格為零。需要時載入次日 tape 併接，不剔除、
  不靜默產生 nan。
- **仍非可交易宣稱**：佇列位置未建模，definite-fill 為上界（R-L201 註記
  沿用）；`bookTicker` 面 L-MO19 不免費結論不變。
- **f1 mean 仍負**（B2 −2.670，A −2.112）：parent closure 誠實邊界第一條
  第九次同型，B2 下更負。
- **多重性**：本 fold 幾何第四次 tape 消費（E1=R-TH01、E2=R-DC01、
  E3=R-CT01、本次=A/B1/B2 重算）。本次無新事件選擇、無網格、判準先於讀數
  凍結於 `80079aa`。

## 8. 產出物

| 檔 | 內容 |
|---|---|
| `design.md` | FROZEN 設計（變體定義、P1–P4、K1/K1b） |
| `results_stage0.tsv` | Stage 0b T1 錨點對照 |
| `results_stage1.tsv` | 逐折 summary + verdict 區塊 |
| `results_stage1_events.tsv` | 9,398 筆逐事件明細（A/B1/B2 三欄 chain） |
| `tools/fbtime_probe.py` | scope / stage0b / read 探針 |
| `tools/fbtime_figs.py` | 三張標配圖 |
| `reports/stage0.md` | Stage 0 錨點對照表 |
| `reports/T1_brief.md` | T1 簡報 |
