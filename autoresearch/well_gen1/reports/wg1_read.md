# wg1_read — 北極星新井生成第一輪：三格全過 gate（3/3 PASS，預測 1/3）

> 日期：2026-08-31　|　spec：`PROMPT_well_gen1.md`（P-WG-1..4 分析前凍結，commit 9bac7a3）
> 工具：`tools/well_gen/wg1_run.py`（三格 gate）、`wg1_supp.py`（機制對照，SUPPLEMENTARY）
> 紀律：全讀數 dev < 2024-12-11、零 frozen 接觸；null 全實跑（≥20 offsets）；過 gate ≠ 加冕。

## 0. 一句話結論

**三格全過 gate 且兩個機制對照存活**——C3 多尺度一致（Sharpe 0.849→1.189、ann 反升）、
C1 條件棄權（pooled ΔSharpe +0.139 > null p95 +0.057，載體=短期過熱迴避非 vol-regime）、
C2 BTC→alt lead-lag（pooled IC −0.043 ≈ 3× null，own-lag partial 後存活）。
「單標的×方向符號×固定h×平均IC」三個假設各被打破一次；升格需新 spec＋裁決（§4）。

## 1. C3 ms-agree（打破「固定 h」）——**PASS，三格最強**

| 量 | 值 |
|---|---|
| 基線 W1-dev（sign-only TSMOM L=168h） | Sharpe 0.849、ann +78.3% |
| **agree（僅 sign(r_168h)==sign(r_720h) 持倉）** | **Sharpe 1.189、ann +92.7%** |
| 曝險 | 65.4%（少 35% 曝險、賺更多） |
| per-exposure Sharpe（active-only） | 1.323 > 基線 → **非純曝險縮減，降級條款不觸發** |
| null（sig720 per-symbol circular shift ×20）p95 | 0.867 < 1.189 ✓ |

窗 2017-09→2024-12（6,751 段日）。機制與 L-UNI-03（慢活快死）一致：168h 動量在 720h 趨勢
反向時的持倉是純磨損。**單變體無掃描**（L=720h 為 crypto_universal 預註冊 open thread 值，
無選擇偏差，但也僅單點證據）。

## 2. C1 meta-abstain-W1（打破「平均 IC→條件棄權」）——**PASS**

| fold | AUC | 棄權比 | Sharpe 基線→棄權後 | Δ |
|---|---|---|---|---|
| 2021 | 0.510 | 18.8% | 1.633→1.346 | −0.287 |
| 2022 | 0.532 | 20.7% | 0.670→1.220 | **+0.550** |
| 2023 | 0.541 | 15.8% | 1.200→1.701 | **+0.501** |
| 2024 | 0.526 | 16.8% | 0.726→0.785 | +0.058 |
| **POOLED** | — | 18.0% | 1.097→**1.236** | **+0.139** > null p95 +0.057 ✓ |

fold-wins 3/4 ✓。HGB walk-forward 年折、τ=train p 20 分位、null=同折同比例隨機棄權 ×20。
**載體歸因（S1，supplementary）**：p(pay) 對 trend_r6 ρ=−0.45 壓倒性（sigma_ratio 僅 −0.09）
→ 棄權的是「短線已順勢暴衝後的追勢段」——**與 W1 既有 vol-sizing overlay 不重複**，
spec 對 vol-regime 重複的擔憂否證。有趣結構：Δ 在基線強年（2021）為負、弱年（2022/23）大正
→ 棄權=**壞年保險**，與 C3 互補性待驗。

## 3. C2 lead-lag（打破「單標的」）——**PASS（統計層；經濟層未測）**

7 特徵中 6 個 pooled |IC| > 24-offset null p95 且符號 8/8 一致（btc_lag1 −0.043、
eth_lag1 −0.040、null p95 ≈0.013）；n=17,577 非重疊樣本。**方向為負**：BTC/ETH 前一根 4H
上漲 → alt 未來 24h 相對走弱（跨資產反轉/再平衡效應）。
**自身反轉控制（S2，supplementary）**：own_lag1 IC −0.031（alt 自身反轉確實存在），但
btc_lag1 對 own_lag1 rank 殘差化後 partial IC **−0.030 > null p95 0.017 → 獨立 lead-lag
成分存活**，非自身反轉的相關代理。⚠ 經濟化未測：|IC| 0.04@24h 對成本刀鋒敏感（L-CA01~03
前科），升格 gate 必須是成本後 rule probe。

## 4. P-WG-1..4 裁決與升格排序

| 預測 | 裁決 |
|---|---|
| P-WG-1（C1 預測 FAIL、載體=vol-regime） | **雙重否證（有利向）**：gate PASS 且載體=短期過熱迴避 |
| P-WG-2（C2 預測 FAIL） | **否證（有利向）**：6/7 特徵 PASS＋partial 存活 |
| P-WG-3（C3 預測 PASS、ann 降） | **成立且強於預測**：ann 反升、per-exposure Sharpe 亦升 |
| P-WG-4（≥1/3 過） | 成立（3/3） |

**升格候選排序（gate margin）**：**C3**（1.189 vs null 0.867，+0.32）>
**C1**（+0.139 vs +0.057）> **C2**（統計 3× null 但經濟路徑未定）。

## 5. 誠實邊界

1. 全部 dev 讀數（C1 為 walk-forward 但家族層面仍 dev）；**零 OOS 宣稱**。W1 的 OOS 已消費
   （uni_007），改良變體的驗證路徑只剩 live-forward 或未來新資料窗——升格 spec 必須面對此點。
2. C1 的 σ* 為全 dev 常數（per-symbol 縮放含輕微前視；樹模型對常數縮放不敏感，影響輕）。
3. 三格皆 crypto-touching → 依 L-ES-02 與 W1 尾部共振預期同帶；本輪產物屬 **W1 載體增強**
   多於「完全獨立新井」；真獨立軸（非 crypto 資產類別、C4/C5 新編碼）仍待開。
4. C3 基線為 sign-only（無 overlay）口徑；overlay 疊加後的交互未測（升格輪工作）。

## 6. 待裁決（Step 5 回報）

- **(a) well_gen2 升格輪**（建議首選）：C3+C1 疊上 W1 完整載體（vol overlay + agree filter +
  meta-abstain）dev 定案＋交互消融；C2 進成本後 rule probe。全 dev，不碰 frozen。
- **(b) 真獨立新井輪**：C4 vol-label／C5 path-signature／非 crypto 資產類別擴展（L-ES-02 方向）。
- **(c) 兩者並行**（a 便宜先跑、b 排後）。

## 7. 產出物

`wg1_{c1,c2,c3}.tsv`、`_wg1_supp.tsv`、`tools/well_gen/wg1_{run,supp}.py`。
