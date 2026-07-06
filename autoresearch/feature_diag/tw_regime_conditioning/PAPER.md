# Regime 條件化不能收編非穩態：離散態切分下的 within-state 漂移、shuffled-z 虛無與資料集軸的終局

**作者**：RLHF_Quant autoresearch（2026-07-06）
**關鍵詞**：regime-conditioning、分佈漂移、domain-classifier、shuffled-z null、互資訊下界、台股日線

---

## 摘要

分佈穩定資料集研究線先前確立：池篩選（L1）非槓桿、特徵選擇（L2）是唯一強槓桿但撞到
不可達殘餘 floor（stable49 domain-AUC 0.807，殘餘 = vol-regime 驅動的 K 棒形狀擴散漂移）、
normalization（L3）弱、頻率（L4）不買可交易性。所有證據指向漂移主體是全市場共同的
within-name regime 非穩態。本文檢驗該研究線的最後一個未否證假設：**若把 regime 狀態
顯式條件化為可觀測變數 z，P(x) 與 P(y|x) 是否在 state 內穩定**——若成立，「非穩態」
就被收編為條件變數而非不可控漂移。

我們在 981 檔衛生池（還權息台股日線、流動性 p25 floor）上以三個因果可計算、Train-early
校準的 z 候選（市場級 vol 2 態、市場級 MA×ATR 4 象限、per-symbol 4 象限）預註冊檢驗三個
判定：(A) within-state 早/晚 pooled domain-AUC；(B) per-state 晚折 MI_LB；(C) z 的 online
可辨識性。所有條件化比較配 **shuffled-z null**（循環滾動 z：保佔比與 episode run 結構、
破壞與 x 的對齊，天然 size-matched + calendar-episode-matched）。

三項發現：(1) **市場級條件化使 within-state 漂移不減反增**（stable49 加權 AUC 0.812→
0.850/0.860），且大半被 shuffled-z null 復現——效應主體是「切 episode」的機械成分；
full109 機制 cell 顯示 within-state AUC 仍 0.997+，**離散 regime 態吸收不了連續 vol 水位
座標的漂移**：漂移不是離散定態的混合，是態內連續非穩態。(2) **條件可預測性 0/9 cell
過判準**；唯一殘跡（市場 vol 2 態，Δ+0.0015~+0.0043 nats）低於實質門檻一個量級，且
global-fit ≥ per-state-fit 證明 z 未解鎖全域 tabular 模型學不到的條件結構；per-symbol
態的真實 Δ 一致**低於**隨機態 null——真實態邊界（波動轉折處）主動有害。(3) z 的
episode run length median 僅 4–11 天（gate 20 天），佔比年級全有/全無（市場 VolHigh
2019=0.06 → 2021=0.95）——條件化在 calendar 上退化為切世代，online 不可用。依預註冊
D 規則結案且**不接觸 test**。結論：**資料集軸（L1/L2/L3/L4/conditioning）宣告全關**；
分佈穩定的可達上限就是 L2 的 0.807 floor；唯一未否證前進方向是觀測模態外移。

---

## 1. 引言

### 1.1 問題

saga 對台股日線的核心結論是：方向 edge 經濟邊際、瓶頸在觀測資訊量 + regime 非穩態。
dist_stable 與 universe_gate 兩輪把「非穩態住在哪裡」定位到：不在池組成（L-UG01~04）、
只部分住在特徵座標（L2 砍到 0.807 為止）、不在 normalization。殘下的假設只有一個：
非穩態或許是**可觀測的低維狀態過程**——若以 regime 狀態 z 條件化，state 內的
P(x)/P(y|x) 或許穩定，非穩態被收編為條件變數。本文以可否證的預註冊協定終結此假設。

### 1.2 貢獻

1. **Shuffled-z null**：條件化比較的正確虛無——分 state 必然切小樣本並切碎 calendar，
   任何 within-state 度量的表面移動必須先扣掉這個機械成分（L-UG01 size-matched 教訓的
   conditioning 推廣）。本輪三處表面效應全由它定位。
2. **離散態不能吸收連續非穩態的機制證據**：市場態切片對齊相異 calendar 世代
   （within-state 早/晚更可分）＋ full109 cell within-state 0.997+ ＋ global-fit ≥
   state-fit 三路收斂。
3. **資料集軸終局**：L1（池）、L2（特徵）、L3（normalization）、L4（頻率）、
   conditioning（本文）全部窮盡否證——把「資料集能否救回台股日線方向」問題正式關閉。

## 2. 方法（摘要；全文協定見 rc_design.md）

981 檔衛生池（1308 ∩ 流動性 p25）；v3 zscore 109 特徵 cache（Train-internal，pre-2022）；
判定集 stable49、機制 cell full109。z 候選（門檻只用 Train-early、禁 expanding rank）：
`mkt_vol2`（橫斷面 median σ20 > valid-calendar 前 1/3 的 q0.66）、`mkt_quad4`（× 橫斷面
median MA50 trend）、`sym_quad4`（per-symbol 版）。判定 A = within-state 早/晚
domain-AUC（per-symbol 相對折，calendar-split 對照）；判定 B = per-state fit/read 晚折
MI_LB（labels per-symbol tercile 早折擬合）；判定 C = episode run length + 佔比穩定性。
Null = shuffled-z 8 reps。預註冊判準：A-lever Δ≥0.03 且 < null p5；B-lever Δ≥0.005 nats
且 > null p95；C-gate run median ≥ 20 天。test 僅在 lever 成立時 frozen 一次。

**資料事實**：raw 宇宙覆蓋斷崖——僅 ~44 檔回溯 2012，橫斷面 ≥100 檔自 2017-06 成立；
市場 z 的有效域為 2017-06 之後（4.7% rows 排除，設計修訂於接觸結果前記錄）。

## 3. 結果

### 3.1 判定 A：非槓桿，市場級主動變糟（rc_001）

| z | uncond AUC | cond_w AUC | Δ | shuffled-z null | A-lever |
|---|---:|---:|---:|---|---|
| mkt_vol2 | 0.8118 | 0.8504 | −0.039 | cond med≈0.845 | ✗ |
| mkt_quad4 | 0.8118 | 0.8602 | −0.048 | cond med≈0.870 | ✗ |
| sym_quad4 | 0.7915 | 0.7877 | +0.004 | 0.781–0.787（real 帶內） | ✗ |

market 態的 per-state 早/晚中位日期相距 1–2 年（episode 群世代化）；calendar-split ≈
相對折（無 fold 幾何 artifact）；full109 within-state 0.9969/0.9984/0.9756。

### 3.2 判定 B：0/9 cell（rc_002）

mkt_vol2 唯一殘跡 Δ+0.0015/+0.0021/+0.0043（h1/5/20；h1/h20 過 null p95）≪ 0.005 門檻；
mkt_quad4 全負（切 4 態資料代價，null 同向）；sym_quad4 real Δ 低於 null（−0.004 vs
null +0.004~+0.017）。global-fit ≥ state-fit 於多數 cell。

### 3.3 判定 C：Fail（rc_003）

run length median 4–11 天（p25 = 1–2 天）；佔比年級全有/全無（VolHigh 0.062→0.951；
BearLow 2021 = 0.000）。

## 4. 討論

1. **為什麼條件化救不了**：dist_stable §5.2 的殘餘漂移是「擴散於 K 棒形狀特徵的
   vol-regime 驅動連續漂移」。離散 z 把時間切成世代，state 內連續漂移照常累積；把 z
   加細（4 態）只付資料代價。條件化要成立需要 P(x|z) 定態的**混合模型結構**，證據
   顯示台股日線不具備。
2. **與模型內隱條件化的關係**：global-fit ≥ state-fit 說明 tabular 模型本就能從特徵
   （含 vol 水位座標）學到條件行為；顯式資料集級條件化不增加資訊、只減少每 cell 樣本。
   這與 saga「瓶頸是觀測資訊量非表徵」一致——z 是觀測的函數，不帶新資訊。
3. **方法學**：條件化研究的最低標配 = shuffled-z null + calendar-split 對照 + 機制
   cell（被 L2 移除的座標在 state 內是否定態）。缺 null 時本輪會誤讀出「sym_quad4
   小幅改善」與「mkt 條件化製造 0.04 的效應」兩個假結論。
4. **限制**：z 候選限 MA×ATR 語意（saga regime 特徵的既有座標）；未測連續 z（如
   vol 水位當回歸條件）——但 global-fit 診斷已間接覆蓋（模型可自由使用連續座標）；
   未測外生 z（宏觀/資金流）——屬觀測模態外移範疇，非資料集軸。

## 5. 結論

Regime 條件化不是分佈穩定槓桿：A（within-state P(x)）、B（P(y|x,z)）、C（online z）
三判定在三個 z 候選上全數否證，test 期依預註冊未接觸。**資料集軸全關**——台股日線
方向研究在資料集層面的可達上限就是 stable49 + 0.807 floor + 免費 OOS 改善；saga 的
RL NoGo / h1/h5 經濟邊際 / h20 NoGo 不變。唯一未否證前進方向：觀測模態外移
（跨資產／order book／on-chain）。

## 附錄

- 工具：`tools/feature_diagnostics/dist_stable/regime_conditioning.py`
  （zbuild/sweep/mi；shuffled-z null；within-state 相對折 + calendar-split）。
- 結果：`rc_001_zbuild.json`、`rc_001_sweep.json`、`rc_002_mi.json`；報告
  `reports/rc_00{1..3}.md`；預註冊 `rc_design.md`；決策骨架 `research_tree.md`。
- 設定：981 檔（衛生 floor）；train_end = 2022-01-01；max_pool 120k；MI fit/read cap
  150k/300k；null 8 reps（seed 7）；HGB 同 dist_stable 附錄 B。
