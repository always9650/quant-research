# TWD-PTF-001 — T2 完整報告

> issue **HH-103**／parent `TWD-LBL-003`／repo `4b952b4`／platform `1.5.0 (d8d8a33)`
> `data_manifest_hash` `f507be23a3063df787f76ff88f3f415fc641d099fc8a803090631790dc9188bc`
> host host-mac-a｜design 凍結於 `7ecac97`（**早於第一筆結果**，DoD 1）

---

## 0. 執行摘要

連續 breadth sizing tilt（弱市加碼、強市減碼）在主面上把 Sharpe 從 +0.21 推到 +0.42，maxDD 不惡化、Q1 大幅改善
——**但這個位移不是擇時**。隨機對齊的同一條 breadth 序列有 25% 做得一樣好或更好，ΔSharpe 在對照面只剩 +0.03，
而支撐整張卡的 L-TSM06「近單調負相關」在放寬評估面後變成 **U 型**。
裁決草案 **Converge**：符號方向比 L-TSM05 的棄權好，但 signed breadth 在這個載體上沒有可提取的擇時內容。

---

## 1. 依賴處理（HH-101／H2）

卡片原文要求「以修正後的池執行」。HH-101（`TWD-DAT-002`）的結論明文授權用 `orig` 池：
兩池在 aprime 上差 **0.018% 名字**、**0.02 bps/場**讀數（門檻 2／5 bps，差約兩個數量級）。
本卡依此用現行 `pool_mask(p, ex, "aprime")`，**不另建修正池**——這是依賴的結論本身，不是繞過依賴。

**旁證**：本卡用現行 main ＋現行資料重算 parent 的 test 面 baseline，得 mom20 折
`[−5.9, 43.5, 30.4, 38.4]`、med **+34.4**、Q1 **+30.4**，與 HH-101 Stage 0 及 G1 已發表值逐位相同。
mom60 得 `[7.7, 46.3, 40.0, 19.4]`、med **+29.7**、Q1 +19.4，同樣相符。儀器與資料鏈完整。

---

## 2. Stage 0 — parent 錨點重測（使用者 `[範圍修訂]` 指定欄位）

| 錨點 | 原值 | 重測值 | Δ | 可能原因 |
|---|---|---|---|---|
| L-TSM06 mom60 × breadth Q1（inner-val） | +735 bps | **+735** | 0 | 無位移 |
| L-TSM06 mom60 × breadth Q5（inner-val） | −63 bps | **−63** | 0 | 無位移 |
| L-TSM06 Spearman(breadth, cohort net) | −0.10 … −0.22 | **−0.221**(mom60) / −0.118(mom20) | 0 | 落在原區間端點 |
| L-TSM05 二元棄權通過格數 | 0/24 | **0/24** | 0 | 無位移 |
| L-TSM05 棄權 maxDD vs 同比例隨機 | 24/24 更深 | **24/24 更深** | 0 | 無位移 |
| L-TSM05 水下期 | 481 → 633~696 d | **481 → 最深 696 d** | 0 | 無位移 |
| G1 mom20 test 面 med / Q1 | +34.4 / +30.4 | **+34.4 / +30.4** | 0 | 無位移 |
| G1 mom60 test 面 med | +29.6 | **+29.7** | +0.1 | 列印精度 |

**讀數：使用者預留的「資料已有更動、不要求逐位一致」並未兌現——每一個錨點都回到原值。**
不需歸因於資料更新或儀器修正。

### 2.1 L-TSM05 棄權格的 maxDD（`reports/stage0_g2_5_market_gate.tsv`，200 draws，871 s）

`tools/tw_strong_move/g2_5_market_gate.py` **一行未改**重跑，24 格（2 載體 × {breadth 6 τ, ma60 6 τ}）：

| 檢查 | 讀數 |
|---|---|
| `gate_pass` | **0/24** |
| maxDD 比**同比例隨機棄權** null 更深 | **24/24** |
| maxDD 比**同平均曝險 scaled** 線更深 | **24/24** |
| baseline 水下期 | mom20 481 d、mom60 474 d |
| 棄權格水下期範圍 | 203 – **696** d |

`best-DD` 格（ma60 τ=+0.05、f=0.13）看似把 maxDD 從 −39.5% 壓到 −14.4%，但同比例隨機棄權只要 −6.8%、
純降曝險 scaled 線只要 −5.5% ⇒ **棄權的回撤壓縮全部來自少做，而且做得比亂做更差**。這正是 L-TSM07 要求
配隨機 null ＋ scaled 線的理由，也是 L-TSM05 的原始結論。

---

## 3. Stage A — K1 可行性（卡片指定的「最便宜的第一個測法」）

凍結面 `dev_wvalid`（w 可作用的 1184 日）、carrier mom20：

| K1 子條件 | 門檻 | 實測 | 判定 |
|---|---|---|---|
| 最低 breadth 分位樣本日數 | ≥ 200 | **237** | ok |
| 最低分位 top-2-year 集中度 | < 70% | **61.6%**（2022:91 ＋ 2021:55 of 237） | ok |

**K1 PASS ⇒ Stage 1 可跑。**

### 3.1 但同一把尺量在 L-TSM06 自己的面上

| 面 | 最低分位 n | top-2-year 集中度 | K1 若套用 |
|---|---|---|---|
| inner-val（**L-TSM06 的面**） | 140 | **85.7%**（2022:77 ＋ 2021:43） | **雙重觸發**（n < 200 且 ≥ 70%） |
| test | 140 | 81.4% | 雙重觸發 |
| dev_wvalid（本卡凍結面） | 237 | 61.6% | PASS |
| dev_all | 287 | 52.6% | PASS |

**L-TSM06 的錨點長在一個會被本卡 K1 擋下的面上。** 這不是事後找碴——K1 是卡片 §6 預先寫死的條件，
而卡片 §5 也預先點名這就是最可能的死法（L-TSM13／14）。

---

## 4. Stage 1 — 連續 tilt 的讀數

### 4.1 主格 mom20 λ=1.0，inner-val（主面）

| 指標 | baseline | tilt λ=1 | Δ |
|---|---|---|---|
| 逐折年化 %/yr | [+6.5, −22.4, +24.0, +32.3] | [+25.8, −13.2, +22.9, +42.1] | — |
| 中位（**不當判準**，L-TSM08） | +15.3 | +24.4 | +9.1 |
| **Q1**（次低折） | +6.5 | **+22.9** | **+16.5** |
| **Sharpe** | +0.206 | **+0.423** | **+0.217** |
| **maxDD** | −44.2% | **−43.9%** | +0.26（略淺） |
| 水下期 | 696 d | 385 d | −311 d |
| 平均曝險 | 1.00 | 1.106 | — |

### 4.2 三道 null（design §5.2）

| null | 讀數 | 對主格的判定 |
|---|---|---|
| **N1 w 重排**（200 draws） | Sharpe med +0.223 / p95 +0.348 | tilt +0.423 **超過** p95（0.5% 的 draw ≥） |
| **N2 breadth 環狀位移**（20 offsets） | Sharpe med +0.190 / **p95 +0.726** | tilt +0.423 **UNDER**；**25%（5/20）的 offset ≥ tilt** |
| **N3 同平均曝險 scaled** | Sharpe +0.206、maxDD −48.4% | Sharpe 恆等於 baseline（常數縮放不改 Sharpe）⇒ 只對 maxDD 有鑑別力；tilt 的 −43.9% 比 scaled 的 −48.4% 淺 |

**N2 是決定性的那道。** 它保留 breadth 的邊際分布與自相關、只破壞對齊；
真實對齊落在隨機對齊的第 75 百分位附近（**p ≈ 0.25**）——在噪音帶內，不是被 null 打敗，但離證據很遠。
N1 之所以過，是因為 i.i.d. 重排同時毀掉了自相關，而「有自相關的時變曝險」本身就會在這種正漂移低 Sharpe 帳本上加分；
這正是 L-RC01 要求用 roll null 而不是 shuffle null 的理由。

### 4.3 槓桿漂移的控制（事後加的 control，只會縮小效果）

主跑發現平均曝險不是 1.00 而是 **1.106**：u 是對全歷史排名，而評估面是 breadth 低於歷史中位的子區段，
於是 tilt 偷偷多帶 11% 槓桿。以**因果 expanding 平均**除掉後：

| | 平均曝險 | Sharpe | ΔSharpe |
|---|---|---|---|
| raw tilt | 1.106 | +0.423 | +0.217 |
| exposure-neutral | **1.040** | +0.395 | **+0.190** |

槓桿只解釋 0.027 的位移——**效果不是槓桿**，但也因此不能靠「扣掉槓桿就乾淨了」來救 N2。

> **儀器備註（已修）**：`exposure_neutral` 的 expanding 平均最初把 warmup 日（w=0）也算進分母，
> 使除數從 0.55 往 1 漂，λ=0 的曝險被記成 1.49× 而非 1.00×。改成只對 w 有定義的日子取平均後，
> λ=0 的曝險與 ΔSharpe 回到 1.00／0.00。此 bug 只影響 control 欄，不影響主讀數。

### 4.4 λ 劑量反應（不選 best-λ）

| λ | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|
| ΔSharpe（inner-val） | +0.06 | +0.12 | +0.17 | **+0.22** |
| 同 λ 的 **N2 p95** | +0.35 | +0.49 | +0.62 | **+0.73** |
| ΔSharpe（test 對照面） | +0.02 | +0.03 | +0.03 | **+0.03** |

P-BSZ-03 在主面 3/3 命中——**但 roll null 的 Sharpe 同步隨 λ 升高**（+0.49 → +1.05）。
劑量反應因此不是 breadth 專屬的性質，而是「時變曝險幅度」的性質；它命中了，卻不構成證據。

### 4.5 對照臂 mom60（不選、不裁決）

inner-val ΔSharpe **+0.45**（+0.49 → +0.93）、maxDD −46.9% → −43.8%，看起來比主格強得多；
但同樣 **UNDER N2 p95**（+0.93 vs +1.05，25% 的 offset ≥），test 面只剩 +0.09。
mom60 在 inner-val 上更漂亮，正是因為 L-TSM06 的單調形狀就是在 mom60 × inner-val 上量到的——
**同一個面、同一個載體、同一個形狀**，不是獨立佐證。

---

## 5. 凍結預測逐條對照

| id | claim | 實測 | 命中 |
|---|---|---|---|
| **P-BSZ-01** | ΔSharpe ≥ +0.25 且 maxDD 不惡化 | ΔSharpe **+0.217**、maxDD −43.9 vs −44.2 | **未命中**（落 GREY 帶 [0.10, 0.25)） |
| **P-BSZ-02** | 五分位近單調遞減（≥3/4 相鄰差為負）且 Spearman < 0 | 全 DEV **U 型**，mom20 僅 **2/4** 為負，Spearman **+0.021** | **未命中** |
| **P-BSZ-03** | ΔSharpe 對 λ 單調遞增 ≥3/3 | inner-val **3/3**；test 2/3 | 命中（但見 §4.4） |
| **P-BSZ-04** | L-TSM06 錨點重現（跨度 > +300 bps、Spearman −0.05…−0.30） | 跨度 **+798**、Spearman **−0.221** | 命中 |
| **P-BSZ-05** | λ=0 逐位等於 baseline | 4/4 carrier×face PASS | 命中 |

**卡片明文的「不成立」分支**：「Sharpe 位移 < +0.10；**或**單調性斷裂（孤立峰不立案，L-WG11-01）」。
Sharpe 位移 +0.22 落在 GREY 帶，但 **P-BSZ-02 單調性斷裂** ⇒ 依卡片定義 **不成立**。

### kill 條件

| id | 判定 |
|---|---|
| **K1** | PASS（237 日、61.6%） |
| **K2** | **未觸發**——加碼腿 Q1 +22.9 > baseline +6.5、maxDD 未惡化。**不是 L-TSM05 的鏡像失敗** |
| **K3** | 未觸發（正控制 4/4 PASS） |

---

## 6. 裁決草案（**草案，不是裁決**——由 ResearchReviewer 裁）

**Converge。**

三點理由，依強度排序：

1. **沒有擇時內容**（最強）。N2 環狀位移 null：真實對齊 p ≈ 0.25。保留 breadth 的分布與自相關、只打亂對齊，
   有四分之一的對齊做得一樣好。這不是「效果小」，是「效果不在對齊上」。
2. **不跨面複製**。主面 ΔSharpe +0.22，對照面 +0.03。兩個面在同一個資料跨度上，差了七倍。
3. **假說的經驗地基比它宣稱的窄**。L-TSM06 的近單調負相關是 inner-val 面限定；放寬面之後是 U 型，
   mom20 的 Spearman 甚至翻正（+0.021）。而 L-TSM06 那個面的最低分位 85.7% 集中在兩年。

**但要誠實記下反向的一面**：K2 沒觸發。符號方向確實比 L-TSM05 的棄權好——加碼腿的 Q1、maxDD、水下期**三項都改善**。
「市場層資訊只能用來減碼」這個共同假設**沒有被本卡推翻，也沒有被確立**；本卡能說的是
**signed breadth 兩個符號都沒有擇時內容**。

---

## 7. 後果：關了哪個軸、開了哪個 thread

### 關掉

- **「signed breadth 當 sizing 分母」**。這是 L-UNI-04 之後的第二個 sizing 座標候選，本卡把它關掉。
  不建議再以任何 τ／λ 形式重提 breadth 的**帶符號**用法（棄權已由 L-TSM05 關，連續 tilt 由本卡關）。

### 建議 Librarian 補註（不是本卡自己改）

- **L-TSM06 應加註「inner-val 面限定」**：近單調負相關不是跨面性質，全 DEV 面為 U 型、mom20 Spearman 翻正。
  原 lesson 不必撤銷（它在它的面上是對的），但「載體本質＝市場走弱時買相對強勢股」這句**過度外推**，
  建議改寫為「在 2021–2022 主導的 inner-val 面上⋯」。

### 開了一個 thread（**本卡不據此宣稱任何事**）

- U 型意味著有資訊量的可能是 **|breadth − 中位|**（離中心距離，≈ 市場分歧度／極端度）而不是帶符號的 breadth：
  動能尾部在市場**一致看多**與**一致看空**時都賺，在**分歧**時最差。
- **此形狀是看了 DEV 資料才發現的，屬 in-sample，不能在本卡測。**
  交 HypothesisLead 評估是否值得開新卡；若開，必須在未花過的面上測（L-TWX09 ⇒ 只能是 forward）。

### 不開 forward 卡

卡片 §優先序預留了「DEV 正讀數 ⇒ 另開 forward 卡宣稱」的路徑。**本卡不走這條路**：
P-BSZ-01／02 未命中、N2 未過，沒有值得花 forward 面的候選。

---

## 8. 誠實邊界

- DEV 的任何正讀數都不能宣稱（L-TWX09）。本報告的所有數字都是「值不值得往下走」的判斷依據，不是 edge 宣稱。
- N2 只有 20 個 offset，p95 等於第 2 高值，解析度粗；但這是 house 既有口徑（`g2_5_market_gate.py` 同構），
  且在 design 中預先凍結，本卡照用不改。
- N3 scaled 線對 Sharpe 無鑑別力（常數縮放不改 Sharpe），只對 maxDD 有用。這是 design 的設計弱點，誠實列出。
- 容量未測：低 breadth 日成交量本身偏低，2× 曝險的可成交性沒有量測。因結論為 Converge，未進一步追。
- w 的 warmup 吃掉 2019 年；全 DEV 的分位診斷另報 1433 日版本（含 2019），形狀結論不變。
- survivor bias 沿用 parent，本卡未改善。

---

## 9. 工具鏈與重現

| 腳本 | 輸出 | 耗時 |
|---|---|---|
| `autoresearch/tw_breadth_sizing/tools/s1_k1_feasibility.py` | `reports/stageA_k1.tsv` ＋ `_diag.tsv` | 27 s |
| `autoresearch/tw_breadth_sizing/tools/s2_breadth_sizing.py` | `reports/stage1_sizing.tsv` ＋ `.log` | 7 s |
| `autoresearch/tw_breadth_sizing/tools/s3_figs.py` | `reports/fig/*.png`（3 張） | 20 s |
| `tools/tw_strong_move/g2_5_market_gate.py`（**一行未改**） | `reports/stage0_g2_5_market_gate.tsv` ＋ `.log` | 13 min |

```bash
uv run python tools/data_manifest/sync_mirror.py --ensure --only tw_xsec_exec.pkl \
    --only tw_strong_move_panels.pkl --only tw_min_close_panel.pkl --only tw_industry.pkl
uv run python autoresearch/tw_breadth_sizing/tools/s1_k1_feasibility.py
uv run python autoresearch/tw_breadth_sizing/tools/s2_breadth_sizing.py --draws 200
uv run python autoresearch/tw_breadth_sizing/tools/s3_figs.py
uv run python -m tools.tw_strong_move.g2_5_market_gate \
    --cache Datas/tw_strong_move_panels.pkl --draws 200 \
    --out autoresearch/tw_breadth_sizing/reports/stage0_g2_5_market_gate.tsv
```

共用 `tools/`、`modules/` **一行未改**（結論是「不動讀數」，就不該為它改 31 條 lesson 共用的程式）。
平台版本未 bump：無 `modules/` 或資料契約變更。

## 10. 圖

| 圖 | 檔案 | 說明 |
|---|---|---|
| 累積淨值 vs null 帶 | `reports/fig/bsz_001_cum_vs_null.png` | tilt（紅）在 roll null 的 5–95% 灰帶內 |
| 逐折 bar（Q1／中位） | `reports/fig/bsz_001_folds.png` | Q1 ＋16.5、中位 ＋9.1；中位**不當判準** |
| 裁決診斷 | `reports/fig/bsz_001_verdict_diag.png` | 四個面的五分位曲線：inner-val 單調 vs 全 DEV U 型 |
