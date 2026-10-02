# TWD-DAT-002 — 池層曝險校準：31 條台股 lesson 的 aprime 池到底被 bug (a) 動了多少

> 假說卡（欄 1–6）在本檔凍結。issue **HH-101**（H2），parent campaign **TWD-LBL-003**
> （`tw_stock_strong_move`）。使用者 2026-09-30 批准並加註兩段式範圍（Stage 0 基準重測 + Stage 1 單軸變動）。
>
> **本卡誠實標為「校準件」，不宣稱任何 edge、沒有對手方。**

## 1. 動機

`instrument_fixes.yaml` 的 `2b3e341`（2026-09-11）記下一件 Pass 2 刻意不整批回填、明文留給 Pass 3 的事：
全部 L-TWX(9) / L-TSM(16) / L-BP(6) ＝ **31 條 lesson** 都跑在被 bug (a) 影響的 aprime 池上。

bug (a)：`tw_daily.bars` 的 OHLC 是除權息還原價卻被當成 raw 報價，價格 ≥ 5 元的衛生篩因此用還原價篩選，
自述「2019–22 多剔 4–6% 的名字」。L-OP07 把它記為 NoGo 並寫明「方向性影響**待評估**」——
也就是這個 4–6% **從未被量測**，只是被估計。本卡把它從「未知」搬到「已知」。

## 2. 目的

一次量測決定 31 條 lesson 要不要重測：整批 clear，或點名哪幾條。

## 3. 機制與對手方

無對手方。理由不是 edge，而是地基：31 條 lesson 的池定義帶一個未量測的系統性偏差，
任何建在上面的新卡都是建在浮沙上。便宜的量尺比昂貴的載體更常成為 Keep（T1(a) pattern 6）。

## 4. 變動（相對 parent TWD-LBL-003）

**只換一軸**：衛生篩的「價格 ≥ 5 元」改用 raw 報價，不再用 `tw_daily.bars` 的還原價。

| 項 | parent（orig） | 本卡（fix） |
|---|---|---|
| `>= 5 元` 的價格來源 | `Panels.raw_close` ＝ `tw_daily.bars.close`（實為還原價） | `tw_min.klines` 逐日最後一筆成交價（＝ `build_exec.py` 的 `px_last`，raw 報價） |
| `turnover`、`raw_return`、`liq >= 2e7`、20 日完備、`locked_at_1300` | — | **逐字不動** |
| label、成本檔（58.5 bps）、null 協定、sticky 會計、折切 | — | **逐字不動** |

**修法的資料來源替代（本卡的唯一偏離，需 reviewer 確認）**：L-OP07 指定的修法是
`Datas/tw_min_close_panel.pkl`。該 pkl 在 host-mac-a 取不到——`research-datas` 分享雖已掛載，
但 share 根目錄對本機 SMB 帳號 permission denied（見 `reports/blockers.md`）。
本卡改為**從 pkl 自己的上游** `tw_min.klines` 重建同一個量：pkl 的生產者
`tools/tw_xsec/build_exec.py` 取的就是 `(array_agg(close ORDER BY ts DESC))[1]`，
與消費者 `tools/tw_tristate/common.py:93` 的 `["last"]` 同義。因此這是**同一個數字的等價重建**，
不是換一份資料。

兩個價格軌的時點變體都量（隔離「換軌」與「換時點」）：

- `fixA` ＝ raw **當日**收盤 ≥ 5（純換軌，與 orig 的時點一致）
- `fixB` ＝ raw **前收** ≥ 5（L-OP07 與卡片 §4 的字面修法；亦無 lookahead）

**`fixB` 為主**，`fixA` 為敏感度對照。

## 5. 凍結預測

**Stage A（可行性 / K1 閘，卡片 §可行性 指定的「最便宜的第一個測法」）**

- 預測 A1：名字交集 ≥ 90%（否則 K1 觸發）
- 預測 A2：逐年剔除率差 **4–6%**，且集中在 2019–22

**Stage B（確認，本檔 commit 後才跑）**

- 預測 B1（成立）：隨機 k=10 null 的位移 **< 2 bps/場**
- 預測 B2（成立）：最強載體 mom20 的位移 **< 5 bps/場**
- 兩者皆成立 ⇒ 31 條整批 clear，Librarian 在 `lessons.yaml` 加一行「池層曝險已量測，位移 < 噪音」
- 任一 ≥ 門檻 ⇒ 逐條評估（優先序：k 小的 > 分位數的 > null 貼線的），另開重測卡
- **先驗：偏向成立（65/35）**

## 6. Kill 條件

- **K1**：修正池與原池的名字交集 < 90% ⇒ 停，先查修法是否引進第二個 bug，不要直接讀位移。
  - **K1 的反向陷阱（本卡自加）**：交集 ≈ 100% 同樣可能是「修法根本沒接上」。
    因此 K1 通過還須附三項反向證據：(i) 兩個價格軌的數值確實不同（ratio 面板）、
    (ii) 價格項**單獨**看確實會翻名字、(iii) 幾乎不動的**機制**被指認出來。三項缺一不得宣布 clear。
- **K2**：修正後 0050 基準腿的逐折數字與前一輪不同 ⇒ 停（L-TWX08）。

## 7–9

結果 / 裁決 / 後果由執行與審查填（見 `closure.md`）。

---

## Stage 0（使用者 2026-09-30 加註）

以現行 `origin/main` + 現行資料重跑 parent 的錨點讀數，與 closure 原數字並列。
**不要求逐位一致，也不因不一致而停**——位移本身就是讀數。

錨點（`autoresearch/tw_stock_strong_move/reports/g1_rules.md` §2）：

| 錨點 | 原值 |
|---|---|
| mom20 k=10 H=20 四折中位 | +34.4 %/yr |
| mom20 Q1（四折第二低） | +30.4 |
| mom20 逐折 | f1 −5.9 / f2 +43.5 / f3 +30.4 / f4 +38.4 |
| mom60 k=10 H=20 四折中位 | +29.7（Q1 +19.4） |
| 隨機 null p95 中位 | +9.6 |
| roll null 四折中位 p95 | +10.3 / +10.5 |
| 0050 相對折數 | 3/4（mom20 f3 −3.0） |

範圍僅限規則 / 統計 / GBDT；**不跑任何 RL 訓練**。

## Stage C（2026-10-01 追加，**凍結之後**，標為探索）

> 本節寫於第一筆結果之後，**不是預註冊**。欄 1–6 的凍結內容一字未改；
> 本節只記錄「為什麼在凍結軸之外又量了一項」，供 reviewer 判斷其分量。

Stage A 指認「`>= 5 元` 在流動性篩之下冗餘」時，順帶暴露了一件卡片沒問的事：
讓 5 元變冗餘的那道門檻（`median_20(turnover) >= 2e7`）**自己也吃 `raw_close`**
（`Panels.turnover = volume * raw_close`，`tools/tw_xsec/common.py:64`），
也就是被 bug (a) 污染的同一條軌。卡片 §4 選中的單軸，是三個出口裡**最不會咬的那一項**。

因此追加 Stage C，只問一個問題：把 turnover 換軌，池與讀數動多少？
以卡片的門檻（B1 < 2、B2 < 5）評分，但**明確標為事後套用到另一條軸**：

- `fixT` ＝ turnover 用 raw 軌，價格門檻維持發表值
- `fixBT` ＝ 兩項都用 raw 軌
- Stage C3 ＝ K1 反向陷阱的對應檢查：換軌究竟是「修正」還是「第二個 bug」？
  （**初版結論「無結論」已作廢**，見下）
- **Stage C4（2026-10-02 再追加）** ＝ 把 ground truth 先修好再問同一個問題。
  `tw_min.klines.amount` 逐 symbol 帶兩種單位，還原後 `fixT` 在五個有鑑別力年份全勝 ⇒ **方向確立**

**這是 exploratory**：不進 `lessons.yaml`、不作為 confirmatory 裁決，
但足以阻止「31 條整批 clear」這個超出量測範圍的推論。

## 執行紀錄的邊界

- 本卡**不改** `modules/` 與 `tools/` 的共用程式碼。池的兩種口徑在
  `autoresearch/tw_pool_exposure_calib/tools/` 內以 campaign 一次性腳本建構。
  理由：若量測結論是「bug (a) 不動讀數」，就不該為它改動 31 條 lesson 共用的 `hygiene_mask()`；
  真要採用修法，另開 PR 晉升。
- `est_hours: 6`、`needs_cuda: false`、host-mac-a 執行。
