# Claims Ledger — 批次 y0000（10 部，2026-09-11）

> 語料：學吧（LearningPa）10 部（8 部創作者字幕 + 2 部 Mocha 直播問答 ASR）。取樣與 id 見 `social_yt/runs/y0000/{ids,sampling}.txt`。
> **本檔是情報不是證據**（plan 階段 2 定位）。每條主張附 `url_t`，點開即跳到原始語音；分類對照 `autoresearch/baseline.md` §B/§C。
> 全部 247 部同一頻道，`channel_rules` 在本批等於「頻道內 distinct rule_sig」；報表分母**禁用 raw_claims**。

---

## 0. 批次品保（四門檻同時過才有效）

| 門檻 | 讀數 | 判定 |
|---|---|---|
| 反向重建一致率 ≥ 0.8 | **14/16 = 0.875**（pool = rule 且 direction∈{long,short}） | ✅ |
| grounding ≥ 0.8 | **25/30 = 0.833**；5 個失誤全是 Haiku 選 A 的位置偏誤（quote 逐字在真出處內）；程式端 quote 落地 **101/101** | ✅ |
| chunk 不變性 Jaccard ≥ 0.6 | **0.156**（coarse sig `direction\|fields\|action`，computable rule；\|A\|=19、\|B\|=33、交集 7）；細 sig（含自由文字 ops）= 0.000 | ❌ |
| channel_rules ≥ 5 | **21**（computable rule distinct sig；含 non-computable 35） | ✅ |

**批次判定：無效**（3/4）。依預註冊規則不放量、不重跑放寬門檻；帳本照寫但只能當情報。

### 0.1 不變性失敗的診斷（免費 + 一次對照）

| 對照 | segment 層 T1 kind 一致率 | rule-segment Jaccard | T2 進出閘一致率 |
|---|---|---|---|
| **同一組 chunk 重跑 T1**（LLM 變異下限） | **0.567**（chunk 層 0.558） | **0.475** | 0.767 |
| 位移半窗重切（邊界效應 + LLM 變異） | 0.396 | 0.363 | 0.699 |

- **T1（Haiku、chunk 層七分類）本身就不穩定**：同輸入重跑，86 個 chunk 有 38 個換類別；`general ↔ rule` 佔最多（10+4）。單靠 LLM 變異已把 rule-segment Jaccard 壓到 0.475 < 0.6，邊界效應再扣 ~0.11。
- 極端例：`BaSqml7ueUs`（心態／期望值教育）base 全 general、位移版 5 個 rule；`1_w7UCJX4ys` 的「黃金時段 9–10 點」在 base 被 T1 擋在 T2 外（位移版才抽到，見附錄 A）。
- T2 端的 sig 也對 `fields` 選擇敏感（`Limit_Up|stop_loss` vs `Limit_Up+Position_PnL|stop_loss` 是同一條規則）。
- 結論：**chunk 層 T1 閘門是這條管線的弱環**。PTT 管線的 T1 單位是推文（天然邊界），從沒做過這個檢驗；口語語料沒有邊界，T1 的「這一窗算不算 rule」判斷變成隨機變數。
- 修法候選（**本輪不執行**，留給使用者裁決）：(a) 拿掉 T1 閘門、全 chunk 進 T2（Sonnet 自帶 claim_kind），成本約 +60%；(b) T1 改 segment 層標記而非 chunk 層；(c) T1 升 Sonnet。任一修法都要重做同輸入重跑 + 位移兩個對照，且判準不變（0.6）。

### 0.2 產量（僅供對照，非判準）

raw_claims 101：rule 40（computable 22）/ exec_info 27 / regulatory 24 / walkthrough 7 / promo 3。`needs_regulatory_check` 35 條。
subagent token：T1 3×~95k、T2 2×~130k、反向 56k、grounding 73k；位移對照 T1 3×~95k + T2 3×~135k；同輸入重跑 T1 3×~95k。**本批含品保約 1.6M token**（plan 估 25–28 萬／批只算主線）。

---

## 1. 規則帳本（rule，rule_sig 去重後 35 條）

分類：**已否證**（落在已關閉軸）／**已測且同義**（與既有池衛生、窗口定義、Lesson 結論重複）／**未測**（真 gap，進 §4 假設清單）／**執行情報**（改寫既有 gate 的參數或約束）／**不可測**（需本專案沒有的資料，或條件是敘事）。
`n` = 同 sig 的 raw 出現次數（R04 一部影片講 4 次 = 計數膨脹的實例，陷阱 #7）。

| ID | 主張（條件 → 動作） | 方向 | comp | n | 分類 | 對照 | 出處 |
|---|---|---|---|---|---|---|---|
| R01 | 收盤前最後 10 分鐘 → 新手不進場（避免沖銷不掉） | – | ✓ | 1 | 已測且同義 | env Rule A（13:30 前強制平倉）；census pm 窗 13:00–13:25 | [2bJ8 1:08](https://www.youtube.com/watch?v=2bJ8gemAxvI&t=68s) |
| R02 | 禁現沖 + 非處置股 + 成交量 ≥ 1500 張 + 券商有券可借 → 空方候選 | S | ✗ | 1 | 執行情報 | L-TSM11 借券可得性未建模 → 3a `TWT93U` 代理；池層條件 | [2bJ8 3:59](https://www.youtube.com/watch?v=2bJ8gemAxvI&t=239s) |
| R03 | 主力當日大買、隔日開高倒貨 → 隔日沖空方觀察 | S | ✗ | 1 | 已測且同義 | census §2.5 gap top-10 空方 = 同一機制（L-TSM11：毛利正、全落滑價） | [2bJ8 4:09](https://www.youtube.com/watch?v=2bJ8gemAxvI&t=249s) |
| R04 | 看到禁現沖標示 → 不直接放空，先確認弱勢環境 | S | ✗ | 4 | 不可測 | 「弱勢環境」為敘事條件 | [2bJ8 4:32](https://www.youtube.com/watch?v=2bJ8gemAxvI&t=272s) |
| R05 | 禁現沖 且 處置股 → 不做 | – | ✗ | 1 | 執行情報 | 池層雙邊剔除清單（L-TWX02 同型）；處置股標記需資料源 | [2bJ8 3:46](https://www.youtube.com/watch?v=2bJ8gemAxvI&t=226s) |
| R06 | 隔日沖股拉高後跌破盤中低點 → 順勢做空 | S | ✓ | 1 | **未測** | census 空方只測固定窗；盤中 breakdown 觸發未測 → §4 H-OP-02 | [cTsC 3:46](https://www.youtube.com/watch?v=cTsCnY9JU0o&t=226s) |
| R07 | ≥2 張且上漲想賣 → 先出一半、剩餘續抱 | L | ✗ | 1 | 不可測 | 「想賣的衝動」為敘事；分批出場的可測版見 R08 | [AHU 3:02](https://www.youtube.com/watch?v=AHU_tVxz3UQ&t=182s) |
| R08 | 買 100 停損 98（−2%）；漲到 105 防守 103、110 防守 107 → 移動防守線 | L | ✓ | 1 | **未測** | census §5 誠實邊界（未測停損/移動出場）→ §4 H-OP-01 | [AHU 3:40](https://www.youtube.com/watch?v=AHU_tVxz3UQ&t=220s) |
| R09 | 每根 K 棒最低點作移動停損，只上不下 | L | ✓ | 1 | **未測** | 同上，bar-low trailing 變體 | [AHU 4:04](https://www.youtube.com/watch?v=AHU_tVxz3UQ&t=244s) |
| R10 | 盤中不追價，等訊號明確才進 | – | ✗ | 1 | 不可測 | 「訊號明確」未定義 | [1_w7 2:33](https://www.youtube.com/watch?v=1_w7UCJX4ys&t=153s) |
| R11 | 中盤三判斷（真買盤／假動作／型態未破）確認才出手 | – | ✗ | 1 | 不可測 | 需五檔/明細 | [1_w7 2:37](https://www.youtube.com/watch?v=1_w7UCJX4ys&t=157s) |
| R12 | 盤前試撮時段 → 不參與價格跳動（假單） | – | ✓ | 1 | 已測且同義 | census 進場窗 09:01 起，本就排除試撮 | [ECFW 3:47](https://www.youtube.com/watch?v=ECFW6F-o8mU&t=227s) |
| R13 | 盤中看五檔掛單量價找主力 → 順勢 | – | ✓ | 1 | 不可測 | 需逐筆委託簿（本專案無） | [ECFW 4:07](https://www.youtube.com/watch?v=ECFW6F-o8mU&t=247s) |
| R14 | 接近壓力線且難突破 → 放空參考 | S | ✓ | 1 | **未測**（需先定義） | S/R 為人工畫線；可操作化為「前日高／盤中前高」→ §4 H-OP-02 變體 | [srfr 0:52](https://www.youtube.com/watch?v=srfrkWum9fc&t=52s) |
| R15 | 開高且持續強勢無拉回 → 不追、等待 | – | ✓ | 1 | 已測且同義 | L-TSM10：追跳空/動能多方為單調反向指標，與此規則同向 | [srfr 0:35](https://www.youtube.com/watch?v=srfrkWum9fc&t=35s) |
| R16 | 接近漲停放空 → 必設觸價停損單 | S | ✓ | 1 | 執行情報 | L-TSM11 鎖死尾部；P-OP-01 的 p_lock 量測對象 | [srfr 1:13](https://www.youtube.com/watch?v=srfrkWum9fc&t=73s) |
| R17 | 進場前評估資金承受力 | – | ✗ | 2 | 不可測 | 資金管理心態 | [srfr 1:20](https://www.youtube.com/watch?v=srfrkWum9fc&t=80s) |
| R18 | 放空前確認券商融券餘額 | S | ✓ | 1 | 執行情報 | 3a `MI_MARGN`/`TWT93U` 為日頻代理；盤中餘額無公開歷史 | [srfr 2:52](https://www.youtube.com/watch?v=srfrkWum9fc&t=172s) |
| R19 | 怕融不到券 → 優先用資券當沖放空（先搶先贏） | S | ✗ | 1 | 執行情報 | pilot_intel §1 路線 B（稅不減半 58.5 bps） | [srfr 3:11](https://www.youtube.com/watch?v=srfrkWum9fc&t=191s) |
| R20 | 已達獲利目標、怕隔日跳空 → 當天出場不留倉 | – | ✓ | 1 | 已測且同義 | census 日內腿定義；L-TWX01 隔夜段另計 | [0hAV 5:00](https://www.youtube.com/watch?v=0hAVNAqkmK0&t=300s) |
| R21 | 只能中午看盤 → 延到接近 13:00（上證/深證開盤） | – | ✓ | 1 | **未測**（低優先） | 時段條件；注意 L-TWX02（13:00 快照不可用於早盤決策，此處反向使用無此問題） | [0hAV 5:51](https://www.youtube.com/watch?v=0hAVNAqkmK0&t=351s) |
| R22 | 五檔掛單 < 50–100 張 → 剔除該股 | – | ✓ | 2 | 已測且同義 | census §3.5 池衛生已含流動性；五檔本身不可得，成交量代理 | [0hAV 6:32](https://www.youtube.com/watch?v=0hAVNAqkmK0&t=392s) |
| R23 | 五檔掛單個位數 → 不做 | – | ✓ | 1 | 已測且同義 | 同 R22 | [0hAV 8:47](https://www.youtube.com/watch?v=0hAVNAqkmK0&t=527s) |
| R24 | 外資一買一賣頻率固定 → 外資賣出後拉回做多、小張數 | L | ✓ | 1 | **未測**（低優先） | `chips.daily` 有外資日頻；L-BP 外資訊號 100% 在隔夜跳空——此規則要求盤中拉回，與 L-BP 測的面不同 | [0hAV 9:18](https://www.youtube.com/watch?v=0hAVNAqkmK0&t=558s) |
| R25 | 美股當沖 → 停損停利拉寬 | – | ✗ | 1 | 不可測 | 非台股，範圍外 | [0hAV 12:21](https://www.youtube.com/watch?v=0hAVNAqkmK0&t=741s) |
| R26 | 單看五檔勝率 65% → 現需加內外盤力道 | – | ✓ | 1 | 不可測 | 需逐筆；且為講者自述勝率，不可驗 | [0hAV 13:34](https://www.youtube.com/watch?v=0hAVNAqkmK0&t=814s) |
| R27 | 進出場當下不用 K 線／1 分 K／5 分 K | – | ✓ | 1 | 已測且同義 | tw_1min_featfilter closure：1min 技術面「統計活、經濟死」 | [_ELd 1:10](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=70s) |
| R28 | 自訂訊號第一次觸發不進，第二次才進 | – | ✗ | 1 | 不可測 | 訊號未定義 | [_ELd 3:35](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=215s) |
| R29 | 股價不在 10–35 或 100–350 元（或手續費未 <3 折）→ 不用「挑一檔就賺」 | – | ✓ | 1 | **未測** | tick/價位比 = 成本地板的隱藏維度（pilot_intel §5 已指出結構性停損 bps 隨股價變）→ §4 H-OP-03 | [_ELd 4:34](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=274s) |
| R30 | 進場理由消失 → 固定停損出場（不用移動停損） | – | ✗ | 1 | 不可測 | 理由未定義；與 R08/R09（移動停損）互斥，同頻道兩位講者相反 | [_ELd 7:08](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=428s) |
| R31 | 110 放空（訊號：突破 110.5 關鍵價）→ 再破 110.5 到 111 停損，最多凹 2 檔 | S | ✓ | 1 | **未測** | = pilot_intel §2 結構性停損（2 檔 ≈ 成本 23 bps 量級）→ §4 H-OP-01 空方版 | [_ELd 7:22](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=442s) |
| R32 | 單筆 ≥ 20 張 → 拆 2 張一筆進場（避大單警示） | – | ✓ | 1 | 執行情報 | 市場衝擊／可見度；本專案無法量測 | [_ELd 8:48](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=528s) |
| R33 | 不能看 9–10 點 → 改看 11:00–11:30（上證/深證收盤前後） | – | ✓ | 1 | **未測**（低優先） | 與 R21 同族：時段條件 | [_ELd 9:45](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=585s) |
| R34 | 新手當沖本金 ≥ 3 萬、先 1–2 張 | – | ✗ | 1 | 不可測 | 資金管理 | [_ELd 15:23](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=923s) |
| R35 | 股票期貨當沖 ≥ 30 萬 | – | ✗ | 1 | 不可測 | 資金管理／期貨 | [_ELd 15:53](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=953s) |

**分類統計（35 條 distinct）**：已否證 0 ／ 已測且同義 8 ／ 未測 9（其中高優先 4：R06、R08/R09、R29、R31）／ 執行情報 7 ／ 不可測 11。

> 「已否證」為 0 不是好消息：本批取樣刻意排掉 entry_rule 類（L-TSM10 已填），所以選股法幾乎沒進來。跨頻道共識類規則（黃金交叉、停損 8%）本批一條都沒有——這個頻道講的是**執行與出場**，正好是 plan 三個開放洞的位置。

---

## 2. 執行情報（exec_info，27 條 → 去重後 12 項）

| 項 | 內容 | 對既有 gate 的影響 | 出處 |
|---|---|---|---|
| E1 | 現股當沖四步：同一證券帳戶、同一股票、9:00–13:30 內完成、收盤前確認庫存為 0 | census 執行假設一致；env Rule A 一致 | [2bJ8 0:30](https://www.youtube.com/watch?v=2bJ8gemAxvI&t=30s) |
| E2 | 「禁現沖」標示 + 非處置股 = 只能資券當沖的股票，講者視為空方觀察池 | 池層需**禁現沖旗標**（TWSE 每日公告可回補）——目前池衛生沒有這個欄位 | [2bJ8 5:40](https://www.youtube.com/watch?v=2bJ8gemAxvI&t=340s) |
| E3 | 下單軟體：放空選「融券・賣出」、回補選「融資・買進」 | — | [2bJ8 5:55](https://www.youtube.com/watch?v=2bJ8gemAxvI&t=355s) |
| E4 | 當沖 = 無本（T+2 只結價差）；隔日沖需全額交割 | 隔日沖的資金占用是當沖的 100% → 兩者年化不可同基準比 | [cTsC 2:15](https://www.youtube.com/watch?v=cTsCnY9JU0o&t=135s) |
| E5 | 隔日沖選股：話題股（記憶體/低軌衛星/AI）、成交量放大、快速漲停 | 隔夜段（L-TWX01 真訊號但輸 0050）；量能/漲停 = L-TSM10 反向指標（日內）——**兩個 Lesson 在隔夜/日內兩段給相反答案**，隔日沖恰好只吃隔夜段 | [cTsC 1:30](https://www.youtube.com/watch?v=cTsCnY9JU0o&t=90s) |
| E6 | 交易時段：8:30–9:00 盤前試撮（可掛不成交）、9:00–13:25 正式撮合、13:25–13:30 收盤試撮、14:00–14:30 盤後零股 | census am 窗 09:01–09:30 / pm 窗 13:00–13:25 與此相容；**13:25–13:30 不可成交** → 任何「收盤價成交」假設在此 5 分鐘無效 | [ECFW 1:57](https://www.youtube.com/watch?v=ECFW6F-o8mU&t=117s) |
| E7 | 瞬間價格穩定措施：下一筆成交價偏離 > 3.5% → 暫緩撮合 2 分鐘、每 5 秒集合競價 | 分鐘 bar 內可能出現 2 分鐘空洞；滑價模型在暴衝 bar 上不能假設連續成交 | [ECFW 4:37](https://www.youtube.com/watch?v=ECFW6F-o8mU&t=277s) |
| E8 | 開盤前 1 分鐘取消單量 > 試撮量 3 成 → 交易所偵測（延後開盤） | 09:00 開盤價不保證存在 → am 窗起點用 09:01 是對的 | [ECFW 5:41](https://www.youtube.com/watch?v=ECFW6F-o8mU&t=341s) |
| E9 | 現股當沖放空鎖死 → 14:30 前改融券（付 90% 保證金 + 融券費）；券商沒券 → 標借，**每日費率上限 7%、無回補控制權、強制回補**；新手建議直接用資券當沖放空 | pilot_intel §1 路線 A 尾部（標借費 + 價格風險）與路線 B（影片自己的對策）；P-OP-01 的 (b) 項 | [srfr 1:40](https://www.youtube.com/watch?v=srfrkWum9fc&t=100s)、[3:28](https://www.youtube.com/watch?v=srfrkWum9fc&t=208s) |
| E10 | 逐筆交易後五檔/明細判讀難度提高，需加內外盤力道 | pilot_intel §3 同義（2020-03-23 微結構硬分界） | [0hAV 13:10](https://www.youtube.com/watch?v=0hAVNAqkmK0&t=790s) |
| E11 | 進場依據 = 主力掛單手法 + 買賣力道（五檔/明細），不是技術線型 | 不可測（需逐筆委託簿）；標記為本頻道核心方法的資料需求 | [_ELd 1:51](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=111s) |
| E12 | 單筆進出多在 5 分鐘內完成；訊號接近關鍵價才看盤 | H-EVENT (a) 的觸發頻率特性：低頻、短持有 | [_ELd 11:05](https://www.youtube.com/watch?v=_ELdcxgpnVI&t=665s) |

---

## 3. 法規／費率數字（全部 `needs_regulatory_check`，不進 kill criterion）

| 數字 | 影片說法 | 與 census 對照 | 出處 |
|---|---|---|---|
| 手續費 0.1425%、證交稅 0.3%、現沖減半 0.15% | 三部影片一致 | census 43.5 bps 檔 = 14.25×2+15 ✓ | [--3H 0:53](https://www.youtube.com/watch?v=--3H-65Pm3w&t=53s) |
| 當沖來回成本 0.435%（股票）／0.430%（ETF） | 講者算法 | **與 census 43.5 bps 檔完全相同** | [--3H 1:19](https://www.youtube.com/watch?v=--3H-65Pm3w&t=79s) |
| ETF 證交稅 0.1%，**無當沖減半** | — | 若池含 ETF，成本模型須分流；census 池為個股，無影響 | [--3H 1:09](https://www.youtube.com/watch?v=--3H-65Pm3w&t=69s) |
| 20 元股 tick 0.05 = 0.205%/tick → 3 tick 才過 0.435%；ETF tick 0.01 = 0.042% → 11 tick | 講者算法 | **tick/成本比是價位的函數** → R29 / H-OP-03 | [--3H 1:47](https://www.youtube.com/watch?v=--3H-65Pm3w&t=107s) |
| 信用戶：開戶滿 3 個月、近一年 ≥ 10 筆、成交金額 ≥ 額度 50%（50 萬額度→25 萬）、100 萬額度需 30 萬財力證明 | 與 pilot_intel §1 的 5 條件版本略有出入（滿 20 歲未提） | 待查 TWSE/券商規章 | [2bJ8 4:54](https://www.youtube.com/watch?v=2bJ8gemAxvI&t=294s) |
| 融券保證金 90% | — | 資券當沖資金占用 | [srfr 1:40](https://www.youtube.com/watch?v=srfrkWum9fc&t=100s) |
| **借券「每天利息」高達 3~7%**（`srfrkWum9fc`）；「借券日利率最高 7%」（`RIax4Ue9MnA`） | 現股當沖放空鎖死 → 券商向證交所**標借**的每日費率（上限 7%，收盤價計）——**使用者確認為現沖鎖死的變相懲罰機制，影片沒有錯**（2026-09-11 二次修正，推翻 pilot_intel 第一次修正） | 尾部 = 標借費（最高 700 bps/天）＋隔日強制回補價格風險；實際每日標借費率 TWSE 有公告 → P-OP-01 (b) 的資料；仍 `needs_regulatory_check`（上限 vs 實際） | [srfr 2:44](https://www.youtube.com/watch?v=srfrkWum9fc&t=164s) |
| 瞬間價格穩定 3.5% / 2 分鐘 / 5 秒 | — | 待查 TWSE 規章（E7） | [ECFW 4:37](https://www.youtube.com/watch?v=ECFW6F-o8mU&t=277s) |
| 開盤前 1 分鐘取消量 > 30% 試撮量 | — | 待查（E8） | [ECFW 5:41](https://www.youtube.com/watch?v=ECFW6F-o8mU&t=341s) |

---

## 4. 未測 → 可預註冊的假設候選（不在本輪執行；歷史面只量測不宣稱）

| 假設 | predicate（可執行版） | 資料 | kill criterion 草案 | 來源 |
|---|---|---|---|---|
| **H-OP-01 結構性停損** | 進場後停損距離 = 2 tick 或 −2%（兩臂）；移動防守線 = max(進場停損, 前根 1min bar low)；出場 = 停損觸發或 13:25 | `tw_min.klines`（wall clock，L-TSM12 同軌） | 條件期望 E[r\|進場] − 成本 23 bps ≤ 0，或不過同頻率隨機進場 null p95 → 死 | R08/R09/R31、pilot_intel §2 |
| **H-OP-02 盤中 breakdown 空方** | 前日漲停或 gap top-10 的名字，盤中跌破 09:01–09:30 低點 → 放空至 13:25；路線 A 成本 43.5 + P-OP-01 鎖死尾部，路線 B 58.5 | 同上 + `TWT93U` 借券餘額代理 | 兩條路線皆 ≤ 0 → 空方軸關閉（併 L-TSM11） | R06/R14、E9 |
| **H-OP-03 tick/價位條件** | census 全池重跑，按價位分箱（<10、10–35、35–100、100–350、>350）報 tick/成本比與日內腿期望 | census exec cache | 若任何價位箱的日內腿 > +23 bps 且過 null → 開一個池層條件；否則 R29 死 | R29、§3 tick 表 |
| H-OP-04 時段條件（低優先） | 進場窗改 11:00–11:30 或 13:00–13:10 vs census 09:01–09:30 | census 工具 `--am-window` | 與 census 同判準 | R21/R33 |

> **H-EVENT 對照**：H-OP-01/02 的觸發頻率必須一起報（每檔每月 < 3 次才算「事件式」），否則就是 census 的重跑。
>
> **2026-09-11 第二輪判定**（`short_exec_measurement.md`）：P-OP-01 量出鎖死尾部 +543 bps、鎖死率 regime 變數（L-OP02）；**H-OP-02 死**（兩路線皆負、比隨機分鐘差 49 bps，L-OP04）→ R06 / R14 關閉；**H-OP-03 死**（五箱全負，L-OP05）→ R29 關閉、H-OP-01 不開；R16 / R18 / R19 / E9 的執行情報已被交易所資料證實並量化（L-OP03 / L-OP06）。H-OP-04 未跑（低優先）。

---

## 5. 誠實邊界與對 pilot 報告的更新

- **n = 10 部、1 個頻道、2 位講者**（Wade／Jasper 主講 + Mocha 來賓）。R30 與 R08/R09 互相矛盾（固定停損 vs 移動停損）就是兩位講者。任何「共識」讀數不可外推。
- **批次品保未過**（§0）：本帳本的**條數不可當計數用**；每條主張各自可回放核對（url_t），所以作為情報是可用的。
- 借券「日利率 7%」：兩部影片（`RIax4Ue9MnA`、`srfrkWum9fc`）講的是**標借**（現沖鎖死的懲罰費率，每日上限 7%），**影片沒有錯**；錯的是 pilot_intel 第一次修正把標借、一般借券年利率、融資利息三者混為一談（使用者 2026-09-11 審查後更正）。融資（多方，年利率 5~7%）／融券（空方，融券費 + 90% 保證金）／標借（現沖鎖死）三套制度要分開看。
- ASR 對本語料核心詞「當沖」的錯誤率極高（pilot_asr §6.2）；本批 2 部 ASR 影片（Mocha）的主張若含「當中／當充」請以語意讀，quote 照原文。
- 停放項狀態：**P-OP-01** 未執行（障礙不變：`tools/` gitignored、worktree 看不到）；**chips.daily** 已合併進 NetGetStocks `stock_us`（21fe780）但 **crontab 無每日更新排程**——階段 3a 的「合併」完成、「排程」未做，本輪不動。

---

## 附錄 A — 位移版才抽到、base 版漏掉的規則（不變性失敗的具體代價）

| 主張 | 出處 | base 版 T1 判定 |
|---|---|---|
| 09:00–10:00 為黃金時段；11:30 後不做 | `1_w7UCJX4ys` | general（被擋在 T2 外） |
| 開盤 30 分鐘後、趨勢明顯才進場 | `1_w7UCJX4ys` | general |
| 帳戶已有大幅未實現獲利 → 續抱不急出（地雷一：小賺就跑） | `BaSqml7ueUs` | general（心態教育，T1 兩版判定相反） |
| 虧損擴大時不加碼、不撤停損（地雷二／三） | `BaSqml7ueUs` | general |
| 單筆部位 > 資金 90% → 不做（Margin_Balance+Position_PnL size） | `BaSqml7ueUs` | general |
| 3 tick 過成本 / ETF 11 tick 才過成本（Fee+Tick） | `--3H-65Pm3w` | regulatory（T2 未當 rule 抽） |
| 試撮顯示異常漲停 + 五檔異常 → 避開 | `ECFW6F-o8mU` | rule（T2 抽成 R12 的不同 fields 組合） |

這些**未計入 §1**；若修 T1 後重跑，預期會回收。
