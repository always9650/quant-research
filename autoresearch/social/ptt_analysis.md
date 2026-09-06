# PTT Stock 版文章整理 — subagent 分層抽取 playbook

> 目的：從散戶論壇歸納「可測試的方法框架」當作靈感清單，再丟進 tw_xsec 橫截面框架驗證。
> 不是找 alpha，是找假說。**不做人工黃金集**（避免研究者偏好汙染），品質控管全走機械式檢查。
> 觸發方式：使用者在空閒時手動指定（無 crontab）。

## 0. 資料與量級（2026-09-04 實測，13 個月回填）

| 項目 | 數字 |
|---|---|
| 文章／日 | 16.5（標的 + 心得 + 請益，含 Re:） |
| 兩年文章數 | ≈ 12,000（心得非回文只有 ≈ 1,100） |
| 推文／篇 | 55–144（請益原文最多 144，心得 131） |
| 推文均長 | 14 字（九成是噪音） |
| 規則預篩後保留 | 28%（含數字或技術／籌碼詞、長度 ≥ 6） |
| 10 篇心得 + 預篩推文 JSONL | ≈ 94 KB ≈ 30k tokens |

推文是量的大頭（兩年 ≈ 110 萬則），**推文層必須靠零成本預篩和最便宜模型扛**。

資料來源：`social.posts` / `social.comments`（NetGetStocks 爬蟲），匯出工具
`python -m stock_crawler.social_export`（NetGetStocks），結果寫回 `social.claims`。

## 1. 分層：殺豬不用牛刀

| 層 | 工具 | 做什麼 | 量 |
|---|---|---|---|
| **T0 無 LLM** | SQL / regex | 標題抽 4 碼股號；推噓箭頭數；發文日 join `tw_daily.bars` 算 regime（趨勢 × 波動四象限，同 `regime_features.py`）與 5/20 日事後報酬；推文預篩 | 全部 |
| **T1 Haiku** | `Agent(model="haiku")` | (a) 文章閘門：「有沒有可歸納的操作邏輯？」二元；(b) 推文分流：predict / hindsight / sentiment / none | 全部通過 T0 的 |
| **T2 Sonnet** | `Agent(model="sonnet")` | 結構化抽取 → `social.claims` 欄位（symbol、direction、horizon、price_level、basis、rule_text、stance） | 只做 T1 通過的文章 + predict/hindsight 推文 |
| **T3 Opus** | `Agent(model="opus")` | 只做聚合：rule_text embedding 分群後命名、每 regime 的框架分布、寫假說清單 | 每批次一次 |

Fable 不進這條線：抽取是模式化工作，貴的模型沒有邊際效益；T3 一批只呼叫一次，Opus 足夠。

## 2. 每個 subagent 的工作單位

- **輸入是 JSONL 批次檔，不連 DB**：`social_export --batch-posts 10`（心得類推文多，10 篇 ≈ 30k tokens；標的類可 20 篇）。
- **輸出是同名 `.claims.jsonl`**，一行一條主張，欄位對齊 `social.claims`；由主 session 統一 COPY 進 DB。
- subagent prompt 固定放在本檔 §5，改 prompt 就換 `run_id`，舊結果保留供比對。
- 一個 batch 一個 subagent，平行最多 4 個（避免 usage 尖峰）；先跑 1 個 batch 看輸出格式再放量。

## 3. 品質控管（全機械式，取代黃金集）

1. **雙跑一致性**：T2 用 Sonnet 跑一次、Haiku 跑一次（`run_id` 不同）；(symbol, direction) 一致才進聚合，不一致標 `ambiguous`。Haiku 當第二意見比 Sonnet 雙跑便宜一個量級。
2. **客觀錨點**（SQL）：symbol 必須存在於 `tw_daily.bars`（**symbol 是小寫 `2330.tw` / `.two`**；DB 無大盤日線，`TAIEX` 一律以 `0050.tw` 代理算報酬，price_level 不對 TAIEX 檢查）；price_level 必須落在主張日收盤 ±30%；direction 不得與該推文推噓標記衝突（噓 + long 視為可疑）。任一失敗即丟。
3. **反向重建**：抽樣 5%，把 claims JSON 給 Haiku 只憑 JSON 判斷原推文看多或看空，跟原文推噓比對，一致率是本批抽取品質分數；低於 0.8 整批重跑。

## 4. 執行順序（第一次）

1. 回填完成後：`social_export --category 心得 --from 2024-09-04 --to 2026-09-04 --batch-posts 10`（非回文優先，≈ 110 個 batch）。
2. 先 1 個 batch 走完 T1 → T2 → 錨點檢查 → 反向重建，看 claims 格式與品質分數。
3. 放量心得類；T3 出第一版假說清單。
4. 清單有「眼睛一亮」的項目才擴到 標的／請益 與 15 年回填；否則先檢討 prompt。

usage 粗估（心得非回文兩年，T1+T2+雙跑）：≈ 110 batch × 30k ≈ 3.3M input tokens × 3 次呼叫 ≈ 10M tokens，其中 2/3 在 Haiku。
全量 12k 文章約 10 倍，分多次空閒時段跑。

## 5. Prompt 骨架

**T1 閘門（Haiku，一次一個 batch）**
```
以下是 PTT Stock 版文章（JSONL）。對每篇只回答 JSON：
{"post_id":..., "has_method": true/false, "reason": "<10 字"}
has_method=true 的條件：文中有可被他人重複執行的進出場邏輯（條件 + 動作），
純情緒、純結果、純新聞轉貼為 false。
```

**T1 推文分流（Haiku，同 batch 內的預篩推文）**
```
對每則推文回 {"post_id","seq","claim_type": "predict"|"hindsight"|"sentiment"|"none"}
predict = 對未來走勢／價位的判斷；hindsight = 解釋已發生走勢；sentiment = 情緒或玩笑；none = 無關。
```

**T2 抽取（Sonnet，只餵通過的文章 + predict/hindsight 推文）**
```
輸出 JSONL，每行對齊 social.claims：
{post_id, seq(-1=本文), claim_no, author, is_op, claimed_at, claim_type,
 symbol(4碼或TAIEX或null), direction(long/short/neutral), horizon_days(整數或null),
 price_level(數字或null), basis(technical/chips/fundamental/event/news/other),
 rule_text(用一句可測試的規則改寫，非逐字), stance(推文才填：agree/disagree/add/mock)}
沒寫到的欄位填 null，不要猜。一則來源可多條主張（claim_no 遞增）。
```

**T3 聚合（Opus，輸入是 claims + regime + 事後報酬的統計摘要，不是原文）**
```
把 rule_text 依機制分群並命名；每群給：出現次數、主要 regime、predict 型的 5/20 日命中率
對比同期隨機基準；最後列出 5–10 條「值得在 tw_xsec 驗證的假說」，每條寫成可計算的橫截面訊號定義。
```

## 6. 執行紀錄

### b0000（2026-09-04）— 心得非回文 10 篇，2026-06-01 ~ 06-07，673 則推文
中間產物：`autoresearch/social/runs/b0000/`；DB run_id：`b0000_sonnet_v1_kept`（錨點後 72 條）、`b0000_haiku_v1`（89 條，未過錨點）。

| 步驟 | 結果 | token（subagent） |
|---|---|---|
| T1 Haiku 閘門 + 分流 | has_method 3/10；推文 predict 59 / hindsight 25 / sentiment 425 / none 164（覆蓋 673/673） | 72k |
| T2 Sonnet 抽取 | 90 條（predict 54） | 120k |
| T2 Haiku 第二意見 | 89 條（predict 55） | 66k |
| 雙跑一致性 | (symbol, direction) 一致 40/87 = 46%；分歧中真正矛盾 13、一方為 null 34 | — |
| 客觀錨點 | 丟 8（symbol 不在 DB 5、價位偏離 1、噓卻 long 2）→ 保留 72/80 | — |
| 反向重建（Haiku，10 條） | 10/10 一致 | 39k |
| 事後報酬回填 | 57/72 有 20 日報酬（TAIEX 以 0050 代理） | — |

觀察：
- **這批 predict 幾乎全是 TAIEX、同一週（急跌後反彈）**，5 日 -2.1%、20 日 +3.9% 對每條都一樣，命中率沒有統計意義；跨 regime 的判斷要等多批累積。
- Haiku 當第二意見的分歧七成是「Haiku 填 null、Sonnet 從上下文推出 TAIEX/方向」，不是矛盾；一致性門檻建議改成「兩者皆非 null 時不得矛盾」，否則 Haiku 會把可用主張都刷掉。
- 3 篇過閘門的文章抽出 5 條本文主張，其中「回測老牛點名：看多訊號 T+90 命中 62.8%、看空訊號 38.3%」是可直接在 tw_xsec 驗證的假說形態。
- 槓桿 ETF（00680L）不在 tw_daily.bars，被錨點丟掉；若要收 ETF 主張需補日線。
- 單批總 token ≈ 300k（含讀檔）；心得類兩年 110 批 ≈ 33M，比 §4 估的高 3 倍，主要是 subagent 讀 130KB JSONL 的固定成本。**下一批先把 batch-posts 降到 5 或把 sentiment 推文在 export 端就丟掉。**

### T0 全語料討論度（2026-09-05，兩年 13,937 篇回填完成後）
表：`social.mentions`（board × symbol × 日：n_posts / n_comments / n_push / n_boo）。
股號辨識 = 標題+本文前 3000 字+推文中的 4 碼數字，且必須存在於 `tw_daily.bars`，**排除 1990–2035（年份誤判）**，
故 2020/2022/2023/2025/2027 等真實股號目前收不到（代價已知）。推文年份推算溢出到未來者 424 則，已退回一年。

**討論度暴增事件**（單日文章數 ≥ 3 且 ≥ 過去 60 日均值 3 倍；事件日收盤進場，20 交易日後）：

| 事前 5 日 | 事件數 | 20 日均報酬 | 上漲比例 | 同期控制組（所有 symbol-日同分桶） |
|---|---|---|---|---|
| 漲 0–5% | 64 | +2.6% | 83% | +0.4% / 44% |
| 漲 >5% | 25 | +8.8% | 80% | +2.2% / 46% |
| 跌 0–5% | 41 | +2.6% | 59% | +0.4% / 45% |
| 跌 >5% | 18 | −0.0% | 50% | +2.2% / 51% |

事件橫跨 2024-09 至 2026-07 每月都有，不集中在單一多頭段；被噓比例高（噓 > 推×0.3）的事件 20 日反而更高（+5.2% vs +3.1%），與「反向指標」直覺相反。

**候選假說 H1（待 tw_xsec 驗證）**：`attention_spike × prior_5d_return > 0` 的橫截面訊號，持有 20 日。
已知缺陷：(a) 事件日含收盤後的推文，嚴格版應改次日開盤進場；(b) `tw_daily.bars` 只含現存標的（生存者偏誤）；(c) n 小，2024–2026 只有 89 個上漲側事件。
這三點都要在 tw_xsec 框架內用 Study 規格處理，不在這裡下結論。

### symbol 對照（2026-09-05，使用者提出：各表 symbol 寫法不一致、同一標的稱呼不同）
- 對照表 `social.symbol_alias` + `stock_crawler/symbols.py` 的 `Resolver`（NetGetStocks）。來源：`Datas/tw_industry.pkl`（1984 檔正式名）、`rank.snapshots*`（含 ETF 與新掛牌，2548 檔）、`tw_daily.bars` 的代號；自動產生 .tw/.TW/.two/.TWO 後綴、去 -KY、唯一 2 字簡稱；PTT 暱稱（GG、海公公、正二、發哥、大盤…）放 `MANUAL_NICKS` 手動維護。
- **T2 從 b0001 起改輸出 `symbol_raw`（原文稱呼逐字）**，code 由 Resolver 解析、不採信模型自己填的 symbol，兩者不一致時以 Resolver 為準並記錄。
- `tw_daily.bars` 沒有槓桿／債券 ETF（00631L / 00680L / 00679B），這類主張錨點會落空；若要收，需把 tw_daily 的 yfinance 抓取清單補上這些 ETF。

### b0001（2026-09-05）— 心得非回文 10 篇，2026-06-07 ~ 06-18，336 則推文
中間產物：`runs/b0001/`；DB run_id：`b0001_sonnet_v2_kept`（41 條）。依使用者同意的調整：**省掉 Haiku 第二意見**、T2 改輸出 `symbol_raw`。

| 步驟 | 結果 | token |
|---|---|---|
| T1 Haiku | has_method 3/10；predict 24 / hindsight 22 / sentiment 137 / none 153 | 100k |
| T2 Sonnet | 59 條（predict 30，symbol_raw 23） | 98k |
| symbol 解析 | Resolver 解析 17/23；失敗：NV×2、金融股、電子股、夜盤、股市（已加暱稱：族群→0055/0053 代理、美股→US:*、夜盤→TAIEX）；模型自填 symbol 與 Resolver 零衝突 | — |
| 客觀錨點 | 丟 7（不在日線 4、價位偏離 2、噓卻 long 1）→ 41/47 | — |
| 反向重建（8 條） | 8/8 一致 | 38k |
| 事後報酬 | 17/41（TAIEX 以 0050 代理；0055/0053/槓桿 ETF 不在 tw_daily，算不到） | — |

單批 ≈ 240k token（b0000 為 300k），省下的是 Haiku 第二意見。

本文層抽到的可測試主張（3 篇）：
- 金融股殖利率跌破 ~4% 且大戶停止領息套利 → 多頭尾聲、獲利了結（chips）
- 電子股本益比 50–100 倍 → 過度炒作、將修正（fundamental）
- 台指期夜盤跌 >1500 點觀望；夜盤反彈至雙週線不過 → 放空點（technical）
- 台積電本益比殺到 10–15 倍才是新多頭起點（fundamental，長 horizon）

**回答「有沒有做細部分析」**：到 b0001 為止做的是「流程 + 每條主張的標的／方向／依據／事後報酬」這一層，
**還沒有**做「方法 × 標的 × regime」的交叉統計，原因是兩批只有 58 條有報酬的 predict、標的集中在 TAIEX/0050/2330，交叉表每格 n<5。
細部分析的正確順序是：先靠 T0 的 `social.mentions`（全語料、零 LLM）回答「哪些標的被討論、討論度何時異常」（已做，H1），
再讓 T2 抽取集中在**討論度異常事件當天的文章與推文**（而不是按時間順序掃心得文），這樣 claims 會自然聚在有事件的標的上，交叉表才會有 n。
下一批建議改用這個取樣方式：`social_export` 加 `--symbols` / `--dates` 參數，從 mentions 的 spike 事件反查文章。

### b0006 / b0007 / b0008（2026-09-05 深夜）— 第二輪 regime 分層 + 事件驅動取樣，各 10 篇
15 年回填於 07:17 完成（social.posts 69,933 篇、2011-09 起），取樣視窗仍照 skill 固定 `--from 2024-09-04`（regime_daily 只回到 2017-01，mentions 尚未確認覆蓋舊文）。三批 `--from-events` 都取滿 10 篇。

| 批 | regime | T1 過閘門 / predict / hindsight | T2 主張（predict） | 錨點保留 | 反向重建 | token |
|---|---|---|---|---|---|---|
| b0006 | up_hivol | 1/10 · 152 · 92 | 295（182） | 270/288（不在日線 9、價位偏離 7、噓卻 long 3） | 8/8 | T1 101k · T2 154k · rev 38k |
| b0007 | down_hivol | 3/10 · 30 · 24 | 65（16） | 25/29（不在日線 4） | 7/8（修 key 後） | T1 70k · T2 91k · rev 45k |
| b0008 | down_lovol | 8/10 · 124 · 9 | 143（121） | 121/130（價位偏離 8、噓卻 long 1） | 8/8 | T1 96k · T2 122k · rev 37k |

未解析稱呼全是美股 / 定存（SMR 13、qqq、AVDV、oklo、VOO、VT、AMD、各種定存），不加 MANUAL_NICKS。
b0006 T2 回報 predict 182 但 T1 只標 152 predict：T2 把多標的推文拆成多條 claim_no（一則推文提 0056/00929/00919 → 三條），計數膨脹來自拆分而非重新分類。

**修的 bug**：`reverse_truth.json` 原本用 `post#seq` 當 key，同一推文抽出兩條方向相反的主張時（b0007「關稅股災抄底就是賣 713 買正二」→ 713 short + 正二 long）後者覆蓋前者，且 Haiku 自行輸出 `post#seq#claim_no` 造成 0/6 全 None。現在 truth key 含 claim_no、`score-reverse` 相容舊格式（b0003–b0005 不需重跑）、`prompts/reverse.md` 明寫 key 格式。b0007 修完重跑 anchor（rng seed 固定、樣本不變）後 7/8。

**樣本集中度警訊**：b0006 的 3293（鈊象）一篇就 44 條、b0008 的 TAIEX 75 條、2330 27 條。同一篇底下的推文共用同一個 claimed_at 與 ret20，crosstab 的 n 是「主張數」不是「獨立事件數」，有效樣本遠小於 n；下一輪 crosstab 應加一欄 distinct (symbol, date) 數。

**八批累積（predict、有 20 日報酬、long/short）— regime × direction，n ≥ 20 的格從 2 格變 5 格：**

| regime | direction | n | ret20 | hit | 同 regime 基準 pct_up（做多 20 日） |
|---|---|---|---|---|---|
| up_hivol | long | 92 | +5.9% | 74% | 45% |
| down_lovol | short | 78 | −4.3% | 74% | 37%（→ 做空基準 63%） |
| down_lovol | long | 66 | −4.3% | 24% | 37% |
| up_hivol | short | 53 | +5.2% | 4% | 45%（→ 做空基準 55%） |
| down_hivol | long | 24 | +6.4% | 79% | 59% |

**basis × regime × direction 第一次有 n ≥ 20 的格（4 格）：**

| basis | regime | direction | n | ret20 | hit |
|---|---|---|---|---|---|
| other | up_hivol | long | 64 | +7.1% | 75% |
| None | down_lovol | short | 30 | −3.3% | 70% |
| technical | down_lovol | short | 26 | −7.0% | 92% |
| technical | up_hivol | short | 22 | +5.6% | 0% |

讀法：第一個可以跨 regime 對照的 basis 出現了——**technical short** 在 down_lovol 92% 對（基準做空 63%），在 up_hivol 0% 對（基準 55%）。
兩格都偏離基準、但方向相反：技術面看空的推文並沒有「方法」上的優勢，它只是把當期 regime 放大。
這與 b0003–b0005 的結論一致（命中率由 regime 走勢主導），差別是現在有數字可以說「偏離基準的幅度」。
同 basis 在同 regime 的 long/short 對照仍然一格都沒有（technical/down_lovol/long 16、technical/up_hivol/long 13），還需要再 3–5 批。

累積 predict 主張 484 條（S8 門檻 500），再一批即達標；但考慮上面的集中度問題，建議 S8 之前先把 crosstab 加 distinct-event 欄，再決定要不要先多跑幾批分散事件。
regime 輪替下一批：b0009 = up_lovol（此 regime 累積 long 9 / short 3，最缺）。

### b0009 / b0010 / b0011（2026-09-06）— 第三輪；發現跨批重複取樣、crosstab 去重、加 events 欄

**跨批重複取樣**：抽完才發現 96 篇裡 14 篇重複（b0007↔b0003 3 篇、b0008↔b0004 2 篇、b0010↔b0006 5 篇、b0011↔b0003/b0007 3 篇、b0009↔b0005 1 篇）。同 regime 的事件池很小，換 seed 仍撞。處理：
- `social_export` 加 `--exclude-posts FILE`；skill S1 先從 `runs/b*/input.jsonl` 產 `used_posts.txt` 再抽。
- 本輪只把重複篇換掉（排除歷史 + 本批未重複篇，seed+100 補抽 1/5/3 篇），T1 只補跑替換篇後合併（`input_orig.jsonl` / `t1_orig.json` 留底）。
- crosstab 保險：同一篇出現在多個 run_id 時只計最早的（b0007、b0008 各 2 篇被排除）。**b0004/b0008 重複的兩篇是 down_lovol 大盤文，去重後 down_lovol short 從 78 → 49、hit 0.74 → 0.59，先前「technical/down_lovol/short 92%」那格掉到 n < 20——上一輪的那個讀法作廢。**

**crosstab 加 events 欄** = distinct (symbol, 日期)；n 是主張數，events 才是獨立樣本數。

| 批 | regime | T1 過閘門 | T2 主張（predict） | 錨點保留 | 反向重建 | token |
|---|---|---|---|---|---|---|
| b0009 | up_lovol | 4/10 | 49（27） | 41/49（不在日線 5、價位 2、噓卻 long 1） | 7/8 | T1 71k+42k · T2 85k · rev 37k |
| b0010 | up_hivol | 6/10 | 185（88） | 126/140（價位 12、不在日線 1、噓卻 long 1） | 8/8 | T1 54k+97k · T2 122k · rev 39k |
| b0011 | down_hivol | 5/10 | 66（40）→ 重跑 67（44，neutral 21） | 56/67（價位 6、不在日線 5） | 5/8 → 重跑 8/8 | T1 75k+46k · T2 96k+103k · rev 39k×2 |

b0011 第一次 5/8：三條不一致都是 rule_text 沒有方向卻給了 long（「停利目標不變」「殺進殺出已獲利入袋」「等恐慌完才反彈」）。T2 規則 4 補了四類該填 neutral 的例子（見 prompt 變更紀錄），重跑後 neutral 從 5 → 21、8/8。
重跑後 symbol_raw 只有 14 條（繼承文章標的的推文 Sonnet 留 null 只填 symbol）；anchor 對 symbol_raw 為 null 的會退而解析 symbol，錨點保留不受影響。
未解析稱呼全是單次出現（757、殘障象、ABF、美光、SOXL、正5…），不加 MANUAL_NICKS。

**十一批去重後累積（predict）**：564 條（long 300 / short 160 / neutral 86 / null 18），有 20 日報酬 462，long/short 且有報酬 387，**獨立事件 124、獨立文章 80**。

**regime × direction（去重後，n ≥ 20）：**

| regime | direction | n | events | ret20 | hit | 基準 pct_up |
|---|---|---|---|---|---|---|
| up_hivol | long | 137 | 55 | +10.8% | 82% | 45% |
| up_hivol | short | 58 | 23 | +6.5% | 3% | （做空基準 55%） |
| down_lovol | long | 51 | 21 | −3.1% | 31% | 37% |
| down_lovol | short | 49 | 14 | −1.4% | 59% | （做空基準 63%） |
| down_hivol | long | 45 | 20 | +6.4% | 80% | 59% |
| down_hivol | short | 24 | 7 | +9.3% | 0% | （做空基準 41%） |

**basis × regime × direction（n ≥ 20）**：other/up_hivol/long 64（28 ev）75%、None/up_hivol/long 29（8 ev）97%、technical/up_hivol/short 24（9 ev）0%、technical/down_hivol/long 24（13 ev）83%。

讀法：
1. 去重後 down_lovol 兩個方向的命中率都**低於**基準（long 31% vs 37%、short 59% vs 63%），up_hivol / down_hivol 的 long 則高於基準 20–35 個百分點。但 down_lovol 的 events 只有 14–21，up_hivol long 的 55 個事件也大半來自 b0006/b0010 同一波（2026-06 急跌反彈）。
2. 可讀的四個 basis 格全部落在 hivol regime，且方向命中完全跟著 regime 走；technical short 在 up_hivol 0%（9 事件）仍是唯一「偏離基準且方向相反」的訊號——技術面看空只放大市況。
3. S8 門檻（predict ≥ 500）以主張數算已達，但獨立事件 124、文章 80；建議 S8 以 events 為單位再多累積 3–4 批（up_lovol 仍最缺：long 9 / short 3 都 < 20），或先跑 S8 只做 rule_text 分群、不做假說排序。

**取樣視窗覆蓋確認（使用者同意維持 2024-09-04 起）**：`social.mentions` 只有 2024-09-04 → 2026-09-04（7,395 列）；`regime_daily` 2017-01-05 起；2011–2018 的文章只剩 476 篇（PTT 舊文已刪、index 頁稀疏），2019-01 → 2024-09 有 55,524 篇但沒有 mentions，`--from-events` 在該區間不能用。要擴視窗得先為 2019+ 回填 mentions（repo 內只找到讀 mentions 的程式，沒找到寫入端，待查是 SQL 還是手動）。

### b0012（2026-09-06）— down_lovol，第一批帶 `--exclude-posts` 取樣

第一次產排除清單用 `cat` 串接壞掉（有些 input.jsonl 沒結尾換行，只得 9 筆），抽到的 10 篇有 4 篇撞舊批；改逐檔解析（105 篇）重抽後零重疊，skill 指令已修。

| 批 | regime | T1 過閘門 | T2 主張（predict / neutral） | 錨點保留 | 反向重建 | token |
|---|---|---|---|---|---|---|
| b0012 | down_lovol | 6/10 | 164（92 / 49） | 131/152（不在日線 12、噓卻 long 6、價位 4） | 8/8 | T1 80k · T2 114k · rev 38k |

「757」在 b0009、b0012 都出現 → MANUAL_NICKS 加 00757（757 / 統一FANG / FANG+）、00924（924）並重建對照表；但 00757 不在 tw_daily，仍以「不在日線」丟棄。AMD 7 條、「科技股」等非台股不加。
標的集中：TAIEX 42、4763 17、8358 17（各一篇文章）。

**十二批去重後累積（predict）**：641 條，long/short 且有 20 日報酬 434，**獨立事件 138、文章 90**。

**新出現的可讀格**：technical × down_lovol 第一次 long / short 都 n ≥ 20——

| basis | regime | direction | n | events | ret20 | hit | 基準 |
|---|---|---|---|---|---|---|---|
| technical | down_lovol | long | 21 | 12 | −4.7% | 24% | pct_up 37% |
| technical | down_lovol | short | 24 | 10 | −1.9% | 58% | 做空基準 63% |

讀法：這是第一個能在同一 regime 內比較同一 basis 兩個方向的格子。兩個方向的命中率都**低於**基準（long 24 vs 37、short 58 vs 63），也就是技術面推文在 down_lovol 沒有方向邊際，甚至略差於「順著 regime 丟銅板」。
合併 up_hivol 那格（technical short 0%、10 事件），技術面主張目前三格可讀、三格都不優於基準。事件數 10–13，還不到能下結論的程度，但方向一致。
regime × direction 六格不變（up_lovol 仍 < 20）。

下一批 b0013 = up_lovol（seed 13）。S8 仍建議等 events 再多累積（目前 138）。

### b0013（2026-09-06）— up_lovol

| 批 | regime | T1 過閘門 | T2 主張（predict / neutral） | 錨點保留 | 反向重建 | token |
|---|---|---|---|---|---|---|
| b0013 | up_lovol | 3/10 | 174（79 / 27） | 112/174（**價位偏離 47**、不在日線 12、噓卻 long 6） | 8/8 | T1 91k · T2 111k · rev 37k |

價位偏離 47 條裡 45 條來自同一篇台積電喊價文（2025-10-07，現價約 1,400，推文喊 2,000 / 2,330 / 3,000 / 5,000「地板價」），±30% 錨點正確擋掉，不放寬。
未解析都是美股 / 加密（DXYZ、SOXL、LEU、oklo、比特幣）與泛稱（債、小那）。標的集中：2330 42、0050 20。

**十三批去重後累積（predict）**：681 條，long/short 且有 20 日報酬 466，**獨立事件 145、文章 97**。

**up_lovol 第一次有可讀格**：long n=46（18 事件）ret20 +0.2%、hit 83%（基準 pct_up 43%）；short 11 ⚠。basis 層 other/up_lovol/long 35（13 事件）89%。
讀法：up_lovol 看多命中率高但 20 日均報酬只有 +0.2%——命中的是「沒跌」而不是「漲」，這個 regime 本身就是低波動的緩漲，hit 在這裡的資訊量很低；之後讀 up_lovol 要看 ret20 而不是 hit。
四個 regime 現在都至少有一個方向 n ≥ 20（7 格）；basis 層 7 格可讀，technical 佔 4 格（up_hivol short 0%、down_hivol long 83%、down_lovol short 58% / long 24%），仍然全部跟著 regime 走、沒有一格優於基準。

下一批 b0014 = up_hivol（seed 14）。S8 建議門檻改看 events（目前 145）。

## 7. 工作流程定義（2026-09-05 提案，待使用者確認）

### 7.1 交叉統計現況（追溯至 b0000）
b0000 / b0001 兩批都已重新走過「Resolver 解析 → 錨點 → 事後報酬」（run_id `*_sonnet_v3_kept`），
交叉表 = `basis × symbol × regime × direction`，regime 以 0050 代理大盤：trend = close > MA60，vol = 20 日報酬 std 的滾動分位 > 0.66。
結果見本節末尾的執行紀錄與 §6。**兩批 113 條主張全部落在 `up_hivol` 一個 regime**，因為兩批取樣都在 2026-06 同一段；
交叉表形狀已經有了，但四個 regime 只填了一格，這是取樣方式的問題，不是流程的問題。

### 7.2 正確順序（提案）
```
S0  資料層（每日 cron，零 LLM）
    ptt_crawler --update            → social.posts / comments（7 天追蹤視窗）
    mentions 重算（SQL）            → social.mentions（symbol × 日討論度）
    regime 表（SQL，0050 代理）     → social.regime_daily（新增，date → up/down × hivol/lovol）
S1  取樣（零 LLM）—— 決定「哪些文章值得花 LLM」
    來源 A：mentions 暴增事件（symbol, d）→ 反查當日 ±1 日提到該 symbol 的文章與推文
    來源 B：分層抽樣：四個 regime 各抽 N 篇 心得/標的（保證交叉表每格有 n）
    輸出：JSONL 批次（social_export --from-events / --stratify）
S2  T1 Haiku：閘門 + 推文分流（predict/hindsight/sentiment/none）
S3  T2 Sonnet：抽主張，輸出 symbol_raw；不採信模型自填 symbol
S4  解析與錨點（零 LLM）：Resolver → code；不在日線 / 價位偏離 / 噓卻 long → 丟
S5  匯入 social.claims（run_id = 批次 + prompt 版本）+ SQL 回填 ret_5d / ret_20d / level_hit
S6  品質（每批）：反向重建抽樣 ≥ 8 條，一致率 < 0.8 整批重跑；Haiku 第二意見只在 prompt 改版時跑一次
S7  交叉統計（零 LLM，累積所有批次）：basis × symbol × regime × direction → n / ret20 / hit，
    對照同 regime 的隨機基準；每格 n ≥ 20 才讀
S8  T3 Opus（累積 ≥ 500 條 predict 後才跑一次）：rule_text 分群命名 + 假說清單 → tw_xsec Study 規格
```
與目前做法的差異：S1 是新的（前兩批是按時間順序掃心得文，導致 regime 單一）；S0 的 regime 表要落地成表而不是每次臨時算；S7 每批自動跑、附在執行紀錄。

### 7.3 要不要寫成 skill
建議**要**，理由：S1–S7 每批都一樣、步驟間有固定的檔案與 run_id 約定，寫成 `.claude/skills/ptt-analysis/SKILL.md`
後「跑下一批」就是一條指令，模型分層（Haiku/Sonnet/Opus）與 usage 守則也固定在 skill 裡不會漂移。
不寫成 skill 的代價是每次都靠對話記憶重建流程，b0000 → b0001 之間已經出現過三處手動差異（symbol_raw、跳過 Haiku 第二意見、symbol 大小寫）。
skill 內容 = 本節 S0–S8 + 每步的指令與檔案路徑；S0 的 cron 部分不進 skill（已在 crontab）。

### 7.4 追溯重跑結果（b0000 + b0001，run_id `*_sonnet_v3_kept`，2026-09-05）
- b0000：Resolver 重解析後保留 75/80（原 72），TAIEX 56、00680L 3（新補 ETF 日線後可算報酬）、0050 1。
- b0001：保留 41/47，00631L 12、TAIEX 9、0050 5、2330 4、0055/0053 各 1。
- 有 20 日報酬的 predict：78 條，全部在 `up_hivol`。

| basis × direction（合併標的） | n | 20 日均報酬 | 命中 |
|---|---|---|---|
| technical short | 17 | +4.8% | 0% |
| technical long | 10 | +5.0% | 90% |
| chips short | 7 | +4.5% | 0% |
| other long | 6 | +3.0% | 100% |

讀法：這段（2026-06 急跌後反彈）看空的全錯、看多的全對，反映的是**這一個 regime 的走勢**而非方法本身的好壞；
要能區分「方法」與「市況」，必須有另外三個 regime 的樣本，這就是 §7.2 S1 分層取樣存在的理由。
修過的 bug：Resolver 對純 ASCII 字串做子字串比對，`TAIEX` 被 2 字簡稱 `IE` 誤中成 4971（第一次重跑 46 條全錯），已改為 ASCII 只整字比對、且不再產生純 ASCII 簡稱。

### prompt 變更紀錄
- 2026-09-06 T2 規則 4 補例：「典型該填 neutral 的：只講停利/停損價位而沒說看漲看跌、嘲諷別人操作、『等恐慌完才反彈』這類先跌後漲的條件句、純結果炫耀」。起因 b0011 反向重建 5/8。run_id 仍 v3（欄位未變），b0011 以新 prompt 重跑。
- 2026-09-06 reverse prompt 的 key 改為 `post_id#seq#claim_no`（truth 同步；同一推文多條主張時原本會互相覆蓋）。
- 2026-09-05 T2 規則 4 追加：「rule_text 必須自含方向；方向不明填 neutral 不硬猜」。起因 b0004 反向重建 4/8，四條不一致都是方向模糊的推文被硬給了 long/short（例如「就算是空頭也不會像 2022 這麼久」被抽成 short）。run_id 仍用 v3（欄位未變），b0004 以新 prompt 重跑。

### b0003 / b0004 / b0005（2026-09-05）— 第一次 regime 分層 + 事件驅動取樣，各 10 篇（心得+標的非回文）
skill `/ptt-analysis` 第一次實跑；driver `social_pipeline.py`。累積 crosstab 在 `runs/crosstab.md`。

| 批 | regime | T1 過閘門 / predict / hindsight | T2 主張（predict） | 錨點保留 | 反向重建 | token |
|---|---|---|---|---|---|---|
| b0003 | down_hivol | 6/10 · 36 · 58 | 104（43） | 67/80（價位偏離 10、不在日線 3） | 8/8 | T1 64k · T2 95k · rev 37k |
| b0004 | down_lovol | 7/10 · 51 · 50 | 125（58，重跑後） | 95/101（價位偏離 6） | 第一次 4/8 → 改 prompt 重跑 T2 → 7/8 | T1 78k · T2 111k+129k · rev 39k×3 |
| b0005 | up_lovol | 3/10 · 14 · 15 | 37（22） | 27/37（不在日線 6、價位 3、噓卻 long 1） | 7/8 | T1 75k · T2 75k · rev 37k |

事故：b0004 反向重建第一次 3/8 是因為 anchor 在 Haiku 讀樣本後又重跑（補 ETF 日線）把樣本換掉；第二次 4/8 是真的抽取品質問題（方向模糊推文被硬給方向），T2 prompt 規則 4 補「不明填 neutral」後 7/8。skill 已註明「反向重建必須在最後一次 anchor 之後」。
補進 tw_daily 的 ETF 再增 15 檔（00675L、00685L、00904、006208 等），b0004 的 23 條「不在日線」全數救回。

**五批累積（predict、有 20 日報酬、long/short）— regime × direction，n ≥ 20 才讀：**

| regime | direction | n | ret20 | hit | 同 regime 基準（做多 20 日） |
|---|---|---|---|---|---|
| up_hivol | short | 30 | +4.7% | 0% | 見 crosstab.md |
| down_lovol | long | 30 | −1.3% | 40% | 見 crosstab.md |
| up_hivol | long | 19 | +3.9% | 89% | |
| down_hivol | long | 18 | +8.9% | 83% | |
| down_lovol | short | 15 | −5.6% | 87% | |

讀法：四個 regime 都有樣本了，但 n ≥ 20 的格只有兩格；basis × regime × direction 全部 < 20。
現階段唯一能說的是「方向命中率幾乎完全由當期 regime 的走勢決定」——down_lovol 看空 87% 對、看多 40% 對；up_hivol 相反。
這正是要用 regime 拆開的理由：不拆開會把「市況」誤讀成「方法有效」。要判斷方法本身，需要同一 basis 在同一 regime 內 long/short 都有 n ≥ 20，估計還要 8–10 批。
