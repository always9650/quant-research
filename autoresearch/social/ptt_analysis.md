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

**T1 推文分流（Haiku，同 batch 內的預篩推文；v4 起五選一）**
```
對每則推文回 {"post_id","seq","claim_type": "predict_rule"|"predict_stance"|"hindsight"|"sentiment"|"none"}
predict_rule = 對未來的判斷且附可由日線／籌碼／財報欄位計算的條件（價位、均線、量、融資、外資、本益比、事件）；
predict_stance = 純方向／目標價表態，無可計算條件（「會漲」「上看三萬」「買 0050 就對了」）；
hindsight = 解釋已發生走勢；sentiment = 情緒或玩笑；none = 無關。不確定填 predict_stance，不硬升格。
只有 predict_rule 與 hindsight 進 T2。（v3 只有 predict 一類，全數進 T2。）
```

**T2 抽取（Sonnet，只餵通過的文章 + predict_rule/hindsight 推文；v4）**
```
輸出 JSONL，每行對齊 social.claims：
{post_id, seq(-1=本文), claim_no, author, is_op, claimed_at, claim_type(predict/stance/hindsight/none),
 symbol_raw(原文稱呼逐字), symbol(4碼或TAIEX或null), direction(long/short/neutral), horizon_days(整數或null),
 price_level(數字或null), basis(technical/chips/fundamental/event/news/other),
 rule_text(固定「條件 → 動作」一句；條件須可由日線／籌碼／財報欄位計算),
 condition_fields(規則所需欄位清單，如 ["MA20"] ["融資餘額","維持率"] ["本益比","EPS"]；predict 必填、stance 為 []),
 stance(推文才填：agree/disagree/add/mock)}
原文沒有條件 → claim_type=stance，不替作者補條件。horizon_days 可推斷時必填：當沖/明天 1、短線/這週 5、
波段/這個月 20、長期/存股/年底 60；完全無線索才 null。沒寫到的欄位填 null，不要猜。一則來源可多條主張（claim_no 遞增）。
```
v3 版差異：claim_type 只有 predict/hindsight/none、無 condition_fields、rule_text 只「偏向」條件→動作、horizon 幾乎全 null（S8 實測 90%）。
v3 完整 prompt 留在 `.claude/skills/ptt-analysis/prompts/*_v3.md`。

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

### b0014 – b0018（2026-09-06）— 第四輪，五批連跑（up_hivol → down_hivol → down_lovol → up_lovol → up_hivol）

取樣：逐檔解析重建 `used_posts.txt`（125 → 175 篇），五批依序抽、每抽完一批就重建排除清單，五批之間與歷史批**零重疊**（程式驗證）。皆為 `--from-events` + `--regime`，seed = 批次編號。

| 批 | regime | T1 過閘門 | T1 推文（predict / hindsight / sentiment / none） | T2 主張（predict / 有 symbol_raw） | 錨點保留 | 反向重建 | token（T1 · T2 · rev） |
|---|---|---|---|---|---|---|---|
| b0014 | up_hivol | 3/10 | 293（103 / 63 / 70 / 57） | 174（86 / 60） | 123/143（不在日線 12、價位 5、噓卻 long 1、**無時間戳 2**） | 8/8 | 84k · 145k · 38k |
| b0015 | down_hivol | 5/10 | 155（26 / 20 / 65 / 44） | 53（31 / 25） | 34/53（不在日線 14、價位 4、噓卻 long 1） | 8/8 | 75k · 75k · 38k |
| b0016 | down_lovol | **9/10** | 152（46 / 4 / 94 / 8） | 75（67 / 35） | 52/71（**價位 18**、噓卻 long 3） | 8/8 | 72k · 91k · 37k |
| b0017 | up_lovol | 3/10 | 354（58 / 68 / 228 / 0） | 141（70 / 65） | 95/104（價位 4、不在日線 5） | **7/8 = 0.88** | 98k · 117k · 37k |
| b0018 | up_hivol | 4/10 | 168（72 / 40 / 48 / 8） | 118（77 / 43） | 104/117（價位 8、不在日線 3、噓卻 long 3） | 8/8 | 85k · 112k · 38k |

- **pipeline 小修**（NetGetStocks 另外 commit）：b0014 有兩則推文爬蟲沒抓到 `commented_at`（input 本身就是 null，非 T2 之過），anchor 在查日線時 `claimed_at[:10]` 崩掉。加 `no_claimed_at` 丟棄理由，**不用 posted_at 補時間**（推文可能晚文章數日，補了會讓 20 日錨點失真）。
- b0015 不在日線 14 條 = 00646 / 00757 / 00662 / 00924 / 4205（ETF、櫃買），與前幾批同一批標的；b0016 價位偏離 18 條全是極端喊價（台積電 600 / 1500 / 1600、台塑 10 / 500 / 3000、群創 80、京元電 2000），±30% 正確擋掉，不放寬。
- 未解析全是美股 / 加密 / 泛稱（TSMX、USO、VTI、那指、費半、比特幣、可樂、台灣 ×3、科技股）與已下市（勝華），沒有反覆出現的台股稱呼，**本輪未加 MANUAL_NICKS**。
- b0016 閘門 9/10 偏高（其他批 3–6），Haiku 對「有進出價位」的文章判 has_method 較寬；T2 抽出的本文主張仍走同一套錨點，不另處理，只記錄。
- b0017 T1 subagent 口報統計錯（報 794 則），檔案本身 354 則零缺漏；紀錄一律以檔案重算為準。
- b0017 反向唯一不一致：「買00713沒用根本不會漲」抽取 short、反推 long，rule_text 寫法讀不出方向；0.88 過門檻不重跑。
- 標的集中：b0014 2027 16 / 2317 16 / 2891 13；b0015 2317 17；b0016 2330 21；b0017 TAIEX 29 / 2330 13（其中一篇台指期空文貢獻 up_lovol short 9 個事件）；b0018 2609 25 / 2408 16。

**十八批去重後累積（predict）**：953 條，long/short 且有 20 日報酬 628，**獨立事件 192、文章 149**（有 long/short 主張的 115）。

**crosstab 新變化（13 → 18 批）**

regime × direction 八格 **n 全部 ≥ 20**（up_lovol short 11 → 35 首次可讀），但以 events 計只有六格 ≥ 20：

| regime | direction | n | events（13 批 →） | ret20 | hit | 基準 pct_up |
|---|---|---|---|---|---|---|
| up_hivol | long | 189 | 55 → 74 | +9.4% | 71%（↓ 自 82%） | 45% |
| up_hivol | short | 78 | 24 → 33 | +4.4% | 19%（↑ 自 3%） | 做空 55% |
| down_lovol | long | 94 | 29 → 37 | −1.6% | 39% | 37% |
| down_lovol | short | 86 | 20 → 27 | −0.1% | 44%（↓ 自 50%） | 做空 63% |
| up_lovol | long | 60 | 18 → 22 | +1.7% | 87% | 43% |
| up_lovol | short | 35 | 9 → 17 ⚠ | +1.8% | 17% | 做空 57% |
| down_hivol | long | 54 | 20 → 26 | +8.8% | 81% | 59% |
| down_hivol | short | 32 | 7 → 9 ⚠ | +12.9% | 0% | 做空 41% |

讀法不變：命中率仍完全由 regime 走勢決定——hivol 兩格 long 高於基準、short 幾乎全錯；down_lovol 兩個方向都不優於基準；up_lovol 看 ret20（+1.7%）不看 hit。up_hivol long 加了 19 個事件後 hit 從 82% 降到 71%、ret20 從 10.8% 降到 9.4%，b0006 那一波（2026-06 急跌反彈）的權重正在被稀釋，方向未變。

basis 層可讀格 7 → 10。technical 現在六格可讀（events 7–22）：up_hivol long 76%（22 事件，新）/ short 24%；down_hivol long 86% / short 0%（新）；down_lovol long 39% / short 48%。新增的 technical/up_hivol/long 76% 看起來高於基準 45%，但同 regime 全體 long 就是 71%，差 5 個百分點、22 個事件，不能算優於 regime；fundamental/up_hivol/long（n 21、15 事件）76% 同理。**technical 六格、fundamental 一格，仍無一格優於所在 regime 的整體格。**
symbol 層唯一可讀格 other/0050/up_hivol/long：n 29、9 事件，hit 從 67% 掉到 48%、ret20 −0.3%——0050 在 up_hivol 被喊多的那幾天之後 20 日是平的。

### 任務二：還需要幾批（2026-09-06，以 events 為單位估算）

**現況（18 批去重）**：predict 953、long/short 且有 ret_20d 628、獨立事件 192、文章 149。每批新增事件（事件歸屬首次出現的批）：4, 13, 10, 14, 4, 32, 4, 11, 9, 15, 8, 14, 7, 13, 6, 10, 10, 8 → 全期平均 10.7、最近五批 9.4、中位數 10。

**各 regime 每批產出（該 regime 批次的事件 / 批數，含批間少量重複、約高估 10%）**

| regime | 已跑批 | long 事件/批 | short 事件/批 |
|---|---|---|---|
| up_hivol | 6 | 12.8 | 5.3 |
| down_hivol | 4 | 6.8 | **2.3**（11 raw → 9 去重） |
| down_lovol | 4 | 10.3 | 7.5 |
| up_lovol | 4 | 6.0 | 4.3（扣掉 b0017 那篇台指期空文只剩 2.7） |

**(a) 八格 events ≥ 20**：缺 down_hivol short（9，缺 11）、up_lovol short（17，缺 3）。down_hivol short 以 2.3/批 要 **5 批 down_hivol**；up_lovol short 1 批。若維持四 regime 輪替，5 批 down_hivol = **20 批**；只補缺口則 **6 批**。

**(b) 三個 basis 在同一 regime 內 long / short 都 ≥ 20 事件**（目前零個）：

| basis / regime | long | short | 缺口 → 需該 regime 批數 |
|---|---|---|---|
| technical / down_lovol | 19 | 16 | +1 / +4 → **1 批** |
| technical / up_hivol | 22 | 15 | +5 → **2 批**（short 2.5/批） |
| other / up_hivol | 40 | 13 | +7 → **3–4 批**（short 2.2/批） |
| technical / down_hivol | 14 | 7 | +6 / +13 → 7–8 批（不可行） |
| fundamental / up_hivol | 15 | 8 | +12 → 9 批（不可行） |

最快三格 = technical/down_lovol + technical/up_hivol + other/up_hivol → 4 批 up_hivol + 1 批 down_lovol，只補缺口 **5 批**；輪替要等 4 輪 = **16 批**。

**(c) 總事件 ≥ 300**（S8 門檻，取代 predict ≥ 500）：缺 108，以 9.4–10.7/批 → **10–12 批**，取樣策略無關。

**合併**：按缺口配置 down_hivol 5 + up_hivol 4 + down_lovol 1 + up_lovol 2 = **12 批**，同時滿足 (a)(b)(c)（12 批 × ~10 事件 ≈ +115）；維持嚴格輪替則 (c) 12 批、(b) 16 批、(a) 20 批。

**靠現行輪替補不起來的格子**：
1. **down_hivol short**（9 事件）——結構性：崩跌 regime 裡 PTT 發文是「抄底 / 停損哭訴」，看空推文本來就少（long 26 vs short 9），輪替下每 4 批才 1 批 down_hivol、整體每批只多 0.6 個事件。technical/down_hivol/short（7）同病。
2. **fundamental 所有 short 格**（up_hivol 8、down_lovol 4、down_hivol 3）——基本面推文幾乎只看多，不論 regime；這不是取樣能補的，basis 三格目標裡直接排除 fundamental。
3. up_lovol short 已從 9 → 17，但 9 個來自 b0017 一篇台指期空文，單篇集中；再 1 批就過 20，但要看是否又靠單篇。

**事件池已見底（本輪新量測，帶 `--exclude-posts` 後）**：

| regime | `--from-events` 剩餘篇數 | 純 regime 剩餘篇數（≥10 則預篩推文者） | 標題含空方關鍵字 |
|---|---|---|---|
| up_hivol | 23 | 1,227（772） | 167 |
| down_hivol | **9** | 584（346） | 74 |
| down_lovol | 18 | 302（160） | 44 |
| up_lovol | 19 | 773（442） | 81 |

`--from-events` 四個 regime 合計只剩 69 篇（≈ 7 批），down_hivol 已不足一批，下一批 down_hivol 就得依 skill 規則退回純 regime 分層（`--regime` + `--exclude-posts`，不帶 `--from-events`）。純 regime 池充足（2,886 篇），但每篇的討論度較低，事件產出率可能低於上表。

**取樣策略建議**：
- **改輪替為缺口加權**：下 12 批的 regime 配置 down_hivol 5 / up_hivol 4 / down_lovol 1 / up_lovol 2，順序交錯（例如 dh, uh, dh, ul, uh, dh, dl, uh, dh, ul, uh, dh），避免同一波行情連續進來。
- **direction 缺口不能直接抽**（direction 是 T2 產出），可用標題關鍵字當代理：在 `social_export` 加選用 `--title-regex`（空|跌|崩|停損|放空|反1|00632R|00664R|00673R），down_hivol 批 10 篇中 5 篇從關鍵字子集抽、5 篇隨機。純 regime 池裡 down_hivol 有 74 篇符合。代價是樣本偏向「看空發文者」子群，crosstab 讀數要註明取樣模式；建議只對 down_hivol 用。
- **`--from-events` 改以 symbol 缺口反查**：現階段不建議。symbol 層只有一格可讀（0050），問題是事件太分散、不是某些 symbol 缺；反查會讓 symbol 更集中而非補 direction 缺口。等總事件 ≥ 300 後再看 symbol 層要不要補。
- **S8 時點**：events 192 → 300 還要 10–12 批；在那之前不啟動 Opus 聚合。若要提前，只做 rule_text 分群、不排假說。

**假設**：每批事件產出沿用最近五批（9.4）到全期（10.7）；各 regime 方向產出率沿用已跑批次（down_hivol 只 4 批、變異大）；純 regime 取樣的產出率假設與事件取樣相同（偏樂觀，實際可能低 20–30%，估算批數應視為下限）；events 定義維持 distinct (symbol, 主張日)。

下一批 b0019 = down_hivol（seed 19），預期 `--from-events` 不足 10 篇、退回純 regime，並註明。

### b0019 – b0028（2026-09-06）— 第五輪，十批連跑，**首次缺口加權排程**（down_hivol 4 / up_hivol 3 / up_lovol 2 / down_lovol 1）

使用者同意上一節的建議後執行。排序交錯：dh, uh, dh, ul, uh, dh, dl, uh, dh, ul。seed = 批次編號。

**取樣模式**（`runs/<b>/sampling.txt` 逐批記錄）：
- `social_export` 新增 `--title-regex` / `--title-share`（NetGetStocks commit）：N 篇中 round(N × share) 篇從標題命中子集抽、其餘從非命中抽；命中不足以非命中補滿。四批 down_hivol 全部用 `空|跌|崩|停損|放空|反1|00632R|00664R|00673R`、share 0.5（每批 5 命中 + 5 隨機）。
- `--from-events` 池如預估見底：四批 down_hivol 都只剩 9 篇 → 退回純 regime；b0026（第三批 up_hivol）剩 3 篇、b0028（第二批 up_lovol）剩 9 篇也退回純 regime。b0020 / b0022 / b0023 / b0025 仍為 from-events。十批與歷史批零重疊（程式驗證，used_posts 175 → 275）。

| 批 | regime | 模式 | T1 閘門 | T1 推文（pred / hind / sent / none） | T2 主張（predict / symbol_raw） | 錨點保留 | 反向 | token（T1 · T2 · rev） |
|---|---|---|---|---|---|---|---|---|
| b0019 | down_hivol | pure+regex | 4/10 | 272（43 / 27 / 177 / 25） | 73（47 / 36） | 55/73（不在日線 9、價位 8、噓卻 long 2） | 8/8 | 85k · 104k · 37k |
| b0020 | up_hivol | from-events | 5/10 | 370（46 / 43 / 261 / 20） | 103（56 / 78） | 96/98（不在日線 1、價位 1） | 8/8 | 86k · 115k · 37k |
| b0021 | down_hivol | pure+regex | 5/10 | 235（49 / 20 / 165 / 1） | 90（63 / 43） | 74/84（不在日線 6、噓卻 long 4） | 8/8 | 86k · 105k · 36k |
| b0022 | up_lovol | from-events | 3/10 | 266（49 / 35 / 65 / 117） | 90（28 / 32） | 25/51（**不在日線 22**、價位 3、噓卻 long 1） | 8/8 | 83k · 108k · 37k |
| b0023 | up_hivol | from-events | 4/10 | 258（94 / 59 / 85 / 20） | 162（74 / 68） | 108/120（價位 7、不在日線 5） | 8/8 | 85k · 143k · 40k |
| b0024 | down_hivol | pure+regex | 3/10 | 145（18 / 40 / 87 / 0） | 65（25 / 28） | 60/65（不在日線 3、價位 1、噓卻 long 1） | 8/8 | 77k · 92k · 46k |
| b0025 | down_lovol | from-events | 7/10 | 197（26 / 41 / 126 / 4） | 74（33 / 17） | 63/70（價位 7） | **6/8 → T2 重跑 → 8/8** | 83k · 103k+94k · 41k+39k |
| b0026 | up_hivol | pure | 7/10 | 124（35 / 20 / 48 / 21） | 65（44 / 18） | 58/65（不在日線 5、價位 2） | 8/8 | 82k+74k（T1 重跑） · 100k · 37k |
| b0027 | down_hivol | pure+regex | 4/10 | 290（49 / 8 / 48 / 185） | 61（50 / 16） | 55/60（不在日線 3、價位 2） | 8/8 | 97k · 98k · 36k |
| b0028 | up_lovol | pure | 7/10 | 154（13 / 12 / 63 / 66） | 40（22 / 29） | 36/40（價位 2、不在日線 2） | 8/8 | 96k · 77k · 37k |

十批 subagent 合計約 2.5M token（T1 0.93M、T2 1.14M、rev 0.42M）。

- **重跑兩次**：b0026 T1 漏 2 則推文（prep-t2 WARN）→ T1 重跑補齊（重跑 prompt 要求自行核對筆數）；b0025 反向 6/8（「早盤摸到停損點了QQ」抽 long / 反推 short、「抓500點就好，23000不太可能」抽 short / 反推 long）→ T2 重跑後 8/8。重跑時在 T2 規則 4 的 neutral 例子加了「『摸到停損點了』這類只描述自己部位狀態的推文」，prompts/t2.md 同步；仍算 v3（例子補充，非規則變更）。
- **MANUAL_NICKS 加 00713**（713 / 元大高息低波 / 高息低波）：b0020、b0024 都出現「713」未解析，加完 `--build` 後重跑兩批 anchor。其他未解析全為美股（TSM、SOXL、S&P500、VTI、NVDL）、外匯、泛稱（特別股、營造股、航空股、台灣晶片）與已下市。
- b0022 不在日線 22 條 = 00757（15）+ 00887（5），都是 tw_daily 沒有的 ETF。價位偏離仍全是極端喊價，不放寬。
- T1 閘門 7/10 出現三次（b0025 / b0026 / b0028），比前幾輪（3–5）高；純 regime 取樣的文章多為個股標的文、帶進出價位，Haiku 判 has_method 較寬。只記錄不處理。
- 標的集中：b0020 2330 22 / 00631L 18 / 0050 14；b0023 TAIEX 40；b0025 TAIEX 23 / 2330 10 / 4763 10；b0026 1786 13（一篇科妍文）。

**二十八批去重後累積（predict）**：1,328 條，long/short 且有 20 日報酬 808，**獨立事件 280、文章 235**（有 long/short 主張 173）。每批新增事件（b0019–b0028）：9, 12, 8, 4, 15, 7, 9, 8, 8, 8，平均 8.8（純 regime 批平均 8.2、from-events 批 10.0；b0022 只有 4）。

**title-regex 效果（down_hivol short 事件，含批間重複）**：加權前四批 3 / 0 / 6 / 2 = 11（2.75/批）；本輪四批 6 / 1 / 6 / 3 = 16（4.0/批）。b0019、b0024 兩批 short 事件都多於 long，是第一次出現這種批次。去重後 down_hivol short 從 9 → **25**，跨過 20。代價：這四批 T2 predict 佔比與前幾批相近，未見明顯的「純看空者」偏差，但 b0027 none 185/290 偏高（推文多為閒聊）。

**crosstab 新變化（18 → 28 批）**

regime × direction：events **七格 ≥ 20**（只剩 up_lovol short 19）。

| regime | direction | n | events（18 批 →） | ret20 | hit | 基準 pct_up |
|---|---|---|---|---|---|---|
| up_hivol | long | 257 | 74 → 102 | +6.3%（↓ 9.4） | 67%（↓ 71） | 45% |
| up_hivol | short | 98 | 33 → 45 | +4.9% | 19% | 做空 55% |
| down_hivol | long | 75 | 26 → 44 | +9.1% | 84% | 59% |
| down_hivol | short | 62 | 9 → **25** | +10.6% | **8%** | 做空 41% |
| down_lovol | long | 105 | 37 → 44 | −2.0% | 39% | 37% |
| down_lovol | short | 95 | 27 → 31 | −0.3% | 43% | 做空 63% |
| up_lovol | long | 79 | 22 → 36 | +1.5% | 78% | 43% |
| up_lovol | short | 37 | 17 → 19 ⚠ | +1.9% | 19% | 做空 57% |

讀法：**down_hivol short 第一次可讀，25 個事件命中 8%、20 日均報酬 +10.6%**——崩跌 regime 裡看空的推文幾乎全錯，因為取樣日之後 20 日平均是反彈（基準 pct_up 59%）；這與 down_hivol long 84% 是同一件事的兩面，仍是 regime 走勢主導。up_hivol long 持續被稀釋（82 → 71 → 67%，ret20 10.8 → 9.4 → 6.3%），b0006 那波的權重已降到約四分之一，趨勢是往基準靠。down_lovol 兩向、up_lovol short 都不優於基準；up_lovol long 看 ret20 +1.5%（不看 hit）。

basis 層可讀格 10 → 11。technical 六格：up_hivol long 76%（30 事件；regime 格 67%，高 9 個百分點，是目前唯一連續兩輪高於所在 regime 格的 basis 格，但 30 個事件不足以下結論）/ short 27%；down_hivol long 84% / short 0%（13 事件）；down_lovol long 35% / short 48%。fundamental 兩格（up_hivol long 66%、down_lovol long 33%）都貼著 regime 格。**None**（T2 未填 basis）up_hivol long 32 事件 71%，與 regime 格相同。
結論不變：除 technical/up_hivol/long 待觀察外，無 basis 格優於所在 regime 格。

### 任務二更新：還需要幾批（28 批後，2026-09-06）

| 目標 | 現況 | 缺口 | 需要 |
|---|---|---|---|
| (a) 八格 events ≥ 20 | 7/8，up_lovol short 19 | +1 | 1 批 up_lovol |
| (b) 三個 basis 同 regime 雙向 ≥ 20 | 0/3；technical/up_hivol 30 / **19**、technical/down_lovol 22 / **19**、other/up_hivol 42 / 13、technical/down_hivol 17 / 13 | 前兩對各 +1；第三對 +7（other/up_hivol short 2.2/批 → 3 批 up_hivol）或 +3 / +7（technical/down_hivol，regex 批 short 約 3/批 → 2–3 批 down_hivol） | 1 up_hivol + 1 down_lovol 拿到兩對；第三對再 2–3 批 |
| (c) 總事件 ≥ 300 | 280 | +20 | 2–3 批（8.8/批） |

**建議下五批**：up_hivol（seed 29）、down_lovol（30）、up_lovol（31）、down_hivol + title-regex（32）、down_hivol + title-regex（33）。預期五批後 events ≈ 325、八格全 ≥ 20、basis 對 ≥ 3（technical × up_hivol / down_lovol / down_hivol）。屆時 S8 門檻達成，可由使用者指定啟動 Opus 聚合。
取樣：from-events 池已不可用（各 regime 剩 3–9 篇），一律純 regime + `--exclude-posts`；down_hivol 沿用 regex share 0.5，其他 regime 不加 regex（避免把偏差擴散到不需要的格子）。

### b0029 – b0038（2026-09-06）— 第六輪，十批連跑，缺口加權排程（第二次）+ 五批後改配

使用者指定排程：b0029 up_hivol、b0030 down_lovol、b0031 up_lovol、b0032 down_hivol、b0033 down_hivol、b0034 up_hivol、b0035 up_lovol、b0036 down_lovol、b0037 up_hivol、b0038 down_hivol；前五批跑完先看 crosstab，已補滿的格子可把後五批改配。seed = 批次編號。

**取樣模式**（`runs/<b>/sampling.txt` 逐批記錄）：`--from-events` 池已耗盡，十批一律純 regime + `--exclude-posts`（S1 每抽完一批就逐檔解析重建 used_posts，275 → 365，程式驗證十批與歷史批零重疊、彼此零重疊）。down_hivol 批加 `--title-regex '空|跌|崩|停損|放空|反1|00632R|00664R|00673R' --title-share 0.5`（每批 5 命中 + 5 隨機；命中池 49 → 29 篇，還夠再抽約 5 批），其他 regime 不加。

**五批後改配**：33 批時八格已全 ≥ 20（up_lovol short 19 → 26）、總事件 328 ≥ 300、basis 對 2/3（technical/up_hivol 36 / 22、technical/down_lovol 23 / 21），唯一缺口是 technical/down_hivol short 17（需 +3）。故 **b0034、b0037 由 up_hivol 改為 down_hivol（+regex）**，b0035 up_lovol、b0036 down_lovol、b0038 down_hivol 維持。理由：up_hivol 已是最飽和的 regime（117 / 51 事件），原本兩批 up_hivol 是為 technical/up_hivol 對與 other/up_hivol short（14）而排，前者已達成、後者兩批補不到 20；改配三批 down_hivol 給 technical/down_hivol short 留餘裕（regex 批 technical short 事件 4 / 0 / 5 / 4 / 5 ＝ b0032 / b0033 / b0034 / b0037 / b0038）。

| 批 | regime | 模式 | T1 閘門 | T1 推文（pred / hind / sent / none） | T2 主張（predict / symbol_raw） | 錨點保留 | 反向 | token（T1 · T2 · rev） |
|---|---|---|---|---|---|---|---|---|
| b0029 | up_hivol | pure | 2/10 | 199（73 / 22 / 41 / 63） | 105（80 / 104） | 83/104（價位 14、不在日線 5、噓卻 long 2） | 8/8 | 80k · 86k · 37k |
| b0030 | down_lovol | pure | 4/10 | 268（58 / 110 / 57 / 43） | 174（64 / 53） | 152/174（價位 15、不在日線 6、噓卻 long 2） | 8/8 | 78k · 120k · 40k |
| b0031 | up_lovol | pure | 7/10 | 145（40 / 32 / 62 / 11） | 87（53 / 36） | 81/87（不在日線 4、價位 2） | 8/8 | 72k · 103k · 37k |
| b0032 | down_hivol | pure+regex | 2/10 | 156（37 / 16 / 37 / 66） | 58（40 / 14） | 41/57（價位 15、噓卻 long 1；另 1 條 no_claimed_at） | 8/8 | 84k · 88k · 37k |
| b0033 | down_hivol | pure+regex | 6/10 | 145（11 / 14 / 104 / 16） | 33（19 / 15） | 26/33（不在日線 4、價位 3） | 8/8 | 74k · 71k · 37k |
| b0034 | **down_hivol**（改配） | pure+regex | 4/10 | 246（98 / 6 / 122 / 20） | 118（111 / 91） | 114/117（價位 3） | 8/8 | 82k · 116k · 37k |
| b0035 | up_lovol | pure | 5/10 | 141（18 / 32 / 79 / 12） | 62（29 / 35） | 50/57（價位 7） | 8/8 | 89k · 102k · 37k |
| b0036 | down_lovol | pure | 6/10 | 141（28 / 42 / 60 / 11） | 77（36 / 60） | 64/75（**不在日線 11**） | 8/8 | 79k · 95k · 38k |
| b0037 | **down_hivol**（改配） | pure+regex | 6/10 | 190（27 / 10 / 53 / 100） | 59（44 / 55） | 47/58（不在日線 5、價位 5、噓卻 long 1） | 7/8 | 77k · 92k · 37k |
| b0038 | down_hivol | pure+regex | 5/10 | 246（33 / 28 / 171 / 14） | 69（39 / 30）→ 重跑 72（40 / 28） | 66/68 → 重跑 62/65（價位 2、不在日線 1） | **6/8 → T2 重跑 → 8/8** | 77k · 92k+96k · 37k+38k |

十批 subagent 合計約 2.27M token（T1 0.79M、T2 1.06M、rev 0.41M）。T1 統計全部從 t1.json 重算，十批推文覆蓋皆完整（prompt 加了「自行核對筆數」一句後無 WARN，T1 零重跑）。

- **重跑一次**：b0038 反向 6/8——「保重.估您1口虧200點,4口虧8百點」與「明天一堆分析師要帶人進場了吧」都被抽成 long（自述部位虧損 / 嘲諷分析師，該填 neutral）→ T2 重跑（prompt 不變、run_id 不變，舊檔留 `t2_v1_rev075.jsonl` / `reverse_pred_v1.json`）後 8/8，predict 39 → 40、neutral 5 → 7。b0037 7/8 的不一致是「女人才買0050 男人都買正二」（嘲諷句），過門檻不重跑。
- **MANUAL_NICKS 未新增**：未解析稱呼全為海外或泛稱——b0029 GGR（Gogoro 美股）4 / 恆生 3 / 債；b0030 TSLL 系列 / NVDL / TSDD / 美债 / 台币 / OpenAI；b0031 Coinbase / 美金；b0033 比特幣 / 黃金 / 美國科技 7 巨頭；b0034 **美债 13** / tlt 3 / 30 年美债 2；b0035 四寶；b0036 sc、bp；b0037 油品（飼料）股 / ABF；b0038 日圓 / 中小型。b0034 是一篇美債文（1301 台塑 + 美債討論），13 條美債主張全部丟棄。
- 不在日線：b0036 11 條 = 6409 旭隼（5）+ 6945 圓祥生技（4，新上市）+ 輝達；其餘零星。價位偏離仍全是極端喊價，不放寬。
- T1 閘門：純 regime 批仍偏高（7/10 一次、6/10 三次），b0029 / b0032 只有 2/10。b0037 none 100/190、b0038 sent 171/246 偏高（推文多為閒聊、嘲諷）。只記錄不處理。
- 標的集中：b0029 TAIEX 22 / 3481 15 / 2881 11；b0030 2317 27 / 2330 13 / 3312 11；b0034 TAIEX 45 / 1301 14；b0035 9908 18（一篇大台北文）；b0036 TAIEX 40；b0038 TAIEX 29 / 00919 10。down_hivol 三批改配後 TAIEX 佔比高（大盤空方文），與 regex 命中「空|跌|崩」的標題型態一致。
- 方向分布（predict 去 neutral 後 long / short）：regex 批 b0032 10 / 16、b0034 29 / 51、b0036（down_lovol，無 regex）13 / 20、b0038 11 / 22；非 regex 批 b0029 44 / 12、b0037 28 / 7。regex 對 short 佔比的拉抬持續有效；b0037 雖為 regex 批但 long 多於 short（抽到的空方標題文推文多在反駁）。

**三十八批去重後累積（predict）**：1,777 條，long/short 且有 20 日報酬 1,041，**獨立事件 375、文章 294**（有 long/short 主張 237）。每批新增事件（b0029–b0038）：17, 7, 13, 6, 5, 5, 10, 6, 17, 9，平均 9.5（十批 +95；b0029 與 b0037 各 17 是本輪兩個高點，b0037 是 2330 / 0050 / 食品股散開的批）。

**crosstab 新變化（28 → 38 批）**

regime × direction：events **八格全部 ≥ 20**（最小 up_lovol short 30）。

| regime | direction | n | events（28 批 →） | ret20（28 批 →） | hit（28 批 →） | 基準 pct_up |
|---|---|---|---|---|---|---|
| up_hivol | long | 285 | 102 → 117 | +6.3% → +6.1% | 67% → 65% | 45% |
| up_hivol | short | 107 | 45 → 51 | +4.9% → +3.6% | 19% → 24% | 做空 55% |
| down_hivol | long | 127 | 44 → **71** | +9.1% → +6.4% | 84% → 75% | 59% |
| down_hivol | short | 122 | 25 → **52** | +10.6% → +5.1% | 8% → 21% | 做空 41% |
| down_lovol | long | 123 | 44 → 51 | −2.0% → −3.3% | 39% → 39% | 37% |
| down_lovol | short | 111 | 31 → 41 | −0.3% → −1.0% | 43% → 44% | 做空 63% |
| up_lovol | long | 110 | 36 → 53 | +1.5% → +1.9% | 78% → 75% | 43% |
| up_lovol | short | 56 | 19 → 30 | +1.9% → +1.8% | 19% → 18% | 做空 57% |

讀法不變：**命中率仍由 regime 走勢主導**。down_hivol 兩向在事件數翻倍後同步往基準靠（long 84 → 75%、short 8 → 21%，ret20 +10.6 → +5.1%）——新增的五批 down_hivol 取到不同日期（2024-09、2025-04、2026-07/08），b0006 那波反彈的權重被稀釋，但 long 仍 75% 對基準 59%、short 21% 對做空基準 41%，方向與前幾輪相同，是「崩跌 regime 後 20 日平均反彈」的兩面。up_hivol long 持續稀釋（82 → 71 → 67 → 65%）。down_lovol 兩向、up_lovol short 都不優於基準；up_lovol long ret20 +1.9%（仍看 ret20 不看 hit）。

basis 層可讀格 11 → 17。technical 六格全部可讀：up_hivol long **73%（36 事件；regime 格 65%，+8）** / short 30%（22；regime 24%）；down_hivol long 77%（25；regime 75%）/ short 10%（29；regime 21%）；down_lovol long 39%（24；regime 39%）/ short 48%（24；regime 44%）。**technical/up_hivol/long 連續三輪高於所在 regime 格（76 → 76 → 73% 對 71 → 67 → 65%），差距穩定在 8–9 個百分點，但 36 個事件仍不足以下結論，留給 S8 聚合**。technical/down_hivol/short 10% 比 regime 格 21% 更差（技術面看空崩跌 regime 錯得更徹底，與「規則式停損/放空在反彈時被打臉」一致）。新可讀的 fundamental/down_hivol long 77%（28）、other/up_lovol long 86%（25）、technical/up_lovol long 59%（22，低於 regime 75%）、fundamental/up_lovol long 71%（17 事件但 n 21）、other/down_hivol long 85%（19 事件）都貼著或略高於所在 regime 格。
結論：除 technical/up_hivol/long 待 S8 外，無 basis 格穩定優於所在 regime 格；technical/down_hivol/short 是唯一穩定**低於** regime 格的 basis 格。

### 任務二更新：S8 門檻達成（38 批後，2026-09-06）

以 crosstab base SQL（`social.claims JOIN social.regime_daily`、`claim_type='predict'`、`ret_20d` 非空、direction ∈ {long, short}、同篇只計最早 run_id）重算：

| 量 | 28 批 | 33 批 | **38 批** |
|---|---|---|---|
| predict 去重總數 | 1,328 | 1,540 | **1,777** |
| long/short 且有 ret_20d | 808 | 920 | **1,041** |
| 獨立事件 count(DISTINCT (symbol, 主張日)) | 280 | 328 | **375** |
| 文章數（有 long/short + ret20 的 predict） | 173 | 204 | **237** |
| 文章數（所有去重 predict） | 235 | 254 | **294** |

| 目標 | 現況 | 達成 |
|---|---|---|
| (a) 八格 events ≥ 20 | 8/8，最小 up_lovol short 30 | ✅ |
| (b) 至少三個 basis 在同一 regime 內 long / short 都 ≥ 20 | 3/3：technical/down_hivol 25 / 29、technical/down_lovol 24 / 24、technical/up_hivol 36 / 22（第四對候選 other/up_hivol 47 / 14、technical/up_lovol 22 / 11） | ✅ |
| (c) 總事件 ≥ 300 | 375 | ✅ |

**S8 門檻達成**。三個目標都在 38 批完成，本輪到此停止；S8 Opus 聚合等使用者另行指定，不自行啟動。
若之後要加第四個 basis 對，最近的是 other/up_hivol short（14，約 2/批 → 3 批 up_hivol）；down_hivol regex 命中池剩 29 篇，最多再抽約 5 批。

### b0039 – b0043（2026-09-06）— 第七輪，五批連跑（S8 門檻達成後，使用者指示「進行下五批」，regime 由助手依缺口加權排）

排程理由（記在各批 `sampling.txt`）：S8 三目標已達成，最近的下一個目標是第四個 basis 對，候選 other/up_hivol short 14（估 2/批）→ up_hivol 三批（b0039 / b0041 / b0043）；另兩批補最薄的 short 格 up_lovol（30）→ b0040、down_lovol（41）→ b0042。無 down_hivol 批，故本輪不用 title-regex。seed = 批次編號，純 regime + `--exclude-posts`（used_posts 365 → 415，程式驗證零重疊）。

| 批 | regime | T1 閘門 | T1 推文（pred / hind / sent / none） | T2 主張（predict / symbol_raw） | 錨點保留 | 反向 | token（T1 · T2 · rev） |
|---|---|---|---|---|---|---|---|
| b0039 | up_hivol | 6/10 | 279（142 / 59 / 67 / 11） | 207（124 / 100） | 159/170（價位 6、噓卻 long 4、不在日線 1） | 8/8 | 89k · 128k · 37k |
| b0040 | up_lovol | 5/10 | 193（53 / 34 / 10 / 96） | 97（62 / 28）→ 重跑 99（60 / 29） | 84/91 → 重跑 83/89（價位 6） | **6/8 → T2 重跑 → 7/8** | 86k · 109k+111k · 38k+37k |
| b0041 | up_hivol | 4/10 | 208（65 / 54 / 27 / 62） | 123（64 / 31） | 107/121（價位 8、不在日線 4、噓卻 long 2） | 8/8 | 99k · 103k · 38k |
| b0042 | down_lovol | 3/10 | 208（35 / 77 / 86 / 10） | 125（44 / 68） | 83/125（**不在日線 41**、噓卻 long 1） | 7/8 | 81k · 100k · 38k |
| b0043 | up_hivol | 5/10 | 197（32 / 62 / 93 / 10） | 103（41 / 19） | 71/103（**不在日線 29**、價位 2、噓卻 long 1） | 8/8 | 89k · 100k · 39k |

五批 subagent 合計約 1.36M token（T1 0.44M、T2 0.65M、rev 0.26M）。T1 五批覆蓋完整、零重跑。

- **重跑一次**：b0040 反向 6/8——「大象要回800囉」（方向語意模糊）與「看到停損價蠻有道理的，不過以本短線仔的操作一定…」（評論別人停損價，該 neutral）都被抽成 short → T2 重跑（prompt、run_id 不變，舊檔留 `t2_v1_rev075.jsonl` / `reverse_pred_v1.json`）後 7/8，neutral 23 → 20 但兩則問題推文改判；剩下的不一致是「華邦107.5以前多單要停利.空單建議先觀望」（多空都提，抽 short / 反推 long）。b0042 7/8 的不一致是「阿北進去前明明說台股會回到8000」（嘲諷句）。兩批都過 0.8 門檻。
- **MANUAL_NICKS 未新增**：b0039 泰達電 2（泰國台達電）/ 鹿港 2（玩笑）/ 7866.TW 丹立（興櫃）；b0040 記憶體 2 / 美光 / mu；b0041 美元 2 / 匯率 / 三傻 / 009815 / 那斯達克 / 四寶；b0042 TSLL 3 / 981A 2 / 915 / 原型；b0043 ADBE 3 / GOOGL / GGLL / 卡夫亨氏。「981A」「915」「009815」是 ETF 去零寫法，本輪各只出現一次，未跨批反覆，不加。
- **不在日線偏高兩批**：b0042 41 條 = TSLA 25（一篇特斯拉文，T1 判 has_method=true 但整篇是美股）+ 00965 5 + 00830 2 + 00909 / 00858；b0043 29 條 = 3054 立萬利 20（興櫃）+ 2616 山隆 5 + 00970B 3 + 7779 鍇睿。這兩批各只留下 4 個事件（見下）。
- T1 閘門 3–6/10；b0040 none 96/193（推文多為閒聊）。
- 標的集中：b0039 2308 44（一篇台達電文）/ TAIEX 20 / 00685L 14 / 6664 11；b0040 2344 36 / 2481 16；b0041 TAIEX 53 / 2330 16；b0042 6139 11；b0043 5871 12 / 3032 8。
- 方向分布（predict 去 neutral 後 long / short）：b0039 75 / 31、b0040 23 / 17、b0041 44 / 9、b0042 40 / 3、b0043 30 / 8。無 regex 的批 long 佔壓倒多數，up_hivol 三批 short 事件合計只 17（b0039 12、b0041 5、b0043 0）。

**四十三批去重後累積（predict）**：2,051 條，long/short 且有 20 日報酬 1,215，**獨立事件 428、文章 332**（有 long/short 主張 266）。每批新增事件：b0039 **22**（本研究單批最高，台達電文推文散開到 2308 / 00685L / 6664 / 9938 多個標的與日期）、b0040 12、b0041 11、b0042 4、b0043 4，平均 10.6。

**crosstab 新變化（38 → 43 批）**

| regime | direction | n | events（38 批 →） | ret20（38 批 →） | hit（38 批 →） | 基準 pct_up |
|---|---|---|---|---|---|---|
| up_hivol | long | 384 | 117 → 150 | +6.1% → +5.4% | 65% → 65% | 45% |
| up_hivol | short | 144 | 51 → 71 | +3.6% → +3.5% | 24% → 27% | 做空 55% |
| down_hivol | long | 127 | 71 | +6.4% | 75% | 59% |
| down_hivol | short | 122 | 52 | +5.1% | 21% | 做空 41% |
| down_lovol | long | 130 | 51 → 55 | −3.3% → −3.6% | 39% → 38% | 37% |
| down_lovol | short | 112 | 41 → 42 | −1.0% → −1.2% | 44% → 45% | 做空 63% |
| up_lovol | long | 128 | 53 → 61 | +1.9% → +1.4% | 75% → 70% | 43% |
| up_lovol | short | 68 | 30 → 33 | +1.8% → +3.5% | 18% → 21% | 做空 57% |

regime 層讀法不變：命中率仍由 regime 走勢主導；up_hivol long 在 150 事件穩定於 65%（ret20 +5.4%），up_lovol long 78 → 75 → 70% 持續往下。

**basis 層最重要的變化：technical/up_hivol/long 從 73%（36 事件）掉到 65%（42 事件），ret20 +7.2% → +6.0%，與 regime 格（65%、+5.4%）持平。** 前三輪它是唯一連續高於所在 regime 格的 basis 格（76 → 76 → 73% 對 71 → 67 → 65%），第四輪新增的 6 個事件全部未命中後差距歸零。這符合先前「36 個事件不足以下結論」的保留，現在可以說：**目前沒有任何 basis 格穩定優於所在 regime 格**。反向的例子仍在：technical/down_hivol/short 10% 對 regime 21%（本輪無新增）。其他新可讀格——None/up_hivol long 78%（50 事件，T2 未填 basis，高於 regime 但 basis 缺失本身無解讀價值）、chips/up_hivol long 62%（26）、fundamental/up_hivol long 52%（38，低於 regime）、technical/up_lovol long 53%（24，低於 regime 70%）、fundamental/up_lovol long 57%（21）——都貼著或低於所在 regime 格。

**basis 對狀態（43 批）**：technical 三對不變（down_hivol 25 / 29、down_lovol 24 / 24、up_hivol 42 / 28）。第四對候選 **other/up_hivol short 三批 up_hivol 只從 14 → 15**（other basis 的 short 推文在 up_hivol 極少，先前「2/批」的估計來自 regex 批的外推，不適用於無 regex 的 up_hivol）；其他候選 None/up_hivol 50 / 18、chips/up_hivol 26 / 15、fundamental/up_hivol 38 / 15。若要第四對，需要 up_hivol 的 short 過採樣（title-regex 目前只驗證於 down_hivol）或接受 None 作為一對；本輪不建議再為第四對投批次，S8 門檻早已達成。

### 任務二更新（43 批後，2026-09-06）

| 量 | 38 批 | **43 批** |
|---|---|---|
| predict 去重總數 | 1,777 | **2,051** |
| long/short 且有 ret_20d | 1,041 | **1,215** |
| 獨立事件 | 375 | **428** |
| 文章數（有 long/short + ret20 的 predict） | 237 | **266** |
| 文章數（所有去重 predict） | 294 | **332** |

三個 S8 目標維持達成（八格最小 up_lovol short 33；technical 三對雙向 ≥ 20；事件 428）。S8 Opus 聚合仍待使用者指定，不自行啟動。

### S8 第一次聚合（2026-09-06，T3 Opus，只跑一次；43 批、run_id `b*_sonnet_v3_kept`）

輸入：crosstab base SQL 匯出 `runs/s8/claims.jsonl`——1,215 條 predict long/short 且有 ret_20d、428 事件、266 篇（與 43 批 crosstab 一致）；`runs/s8/regime_bench.json` 同期個股基準。subagent 不連 DB。

**分群初稿（無 LLM）**：試了三種——(1) char 1–3gram TF-IDF + average linkage：k=40、silhouette 0.020，群由股名（台積電／鴻海／大盤／0050）與簡繁字差異主導；(2) 同上但遮蔽 `social.symbol_alias` 股名、簡轉繁、數字→N：k=39、silhouette 0.022，仍有 231 / 146 條的大雜燴群；(3) **bge-small-zh-v1.5 句向量（scratch venv，遮蔽股名）+ ward**：k=24（silhouette 0.032，15–40 內最高）、最大群 103、群語意最一致，採用。average / complete linkage 在句向量上會鏈成 1,182 條的單一大團，不可用。silhouette 絕對值都很低（短句文本常態），不以 silhouette 判定可用性，以群是否對應「規則結構」判定。初稿存 `runs/s8/clusters_draft.json`（不進 git）。

**Opus 一次呼叫**（`Agent(model="opus")`，161k token、18 次工具呼叫、13 分鐘）：輸入 `runs/s8/opus_input.md`（八格基準 + 每個 draft 群的 regime×dir 統計與全部成員 rule_text，約 100k 字）。輸出 `runs/s8/clusters.json`（24 draft → **17 群**，合併 7 組：價位錨點左側承接 / 指數點位目標喊價 / 指數工具與槓桿配置 / 帶停損停利的交易計畫 / 本益比估值 / 總經政策事件 / 不擇時定期定額；draft 10 誠實標「混合：情緒性追價表態」）與 `runs/s8/hypotheses.md`（框架分布、主清單 3 條、附錄 15 條、判定）。

**機械式驗證**（`claims.jsonl` 重算 17 群 × 8 格，完整表 `runs/s8/verify.md` 不進 git；門檻 events ≥ 20 且 |hit 差| 或 |ret20 差| ≥ 10pp）：136 格只有 **2 格過門檻**，兩格都在 up_hivol × long——C05 漲多回檔跌深反彈（31 / 26 事件、hit 0.77 對 0.65、ret20 +11.5% 對 +5.4%）、C02 指數點位喊價（39 / 23、hit 0.80 對 0.65、ret20 持平）。Opus 第三條 H3（C01 價位錨點 / up_lovol × long）重算 events 19，降級至附錄。**再查標的集中：C05 該格 31 條有 13 條 TAIEX，只看個股 18 條（16 事件）hit 0.61、ret20 +12.5%，命中率增量全部來自指數主張**；C02 該格 39 條有 30 條 TAIEX。也就是說兩條過門檻的假說都是「在 0050 站上 MA60 的環境裡看多指數」，與 regime 定義同義反覆；個股層沒有任何群在任何格過門檻。Opus 引用的結構數字重算相符（horizon_days 空值 1,093 / 1,215 = 90%、price_level 空值 881 = 72%、TAIEX 332 = 27%、推文來源 962 = 79%）。最厚的格 C03 工具配置 / up_hivol × long（58 事件）hit 差 −0.3pp、ret20 差 −1.9pp：被講最多的框架零偏離，可視為飽和軸。最接近門檻的個股層候選：C08 本益比 / up_hivol × long events 17、hit −27.9pp（負向）；C04 帶停損停利 / down_hivol × short events 11、hit +45.4pp；C10 籌碼 / up_hivol × long events 10、ret20 +11.1pp。

**結論：S8 無眼睛一亮的項目。** 依 §4 第 4 點，判定為**先檢討 prompt，不全面擴語料**，理由（Opus 提出、主 session 重算確認）：rule_text 大宗是無條件的方向宣示（最大兩群「大盤上看 X 點」「買 0050 就好」共 322 條），九成主張沒有 horizon、七成沒有 price_level，27% 是無法進橫截面的指數主張，79% 來自未經條件閘門的推文；有條件的框架（C04 / C08 / C10）不是語料少而是被稀釋。建議下一個 run_id：T1 推文分流把 predict 細分 predict_rule / predict_stance，只有前者進 T2；T2 rule_text 強制「條件 → 動作」且條件須可由日線／籌碼／財報欄位計算、加 `condition_fields` 欄位、能推斷時必填 horizon_days；TAIEX 主張另走時序線不進 regime 對照；改完先重跑既有 266 篇看 C04 / C08 / C10 能否自然過門檻，只對 C04（停利停損進場價同現）與 C10（融資餘額／維持率／外資買賣超）定向擴語料。H1 / H2 的 tw_xsec Study 規格保留為「對照 0050 buy-and-hold 的證偽測試」，不當 alpha 候選。

git 只收 `runs/s8/clusters.json` 與 `runs/s8/hypotheses.md`；claims.jsonl / opus_input.md / clusters_draft*.json / verify.md 留在本機可重現。資料層未動。

### prompt v4 試點（2026-09-07，五批重跑既有語料；run_id `b*_sonnet_v4_kept`，v3 全部保留）

**目的**：驗證 S8 結論「有條件框架 C04 / C08 / C10 不是語料少而是被稀釋」——若成立，v4（T1 分流 predict_rule / predict_stance、T2 強制條件→動作 + `condition_fields`、TAIEX 走指數線）應讓三格的有條件事件密度上升。prompt 內容見 §5 與「prompt 變更紀錄」；pipeline 改動（`--ver v4`、`compare`、crosstab `--cond-only --index-line`）在 NetGetStocks `social_pipeline.py`；`social.claims` 加 `condition_fields text[]`（舊 run_id NULL）。

**Step 1 試跑 b0039（worktree 內）**：反向一致率 8/8、T1 stance 比例 17/40 = 42%、T2 stance 比例 7/30 = 23%、22 條 kept predict 全有 condition_fields、TAIEX 從 16 → 1，通過門檻。附帶觀察：v3 的 142 則 predict 推文在 v4 有 107 則被 Haiku 改判 sentiment（抽樣全是「都買啊」「0050 10%、正二 20%」的工具配置閒聊 = S8 的飽和軸 C03，掃 107 則只找到 1–2 則帶價位條件的漏網），代表 v3 的 predict 標籤本來就把配置表態算進去；v4 分流把它們丟掉是正確的。

**Step 2 五批選擇**（從 S8 draft 群成員數反查，不憑印象）：C04（draft 1,12）down_hivol 最多的 b0003（n 8）、b0015（n 5）；C08+C10（draft 8,19 / 6）up_hivol 最多的 b0039（21）、b0010（7）；down_lovol 三群合計最多的 b0008（14）。T1 Haiku、T2 Sonnet、反向 Haiku，不用 Opus。

| 批 | regime | T1 predict：v3 → v4 rule / stance（stance 比例） | T2 predict：v3 → v4（v4 stance 比例） | cond 填寫 | horizon 填寫 v3 → v4 | TAIEX 佔比 v3 → v4 | 錨點保留 v3 → v4 | 反向 | v4 token T1 / T2 / rev |
|---|---|---|---|---|---|---|---|---|---|
| b0003 | down_hivol | 36 → 2 / 34（94%） | 43 → 4（0.67） | 4/4 | 14% → 75% | 30% → 1/4 | 67/80 → 40/43 | 無樣本（推文層零 predict；v3 8/8） | 79k / 83k / — |
| b0015 | down_hivol | 26 → 26 / 52（67%） | 31 → 9（0.64） | 9/9 | 6% → 33% | 0 → 0 | 34/53 → 32/38 | 6/6 | 96k / 84k / 36k |
| b0039 | up_hivol | 142 → 23 / 17（42%） | 124 → 23（0.23） | 23/23 | 3% → 35% | 13% → 4% | 159/170 → 47/49 | 8/8 | 92k / 91k / 36k |
| b0010 | up_hivol | 89 → 11 / 43（80%） | 88 → 3（0.75） | 3/3 | 0% → 2/3 | 14% → 1/3 | 126/140 → 25/26 | 1/1 | 83k / 80k / 35k |
| b0008 | down_lovol | 124 → 49 / 25（34%） | 121 → 47（0.19） | 47/47 | 7% → 38% | 58% → 47% | 121/130 → 76/80 | 7/8 | 76k / 106k / 37k |

五批 v4 合計 ≈ 1.0M token（T1 426k、T2 444k、rev 144k），與 v3 同五批（475k / 542k / 188k）相近——T2 輸入變少但 prompt 變長，沒有省到。反向一致率全部 ≥ 0.8（唯一不一致「2018 空頭才半年」抽成 short、反推 long，屬方向模糊句）。T1 stance 比例只有 b0039 / b0008 低於 70%，b0003 / b0010 高於 70%——不是 prompt 過嚴，是這兩批的推文本來就是大盤點位喊價（b0003）與情緒（b0010，none 227 / 434）。

**crosstab_v4**（`runs/crosstab_v4.md`，只計 condition_fields 非空且非 TAIEX 的 predict）：五批進格 predict 共 50 條、20 個事件，八格全部 n < 20；指數線 TAIEX 另列。

**C04 / C08 / C10 對應格事件密度**（events = distinct (symbol, 日)；v3 成員 = S8 draft 群；kw = 以 condition_fields / basis / rule_text 關鍵字重分組，v3 也用同一套關鍵字算一次當對照）：

| 五批合計 | 個股 predict events | C04 @down_hivol×short（S8 / kw） | C08 @up_hivol×long | C10 @up_hivol×long | C04 / C08 / C10 全格 kw |
|---|---|---|---|---|---|
| v3 | 58 | 2 / 1 | 5 / 3 | 5 / 6 | 15 / 10 / 18 |
| v4（有條件） | 20 | — / 2 | — / 3 | — / 4 | 10 / 6 / 6 |

**關鍵檢查**：v4 的 20 個有條件事件 **全部**是 v3 同批已抽到的事件（v4∖v3 = 0；含方向也只有 1 條方向翻轉），v4 本文來源佔 16/50 條。也就是說 v4 沒有從推文裡「救回」任何 v3 漏掉的有條件主張；它只是把 v3 predict 裡的無條件表態（58 → 20 事件，−66%）過濾掉。三格的密度：C04 1–2 → 2、C08 3–5 → 3、C10 5–6 → 4，全在雜訊內，沒有任何一格達到 v3 的 1.5 倍。

**判定（Step 3）**：三格皆無變化 → **收斂為負向結論**：「有條件框架被稀釋」不成立，稀釋只影響 crosstab 的分母、不影響 events 分子；有條件主張的供給是語料本身的性質（每批個股有條件事件 ≈ 4、目標格每批 0–1），不是抽取層訊噪比。全量重跑 43 批（估 T1 3.7M Haiku、T2 3.8M Sonnet、rev 1.5M Haiku）只會得到 v3 事件的子集，**不建議**。定向擴語料（C04 title-regex `停利|停損|進場價`、C10 `融資|維持率|外資買超|千張`）是唯一剩下的槓桿，但以本輪產率（目標格每批 0–1 個有條件事件）估算，C04 down_hivol×short 從 11 補到 20 事件需要 ≥ 10 批定向 down_hivol（≈ 2–2.5M token）且無保證，不作預設建議；若要做，先跑 3 批量產率再決定。建議把此負向結論寫進 `autoresearch/baseline.md`（本輪未寫，待使用者確認）。

**v4 本身值得保留的部分**（與判定無關）：horizon 填寫率 3–14% → 33–75%；TAIEX 分離；`condition_fields` 讓 crosstab 可以按欄位分組（`Close+價位` 是最大群，對應 S8 的 C01 價位錨點）。**v4 的已知問題**：(1) T1 Haiku 對「600 叫我」「至少回到 500 以下」這類價位條件會判 predict_stance（b0003 34 則 stance 裡約 6 則），predict_rule 召回偏低；(2) T2 Sonnet 對多條件敘述（「投信站賣方、假突破 → 放空」）偏嚴判 stance（b0010 兩條本文），但對敘事型條件又用 `事件` 當萬用欄位（b0008 18 條，「複製 2018 年型態 → 續空」不可計算）；(3) condition_fields 詞彙有漂移（`營收年增/月增`、`MA`、`MA10`），若續用需在 anchor 端加白名單正規化。這三點若下一版要修，方向是：T1 的 predict_rule 例句補「X 元再買／跌到 X 才考慮」；T2 把 `事件` 限定為「有日期的外生事件」並給 condition_fields 固定枚舉。

git：playbook 本段 + `runs/crosstab_v4.md`；五批的 `*_v4.*` 中間檔留本機；DB 多五個 run_id `b*_sonnet_v4_kept`（v3 未動）。資料層未動（不重爬、不改取樣、MANUAL_NICKS 未加）。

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
- 2026-09-07 **prompt v4**（run_id `b*_sonnet_v4_kept`，v3 結果全部保留）。起因 S8 第一次聚合（§6 末段）：九成主張無 horizon、七成無 price_level、最大兩群是無條件方向宣示，有條件框架（C04 / C08 / C10）被稀釋。改動：(1) T1 推文分流 predict 拆 `predict_rule` / `predict_stance`，只有前者進 T2；(2) T2 rule_text 強制「條件 → 動作」且條件須可由日線／籌碼／財報欄位計算，原文無條件填 `claim_type=stance` 不硬湊；(3) 新增 `condition_fields`（text[]，`social.claims` 加欄，舊 run_id 為 NULL 不回填），沒填者不進 crosstab；(4) horizon_days 可推斷時必填（1 / 5 / 20 / 60）；(5) crosstab v4 只計 condition_fields 非空且非 TAIEX 的 predict，TAIEX 另列「指數線」；(6) 反向重建樣本只從 predict 抽。pipeline 加 `--ver v4` 版本化中間檔、`compare` 子命令、crosstab `--out/--cond-only/--index-line`（NetGetStocks `social_pipeline.py`）。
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
