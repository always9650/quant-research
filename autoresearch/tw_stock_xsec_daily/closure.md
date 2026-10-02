# Closure — tw_stock_xsec_daily（2026-09-07 結案）

**Campaign**：`exp/tw-xsec-daily` | **起**：2026-08-31 | **迄**：2026-09-07 | **Trials**：G0 / G1 / G2.5 / 稽核 / G2-P0 / G2-P2 / 儀器 2 / Study B / Study A′ |
**Verdict**：**NoGo（誠實負結論結案）**——台股日頻橫斷面「明日相對表現」selector 的訊號為真，但在 58.5 bps 成本與 13:00 決策點下無法變現超過 0050 24h，且輸贏由 regime（fold 2 = 2022 熊市）決定；曝險層與抗過擬合修法皆無效。

> 規格 [design.md](design.md)；逐輪讀數 [research_tree.md](research_tree.md)；結果列 [xsec_results.tsv](xsec_results.tsv)；
> 最終讀數 [reports/study_a_prime.md](reports/study_a_prime.md)。全部 TEST 面已花（§5.7.5），FROZEN 未動。

## 0. 終判一句話

「今天池內誰明天隔夜段最強」可以預測（AUC 0.68、hit@1 2.6× 隨機、4/4 折過 sticky / roll null），
但 (a) 每天全旋轉付 −96～−143%/yr 成本、(b) 續抱把 47% slot-day 變成 24h 曝險、(c) 四折中一折跟著市場 −50%，
三者疊加後沒有一個組態同時過「median > null p95、Q1 > 0、贏 0050 24h」。修正 universe（408 → 1,189）不改變此結論，只把偏誤方向量出來。

## 1. 交付的正面結果（可重用）

| 結果 | 數字 | 來源 |
|---|---|---|
| 隔夜段是訊號所在，日內段是負期望 | 池 EW V 窗 gross +34～+41 bps/day；U 窗 −50～−68；續抱日內腿 −12～−32 %/yr | G0 §1、G1、A′ §4 |
| 池本身的隔夜溢價 | 隨機選股 null −24.4（408）/ −17.7（1,189）bps/day net；gross +30 bps/day、SR 4.9（DEV） | G1 |
| selector 訊號真實 | Phase 0 AUC 0.733 / 0.679（A / A′），junk 0.50，roll-null p95 0.52；hit@1 buyable 0.251 / 0.257 | G2-P0、A′ §3 |
| 續抱會計是唯一正 median 的會計 | N60k5 hold f=0 +38.7 / +30.0（A / A′）；N100k5 A′ +44.1（Q1 +30.6） | G2-P2 §4、A′ §4 |
| **universe 偏誤的量級與方向** | A(408) 高估 selector（AUC −0.054 = 8×IQR、G2.5 全負）、低估池（null +7 bps/day）；hit@k 不變 | A′ §0 |
| 13:00 鎖漲停須在池層剔除 | 漲幅榜 rank#1 as-quoted +16.05 → 池層剔除後 −2.28；pm 買入窗鎖死率 1.55% → 0.33% | G1 §8、A′ §1.4 |
| 交易所漲幅榜 label 不可預測（不可交易半句已撤回） | xboard100 AUC 0.594（null p95 0.557）、hit@1 1.12×；池內名字上交易所 top-10 每日 0.5 檔。**「不可交易」半句已撤回，見 L-TWX10（TWD-LBL-005，HH-230）**——該結論建立在被污染的 13:00 榜上，兩張榜母體本身就是另一批名字；可預測性（1.12×）未受牽連 | design §5.9、A′ §5.1 |
| 執行儀器 | exec cache（1,189 檔、w30/w15/wpc/mid、13:00 快照、還權息）、板重建器（overlap 0.99）、folds 協定、buyability 稽核 | tools/tw_xsec/ |

## 2. 飽和軸（不要重開）

| 軸 | 結論 | 讀數 |
|---|---|---|
| 零參數規則載體（榜位 rank#1 / 1-10 / 池 EW） | 全部 net 負；隱含 IC 0.044–0.060 < IC_need | G1 |
| 棄權層（flat / hold × int / int+us × f） | 協定下 median 過不了 roll null；A′ 二十格全負 | 稽核 §4、A′ §2 |
| meta-label 棄權 / 產業對映美股 / v5 日線 143 欄 | 48/48 過不了同 f 隨機棄權；ΔAUC ≤ +0.004 = junk | G2-P2 §2/§5/§6 |
| 分散 k（3/5/10）、listwise argmax、日線 proxy label | k=1 全區間佔優但尾端驅動；argmax 丟排序；proxy rank corr 0.662 | G0 |
| label 定義（window / board / xboard100）、U 口徑、池定義（turnover / vol20 / gainer / mixed） | window 最佳；U −288%/yr；gainer 池 Phase-0 econ 最高但無續抱會計；混合池不優於端點 | A′ §5/§6 |
| 抗過擬合（bagging / rank-ize / 早停 / 強正則） | Δgap ≤ 0.01；唯 rank-ize hold +12～+17 pp 但逐折重洗 | A′ §7 |
| 曝險層 beta 對沖（intraday / 24h × β=1 / β̂） | P-TWX-29 三條 FAIL；三折溢價換一折保險 | A′ §8 |
| **池定義（常客名單 W=60 / W=120、top-360）— 附錄 A′-pool-stability，2026-09-08** | 池進出 −83% 只換旋轉率 −0.13～−0.20、成本腿 −18～−29 pp；V 腿反增、W 腿崩、fold 2 更深負；Q1 最高 +20.5 < +30.6；top-360 隔夜邊際歸零 | [pool_stability](reports/pool_stability.md) |

## 3. Lessons（升入 baseline.md §C-5 為 L-TWX01~09）

| ID | Lesson | 來源 |
|---|---|---|
| L-TWX01 | TW 日頻動能載於隔夜、反轉載於日內；持有窗把日內段納入 = 付方差買負期望 | G0 §1、A′ §4 |
| L-TWX02 | 鎖死漲停 55% 於 09:30 後才觸頂；日線 close==high 過度保守；**決策時點的 13:00 快照才是對的旗標，且要在池層雙邊剔除** | G0 §2、design §5.8、A′ §1.4 |
| L-TWX03 | 橫斷面 label 的「少數推高」分口徑而異：隔夜段分布位移、全日段右偏 → k=1 死於抽樣分布形狀 | G0 §4 |
| L-TWX04 | 執行價 proxy 均值無偏不代表排序可用：逐日 rank corr 0.662 即讓 IC_need 惡化 50% | G0 §5 |
| L-TWX05 | universe 偏誤有方向：只含上市股的 universe 高估 selector（AUC 一截來自「預測不可買」）、低估池（隔夜溢價）；A/B 兩段研究是量它的唯一方法 | A′ §0/§3 |
| L-TWX06 | 「明天誰上交易所漲幅榜」在可交易口徑下不可預測（1.12×）、且榜上名字買不到；label 必須是可執行窗口的相對報酬。（「且榜上名字買不到」半句已撤回，見 L-TWX10，TWD-LBL-005／HH-230） | design §5.9、A′ §5.1 |
| L-TWX07 | 橫斷面 selector 的 regime 依賴修不掉：對沖用三折溢價買一折保險，特徵層逐日 rank-ize 只是把折間收益重洗；四折協定下都不是證據 | A′ §7/§8 |
| L-TWX08 | 池定義規則（20 日完備）會把 ETF 基準也遮掉：基準腿永遠用未遮罩資料；任何新工具先 sanity-check 0050 逐折數字與前一輪相同 | A′ §4 註記 |
| L-TWX09 | 四個 TEST 面被具名花掉後，同資料跨度上的任何新 label / 新 campaign 都是 in-sample（洩漏走研究者，不走模型）；乾淨 hold-out 只剩前向 | design §5.7.5、folds.py |

## 4. Open threads（不重開本 campaign）

- **前向 paper-trade**：N=100 k=5、續抱 f=0、逐日 rank-ize 版，2026-09-02 之後每日記錄，六個月後對照 sticky / roll null 與 0050 24h。這是唯一乾淨的驗證。
- **池定義軸已關閉（附錄 A′-pool-stability，2026-09-08，design §5.11）**：常客名單 (b)(c) 與 top-360 (d) 十格無一同時過 Q1 > +30.6 且 median ≥ +44.1（最佳 (b) N=100 k=5 median +51.6 / Q1 +20.5）；池的變動速度只解釋旋轉率的三分之一以下（0.67 → 0.47–0.58），省下的成本被續抱日內腿吃掉（L-TWX01 第三次實測）。**不接進前向 paper-trade**；前向仍只跑現行 turnover top-100 版。若日後要碰池軸，唯一未答的問題是「(a) 的旋轉有多少是池退出強迫的」（需直接計數，本實驗只推論）。
- **資料缺口**：交易所實榜 141 檔（108 檔仍掛牌）不在 `tw_daily.bars`，占榜位日 1.8%；7769 日線與 1min 皆缺；4 檔下市無 券商 API 合約。若開 batch 3 須先補日線再補 1min，並改動 universe 定義（另立條文）。
- **G3（RL 只做 sizing / 棄權）未進場**：前提 G2 / G2.5 未過，依 L-CAA02 不立項。
- **市場衝擊未建模**（僅窗內 sd 作滑價尺度）；**倖存者偏誤未消除**（`tw_daily.bars` 1,470 檔約 7 檔下市）。
