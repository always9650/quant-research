# Closure — tw_stock_xsec_daily（work-in-progress）

**Campaign**：`exp/tw-xsec-daily` | **起**：2026-08-31 | **Trials**：G0 完成 | **Verdict**：進行中

> 本檔為骨架，campaign 結案時補完。規格見 [design.md](design.md)，G0 讀數見
> [reports/g0_census.md](reports/g0_census.md)。

## 1. 冠軍參數（Keep 終態）

| 維度 | 值 | 來源 |
|---|---|---|
| 執行口徑 | V：buy vwap(13:00-13:25,t) → sell vwap(09:01-09:15,t+1) | G0 |
| 榜 | turnoverK @ close(t-1)，N=100 | G0 |
| universe | 1min 覆蓋 408 檔 ∩ 衛生 floor | G0 |
| label | raw(評估) / demeaned(selector) / day-mean(gate) | G0 |

## 2. 飽和軸

（待填）

## 3. 新增 Lessons（候選，未升 baseline.md）

| ID | 通則 | 來源 | Status |
|---|---|---|---|
| L-TWX01（候選） | TW 日頻動能載於隔夜、反轉載於日內；持有窗把日內段納入 = 付方差買負期望 | G0 §1 | 待 G1/G2 確認 |
| L-TWX02（候選） | 台股鎖死漲停 55.2% 於 09:30 後才首次觸頂；日線 close==high 剔除法過度保守 | G0 §2 | 儀器結論，已可用 |
| L-TWX03（候選） | 橫斷面 label 的「少數推高」性質分口徑而異：隔夜段 mean≈median（分布位移），全日段 mean≫median（右偏）→ k=1 的死因是抽樣分布形狀，非模型能力 | G0 §4 | 待 G2 |
| L-TWX04（候選） | 執行價 proxy 的均值無偏不代表排序可用：逐日 rank corr 0.662 即足以讓 IC_need 惡化 50% | G0 §5 | 方法學，已可用 |

## 4. Open threads

- 漲幅榜重建 vs Yahoo 實榜重合率僅 0.498（成交額榜 0.913）→ 待查 Yahoo 的額外過濾規則
- 倖存者偏誤未消除；跌幅榜臂敏感度未做
- 市場衝擊未建模（目前僅窗內 sd 作滑價尺度）
- 券商 API 訂閱清單擴大 = 唯一能真正解除 universe 限制的途徑（資料工程，非研究）
