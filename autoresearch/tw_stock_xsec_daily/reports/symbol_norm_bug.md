# 儀器缺陷：上櫃代號正規化 bug，universe 408 → 580（2026-09-03）

> 觸發：Study B 補資料首次真正執行時，29 個帶 `O` 尾碼的上櫃代號在 券商 API 查無合約，
> 追查發現根因在 `tools/tw_xsec/common.py::norm_symbol()`。修正 commit 見 git log
> `fix(tw_xsec): strip .TWO before .TW`。本檔記錄範圍、影響與待裁決事項。

## 1. 根因

```python
str(s).upper().replace(".TW", "").replace(".TWO", "")   # 舊
```

`"3081.TWO".replace(".TW", "")` 先吃掉 `.TW`，剩下 `3081O`；第二個 replace 找不到 `.TWO`。
tw_daily 的 572 個 `.two` 代號全部變成 `xxxxO`，永遠對不上 tw_min 的裸代號。

## 2. 影響範圍

| 項目 | 舊 | 修正後 |
|---|---|---|
| tw_daily ∩ tw_min 對齊 universe | **408** | **580**（+172 檔上櫃股，全部本來就有 1min） |
| exec cache（`Datas/tw_xsec_exec.pkl`） | 上櫃股的還權息係數合併失敗 → NaN → pivot 時整欄丟失 | 需重建（本日重建） |
| board-slot 覆蓋率（成交額榜 top-100、非 ETF、2019+） | 0.584（design §8 記 0.591） | **0.712**（未補任何資料） |
| Study B「缺 51 檔」名單 | 51 | **32 真缺**（19 檔早已有 1min，只是尾碼對不上） |
| 補完今日 22 檔 + 10 檔後的覆蓋率 | — | **0.852** |

所有 G0 / G1 / G2.5 / G2 讀數都是在 408 檔 universe 上取得的，**上櫃股整批不在池內**。
儀器報告「漲幅榜缺 21.3% 且 57% 是上櫃小型股」有一部分就是這個 bug，不是資料真的缺。

## 3. 尚未補齊的榜上常客（修正後仍缺 1min 者）

581 個代號仍在成交額榜 top-100 出現過而無 1min；前幾名（slot-days）：
3131 448、8358 446、8210 411、1477 396、4961 391、1760 353、2338 343、6147 334、3532 332、2458 325。
這是 Study B 第二批候選；名單須以修正後的 `norm_symbol` 重新產生。

## 4. 待用戶裁決

1. **Study A 的定義**：現有全部讀數 = 「Study A(408)」。修正後 universe 是 580（+今日補的 32 檔 = 612）。
   要不要在修正 universe 上逐字重跑 G1 → G2.5 → G2 Phase 0/2（inner-val），作為 Study A′？
2. **四個 TEST 面**：design §5.7.5 已對 arm-3 任何變體宣告 in-sample。換 universe 是變體。
   但被消費的是一個 **儀器有缺陷的池**；是否允許在修正池上重新登記一次 test 消費，是裁決層級的問題，我不自行決定。
3. **Study B 的定義**：原「+51 檔 → 覆蓋 0.80」改為「+32 檔 → 0.852」；design §10 與 §8 的數字須更新。

## 5. 已做

- `norm_symbol` 修正並 commit；`build_exec.py` 在修正後重建 exec cache（含新補的 32 檔）。
- NetGetStocks backfill 腳本：simulation 登入、contracts_timeout、半月單位、`O` 尾碼剝除；
  今日已寫入 22 檔全歷史（745 萬列），10 檔真缺者接續補抓。
