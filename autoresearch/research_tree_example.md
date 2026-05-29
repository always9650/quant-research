# Research Tree（Decision Graph）— 壓縮格式規範

## 為什麼需要這個檔案

TSV / 報告會記錄「**做了什麼、結果是什麼**」，但無法回答：
- **為什麼**當初選這個方向？
- 之前**為什麼放棄**那條路？
- 兩個正在進行的方向，**哪個與哪個正交**？

Research Tree 是「**決策圖**」（Decision Graph），不是 BFS / DFS 的執行記錄。
每個節點記錄「**這個決定的理由**」，邊記錄「**從哪個觀察觸發下一步**」。

> 本檔案為 [_common.md §0.3](./_common.md) 規範的壓縮格式範本。

---

## 設計原則

| 原則 | 說明 |
|------|------|
| **單行壓縮** | 每 trial 一行（4 欄）。詳述全在 `reports/<prefix>_<NNN>.md` |
| 節點 = 決策點 | 一個假設 / 一個變更方向 |
| 邊 = 因果觸發 | 「因為 parent 觀察 X，所以試 Y」 |
| 廢棄分支保留 | 標 ✗ Abandoned + 廢棄理由（廢棄理由寫 report，tree 只標 Lesson 索引）|
| 教訓索引（Lesson）| 從廢棄節點提煉跨 trial 通則 |
| 不是 strict tree | 節點允許多 parent（合成輪 / 跨 trial 整合）|
| 與 TSV 互補 | TSV 是平面記錄、Tree 是因果關係 |

---

## 壓縮格式（每 trial 一行）

```
├─{✓/✗/◐/⌛/⏸} T<NNN> | <假設一句> | <結果一句 + Lesson 索引> | <Decision> → [report](reports/<prefix>_<NNN>.md)
```

### 圖示

- `✓` Validated / Keep — 已驗證並沿用
- `✗` Abandoned — 廢棄
- `◐` Refine / 條件性 — improvement ≤ 0 但有局部突破
- `⌛` Active — 進行中
- `⏸` Pending — 暫緩
- `↳` 教訓索引指向

### 完整範例（BTCUSDT 1MIN combined_v2 campaign 壓縮重寫）

```
[001 baseline combined_v2 預設四桶]                                  ✓ Baseline
 │  feedback_type=combined_v2；四桶 (0.6/0.3/0.1/1.0)；RSI(0.3/0.7)
 │
 ├─✗ T002 | rsi_ratio 0.5→0.7                | RSI 稀疏結構性 0.13，總 reward 縮小 (L-CV2-05)       | Noise   → [report](reports/fb_002.md)
 ├─✓ T003 | RSI band 0.30/0.70→0.40/0.60      | nonzero_ratio 0.47 ×3.8；ep_rew 改善                 | Keep    → [report](reports/fb_003.md)
 ├─✓ T004 | RSI band 0.40/0.60→0.45/0.55      | nonzero 0.71；ep_rew 首次轉正 +1.36                  | Keep    → [report](reports/fb_004.md)
 ├─✓ T005 | RSI band 0.45/0.55→0.475/0.525    | nonzero 0.86 近飽和；三 reward 子模組首次同正        | Keep    → [report](reports/fb_005.md)
 ├─◐ T006 | RSI band 極限 0.49/0.51           | nonzero 0.94 結構飽和；EV 0.14 best；CAGR 仍 0       | Keep+Saturate (主決策 Keep) → [report](reports/fb_006.md)
 ├─✗ T007 | rsi_ratio 0.5→0.3（飽和密度下）   | total_nonzero 砍半；ep_rew -5.51 (L-CV2-05 二次驗證) | Noise   → [report](reports/fb_007.md)
 ├─✗ T008 | bankruptcy_penalty -2→-5          | EV value head 崩塌；T006 low-freq 模式被打散         | Noise   → [report](reports/fb_008.md)
 ├─✓ T009 | w_hold_pos 0.3→0.5                | ep_rew x3.2 突破；max_dd 0.85；best 8-14 trades      | Keep    → [report](reports/fb_009.md)
 ├─✗ T010 | w_hold_pos 0.5→0.7                | OVERSHOOT；agent 學「hold-anything」(L-CV2-14)       | Noise   → [report](reports/fb_010.md)
 ├─✓ T011 | w_open 0.6→1.0                    | Win Rate 0.70；profit_factor inf；EV 0.36 peak       | Refine  → [report](reports/fb_011.md)
 ├─◐ T012 | w_close 1.0→1.5                   | Win Rate 0.94 best；max_dd 0.93 regression (L-CV2-14)| Refine (條件性) → [report](reports/fb_012.md)
 ├─✗ T013 | w_hold_flat 0.1→0.3               | FOMO over-trade；T011 selective-entry 損失           | Noise   → [report](reports/fb_013.md)
 └─✓ T014 | Hold-out seed=123 on T011 sweet   | ep_rew ±20% 內可重現；EV peak 0.43；CAGR 0 trap      | Converge → [report](reports/fb_014.md)
```

> 詳細觸發 / Action / Outcome / 廢棄理由全部在 reports/——tree 只保留因果骨架。

---

## 教訓索引（從廢棄分支提煉）

下次規劃 trial 前**必讀**此表。

| Lesson ID | 通則 | 來源節點 | 對齊 P-RL | Status |
|-----------|------|---------|-----------|--------|
| L-CV2-05 | RSI 稀疏度為結構特性，rsi_ratio 無法改善「reward 兩極分佈」 | T002, T007 | P-RL-01 | active |
| L-CV2-14 | weights 軸超過 sweet spot 後 quality 指標分歧（Win↑ 但 max_dd↑）；非單調 | T010, T012 | P-RL-08 | active |

新增 Lesson 規則：
1. 只從 ✗ Abandoned 節點提煉
2. 必須能描述「**什麼條件下不要做什麼**」
3. 涵蓋至少 1 個觀察證據
4. 若違反 RL 設計要領，**必填 `對齊 P-RL` 欄**並更新 [baseline.md](./baseline.md) §C

**Lesson 衛生（避免索引膨脹）**：

- **壓縮**：同一軸上 ≥ 3 個 sibling trial 產生的同類 lesson 合併為一條 cross-cutting lesson
- **狀態欄**：`active | retracted | amended`
  - `retracted`：後續證據推翻；保留條目（不刪除）+ 推翻來源 trial
  - `amended`：條件變了但通則仍部分有效

---

## 維護流程

| 時機 | 動作 |
|------|------|
| 規劃 Step 1 | 掃 Tree 找未飽和分支 + 讀 Lesson 表 |
| 完成訓練 Step 6 | 在 Tree 新增**一行**；填假設、結果預留 placeholder |
| 決策 Step 7 | 標 Status；填結果欄；若 ✗ 廢棄理由寫 reports/ |
| 觸發新教訓 | 將 ✗ 節點的廢棄理由提煉成 Lesson |
| 合成輪 / 整合 | 新節點掛多 parent 下，記為 `合併自 [00X, 00Y]` |
| Campaign Converge | 框出當前分支終點；closure.md 引用此版本 tree |

---

## 檔案存放路徑

| 研究類型 | Tree 檔案 |
|---|---|
| PPO / Network / Feedback | `autoresearch/<config>_<theme>/research_tree.md` |
| Data (V2/V3 cache) | `autoresearch/<config>_<theme>/data_{PV}_research_tree.md` |
| Debug | `autoresearch/<config>/bug_tree.md` |

每個 config 一棵獨立的樹；不同 config 的 Lesson 不互通（資料特性不同）。

---

## ASCII 範本（複製使用）

```
[root 一句話標題]                                                  ✓ Baseline
 │  baseline.md §A 繼承的固定背景簡述
 │
 ├─{✓/✗/◐/⌛/⏸} T<NNN> | <假設一句> | <結果一句 + Lesson 索引> | <Decision> → [report](reports/<prefix>_<NNN>.md)
 ├─{...} T<NNN+1> | ...
 └─{...} T<NNN+2> | ...
```

> 違反壓縮格式（每 trial 寫超過 1 行）的 PR 退回。
> 詳述全部寫 reports/——tree 是骨架不是日記。
