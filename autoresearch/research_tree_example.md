# Research Tree（Decision Graph）— 工程研究決策圖範例

## 為什麼需要這個檔案

TSV / 報告會記錄「**做了什麼、結果是什麼**」，但無法回答：
- **為什麼**當初選這個方向？
- 之前**為什麼放棄**那條路？是真的不行還是 budget 不夠？
- 兩個正在進行的方向，**哪個與哪個正交**？哪個會互相干擾？
- 這個 trial 的 decision context 是什麼？三週後回來看還能讀懂嗎？

Research Tree 是「**決策圖**」（Decision Graph），不是 BFS / DFS 的執行記錄。
每個節點記錄「**這個決定的理由**」，邊記錄「**從哪個觀察觸發下一步**」。

---

## 設計原則

| 原則                 | 說明                                                                                       |
| -------------------- | ------------------------------------------------------------------------------------------ |
| 節點 = 決策點        | 一個假設 / 一個變更方向。對應到 TSV 的一筆 trial（或一組相關 trials）                      |
| 邊 = 因果觸發        | 「**因為** parent 的觀察 X，**所以** 在這裡試 Y」。邊上寫得出觸發理由                      |
| 廢棄分支保留         | 不刪除，標記 ✗ Abandoned + **廢棄理由**。教訓比成功更值錢                                   |
| 教訓索引（Lesson）   | 從廢棄節點提煉跨 trial 通則，放在檔案底部。下次規劃時掃 Lesson 表即可避免重複踩坑           |
| 不是 strict tree     | 節點允許多個 parent（合成輪 / 跨 trial 整合）。畫不下時用「`合併自 [00X, 00Y]`」標註       |
| 與 TSV 互補          | TSV 是平面記錄、Tree 是因果關係。改 TSV 同時更新 Tree                                      |

---

## 視覺化範例（BTCUSDT 1MIN PPO 探索）

```
[001 baseline]                                                   ✓ 基準
 │  baseline.md §A 冠軍參數複現；用作 improvement 計算錨
 │
 ├── [002 lr 3e-4 → 1e-4]                                        ✗ 廢棄
 │     │  觸發：001 的 entropy_loss 偏低，懷疑 lr 過大震盪
 │     │  廢棄理由：1.2M timesteps 後 sharpe 仍 1.3 < baseline 4.18，
 │     │            收斂明顯太慢，提早 EarlyKill
 │     └── （不再延伸）
 │
 ├── [003 lr 3e-4 → 5e-4]                                        ✓ 採納
 │     │  觸發：001 的 explained_variance 上升慢，提高 lr 測試
 │     │  Outcome：sharpe 4.18 → 4.51（improvement +0.12）
 │     │
 │     ├── [004 batch 64 → 128]                                  ✗ 廢棄
 │     │     │  觸發：003 的 value_loss 仍偏雜訊，希望放大 batch 平滑
 │     │     │  廢棄理由：drawdown 0.31 → 0.42，DD 變差
 │     │     └── 教訓 → L02
 │     │
 │     ├── [005 batch 64 → 32]                                   ✓ 採納
 │     │     │  觸發：004 失敗反向；effective lr 應再放大
 │     │     │  Outcome：sharpe 4.51 → 4.73（improvement +0.05）
 │     │     │
 │     │     ├── [007 ent_coef 0.01 → 0.02]                      ✗ 廢棄
 │     │     │     │  觸發：005 的 entropy_loss 趨近 0，怕 policy collapse
 │     │     │     │  廢棄理由：entropy 在 200K 跳到 -1.8 並震盪
 │     │     │     └── 教訓 → L03
 │     │     │
 │     │     └── [009 合成輪 (003+005)]                          ⏸ 暫緩
 │     │            合併自 [003, 005]；待 008 結束後執行
 │     │
 │     └── [006 ent_coef 0.01 → 0.005]                           ⏸ 暫緩
 │            觸發：005 飽和判定前的另一條路徑
 │
 └── [008 reward shaping change]                                 ⌛ 進行中
        觸發：與 lr/batch 維度正交，獨立分支以避免互擾
```

說明圖示：
- `✓` Validated / Keep — 已驗證並沿用
- `✗` Abandoned — 廢棄；必須附廢棄理由
- `◐` Refine / 條件性 — improvement ≤ 0 但有局部突破（例如 reward 持平、品質指標躍升）；非主路徑採納，作為條件性最佳記錄
- `⌛` Active — 進行中
- `⏸` Pending — 暫緩，待前置節點結束
- `↳` 教訓索引指向

---

## 節點詳細記錄

每個節點維護以下欄位（可整合至訓練報告底部，也可獨立 markdown table）。

### Node 001 — 基準訓練

| 欄位            | 值                                                      |
| --------------- | ------------------------------------------------------- |
| Status          | ✓ Validated baseline                                    |
| Parent          | —（根節點）                                             |
| 觸發            | autoresearch 起點，baseline.md §A 標明既有冠軍 sharpe=4.2 |
| 假設            | 既有最佳組合可複現                                      |
| 決策依據        | `autoresearch/baseline.md`「§A 冠軍參數」對應 config 區段 |
| Action          | trial=001，PPO/Network 用 summary 最佳值                |
| Outcome         | sharpe=4.18, dd=0.31, mean_ret=0.0024                   |
| 學到            | 可重現；後續 improvement 以此為錨                       |
| Children        | 002, 003, 008                                           |
| TSV row         | `results.tsv` 第 1 筆（trial=001）                      |
| 報告            | `autoresearch/btcusdt_1min/reports/ppo_001.md`          |

### Node 002 — lr 降低試驗

| 欄位            | 值                                                                   |
| --------------- | -------------------------------------------------------------------- |
| Status          | ✗ Abandoned                                                          |
| Parent          | 001                                                                  |
| 觸發            | 001 的 entropy_loss 偏低，懷疑 lr 過大造成探索不足而非 lr 過小       |
| 假設            | lr 從 3e-4 降至 1e-4 可穩定 entropy                                  |
| Action          | trial=002，僅變更 `--ppo.learning_rate 1e-4`                          |
| Outcome         | EarlyKill 於 1.2M timesteps，sharpe 1.3                              |
| **廢棄理由**    | 收斂明顯太慢；BTC 1MIN 訓練資料量大，lr 太小 budget 不夠繞 epoch    |
| 學到            | **L01**：BTC 1MIN 不要嘗試 lr < 1e-4（收斂太慢）                    |
| Children        | —                                                                    |
| TSV row         | trial=002，decision=Crash                                            |

### Node 003 — lr 提高試驗

| 欄位            | 值                                                              |
| --------------- | --------------------------------------------------------------- |
| Status          | ✓ Validated                                                     |
| Parent          | 001                                                             |
| 觸發            | 001 的 explained_variance 上升慢，懷疑 critic 學得太保守        |
| 假設            | lr 從 3e-4 提高至 5e-4 可加速 critic 收斂                       |
| Action          | trial=003，`--ppo.learning_rate 5e-4`                            |
| Outcome         | sharpe 4.51 (Δ +0.33)，dd 0.29 (Δ −0.02)，improvement +0.12     |
| 學到            | lr 還有上提空間；繼續探索 batch / ent_coef                       |
| Children        | 004, 005, 006                                                   |

### Node 004 — batch 放大

| 欄位            | 值                                                    |
| --------------- | ----------------------------------------------------- |
| Status          | ✗ Abandoned                                           |
| Parent          | 003                                                   |
| 觸發            | 003 的 value_loss 仍雜訊，希望大 batch 平滑           |
| 假設            | batch 64 → 128 可降低 value_loss variance             |
| Action          | trial=004                                             |
| Outcome         | sharpe 4.40 (Δ −0.11)，dd 0.42 (Δ +0.13) — DD 嚴重劣化 |
| **廢棄理由**    | DD 大幅劣化，suspect lr 與 batch 同向放大造成 effective step 過大 |
| 學到            | **L02**：lr 與 batch 須**反向**搭配；lr ↑ 配 batch ↓  |

### Node 007 — ent_coef 提高（基於 005）

| 欄位            | 值                                                       |
| --------------- | -------------------------------------------------------- |
| Status          | ✗ Abandoned                                              |
| Parent          | 005                                                      |
| 觸發            | 005 的 entropy_loss 趨近 0，怕 policy collapse           |
| 假設            | ent_coef 0.01 → 0.02 可救回探索                          |
| Action          | trial=007                                                |
| Outcome         | entropy_loss 在 200K timesteps 從 −0.55 跳到 −1.8 震盪    |
| **廢棄理由**    | 探索失控；clip_fraction 同步爆增至 0.6                  |
| 學到            | **L03**：lr ≥ 5e-4 時 ent_coef 不要 > 0.015              |

---

## 教訓索引（從廢棄分支提煉）

下次規劃 trial 前**必讀**此表，避免重蹈覆轍。

| Lesson ID | 通則                                                          | 來源節點 |
| --------- | ------------------------------------------------------------- | -------- |
| L01       | BTC 1MIN 不要嘗試 lr < 1e-4（收斂太慢、budget 浪費）          | 002      |
| L02       | lr 與 batch 須反向搭配；lr ↑ 必須 batch ↓ 才能維持 effective step | 004      |
| L03       | lr ≥ 5e-4 時 ent_coef 不要 > 0.015（探索失控）                | 007      |

新增 Lesson 規則：
1. 只從 ✗ Abandoned 節點提煉（成功節點通常太具體，不能直接外推）
2. 必須能描述「**什麼條件下不要做什麼**」（具備行動指引）
3. 涵蓋至少 1 個觀察證據（避免 cherry-pick 個別 trial）

**Lesson 衛生（避免索引膨脹）**：

- **壓縮規則**：同一軸上 ≥ 3 個 sibling trial 產生的同類 lesson，應合併為**一條 cross-cutting lesson**，
  不要逐 trial 各記一條。原 trial 編號保留在 lesson 的「來源」欄聚合（例：`Trial 011-013`）。
- **狀態欄**：每條 lesson 標 `status: active | retracted | amended`。
  - `retracted`：後續證據推翻；保留條目（不刪除），加註推翻來源 trial
  - `amended`：條件變了但通則仍部分有效；補充新條件
- 例：L-D10 在 baseline.md 已被 L-D12 推翻 → 標 `retracted`，不直接刪除——保留審計鏈。

---

## 維護流程（與 program.md / data_program.md / debug_program.md 對齊）

| 時機               | 動作                                                                              |
| ------------------ | --------------------------------------------------------------------------------- |
| 規劃 Step 1        | 掃 Tree 找未飽和分支 + 讀 Lesson 表決定下次方向                                   |
| 完成訓練 Step 6/9  | 在 Tree 新增節點；填觸發、假設、決策依據、Outcome                                 |
| 決策 Step 7        | 標記 Status（✓/✗/⌛/⏸）；若 ✗ 必填廢棄理由                                       |
| 觸發新教訓         | 將 ✗ 節點的廢棄理由提煉成 Lesson，加入索引表                                      |
| 合成輪 / 整合分支  | 新節點掛在多個 parent 下，記為 `合併自 [00X, 00Y]`                                |
| 階段達標 / Converge | 在當前活躍節點打勾並用框框框出該分支「終點」；後續從新根節點開始另一階段          |

---

## 檔案存放路徑

| 研究類型          | Tree 檔案                                              |
| ----------------- | ------------------------------------------------------ |
| PPO / Network / Feedback | `autoresearch/{CONFIG}/research_tree.md`        |
| Data (V2 cache)   | `autoresearch/{CONFIG}/data_research_tree.md`         |
| Debug             | `bugresearch/{CONFIG}/bug_tree.md`                    |

每個 config 一棵獨立的樹；不同 config 的 Lesson 不互通（資料特性不同）。

---

## ASCII 範本（複製使用）

```
[XXX 一句話標題]                                                {✓/✗/⌛/⏸}
 │  觸發：{父節點觀察 / 外部訊號}
 │  假設：{要驗證什麼}
 │  Action：{做了什麼變更}
 │  Outcome：{量化結果，連結 TSV row}
 │  廢棄理由：{若 ✗ 必填}
 │  學到 → L0X：{若提煉出 Lesson}
 │
 ├── [子節點 A]
 └── [子節點 B]
```
