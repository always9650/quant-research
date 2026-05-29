# Campaign Closure 模板

> Campaign 結案文件範本。存放於 `autoresearch/<config>_<theme>/closure.md`。
> **取代舊版 `summary.md` / `final_report.md` / `summary_*.md`** — 統一走 closure 模型。
> 大小目標 < 3 KB（見 [_common.md §0.1](./_common.md)）。

---

# Closure — {CONFIG} / {theme}

**Campaign**：`exp/<config>-<theme>` | **起訖**：{start_date} ~ {end_date} | **Trials**：{N} | **Final Verdict**：{Converge / Aborted / Structural-Blocker}

## 1. 冠軍參數（Keep 終態）

| 維度 | 值 | 來源 Trial |
|---|---|---|
| {param 1} | {value} | T{NNN} |
| {param 2} | {value} | T{NNN} |

> 同步更新到 [baseline.md](../baseline.md) §A 對應 config 區段。

## 2. 飽和軸

- **{軸名稱}**：在 {參數範圍} 內飽和，繼續推進無邊際收益
  - 證據：T{NNN}→T{NNN} 連續 ≥ 3 次 Refine/Noise
  - 同步更新 baseline.md §B

## 3. 新增 Lessons

| Lesson ID | 通則 | 來源 Trial | 對齊 P-RL | Status |
|---|---|---|---|---|
| L-{CAMPAIGN}-{NN} | {一行通則} | T{NNN} | P-RL-NN | active |

> 同步更新 baseline.md §C。

## 4. Open Threads（未跑完的下一步候選）

- [ ] {未驗證的假設 1} — 來自 T{NNN} reports/ 末尾
- [ ] {未驗證的假設 2}

> 若移交下個 campaign，於該 campaign closure.md 引用回本檔。

## 5. 對齊 RL 設計要領總結

| 原則 | 對齊狀態 | 證據 / 偏離後果 |
|---|---|---|
| P-RL-01 reward shaping | ✓ / ◐ / ✗ | ... |
| P-RL-04 exploration | ✓ / ◐ / ✗ | ... |
| P-RL-10 edge 證據 | ✓ / ◐ / ✗ | ... |

（10 條原則見 [rl_design_principles.md](./rl_design_principles.md)；只列本 campaign 觸發的）

## 6. baseline.md Diff

```diff
# §A 冠軍參數（{CONFIG}）
- {old_value}
+ {new_value}（來源 T{NNN}）

# §C Lesson 索引
+ L-{CAMPAIGN}-{NN} | {通則} | T{NNN} | P-RL-NN | active
```

## 7. Campaign Merge 動作

依 [_common.md §12.3](./_common.md)：

```bash
git checkout autoresearch && git merge --no-ff exp/<config>-<theme>
git checkout main && git cherry-pick <feat_commit> <docs_baseline_commit>
git branch -d exp/<config>-<theme>
```

Commit：`docs(closure): <campaign> closed — <verdict>`
