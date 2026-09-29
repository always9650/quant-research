# 平台版本與儀器追溯

## 1. `PLATFORM_VERSION`（repo 根）

SemVer。規則見 [CHANGELOG.md](../../CHANGELOG.md)：MAJOR = 資料契約／observation 定義變（既有 lesson 需重看）；MINOR = 新儀器；PATCH = bug 修正（列受影響儀器與 lesson）。
`modules/` 或資料契約的 PR **必須** bump 版本並寫 CHANGELOG，缺即 CodeReviewer HIGH。

## 2. 每條紀錄都帶三個 hash

| 欄位 | 內容 | 誰填 |
|---|---|---|
| `code_hash` | 產生該讀數的 commit（`git rev-parse --short HEAD`，訓練啟動前） | 報告產生器／執行者 |
| `data_manifest_hash` | 該 trial 用到的 `Datas/MANIFEST.yaml` 條目 sha256 | 執行者 |
| `platform_version` | `PLATFORM_VERSION` 內容；1.0.0 前的歷史用 `"<1.0.0 (<commit>)"` | 執行者／Librarian 回填 |

歷史回填：report 的 `code_hash` ≈ `git log --diff-filter=A --format=%h -- <report path>`（exp commit 是原子的，近似可靠）。

## 3. `instrument_fixes.yaml`（Librarian 與研究工程師共同維護）

```yaml
- fix_commit: 0b5aac7
  date: 2026-08-18
  instrument: tools/mcts_oracle/dh_ce_probe.py
  bug: close_time 錯位 → 15 天特徵 lookahead
  affected_lessons: [L-S1-..., L-S2-...]      # 由 Librarian 查 lessons.yaml 的 instruments 欄回填
  corrigendum: autoresearch/btcusdt_1min_mcts_oracle/reports/...
  note: >-                                    # 選填：判定範圍與精確性保留
    affected_lessons 為空時**必填**理由（零污染／該階段未抽 lesson／淨效果為零）。
```

流程：儀器修正 PR merge → CHANGELOG PATCH 條目 → 研究工程師開 `[Librarian] 儀器修正 <commit>` issue →
Librarian 查所有 `instruments` 含該儀器的 lesson，標 `invalidated_by` → HypothesisLead 決定是否重測（不自動重跑）。

`affected_lessons` 是 fix ↔ lesson 的**多對多**正本；lesson 的 `invalidated_by` 是單一「需重看」旗標，
一條 lesson 被多筆 fix 命中時指向最早且最 material 的那筆（其餘仍留在各 fix 的 `affected_lessons` 裡）。
`affected_lessons: []` 不等於「無後果」——多數儀器 bug 在讀數 commit 前就被守衛攔截（零污染），
或其受害階段未被抽成 lesson；理由寫在 `note`，避免未來重新爭論。

## 4. 儀器的定義

「儀器」= 產生讀數的可重用程式：probe、adjudicator、label generator、replay、env。
campaign 一次性腳本（`autoresearch/<campaign>/tools/`）證明可重用後才晉升 `modules/` 並納入版本。
