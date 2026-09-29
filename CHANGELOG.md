# CHANGELOG — RLHF_Quant 研究平台

平台 = `modules/`、`configs/`、可重用 `tools/`、資料契約。版本跟著 `PLATFORM_VERSION`（SemVer）。
每條 lesson 記錄它在哪個平台版本下成立；儀器修正必在此留痕，讓 Librarian 能查「哪些 lesson 用過這個儀器」。

規則：
- **MAJOR**：資料契約或 observation 定義改變（既有 lesson 需重看）
- **MINOR**：新增儀器 / 模組，向後相容
- **PATCH**：bug 修正（列出受影響儀器與可能失效的 lesson ID）

## 1.3.0 — 2026-09-24

補回 2026-09-21 整併漏掉的 `autoresearch` 尾端 15 個 commit（`archive/autoresearch-20260921` 停在 `48b9042`，
well_bcretest1 同日結案的 commit 沒進 main）。平台面的變更（向後相容，預設行為逐 bit 不變）：

- `modules/env/base_trading_env.py`、`modules/params.py`：flag-gated `run.random_episode_start` /
  `run.min_episode_len`——train env 的 episode 起點於 `[slide_window, N − min_episode_len]` 均勻抽樣
  （env `np_random`），obs buffer 以 `[t0 − slide_window, t0)` 填充；另支援診斷用
  `reset(options={"episode_start": t0})`。預設 False，eval / valid env 不受影響（smoke sha256 old == new）。
  起因：L-S6B-03「固定起點 → 起點記憶」的儀器缺口
- `tools/mcts_oracle/s6b_transition_timing.py`：`--train-windows / --window-len / --exclude-front / --shift-null`
  （K 個隨機 train 窗、Poisson chance 基準、circular-shift recall null）；預設參數重現原模式
- 新增 `tools/well_gen/wbr1_p1_sep.py`（raw-vs-feature 可分性 probe）與 `tools/mcts_oracle/test_wbr1_random_start_smoke.py`

HH-37 審查後補上的兩道 fail-fast（旗標開啟才會到達的路徑，預設關時逐 bit 不變）：

- `min_episode_len` 大到抽樣區間為空（`n − min_episode_len <= slide_window`）時 `raise ValueError`，
  不再靜默退回固定起點——靜默降級正是 L-S6B-03 要修掉的狀態，訓練會照跑而報告照寫「已開隨機起點」
- `MultiTargetEnv.reset()` 不走 base reset，旗標在 `multi_*` env_mode 下無實作；開啟時
  `raise NotImplementedError` 而非靜默無效。`run.random_episode_start` 僅 `single_*` env_mode 生效
- `test_wbr1_random_start_smoke.py` 新增 `--expect-train / --expect-valid`：摘要比對由腳本判定並以非 0 退出，不靠人眼比 hex
- 新增 `tests/test_random_episode_start.py`（HH-44 HIGH）：合成資料、不讀 `Datas/`、不連 DB，涵蓋兩道 raise、
  旗標關閉時的固定起點（single / multi 皆測）、起點區間與 seed 可重現性、obs buffer 對齊 `[t0 − sw, t0)`

受影響 lesson：無（新儀器）。L-WBR1-01 的讀數產生於上述 commit（`9ed6411` / `170e331`），
`platform_version` 記 `"<1.0.0 (9ed6411)"`。`feat/random-episode-start` 為同一組程式碼的 rebase 版，本版 merge 後即被取代。

## 1.2.0 — 2026-09-23

`data_manifest_hash` 改為**在合併實際執行前就算得出來**：打包檔條目改用「成員身分」
（`sha256("<成員路徑>|<成員 sha256>" 逐行)`）參與 hash，不再用打包檔自己的 sha256。
打包檔自身的 sha 移到 `file_sha256`（apply 後才有值），`size_bytes` 未實體化時為 `null`
（改由 `members_bytes` 記成員總和）。

起因：HH-16 正式合併時發現 dry-run 與 apply 的 hash 不同——dry-run 階段 `.npz` 還不存在，
4 個 pack 條目的 sha 是空字串。這違反 `data_manifest_hash` 的用途（`campaign.yaml` 要在**開跑前**比對），
而且 `.npz` 的壓縮位元組會隨 numpy／zlib 版本漂移，換台機器重打包就對不上。

版號取 MINOR 而非 MAJOR：`principles/data_contracts.md` §4 的欄位與用途不變，只是把「算不出來的定義」
換成「算得出來的定義」；目前沒有任何 lesson 引用過舊的 hash 值（正本 2026-09-23 才首次產生）。
既有正本不需重產，重跑一次冪等 `--apply` 即可刷新 `MANIFEST.yaml`。

## 1.1.0 — 2026-09-23

新增儀器 `tools/data_manifest/`（向後相容，無既有 lesson 受影響）：跨機 `Datas` 合併器。
把 research-datas 分享的 `_incoming/<host>/Datas/` 併成正本 `Datas/` + `MANIFEST.yaml`，
實作 `principles/data_contracts.md` §4：sha256 去重、同路徑異內容加 `.<host>` 後綴並標 conflict、
同**子目錄**小檔（< 1 MB 且 ≥ 100 個）打包成 `.npz`（根目錄預設不打包，避免既有程式碼直接引用的
`Datas/<symbol>…` 消失；`--pack-root` 可明示打開）、寫入冪等（暫名 rename）。
`data_manifest_hash` 只由「路徑 + sha256」決定，供 `campaign.yaml` 開跑前比對。

## 1.0.0 — 2026-09-21

基準版。三條長分支（`autoresearch` / `tw-daily` / `tooling/device-bench`）整併進 `main`（`a6078c6`），
舊 tip 封存為 `archive/*-20260921` tag。此前的 lesson 一律視為 `platform_version: "<1.0.0 (<commit>)"`。

已知歷史儀器修正（影響 lesson 標記，供 Librarian Pass 2 起點）：
- `0b5aac7` dh_ce_probe close_time 錯位（15 天特徵 lookahead）→ Stage 1/2/2b corrigendum
- `176a88a` s6 sr_breakout level 以前收為參考（原 cur-close 使突破不可滿足）
- Stage 6b post-hoc（`2bbcc83`）：BC 克隆率 0.99 為 episode 固定起點記憶 → 克隆率宣稱一律改轉換層 + chance baseline

> Pass 2 已完成（2026-09-29，HH-84）：上面三條連同其餘 15 筆已梳理進
> [`autoresearch/instrument_fixes.yaml`](autoresearch/instrument_fixes.yaml)（2026-05-07 ～ 2026-09-18，共 18 筆），
> 18 條 lesson 的 `invalidated_by` 已回填。該檔是儀器 bug 時間線的正本，本節僅留歷史入口。
> 註：`2bbcc83` 是**發現**件，對應的儀器修正記為 `9ed6411`（flag-gated 隨機 episode 起點）。
