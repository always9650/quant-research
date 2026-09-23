# CHANGELOG — RLHF_Quant 研究平台

平台 = `modules/`、`configs/`、可重用 `tools/`、資料契約。版本跟著 `PLATFORM_VERSION`（SemVer）。
每條 lesson 記錄它在哪個平台版本下成立；儀器修正必在此留痕，讓 Librarian 能查「哪些 lesson 用過這個儀器」。

規則：
- **MAJOR**：資料契約或 observation 定義改變（既有 lesson 需重看）
- **MINOR**：新增儀器 / 模組，向後相容
- **PATCH**：bug 修正（列出受影響儀器與可能失效的 lesson ID）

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
