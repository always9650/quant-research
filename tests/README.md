# tests/ — 平台（`modules/`）測試

| 放哪裡 | 測什麼 | 規則 |
|---|---|---|
| `tests/` | `modules/` 平台核心：env、broker、account、processors、params | 不讀 `Datas/`、不連 DB（合成資料）；每個改 `modules/` 的 PR 帶對應測試 |
| `tools/<instrument>/test_*.py` | 可重用儀器 | 與儀器同目錄；需要 `Datas/` 的 smoke 測試在檔頭註明 |
| `autoresearch/<campaign>/tools/` | campaign 一次性腳本 | 能跑、可重現、無 lookahead 即可 |

執行：`uv run python tests/<file>.py`（pytest 尚未列入依賴）。
