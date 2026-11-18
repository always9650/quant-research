# tests/ — 平台（`modules/`）測試

| 放哪裡 | 測什麼 | 規則 |
|---|---|---|
| `tests/` | `modules/` 平台核心：env、broker、account、processors、params | 不讀 `Datas/`、不連 DB（合成資料）；每個改 `modules/` 的 PR 帶對應測試 |
| `tools/<instrument>/test_*.py` | 可重用儀器 | 與儀器同目錄；需要 `Datas/` 的 smoke 測試在檔頭註明 |
| `autoresearch/<campaign>/tools/` | campaign 一次性腳本 | 能跑、可重現、無 lookahead 即可 |

## 執行

一律用 pytest（`pytest`、`pytest-xdist`、`pytest-cov` 在 `[dependency-groups] dev`，`uv run` 預設會裝）：

```bash
uv run pytest tests/test_broker.py                  # 單檔
uv run pytest -n auto --cov=modules \
  --ignore-glob='*forward_freeze*' --ignore-glob='*data_manifest*'   # 與 CI 相同
```

`pyproject.toml` 的 `[tool.pytest.ini_options] pythonpath = ["."]` 會把 repo 根放進 `sys.path`，
所以測試檔直接 `from modules.params import Hyperparameters` 即可，**不要**再手動 `sys.path.insert`。
測試寫成 `test_*` 函式（需要多組輸入就用 `pytest.mark.parametrize`），不要在模組層呼叫 `sys.exit` 或自帶 `__main__` 執行清單——
pytest 收集時會 INTERNALERROR，或讓兩種跑法的結果分岔。

## 寫測試的慣例

- 每個測試的 docstring 寫明它鎖住的是哪條規則，並引用 `docs/` 的對應段落（例：`docs/accounting.md §5`）。
  規則還沒寫進 `docs/` 時，先補文件再寫測試
- 覆蓋率門檻在 `pyproject.toml` 的 `[tool.coverage.report] fail_under`，設在實測值附近；
  補了測試就把門檻往上調，不要為了過門檻寫沒有斷言的測試
