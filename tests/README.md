# tests/ — 平台（`modules/`）測試

| 放哪裡 | 測什麼 | 規則 |
|---|---|---|
| `tests/` | `modules/` 平台核心：env、broker、account、processors、params | 不讀 `Datas/`、不連 DB（合成資料）；每個改 `modules/` 的 PR 帶對應測試 |
| `tools/<instrument>/test_*.py` | 可重用儀器 | 與儀器同目錄；需要 `Datas/` 的 smoke 測試在檔頭註明 |
| `autoresearch/<campaign>/tools/` | campaign 一次性腳本 | 能跑、可重現、無 lookahead 即可 |

執行：`uv run python tests/<file>.py`。pytest 列在 `[dependency-groups] dev`（`uv run` 預設會裝）。

## 檔頭樣板（必要）

`pyproject.toml` 沒有 `[build-system]`，uv 不會把本專案安裝進環境；而直接跑腳本時 `sys.path[0]` 是**腳本所在目錄**（`tests/`），repo 根不在 `sys.path` 上。
因此每個測試檔都要先把 repo 根推進 `sys.path`，否則 `import modules.*` 會 `ModuleNotFoundError: No module named 'modules'`：

```python
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # tests/ 位於 repo 根下一層
sys.path.insert(0, str(REPO_ROOT))

from modules.params import Hyperparameters  # noqa: E402
```

`parents[N]` 的 N = 該檔到 repo 根的層數，**與 `tools/` 不同**：`tests/` 用 `parents[1]`，`tools/<instrument>/` 用 `parents[2]`（例 `tools/mcts_oracle/test_hysteresis_semantics.py`）。
