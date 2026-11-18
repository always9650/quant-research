# 環境模式與 Action Space

> 文中以反引號標示的路徑一律以 repo 根為基準。總覽見 [`../README.md`](../README.md)。

## 環境模式（`network.env_mode`）

```
single_long              # 單一標的，僅做多
single_longShort         # 單一標的，做多 + 做空
single_long_leverage     # 單一標的，僅做多，離散槓桿
single_longShort_leverage# 單一標的，做多 + 做空，離散槓桿
multi_long               # M 個標的，僅做多
multi_longShort          # M 個標的，做多 + 做空
multi_long_leverage      # M 個標的，僅做多，離散槓桿
multi_longShort_leverage # M 個標的，做多 + 做空，離散槓桿
```

`SingleTargetEnv` 處理 `single_*` 模式；`MultiTargetEnv` 處理 `multi_*` 模式。

## Action Space 矩陣

gym space 統一為 `MultiDiscrete`（action 為 `np.array`，格式一致）。
`trading_direction` 參數控制做多/做空方向（預設 long）。

| mode                        | input       | heads                      | gym space                      | mask                                    | RL algo     |
| --------------------------- | ----------- | -------------------------- | ------------------------------ | --------------------------------------- | ----------- |
| `single_long`               | `(T, F)`    | action                     | `MultiDiscrete([3])`           | position → mask buy/sell                | MaskablePPO |
| `single_longShort`          | `(T, F)`    | action                     | `MultiDiscrete([3])`           | position → mask buy/sell                | MaskablePPO |
| `single_long_leverage`      | `(T, F)`    | action + leverage          | `MultiDiscrete([3, N_lev])`    | position → mask buy/sell；leverage 全開 | MaskablePPO |
| `single_longShort_leverage` | `(T, F)`    | action + leverage          | `MultiDiscrete([3, N_lev])`    | position → mask buy/sell；leverage 全開 | MaskablePPO |
| `multi_long`                | `(M, T, F)` | target                     | `MultiDiscrete([m])`           | 無（mask 全 True）                      | PPO         |
| `multi_longShort`           | `(M, T, F)` | target + action            | `MultiDiscrete([m, 3])`        | conditional（見下）                     | MaskablePPO |
| `multi_long_leverage`       | `(M, T, F)` | target + leverage          | `MultiDiscrete([m, N_lev])`    | 無（mask 全 True）                      | PPO         |
| `multi_longShort_leverage`  | `(M, T, F)` | target + action + leverage | `MultiDiscrete([m, 3, N_lev])` | conditional（見下）                     | MaskablePPO |

**single 系列 mask 規則（action 維度，根據 trading_direction 分支）**：

```
trading_direction = "long"（Long only）：
  position > 0：mask buy（已多倉，不能再買）
  position == 0：mask sell（無倉，不能賣出）
  → 有效 action 序列：buy → sell → buy → sell ...

trading_direction = "long_short"（Long-Short）：
  position > 0（多倉）：mask buy（不能再開多倉）
  position < 0（空倉）：mask sell（不能再開空倉）
  position == 0：action 全開
```

`single_long` 與 `single_longShort` 共用相同 action space；`single_long_leverage` 與 `single_longShort_leverage` 亦同。差異僅在 `trading_direction` 參數，`action_masks()` 內部根據此參數走不同分支。

**multi_longShort / multi_longShort_leverage conditional mask 規則（action 維度）**：

- 連續兩次選到同一個標的物時：
    - position == 0 → 不需要 mask
    - position > 0 且上次 action 為 buy or hold → mask buy（不能繼續買）
    - position < 0 且上次 action 為 sell or hold → mask sell
- leverage 維度：永遠全開（包含 hold 時可調整 leverage）

MaskablePPO flat mask 結構：

```
# MultiDiscrete([m, 3])：
[True * m,                      # target：永遠全開
 mask_sell, mask_buy, mask_hold] # action：conditional

# MultiDiscrete([m, 3, N_lev])：
[True * m,                       # target：永遠全開
 mask_sell, mask_buy, mask_hold, # action：conditional
 True * N_lev]                   # leverage：永遠全開
```

Leverage 離散化：`leverage_levels = (1, 5, 10, 20, 50, 100)`，N_lev=6。

## Episode 生命週期（`SingleTargetEnv`，單元測試鎖住）

以下各節由 `tests/test_env.py` 逐條鎖住；改動行為時先改這裡、再改測試。

### §E1 reset

- `reset()` 回傳的 observation 形狀等於 `observation_space.shape` = `(slide_window, total_feature_dim + 2)`；
  最後 2 維是 `[position_flag, unrealized_pnl_pct]`，reset 後（尚無持倉）皆為 0
- `current_step` 從 `slide_window` 開始（未開隨機起點時）；帳戶回到初始現金、無持倉；`trade_log` 與淨值歷史清空
- 資料長度小於 `slide_window`、或未設定資料 → `ValueError`；未 `reset()` 就 `step()` → `ValueError`

### §E2 動作遮罩（事件式動作 sell=0／buy=1／hold=2）

- `hold` 永遠合法
- `trading_direction="long"`：無倉 → 可 buy；持多 → 可 sell
- `trading_direction="long_short"`：無倉 → buy、sell 皆可；持多 → 只能 sell（平多）；持空 → 只能 buy（平空）
- `action_masks()` 長度 = 3 ＋ 其餘 MultiDiscrete 維度的大小總和（`*_leverage` 模式的槓桿維度全部為 `True`）

### §E3 step

- 每次 `step()`：`current_step` 加 1，`trade_log` 與淨值歷史各多 1 筆；淨值歷史的最後一筆等於當下以收盤價計的 `portfolio_value`
- observation 最後一列的 `position_flag` = 當下持倉的正負號（多 1、空 −1、無倉 0）
- 以當根 `Close` 成交

### §E4 episode 結束條件

- **truncated**：下一步已超出資料尾端（`current_step + 1 >= len(data)`）
- **terminated**：破產（見 [`accounting.md`](accounting.md) §3）或上一次開倉被資金／保證金檢查拒絕；
  終止那一步的 reward 加上 `bankruptcy_penalty + (淨值 − 初始現金) / 初始現金`
- 結束後再呼叫 `step()`：不推進、reward 0、`terminated=True`，要求重新 `reset()`
