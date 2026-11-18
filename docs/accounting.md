# 帳務與撮合規則（`modules/account.py`、`modules/broker.py`）

> 文中以反引號標示的路徑一律以 repo 根為基準。每一節對應 `tests/test_account.py`、`tests/test_broker.py`
> 裡鎖住它的測試；改動這裡的規則，就要同時改測試與 `CHANGELOG.md`。

分工：`AccountManager` 是**純 ledger**，只記錄狀態變化（現金、持倉、均價、已實現損益、鎖住的保證金）；
所有驗證與計算（淨值、破產、能不能開倉、強平價、資金費率）都在 `Broker`。

## §1 開倉與平倉的現金流

記 `L` = 槓桿、`c` = `trading_cost_rate`、`q` = 數量、`p` = 成交價。

| 動作 | 現金變化 | 已實現損益變化 |
|---|---|---|
| 開多 `buy` | `−(q·p/L + q·p·c)` | `−q·p·c` |
| 平多 `sell` | `+(釋放的保證金 + q·(p − 多頭均價) − q·p·c)` | `+q·(p − 多頭均價) − q·p·c` |
| 開空 `short` | `−(q·p/L + q·p·c)` | `−q·p·c` |
| 平空 `cover` | `+(釋放的保證金 + q·(空頭均價 − p) − q·p·c)` | `+q·(空頭均價 − p) − q·p·c` |

- 手續費以**成交金額**計（開倉用開倉金額，平倉用平倉金額），每一腿各收一次
- 保證金 = 開倉金額 / `L`；平倉按 `平倉量 / 持倉量` 比例釋放，全部平掉時歸零
- `amount ≤ 0` 或 `price ≤ 0` 的紀錄請求一律拒絕（回傳 `False`、狀態不變）
- 建構時驗證：`initial_cash ≥ 0`、`leverage ≥ 1`、`0 ≤ margin_ratio ≤ 1`

## §2 淨值（portfolio value）

`淨值 = 初始現金 + 已實現損益 + 未實現損益`，其中未實現損益：

- 多倉：`(p − 多頭均價) × 持倉量`
- 空倉：`(空頭均價 − p) × |持倉量|`
- 無倉：0

淨值**不**從 `cash` 推得：鎖住的保證金仍屬權益。

## §3 破產判斷

下列任一成立即破產（唯一定義在 `modules/broker.py` 的 `is_bankrupt_state()`；`Broker.is_bankrupt`、`Broker.account_state()["is_bankrupt"]` 都呼叫它）：

1. `cash < 0`
2. `margin_ratio > 0` 且 `淨值 < |持倉量 × p| × margin_ratio`（維持保證金不足）
3. `trade.bankruptcy_threshold > 0` 且 `淨值 < 初始現金 × bankruptcy_threshold`

破產是 episode 的終止條件（`TradingRules.should_terminate_episode`）。

## §4 開倉量與開倉檢查

- 開倉量 = `min(淨值 × L × position_ratio / p, max_trade_volume)`，再取 `max(min_trade_size, ·)`；`p < 1e-9` 時為 0
- 已有持倉時不能再開倉（不加碼）
- 現金必須 ≥ `q·p/L + q·p·c`；`margin_ratio > 0` 時另需 `淨值 − 手續費 ≥ |開倉後持倉 × p| × margin_ratio`
- 被拒絕時 `account_state()["is_unable_to_trade"]` 為 `True`，下一次成功通過檢查後回到 `False`

## §5 逐倉強平（isolated margin）

強平價（Binance 維持保證金公式，`MMR` = `margin_ratio`）：

- 多倉：`P_liq = 多頭均價 × (1 − 1/L) / (1 − MMR)`
- 空倉：`P_liq = 空頭均價 × (1 + 1/L) / (1 + MMR)`
- 無倉或 `MMR ≥ 1`：沒有強平價

bar 內觸發：多倉 `bar_low ≤ P_liq`、空倉 `bar_high ≥ P_liq`（含等號）。觸發後以 `P_liq` 成交平掉整個部位，
episode **不**因強平而終止（是否終止仍看 §3）。

## §6 資金費率與結算 bar

- 只在 `trade.enable_funding_rate=True`、`funding_rate > 0`、有持倉、價格 > 0、且當前 bar 是結算 bar 時扣費
- 結算 bar：當前時間的 `HH:MM` **精確等於** `trade.settlement_times` 其中之一（不是時間窗）；時間缺失或無法取時間的值一律不是結算 bar（有 `.time` 卻取不出 `HH:MM` 的值，例如 `NaT`，另記一筆 warning log）
- 費用 = `|持倉量| × p × funding_rate`，**多空都付**（保守模擬）；扣 `cash` 並記入已實現損益，不動持倉

## §7 動作語意

- 動作模式（`execute`）：`long` 方向時 Buy＝開多、Sell＝平多；`long_short` 方向時 Buy 在空倉時平空、在無倉時開多，Sell 對稱
- 目標模式（`execute_target`，`target_idx ∈ {0: 空, 1: 平, 2: 多}`）：選當前狀態＝零成本 hold；反手＝同一步先平再開，兩腿各自計費；
  平倉腿成交但開倉腿失敗時停在「平」並回報失敗
- 兩種模式都先經第二道防線 `TradingRules.is_trade_allowed`（見 `docs/trading_rules.md`）
