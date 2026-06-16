# cae_alloc_003 — Stage A1 RL 臂 infra 盤點（blocker）

## 1. 目標

建 34（→31）標的 (N,T,F) npy 群組檔，以 multi_long 模式跑 MaskablePPO/PPO Path A k=1 單倉輪動。

## 2. 已確認的資料契約（file_path:line 證據）

| 事實 | 證據 |
|---|---|
| MultiTargetEnv 用**最後一欄**當價格 | `multi_target_env.py:122` `current_price = npy[sym, step, -1]` |
| obs = npy **全部欄位**（不移除 OHLCV/Date） | `multi_target_env.py:99-104`（無 `_build_feature_array`，與 single 不同） |
| multi `_POSITION_STATE_DIMS=0`、obs F == npy F | `multi_target_env.py:34` |
| V3 processed 欄位順序 = `[Date, Open, High, Low, Close, Volume, …109特徵…, weekday]` | 實測；Close idx=4、**最後一欄=weekday** |
| 群組檔需 `{base}.npy`+`{base}_symbols.txt`+`{base}_dates.npy`（unix s），放 `Datas/` | `load_data.py:64-109` |

## 3. Blocker

**MultiTargetEnv 的 npy 契約與 V3 processed 輸出不相容、且從未端到端驗證：**
1. 直接用 V3 npy → 價格取到 `weekday`（最後一欄）= 完全錯誤。
2. obs 含 `Date`(~1.7e9 raw)、原始 `OHLCV`（跨標的尺度差數萬倍）→ 網路輸入全壞。

→ 確認「MultiTargetEnv multi_longShort 已實作未驗證」（plan 既述）；A1 multi_long 同樣受阻。

## 4. 解法（需用戶裁示：涉及 shared env 程式碼變更）

**最小 flag-gated 修改**（gated by 新 DataConfig flag，預設關，保留現有行為）：
- 自建 npy 佈局 = `[109 正規化特徵, Close_raw]`（F=110），丟掉 Date/原始 OHLCV/weekday-as-price 問題。
- env `_get_multi_observation` 改 `obs = npy[..., :-1]`（排除價格欄）；`observation_space` F=total−1；price 仍取 `[...,-1]`。
- 約 3-5 行、flag-gated（如 `multi_obs_exclude_price`），結案後可 cherry-pick。

**附帶決策（已採防禦性預設，可改）**：
- 池：丟 3 檔晚上市 crypto（SOL/AVAX/DOGE）→ **31 標的**（25 美股+6 crypto），共同網格 2018-06→2026（保住 train）；m_target=25。
- 方向：A1 = multi_long **long-only 選股**（「固定方向」= 恆 long；crypto 做空留 A2 multi_longShort，與 plan A1/A2 切分一致）。
- benchmark：equal-weight long-only-all（31 池）為主 gate。

## 5. 誠實提醒（成本 vs 先驗）

proc_only 109 特徵 = RL 字面 obs，cae_alloc_002 已測其 valid IC −0.001/+0.088（regime 翻、比手工差）。
RL 最佳化同一 obs→selection 映射，先驗強 NoGo。本臂價值 = 補完 sup∥RL 對照記錄 + 驗證 multi-env，
但需先改 shared env + 建 npy + 多小時 PPO（且預期需多輪調 reward）。
