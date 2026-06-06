# B 類 IC/MI 研究 campaign — 收尾總結（CLOSURE）

> Branch: `feat/bclass-ic-mi-features`（FF 合入 `autoresearch`）｜ 2026-06-05 ~ 06-06
> 來源：`autoresearch/research_audit_todo.md` B 類 ｜ 主戰場：btcusdt_1min
> 紀律：B 類只到 **Layer 1 IC/MI 對比**（不接 Phase B 短訓）；版本專屬項在**該版本**量 IC。

## 1. 範圍與成果

audit B 類 10 項 + 3 個版本專屬平行項，**全數完成**：

| # | 改動 | 結果 | 類型 | 版本 | obs 變化 |
|---|------|------|------|------|---------|
| B6 | `Return_N` 去 `.abs()` | Test \|IC\| 0.002→0.025 跨 strong_test（均值回歸） | 得 alpha | v2+共用 | 值變 |
| B8 | `BB_Position_Momentum_{w}` per-window | 三欄去冗餘複製 + 消 KeyError | bug 修復 | v2+共用 | 值變 |
| B1 | `Autocorr_State` 移除 | Close/Returns 兩輸入皆 no-power | 死特徵清除 | v2+共用 | −4 |
| B2 | `Hurst_100` 移出輸出、保互動 | no-power 但餵高 IR `Momentum_x_Hurst` | 外科手術 | v2+共用 | −1 |
| B3 | `Regime_Quadrant` one-hot | 訊號真實（趨勢均值回歸）非序數假象 | 表徵改善 | v2+共用 | +9 |
| B7 | `Gap_Volatility` 相對範圍 | 穩態修好（×2.8→去耗），IC 仍 no-power | 穩態衛生 | v2+共用 | 值變 |
| B10 | 長窗具名 config | 252 早完成；補 200→`momentum_regime_ma_window` | 參數化 | v2+共用 | 不變 |
| B4 | spectral 降級三項 | IC+MI 雙證 no-power，留 Band_Power_Ratio | 降級 | **v4** | −3 |
| B1-HLC3 | `Autocorr_HLC3_State` 移除 | 同 B1（用 HLC3 價格 bug），兩輸入 no-power | 死特徵清除 | **v3** | −3 |
| B5 | HLC3 共線家族精簡 | 10 個 BB/RSI/Momentum_HLC3 \|r\|≥0.95 冗餘 | 共線精簡 | **v3** | −10 |
| B9 | 資料衛生 | purge(預設0) + 35 缺口實證全真停機 + embargo 文件 | 資料切分 | 全 | 不變 |

observation 維度淨變化：**v2 76→78**（B1−4/B2−1/B3+9）；**v3 →94**；**v4 111→108**。

## 2. 跨項主題發現

- **BTC 1-min 是均值回歸結構**：B6（signed Return 負 IC）+ B3（多頭象限負/空頭正）兩條獨立證據一致。
- **no-power 特徵普遍**：Autocorr、Hurst、spectral、Skew/Kurt_HLC3 皆 IC<0.02 且（spectral）MI≈0 → 呼應 [[project_ohlcv_composite_ic_ceiling]] 的「單因子 |IC| 天花板 ~0.06、缺 edge」。
- **HLC3 平行通道幾乎無增益**：technical HLC3 與 Close 版 |r| 0.95–0.999 共線；statistical HLC3 no-power。
- **資料 99.79% 完整**，0.21% 缺失全為合法交易所停機（無資料可補）。

## 3. 方法論收穫（可重用）

1. no-power 判定可加測 **MI** 確認非「IC 漏掉的非線性」。
2. **共線精簡**用 feature-feature corr（非 IC）；高共線+同 IC = 冗餘複製，砍 mirror 留主版不丟訊號。
3. **穩態修正** IC 量不出來（Spearman 局部 rank 不變），需量跨期分布漂移。
4. **「下載補洞」前先驗資料存在性**——交易所停機期間根本無 K 線。
5. 每批 POST 即下批 PRE；shape 變更時同步檢查 `Fit_Model.yaml` drop_column 維度算術。

## 4. 新增工具（tools/feature_diagnostics/ + tools/）

| 工具 | 用途 |
|------|------|
| `ic_dump.py` | 完整 per-feature IC → CSV（補標準工具只印 Top-20） |
| `collinearity_hlc3.py` | HLC3 vs Close 對應版 feature-feature 共線量測 |
| `fill_data_gaps.py` | 缺口探測 + Binance 公開 klines 補洞可行性（免 .env key） |
| (`ic_composite.py`) | 複合/XGBoost IC（並行加入） |

## 5. 落地形式與後續驗證

- 所有 feature 改動**直接改共用 core（不 flag-gate，用戶拍板）**；behavior-preserving 項（B10/B9 預設）已驗 0 IC 差異。
- ⚠️ **尚未 RL 驗證**：B 類紀律只到 Layer 1。feature 值/shape 改動對 RL valid metric 的實際影響需 Phase B 短訓確認（升 main 公佈前建議）。
- ⚠️ **mcts_oracle 工具** hardcode 部分被移除/改名的欄（`Regime_Quadrant_100`、`RSI_HLC3_*`、`Autocorr_HLC3_*`）；讀 cache 故無立即破壞，重建 cache / 重啟 MCTS 需更新欄名。
- ⚠️ **v2/v3 cache** 仍為舊欄；進 Phase B 訓練前需以 `process2npy.py` 重建。

## 6. 升級路徑

- **autoresearch**（研究起點）：全部 FF 合入 → 未來研究繼承乾淨特徵。
- **main**（公佈分支）：見同目錄 cherry-pick 評估；behavior-preserving（tools/B9/B10/docs）可先升，feature 值/shape 改動建議 RL 驗證後再升。
