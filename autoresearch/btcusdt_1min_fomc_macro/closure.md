# Closure — btcusdt_1min FOMC × macro

> **Status: CLOSED — GateFail（2026-06-10）**。三 gate（Phase 0 方向 / 0b 波動·順勢 / 1 blackout
> overlay）一致：FOMC 對 BTC 有**穩健的波動效應、但無穩健的可交易方向 edge**，且唯一可機械
> 導出的風險 overlay 打不過自身成本。FOMC-specific 槓桿耗盡（surprise 軸未測，見下）。

## 終態結論

使用者假設「FOMC 利率決議 → BTC 避險方向走勢」。兩種框架皆測：
(a) 決議內容當特徵（Phase 0），(b) FOMC 當純時間錨、不用決議內容（Phase 0b/1）。

| gate | 方法 | 結論 |
|---|---|---|
| Phase 0 | 方向 CAR + permutation（日級/intraday，依 hike/cut/hold 分組） | 表面 intraday +19–47bps p=0.007–0.012，但 **去 2020–21 牛市後翻負、median≈0、%pos≈40–50%、逐年正負交替** → 方向 edge 是 regime 假象，非 FOMC 效應 |
| Phase 0b | 波動 RV ratio + 順勢（條件於已實現突破方向）+ 避開 | **波動穩健**：post RV=baseline 1.9–2.5×、77–82% 事件噴。**順勢不可交易**：最佳窗淨值<14bps 成本、去牛市翻負。**避開=純風險縮減非 alpha** |
| Phase 1 | blackout overlay model-free A/B（net Sharpe） | ΔSharpe **−0.027（full）**、ex-bull ±0.01 翻號＝雜訊；窗佔 0.185% 撼不動；overlay 自身 124 趟成本抵消避開的變異 → **不值整合** |

**橫跨方向/波動/overlay 三框架：FOMC 的唯一穩健事實是「2× 波動」，但波動是噪音波動
（方向不可預測），可交易產物為零。** 與 [[mcts_v5_bigwindow]] closure（OHLCV edge<成本）、
mcts_oracle root cause A（observation 缺訊號）的大 pattern 一致。

## 關鍵機制（新增）

- **方向 event-study 的 regime 陷阱**：permutation p 測「平均 vs 隨機日期平均」，**擋不住平均被
  非穩態 regime（2021 牛市）灌爆**。~60 離散事件必須加 median / %pos / 去牛市 / 逐年四道穩健度
  檢查，單看 permutation p 會誤判（p=0.007 的訊號去牛市後翻負）。
- **波動穩健 ≠ 可交易**：排程 macro 事件的 vol spike 幾乎必然（regime-robust），但「噪音波動」
  無方向、且窗極小（0.185% 時間）+ overlay 自身成本 → 風險 overlay 也打不過成本。

## 冠軍參數 / 飽和軸

- **無冠軍**（GateFail）。standing baseline 不變。
- 飽和軸（本 campaign 新確認）：**FOMC 日曆/決議/時間錨的方向 edge**——decision-content、
  realized-breakout-momentum、blackout-overlay 三路皆 < 成本或非穩健。

## 新增 Lesson（baseline.md §C 候選）

- **L-FOMC01**：FOMC 方向 CAR 在 BTC 出 permutation 帶（intraday +19bps p=0.007）但**完全是
  2020–21 牛市離群假象**（去牛市翻負、%pos 40%）→ 小樣本 event-study 必加 median/%pos/regime
  四檢查；`principle: P-METHO-03(3)`（對抗驗證）。
- **L-FOMC02**：FOMC 後 BTC RV=baseline 1.9–2.5×（77–82% 事件，穩健），但**波動無方向**
  （順已實現突破 net<成本）→ 波動穩健不等於可交易；`principle: P-RL-10`。
- **L-FOMC03**：FOMC-blackout overlay ΔSharpe≈雜訊（−0.03~+0.01）；窗佔 0.185%+ 自身成本
  抵消 → 風險 overlay 須「base 有 edge + 高槓桿尾險」才談得上；`principle: P-RL-03`（成本 binding）。

## 可重用資產

- `Datas/FOMC_events.csv`（67 事件權威表：date/announce_utc/decision/change_bps/upper_after/
  meeting_type；決議由 target-upper 序列校正，剔除 QE 非會議日，含 2 緊急行動）。
- `tools/fomc/build_events.py`（事件表生成 + 一致性檢查）。
- `tools/fomc/event_study.py`（方向 CAR + permutation + 穩健度分解）。
- `tools/fomc/vol_study.py`（RV ratio + 順勢/反轉 + 避開）。
- `tools/fomc/blackout_backtest.py`（overlay model-free A/B）。
- **方法論**：小樣本離散事件研究的四道穩健度 gate（median/%pos/去 regime/逐年）。

## 下一步 roadmap

- **surprise 軸（唯一未測 FOMC 槓桿）**：理論驅動是 actual−expected 意外，非日曆。需 Fed funds
  futures / OIS implied 真實序列（P-METHO-03(1)）。**但先驗：方向 edge 受 regime 主導已三度應驗，
  surprise 仍 ~60 事件 + 秒級反應，先驗勝率低**——除非有強理由，建議優先級低於下項。
- **連續 macro（推薦）**：DXY/殖利率/funding 每根 bar 有訊號，統計力遠勝 60 離散事件，是 v5
  closure 指的 cross-asset 方向。FOMC 可作其中一個 regime tag。
- 高槓桿尾險：若日後跑 50–100× 且 FOMC 窗爆倉，blackout 可作純尾險護欄（非 edge）。

相關：[[mcts_v5_bigwindow]] closure、`../btcusdt_1min_mcts_oracle/closure.md`、
[[project_exposure_cost_axes_exhausted]]、[[feedback-ic-mi-not-dominant]]。
