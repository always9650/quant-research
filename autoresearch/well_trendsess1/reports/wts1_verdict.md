# Verdict — well_trendsess1（完整裁決文；closure.md 為 <3KB 摘要）

> **Status: CLOSED — GateFail at P1（2026-09-17）**。零 RL、零訓練、零 frozen 讀取（dev < 2024-12-11；統計窗 2020–24）。spec 凍結 d5d2a36。
> 問題（用戶）：在「技術指標趨勢在 4h–1D 有效益」（rulelib_htf1）的基礎上，以 168h 趨勢給方向、只順勢（漲只多、跌只空）進 15min donch / zz 觸發、套 Stage 6b he / mfe 出場、分冷門 / 熱門時段，有無效益？答案：**有方向條件性、無經濟效益；時段只改變波動，不改變淨值符號。**

## 終態結論
| 項目 | 結果 |
|---|---|
| P0 | 4h ↔ 1-min 收盤逐 bit 9/9；趨勢 / 時段映射因果 9/9；mfe ≥ he / tp ≤ mfe 恆等 9/9；觸發密度與 S6 普查同量級 |
| P1 gate | **econ 0/36、indep 0/36、立案 0/36**（T ∈ {T168, Tagree} × {donch, zz} × {he_W60, he_W300, tp1, tp2} × {hot, cold} + sess_open × 2）；taker Sharpe −0.9～−4.0，maker 最高 +0.05 → 兩種成本域皆 0 |
| 順勢 vs 逆勢 | Δ gross Sharpe > 0 於 12/16 he cells、he_W300 +1.1～+1.5（N1 p 0.003–0.015）；但 Δ 來自逆勢子集每筆 −13 bps，順勢子集 gross 僅 −5～+2 bps/筆 → **趨勢過濾去掉的是壞交易，剩下的不賺** |
| 冷 / 熱 | hot − cold Δ taker 18/18 落 N2 null；cold 側較高 15/18；gross 層 he_W60 cold − hot 9/10 (src, 年) 同號、N2 兩側 p 0.003–0.062 → 時段差異真實但只在 gross 層（cold he_W60 gross +3.2～+4.5 bps/筆 = 損益兩平每腿 1.6–2.2 bps < maker） |
| mfe / tp | mfe_W300 天花板 146–168 bps/筆（未來定義）；he / tp capture ≈ 0；tp1 / tp2 劣於 he_W300 16/16（截斷贏家、保留輸家） |
| sess_open | 時段內順勢持有 taker −2.5～−4.0、maker −0.05～−1.0 vs all-day 4h 持有 taker +1.02 / +1.46（sd1 E2 第二次複現：拉短持有只增加腿數） |
| W1 獨立性 | corr 0.04–0.27 但最差 5% 日共現 1.8–4.2×、疊加 W1 ΔSharpe 全負（−0.17～−0.47） |

## 預測對照（凍結 P-1 ～ P-7）
| 預測 | 結果 |
|---|---|
| P-1 he cells taker ≤ 0.5 於 ≥ 15/16；he_W60 每筆 taker < 0 | **成立**（16/16；8/8） |
| P-2 順勢 − 逆勢 Δ gross > 0 ≥ 12/16；Δ 過 α ≤ 4/32 | **成立**（12/16；4/36） |
| P-3 hot − cold Δ net 落 N2 ≥ 30/36 對應口徑；無 cell 因時段翻正；cold ≥ hot | **成立**（18/18；0；15/18） |
| P-4 mfe ≥ 40 bps；tp capture < 0.3；tp ≤ he_W300 | **成立**（146–168；≈ 0；16/16） |
| P-5 sess_open < all-day；hot / cold 皆 < 0.5 | **成立** |
| P-6 立案 0/36 | **成立** |
| P-7 統計可見、經濟不可變現；時段只改波動 | **成立** |

## 三個可帶走的事實
1. **「跟著趨勢做」在 1–5 h 尺度的作用是止損不是獲利。** 168h 趨勢方向把 15min 突破交易分成兩半：逆勢半邊每筆 −13 bps（5 h），順勢半邊 ≈ 0。過濾器有資訊（vs placebo 趨勢 p < 0.02），但資訊的變現形式是「少虧」，順勢子集本身的 gross 付不起一腿 maker。這與 wsat1「回檔預示續跌 = 段壞掉的訊號」、L-AA01 inventory 均值回歸同構：方向已知時可辨識的是壞路徑，不是好路徑。
2. **冷門 / 熱門時段改變的是波動與逆勢虧損幅度，不是順勢期望。** hot 小時（12–17 UTC）15min 突破雙向被 fade（順 −2～−3 / 逆 −1～−2 bps @1h）；cold 小時 1h 延續 +3～+4 bps。差異在 gross 層 9/10 年同號、N2 p ≈ 0.003–0.06，但每腿損益兩平 1.6–2.2 bps 低於 maker 2 bps；加上成本後 hot − cold Δ 18/18 落 null。時段軸第五個尺度（方向已知下的段內時段）關閉。
3. **mfe 出場族只是天花板。** 未來定義的 mfe_W300 每筆 146–168 bps、hit 94–95%；任何可執行代理（k×ATR 目標）capture ≈ 0 且劣於固定時間出場 16/16 —— TP 在趨勢載體上截斷右尾、保留左尾（wv1 (d) / 6b 教材紅線同構）。

## Open thread（不立案；依 L-WSW1-01 (d) 非預註冊讀數）
- **ASIA 01–08 UTC × donch he_W60 順勢**：gross +9～+10 bps/筆、gross Sharpe 1.9–2.0、5/5 年 gross 正、8/9 幣 maker 正、maker Sharpe 1.14、**taker −1.0 / −0.7**。三個減分：(a) 小時範圍為看過剖面後所選（post-hoc）；(b) maker-only 存活，L-S6M-01 已證 K 線 / 趨勢觸發的 maker 有效成本 ≈ taker（逆選擇 −4～−8 bps 會吃掉 9 bps 的大半）；(c) 亞洲安靜時段簿深最薄（L-WS1-01），maker 成交率與逆選擇更差。**重開條件**：以 `s6m_engine.py` 1-min 穿越 maker 引擎預註冊複驗（P2），且 taker 口徑必須 ≥ 0 才算可變現——兩者皆未滿足前不進 baseline §A。

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**168h 趨勢方向已知下的段內順勢規則交易（15min donch / zz × he / tp 出場 × volume-defined 冷 / 熱時段 × 時段順勢持有）**。
- Lesson：**L-WTS1-01**（見 baseline §C-5）。

## 對用戶問題的直接回答
以技術指標趨勢（168h TSMOM）決定方向、只順勢在冷 / 熱時段做 6b he / mfe 短單：**沒有效益**。趨勢方向確實有資訊（順勢明顯優於逆勢與隨機趨勢），但它表現為「逆勢會虧 13 bps」而不是「順勢會賺」；順勢短單扣掉 taker 成本每筆 −10～−20 bps，maker 也只到 0。冷門時段（亞洲 01–08 UTC）1 小時延續比熱門時段（12–17 UTC 雙向 fade）好 5–14 bps/筆，是真實的 gross 差異，但不足以付成本；唯一值得記著的是亞洲安靜時段那條 open thread，前提是 maker 引擎複驗與 taker ≥ 0。要吃趨勢，仍是 4h 全日持有（taker Sharpe 1.0–1.5），不是切時段。

## 工具 / 資料
`tools/well_gen/wts1_{common,p0_audit,p1_run,p1_supp}.py`（import `s6_ta_scanner` / `rl1_common` / `tsmom_scan`；零模型；flag-gated 不進訓練管線）；輸出 `reports/wts1_p0_audit.md/.tsv`、`wts1_p1_trendsess.md`、`wts1_p1_cells.tsv`、`wts1_p1_supp.md`、`wts1_results.tsv`。資料 `Datas/wsat1_cache/{SYM}_1min_ohlcv.npz` + `Datas/universal/{SYM}_4hour.npy`。
