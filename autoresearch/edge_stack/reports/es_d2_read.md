# es_d2_read — 第四口井 W4（cross_asset_equity）擴大重疊矩陣（D2，路線 B）

> 日期：2026-08-31　|　spec：`PROMPT_edge_stack.md` §6（P-ES-5..8 分析前凍結，commit 8d571f5）
> 工具：`tools/edge_stack/es_d2_build_series.py`（重建+對帳）、`es_d2_analyze.py`（讀數；數學逐字複用 D1）
> 紀律：**零新 frozen 讀取**——W4 逐字複用 `equity_g4.basket()`／`wf_vol_parity()`（cross_asset_equity
> closure 明載「無 frozen-OOS 加冕」，全序列為因果 walk-forward）。裁決狀態註記見 spec §6 開頭。

## 0. 最重要的結構性發現（讀數前置）

**W4（美股 equity sleeve）與 W2（cross_asset_alloc tilt）不是獨立井——W2 的 34 標的 book 內含
25 檔美股、方向同為 TSMOM 規則，與 W4 的 20 檔（EQUITY_POS）大量重疊同一批載體資產。**

- 相關 +0.228/+0.297（562 天，p≈0）、左尾共現 **2.94×** 超 shift-null p95——兩讀數同指共享美股
  慢速動量書。spec §6.3 的 P-ES-5/6 以 cae_003 的 crypto×equity 交叉塊 ρ̄≈0.05 為依據，
  但那是 crypto 對 equity；**W2 不是 crypto 井，是「crypto+equity 混合 book」**——預測的參照系錯了。
- 含義：**井的計數必須按載體資產去重**。把 cross_asset_equity 當第四口井，實際上是把 W2 的美股
  sleeve 再算一次。真獨立軸目前只有三條：crypto 動量（W1）、美股動量（W4≈W2 的主要成分）、
  進場規則棄權過濾（W3，仍零重疊不可量測）。

## 1. 重建對帳（spec §6.1：<10% 才進讀數）

`_es_d2_recon.tsv`：**7/7 PASS，誤差 ≤0.03%**（cae_004 L=250 三個 cost 列的 equity_sharpe /
vp_walkfwd_sharpe + crypto_sharpe 全中）。W4 主序列 = equity20 L=250/H=20 net@5bps，
6401 天（2000-12-29→2026-06-15）；W4′ = 2-basket vp_WF，1984 天。

## 2. 讀數（`es_d2_{corr,tail,stack,freq}.tsv`）

### 2.1 相關矩陣擴充

| pair | 窗 | n | Pearson | Spearman | 判讀 |
|---|---|---|---|---|---|
| **W4×W1** | 2024-12-11→2026-06-11 | 375 | **−0.092** | −0.031 | 去相關真實（crypto vs equity 動量）✓ |
| **W4×W2** | 2024-01-11→2026-04-09 | 562 | **+0.228** | **+0.297**（p≈0） | **共享美股載體，非獨立** |
| W4′×W1（機制對照） | 同 W1 窗 | 375 | +0.126 | −0.023 | 同源膨脹低於預期（vol-parity 稀釋） |
| W4′×W2（補充） | 同 W2 窗 | 562 | +0.420 | +0.413 | 2-basket 與 W2 更同源（雙 sleeve 皆重疊） |
| W4(sel)×W3（補充） | 2018-07-10→2021-12-31 | 191 | +0.077 | +0.101 | 不顯著；selection caveat 窗不入裁決 |

### 2.2 左尾共現（q10）

| pair | cooc | 獨立 null 倍數 | shift-null p95 | 超 p95？ |
|---|---|---|---|---|
| W4×W1 | 0.0080 | **0.78×** | 0.0187 | 否（尾部獨立）✓ |
| **W4×W2** | 0.0302 | **2.94×** | 0.0160 | **是**（接近 L-PD01 3–5× 假分散帶下緣） |
| W4(sel)×W3（補充） | 0.0209 | 1.91× | 0.0238 | 否 |

### 2.3 三井 equal-risk 疊加（W1+W2+W4；W3 仍零重疊）

| 量 | 值 |
|---|---|
| 疊加窗 | 2024-12-21→2026-04-09（475 天；union 行事曆，W4 非交易日補 0，√365） |
| **Sharpe_stack3** | **0.622** |
| Sharpe_stack2（W1+W2，D1 口徑同窗） | 0.241 |
| 單井 normed 同窗：W1 / W2 / W4 | 0.298 / 0.021 / **0.932**（W4 自身交易日、√252） |
| **stack3 > max(單井)？** | **否**（0.622 < 0.932，ratio 0.67） |
| stack3 > stack2？ | 是（+0.38，W4 注入增益真實） |
| ρ pairwise（12/14/24）/ ρ̄ / N_eff | −0.125 / −0.057 / **+0.315** → ρ̄ 0.044 → **N_eff 2.76**（<3，W4×W2 同源拖累） |
| 敏感度（weekdays inner、√252） | 0.316（週末 crypto 損益剔除後 W1 貢獻縮水；兩口徑同向：不勝最佳單井） |

⚠ **Selection caveat（spec §6.4 預登記）**：W4 非 frozen held-out（L=250 全歷史選出），其 2024+
段 0.932 恰在 closure 記載的爆發集中期（2024/2025/2026）——此數字可能高估。但 caveat 雙向切割：
不能拿有 caveat 的 W4 加冕，同樣不能拿它立疊加案。

### 2.4 頻率帳

W4 自身 0.43 單/週（sign 翻轉；basket rebalance 日 1.47/週但多數零單）；
stack（W1+W2+W4）18.0 次/週——達標不變，仍全由 W1 廣度承擔。

## 3. P-ES-5..8 逐條裁決

| 預測 | 裁決 | 依據 |
|---|---|---|
| **P-ES-5** W4×W1、W4×W2 皆 \|ρ\|<0.15；W4′×W1>0.3 | **半否證** | W4×W1 −0.09 ✓；**W4×W2 +0.23/+0.30 否證**（機制=W2 book 含同批美股）；W4′×W1 +0.13 亦否證（vol-parity 稀釋高估） |
| **P-ES-6** 左尾 <2× 且不超 shift p95 | **半否證** | W4×W1 0.78× ✓；**W4×W2 2.94× 超 p95 否證**（同上機制） |
| **P-ES-7** stack3 > max(單井) | **否證** | 0.622 < 0.932；但 stack3 > stack2（+0.38）與 > W1（0.298）——注入增益真實，仍輸最佳單井（D1 P-ES-3 同構：等權稀釋強井） |
| **P-ES-8** W4 <1 單/週；達標仍由 W1 | **成立** | 0.43 單/週；stack 18.0/週 |

## 4. spec §6.4 裁決形狀套用

- 「P-ES-5 成立＋P-ES-6 不觸假分散＋P-ES-7 成立 → 疊加立案」：**不觸發**（三條件全不滿足於 W2 對）。
- 「P-ES-7 再度否證 → equal-risk 疊加軸於現有井收口」：**觸發**。D1（W1+W2）與 D2（W1+W2+W4）
  兩輪、兩種井組合、兩種行事曆口徑，equal-risk 等權疊加皆 < max(單井)——**結構原因一致：等權把
  資本攤到弱井/弱窗上，去相關（N_eff 2.3→2.76）不足以補償**。疊加軸（等權 equal-risk 形式）就
  現有井收口；權重優化屬下一階段且前提（stack≥max single 的鄰域）未成立。
- 對帳剔井：不觸發（7/7 PASS）。

**D2 主結論**：路線 B 的答案是「**第四口井不是井**」——cross_asset_equity 與 cross_asset_alloc
共享美股載體（相關+左尾雙證據）；真獨立軸僅 crypto 動量 / equity 動量 / W3 棄權過濾三條，
其中 W3 仍因窗零重疊不可量測。**三井獨立性問題的剩餘資訊瓶頸全部集中在 W3 的 2024+ 窗**
（=路線 A，一次新 frozen 消費，⛔待裁決，spec §7 草案已備）。

## 5. 產出物

| 檔 | 內容 |
|---|---|
| `es_d2_series_{w4,w4p}.tsv` | W4 equity sleeve / W4′ 2-basket 日報酬 |
| `es_d2_{corr,tail,stack,freq}.tsv` | 四項讀數 |
| `_es_d2_recon.tsv` / `_es_d2_w4_freq.tsv` | 對帳表 / W4 頻率原始讀數 |
| `tools/edge_stack/es_d2_{build_series,analyze}.py` | 重建與讀數工具（零新 frozen 讀取） |
