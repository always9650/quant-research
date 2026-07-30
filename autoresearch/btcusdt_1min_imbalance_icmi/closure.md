# Closure — imbalance_icmi（估計層 class-imbalance IC/MI 方法學 probe）

> **Status: CLOSED — 方法學結案（L-IMB01），非 Go/NoGo campaign**（2026-07-29）。
> 起因：用戶質疑三分類 label（No Action ~80%）使 IC/MI 低估 Long/Short 資訊量。

## 終態結論

**偏差機制真實、v3-94 域內實質免疫；真正的篩選偏誤在反方向（h=1 pooled IC
次成本高估）；mcts_oracle closure 全部判定在任何先驗加權下不變。**

- 前提修正：IC 管線 label 全為連續 return（無三分類暴露）；「flat 80%」僅
  h=1 成立（77%），h=30→25%、h=720→5.4%，不平衡方向隨 h 反轉。
- 機制驗證：合成對照 CTRL_DIR 在 h=1 被 natural-prior MI 折價 2.8×，逐字
  吻合 I=Σp(y)·KL 線性折價理論（實測比值 0.355 vs 預測 0.345）。
- 排名免疫：mi_nat vs mi_bal ρ 0.95–0.99、top20 重疊 16–20/20，h∈{1..720}
  全域；顯著比例 nat/bal 相同 → 無被掩埋的稀有類特徵群（根因 A 的另一面）。
- 反向偏誤：h=1 ic_pool vs ic_act ρ=0.33、top IC 腰斬（0.042→0.020）=
  pooled IC 對 deadband 雜訊排序的樂觀偏誤；h≥30 ρ≥0.99 病理消失。
- oracle 重審（§5，實算非上限）：label 51/24/24 溫和、D30≡D240 飽和；
  max mi_nat 0.0033 vs mi_bal 0.0031、ρ 0.978——距 0.3 門檻 ~90×，
  結構性 NoGo 不翻案。oracle label MI ≈ forward-return label 的 1/2
  （擇時+成本結構資訊更稀薄，印證 L-XO01）。
- h 掃描：訊號峰值 h=60（RSI 均值回歸 IC −0.085、mi 0.0068）、12h 內衰亡，
  量級=OHLCV 複合天花板。

## 方法定調（用戶 2026-07-29 指示，之後 IC/MI 一律沿用）

MI（離散 label）雙報 mi_nat+mi_bal **各配自身 circular-shift null**（判讀用
excess）+ one-vs-rest AUC（auc_p1/m1，先驗不變）+ Kish n_eff；IC 短視界
（h=1）必配 ic_act（active-only）雙報；禁 over/under-sampling 評估
（W2≡W1+自相關假膨脹，承 L-3C02/05 訓練層終局）。IC/MI 定位仍=輔助 gate。

## 可重用資產

`tools/feature_diagnostics/imbalance_icmi_probe.py`（--smoke / --shift-only /
--horizons；凍結 v3-94 錨 + CTRL_DIR/CTRL_MAG 合成對照協定——加權/重抽樣類
宣稱的標配 sanity）、`oracle_mi_balanced_check.py`（oracle label 先驗重審）。

## 報告

[reports/imb001.md](reports/imb001.md)（全部數據 + 理論推導 + oracle 重審）。
