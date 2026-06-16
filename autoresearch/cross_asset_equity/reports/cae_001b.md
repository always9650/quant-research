# cae_001b — G1 對抗驗證：美股 TSMOM = equity-beta？

> Phase 1b。工具 `equity_g1b.py`（複用 g1_decompose）。TSV：`cae_001b_g1_decompose.tsv`。

## 結論：**beta 假設被推翻**——edge 含真 idiosyncratic 成分，非純 equity-beta

慢速冠軍 L=250/H=20（net@maker）：

| 指標 | 值 | 判讀 |
|---|---|---|
| corr(strat, market) | **−0.075** | 與等權市場近乎無關 |
| beta | **−0.055** | 幾乎市場中性（微負）|
| beta-adj residual ann / Sharpe | **+8.9% / 0.42** | alpha 殘存（比原始 strat 7.6%/0.36 還高）|
| 去牛市(2020-21) residual | **+7.1% / 0.35** | 存活，非牛市假象 |
| 腿 PnL（gross） | long +9505% / short −4524% | short 腿虧、靠 long 腿淨賺 → 不對稱但真實 |
| long/short 時間 | 68.7% / 31.3% | 淨多但 beta≈0（short 腿對沖市場曝險）|

三格對照（L=40/120/250，H=1/20/20）beta 皆 −0.06~−0.18、residual ann 皆正（+4.4~+10.0%）→ 一致。

## 機制

TSMOM 雖淨多 68.7% 時間，但 short 腿在市場下行時提供對沖，使策略報酬與等權市場去相關。
代價＝short 腿 gross 虧損（做空下跌股遇反彈），靠 long 腿淨賺。

## 對主目標（breadth）的意義

- **edge 非 beta → B_eff 增益將是「訊號分散」而非廉價「資產分散」** → G3 結果值錢。
- 美股 TSMOM 策略報酬近市場中性 → 與 crypto TSMOM 去相關幾乎必然成立。
- 殘留 caveat：edge 中等（Sharpe 0.35-0.42）、short 腿不對稱、G1 近期 fold 集中（regime 待 g3/closure 詮釋）。

## 決策

beta 不擋且已澄清 → **進 G3 breadth**（主獎），beta 結論納入 g3 詮釋。
