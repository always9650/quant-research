# Gate 006-a — Pooled 多標的訓練 sanity

> **Decision: 池化助泛化（regularization）但不創造方向 edge**。使用者假設「只用 BTC、市場太單一
> →泛化低」。A/B：BTC-only vs 池化{BTC,ETH,BNB,SOL} 訓練，皆 eval BTC valid。池化把過擬合的
> MI_LB（−0.23）拉回 ~0、bal_acc +0.014，**但 gross 反降、net 仍 −145、MI_LB 未轉正** →
> majors 同類型 OHLCV 無新方向訊號。瓶頸＝資訊量。→ 上 (b) cross-sectional。

## 結果（eval on BTC valid；固定 70/30 dev split）

| D | mode | train_n | MI_LB | bal_acc | gross | net |
|---|---|---|---|---|---|---|
| 60 | baseline BTC | 1.60M | −0.2287 | 0.361 | +7.48 | −202.6 |
| 60 | pooled 4sym | 5.24M | −0.0150 | 0.375 | +5.34 | −150.6 |
| 240 | baseline BTC | 1.60M | −0.2335 | 0.362 | +8.26 | −204.0 |
| 240 | pooled 4sym | 5.24M | −0.0130 | 0.376 | +6.80 | −145.1 |

symbols dev bars: BTC/ETH 2.29M, BNB 2.17M, SOL 0.73M。完整：[pooled_multisymbol_results.tsv](pooled_multisymbol_results.tsv)

## 解讀（含 confound）

1. **MI_LB +0.22 是 regularization 假象**：baseline MI_LB −0.23 = 固定分割（valid=最遠 2021）的
   **嚴重過擬合**（同 gate-001 悲觀）。池化 4 標的使模型無法死背 BTC 特異 pattern → 過擬合減輕、
   MI_LB −0.23→−0.015（≈0）。**但只到 ~0、未轉正。**
2. **無方向 edge 增量**：pooled **gross 反降**（8.26→6.80）、**net 仍 −145**（災難負）。池化減過擬合，
   不加訊號。
3. **+0.22 大半是 baseline 太爛**：gate-002 的 **walk-forward BTC-only 早已把 MI_LB 拉到 ~0**
   （更好切割，非更多標的）。池化＝另一種 regularizer，達同一 ~0，非訊號源。
4. bal_acc +0.014（0.361→0.375）為真實但微小的泛化增益；方向技巧仍弱。

## 判定

- 「單一市場→過擬合」在**固定分割上有效**（池化正則化），但 **majors 同類型 OHLCV 無新方向訊號**。
- 瓶頸確認＝**資訊量**，市場多樣性只助泛化不助 edge。net 仍災難負、未破成本牆。
- （可選更嚴：BTC-only WF vs pooled WF，去除固定分割 confound——預期 Δ 大幅縮小。）

## 下一步

→ **(b) cross-sectional**：跨標的**同時刻**橫斷面新資訊（領先-落後/相對強弱/廣度/離散度），
找 OHLCV 之外的方向 edge。先過序列聯合 gate（gross/net + 信心門檻）證 edge > 7bps 成本，再投 RL。
