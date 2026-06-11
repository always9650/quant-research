# uni_005 — Phase A3（G3）：breadth / 有效寬度

> 日期：2026-06-11　|　decision：**Keep（G3 PASS）**　|　工具：`tools/universal_probe/g3_breadth.py`
> 相關矩陣：[uni_005_g3_corr.tsv](uni_005_g3_corr.tsv)

## 1. 假設與 Gate

crypto 高相關 → 9 標的 TSMOM 可能是同一條曲線（假 breadth，B_eff→1）。Gate：B_eff > 2。

## 2. 方法

載體 = G2 勝出的規則（`sign(r_42bars)`，4H，rebalance 24h，net@maker per-bar 報酬）；dev only（< 2024-12-11）。
ρ̄ = 九標的**策略報酬**（非價格報酬）兩兩相關平均；B_eff = N/(1+(N−1)ρ̄)。

## 3. 結果：PASS

- ρ̄ = **0.321**（min 0.160 / max 0.573）——遠低於價格相關（crypto 價格 pairwise 通常 0.6–0.8）；TSMOM 的 long/short 切換時點 per-symbol 不同步，天然去相關。
- **B_eff = 2.52 > 2** ✓
- 等權組合 Sharpe **0.940** vs 單標的 median 0.660 → 實測增益 1.42×（理論 √B_eff = 1.59×，吃到大半）。
- Per-symbol Sharpe：AVAX 1.37 / SOL 0.89 / ADA 0.95 / ETH 0.78 / DOGE 0.66 / BTC 0.52 / BNB 0.45 / XRP 0.43 / **TRX 0.09**（第三度墊底：G1 per-sym、G2 唯一負、G3 最弱——universe 降權候選）。

## 4. 含義

Grinold–Kahn 的 breadth 軸**真實存在**：同一規則跨 9 標的 ≈ 2.5 個獨立下注。配合 G1（cost regime）與 G2（zero-shot），「通用基座」三要素全數成立。
