# Gate 002 — Walk-forward × 多 TF 序列聯合預檢

> **Decision: GateFail（紅燈），但診斷大幅精緻化**。walk-forward 推翻 gate 001 的「全無訊號」
> 過度悲觀讀數：**有微弱但一致的真實 edge（gross Sharpe 全正）**；然而 **net Sharpe 跨所有 TF
> 深度為負**，且此為 **leverage-invariant** → 真正的牆是 **edge ≪ 交易成本**，非 leverage、非「零訊號」。

## 1. 對 gate 001 的強化（使用者指示）

- 不用固定分割 → **dev 集（OHLCV 首筆 2017-08-17 ~ 2022-01-01）Rolling walk-forward 4 folds**（expanding train），跨 fold median + IQR。**test 1.75M bars 不動。**
- **resample 15min / 1h** 與 native 1min 比較（同 bar-window 語義）。
- 納入 **volume 特徵**（enable_data_volume，134 特徵，比 gate 001 更完整）。

## 2. 結果（median across 4 folds；IQR 見 TSV）

| TF | D | probe | MI_LB_med (IQR) | sharpe_**gross**_med | sharpe_**net**_med | sig_p_med |
|---|---|---|---|---|---|---|
| 1min | 60 | gbdt | +0.009 (0.048) | +11.5 | **−102** | 0.84 |
| 1min | 60 | tinyTF | +0.027 (0.020) | +0.97 | −44 | 0.28 |
| 1min | 240 | tinyTF | +0.020 (0.034) | +1.6 | −54 | 0.43 |
| 15min | 60 | gbdt | +0.006 (0.038) | +4.7 | −17.0 | **0.098** |
| 15min | 60 | tinyTF | +0.010 (0.033) | +3.0 | −16.3 | 0.30 |
| 15min | 240 | tinyTF | +0.012 (0.034) | +3.4 | −16.3 | 0.97 |
| 1h | 60 | gbdt | −0.008 (0.037) | +1.9 | −4.3 | 0.59 |
| 1h | 60 | tinyTF | +0.002 (0.031) | +2.0 | −3.7 | 0.54 |
| 1h | 240 | tinyTF | +0.001 (0.031) | +1.4 | −4.1 | 0.62 |

完整：[seq_joint_probe_wf_results.tsv](seq_joint_probe_wf_results.tsv)

## 3. 推理（P-RL 對齊）

| 原則 | 判讀 |
|---|---|
| **P-RL-02**（observation 充分性） | **邊際**：MI_LB median 微正但 IQR 跨 0；gross Sharpe 一致正 → 觀察含**微弱**真訊號（比 gate 001 強，較 0.3 重建門檻仍遠不足） |
| **P-RL-10**（edge 存在） | **未過經濟線**：net Sharpe 全 TF 深負；edge ≪ cost |
| **P-RL-03**（交易成本） | **binding constraint**：成本拖累 > gross edge，且 leverage-invariant |

## 4. 完整診斷（核心發現）

1. **Walk-forward 修正了 gate 001 的悲觀**：固定分割（valid=最遠的 2021）MI_LB ≈ −0.05；walk-forward median 拉回 ≈ 0~+0.03。gate 001 的強負部分是「最遠 valid 窗 regime drift」假象。**使用者「固定分割不公平」的直覺正確。**
2. **有微弱真 edge**：`sharpe_gross` 跨所有 fold/TF/probe **一致為正**（非噪音）。tinyTF MI_LB 略 > GBDT → 序列確實多撈一點點聯合資訊。
3. **但經濟上不可行**：`sharpe_net` 全 TF 深度負（1min −102、15min −17、1h −4）。gross edge 被 7bps/side 成本完全吃光。
4. **關鍵：net Sharpe 為 leverage-invariant**。`net = exposure·(sign·r − cost·legs)`，exposure 在 Sharpe 分子分母同乘消去 → **降 leverage 不改 net Sharpe**。這解釋了 closure 的 spot(leverage=1) RL 為何也 CAGR −1.0：牆不是 leverage，是 **per-trade 成本 ≫ per-bar edge**。
5. **TF 階梯**：1h 把 cost-drag 從 −102 縮到 −4（交易次數少），但 edge 也同步變弱（MI_LB→0）→ 無 TF 達 net 正。15min 為「最不差」（一 fold sig_p=0.027，median 0.098 近顯著）。

## 5. 與前次結論的關係

精緻化、未推翻 closure root cause A，並補上**精確機制**：edge 真實存在但 ~ 數 bps 級，< 7bps/side 成本（任何 TF/leverage）。root cause A（弱 edge）與成本牆**同時 binding**。

## 6. 下一步候選（依價值）

1. **（廉價，建議先做）信心門檻執行**：經濟天花板目前跟隨**全部** argmax（過度交易）。改為「只在 probe max-proba > 門檻（高把握）時交易」→ 大減 legs → 測高信心子集 net 是否轉正。直接檢驗使用者原則「只在高把握時交易」，是唯一可能翻轉經濟線的廉價槓桿。
2. **降成本敏感度**：cost_per_side 0.0007 → maker/0.0002 掃描，看 net 何處轉正（量化「需要多低成本才可行」）。
3. **接受 + 轉 Tier 1 強 edge 資料**：order book L2 / on-chain / cross-asset，先過離線 gate 再投 RL（攻 root cause A，把 edge 從數 bps 拉到 > 成本）。

## Git Hash
（gate 啟動前 HEAD：見 commit log）
