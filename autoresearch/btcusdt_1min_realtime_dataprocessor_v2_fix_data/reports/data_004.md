# Trial 004 — PPO vf_coef 0.3 → 0.5 ✗ Refine（不採納，觸發 tracecode）

**Date**: 2026-05-08
**Git Hash**: 171d17e
**Decision**: `Refine`（單 seed 退步；觸發 tracecode 調查，暫停 PPO 維度搜尋）

## Δ from Trial 002 baseline

僅變更：`ppo.vf_coef: 0.3 → 0.5`
依據：Trial 002 value_loss 持續 75-110+，skill 原則 6 — critic underfit
其餘沿用 Trial 002 配置（Sortino + V2 cache）

## 結果（seed=42, EarlyKill at 2.06M）

| 指標 | Trial 002 (vf=0.3) | Trial 004 (vf=0.5) | Δ |
|---|---:|---:|---|
| read_metrics Sharpe | 8.076 | **3.199** | **−4.88** ⛔ 退步 |
| DD | 1.004 | 0.972 | −0.03（略好但仍 ≈1）|
| CAGR | −1.000 | **−1.000** | 0（同樣爆倉）|
| WR | 0.615 | 0.472 | −0.14（退步）|
| Sortino | NaN | 9.364 | — |
| eval Sharpe peak | 8.08 @ 2.74M | 3.20 @ 884K | 更早更低 peak |
| value_loss @ kill | ~75 | 82.6 | 略改善但 actor 學習被壓制 |
| EarlyKill 時點 | 無（跑滿）| 2.06M | 提早 |

## 失敗模式分析

vf_coef=0.5 確實降低 value_loss（從 100+ → 80），但同步壓制 actor 學習：
- ep_rew_mean 增長更激進（峰值 718 vs Trial 002 574）→ policy 更早走極端
- eval Sharpe peak 更低、更早；CAGR 仍爆倉
- → **vf_coef 不是 Sharpe-trap 的根因**

## 結構性觀察（彙整 Trial 001-004）

4 個 trial 跨不同維度（feedback / batch / vf_coef）皆得到相同失敗模式：

| Trial | Δ | mean Sharpe | mean CAGR | mean DD |
|---|---|---:|---:|---:|
| 001 | Sharpe baseline | 4.17 | **-0.67** | 1.03 |
| 002 | feedback Sortino | 5.01 | **-0.67** | 1.04 |
| 003 | batch 4096 | 0.00（hold-collapse） | 0.00 | 0.00 |
| 004 | vf_coef 0.5 | 3.20（單 seed） | **-1.00** | 0.97 |

CAGR ≤ 0、DD ≥ 0.97 是 universal failure mode。PPO 單變數調整無法突破。

## 觸發 tracecode（user 指引：參數調整無顯著變化時 → 檢查程式碼）

依用戶 2026-05-08 指示，暫停 Trial 005 訓練，先做 tracecode：

### Tracecode 候選（按可疑度排序）

1. **best_model 選擇邏輯**：Trial 002/004 best 檔名 Sortino 數值極大（29.378、58.755）— 疑似低 downside_std 引發的 div-by-near-zero 偽峰；best 選到「短期不交易」的快照而非真正交易良好的快照
2. **eval Sharpe / CAGR 計算**：read_metrics 取最高單筆 eval Sharpe，但該 eval 同時 CAGR=-1 / DD≈1 — 計算公式內部一致性需檢驗
3. **Normalize 統計範圍**：zscore 在 train 段算還是全資料算？若全資料則洩漏；若僅 train 則 valid/test 分布漂移會放大特徵尺度
4. **Action mask 在 eval 階段是否正確**：訓練 mask 含 settlement 邏輯；eval 時 mask 行為是否一致需確認
5. **PPO observation 與 env step 在 eval 是否對齊**：sliding window observation 在 eval 模式下構造方式

## 處置

- 不續跑 seed=123/0（單 seed 退步已決）
- yaml 不改變（vf_coef=0.5 還原至 Trial 002 隱含值 0.3）
- 推進 tracecode：寫 `tracecode_001.md` 報告，先檢查項目 1（best_model selection）
