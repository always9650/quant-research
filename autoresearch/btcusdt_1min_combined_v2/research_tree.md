# Research Tree — btcusdt_1min_combined_v2

> Feedback campaign：探索 combined_v2（RSI shaping + Sortino 四桶式 reward）參數。
> Config：`configs/btcusdt_1min_combined_v2.yaml`　|　Playbook：`playbook/feedback_research.md`
> 背景繼承：`baseline.md` §A 冠軍 PPO/Network（已寫入 config）。
> **定位**：診斷性 campaign——50× 曝險下 trading-real 必失敗（baseline.md L-D10），
> 目標為觀察 combined_v2 reward 設計行為，非達成正 CAGR。

## Decision Graph

```
[root] combined_v2 預設四桶權重
  │  feedback_type=combined_v2
  │  w_open 0.6 / w_hold_pos 0.3 / w_hold_flat 0.1 / w_close 1.0
  │  rsi_ratio 0.5 / rsi_oversold 0.30 / rsi_overbought 0.70
  │
  ├─✓ Trial 001 — baseline（預設參數，seed 42, 3M）
  │     觸發：combined_v2 首次完整訓練
  │     假設：四桶 reward 分佈均勻、模型學到 RSI 訊號方向
  │     Action：feedback_type=combined_v2 預設四桶權重
  │     Outcome：學習正常（ep_rew_mean -10.7→-3.97、entropy 未崩潰）；
  │              reward 無死區（nonzero 0.975）但 RSI 稀疏（觸發率 0.124）、
  │              sortino EMA 過弱（~0.004）→ 逐步分佈兩極；
  │              trading-real 全負（CAGR -0.31）如預期（L-D10）。
  │     Status：✓ Baseline 完成
  │
  ├─✗ Trial 002 — rsi_ratio 0.5 → 0.7
  │     觸發：Trial 001 reward 逐步分佈兩極（RSI 稀疏脈衝 vs risk 稠密弱噪音）
  │     假設：提高 rsi_ratio 讓混合桶更倚重有鑑別度的 RSI，降低弱噪音稀釋
  │     Action：--feedback.combined_v2_rsi_ratio 0.7
  │     Outcome：RSI 觸發率不變（0.13，結構性）；總 reward 縮小、risk 分量轉負、
  │              學習略退（ep_rew -4.50）；CAGR 仍全負。
  │     Status：✗ Noise（rsi_ratio 非有效槓桿）
  │
  ├─✓ Trial 003 — RSI 門檻 band 放寬（0.30/0.70 → 0.40/0.60）
  │     觸發：Trial 002 確認 RSI 稀疏度才是核心，rsi_ratio 改不動
  │     假設：放寬門檻提高觸發率（~13% → ~30-40%），降低逐步 reward 兩極分佈
  │     Action：--feedback.combined_v2_rsi_oversold 0.40 --feedback.combined_v2_rsi_overbought 0.60
  │     Outcome：RSI nonzero_ratio 0.124→0.471（×3.8，超越預期）；
  │              combined_v2_total nonzero_mean 0.0122（×2）為三 trial 最高；
  │              ep_rew_mean -2.50（vs T001 -3.97 / T002 -4.50）三 trial 最佳；
  │              entropy/EV 學習健康；trading-real CAGR -0.50 仍全負（L-D10 結構性）。
  │     Status：✓ Keep（insight-Keep：band 是真正的有效槓桿）
  │
  ├─✓ Trial 004 — RSI 門檻 band 再放寬（0.40/0.60 → 0.45/0.55）
  │     觸發：Trial 003 確認 band 是有效軸，需驗證觸發率對學習信號的單調性
  │     假設：觸發率繼續上升；若 ep_rew_mean 改善則仍未飽和、否則 0.40/0.60 已 sweet spot
  │     Action：--feedback.combined_v2_rsi_oversold 0.45 --feedback.combined_v2_rsi_overbought 0.55
  │     Outcome：RSI nonzero_ratio 0.471→0.713；nonzero_mean 0.108→0.142（密度↑強度↑）；
  │              combined_v2_total nonzero_mean 0.0178（四 trial 最高 ×2.7 vs T001）；
  │              **ep_rew_mean +1.36 首次轉正**；entropy/EV 健康；trading-real CAGR -0.50 trap。
  │     Status：✓ Keep（insight-Keep；CV2-L06 加強，未飽和）
  │
  └─⌛ Trial 005 — RSI 門檻 band 推極窄（0.45/0.55 → 0.475/0.525）
        觸發：Trial 004 達 ep_rew_mean 首次轉正，未飽和；需測試 sweet spot 是否在 0.45/0.55
        假設：觸發率 ~80%+；若 ep_rew_mean 進一步↑ → 未飽和、續推；
              若 ep_rew_mean ↓ → 0.45/0.55 為 sweet spot、轉軸探索 rsi_ratio
        Action：--feedback.combined_v2_rsi_oversold 0.475 --feedback.combined_v2_rsi_overbought 0.525
        Outcome：（待訓練完成）
        Status：⌛ Active
```

## Lesson 索引

| ID | 通則 | 來源 |
|----|------|------|
| CV2-L01 | combined_v2 四桶設計達成 reward 無死區（nonzero 0.975）；分類正確、學習動態健康 | Trial 001 |
| CV2-L02 | RSI shaping 在 BTC 1min 觸發率僅 ~12%（多數 bar RSI∈[0.30,0.70] 中性區）→ 稀疏強脈衝 | Trial 001 |
| CV2-L03 | sortino EMA 在 1min per-step return 下訊號極弱（~0.004）；稠密但近零噪音 | Trial 001 |
| CV2-L04 | 50× 曝險下 combined_v2 同樣無法突破 liquidation trap（CAGR 全負）——印證 baseline.md L-D10 | Trial 001 |
| CV2-L05 | `rsi_ratio` 非有效槓桿：RSI 觸發率 ~13% 是結構性的，調混合比例只縮放分量、不改稀疏節奏 | Trial 002 |
| CV2-L06 | **RSI band 是有效槓桿**（與 rsi_ratio 分屬獨立軸）：放寬 band 把觸發率 0.12→0.71，ep_rew_mean 由 -3.97 推至首次轉正 +1.36 | Trial 003-004 |
| CV2-L07 | RSI 放寬 band 後 nonzero_mean 不降反升（0.094→0.142）：agent 學會在更稠密訊號中挑高品質 bar，密度與強度雙提升 | Trial 004 |

## Abandoned 分支

（無）
