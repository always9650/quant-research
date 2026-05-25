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
  ├─✓ Trial 005 — RSI 門檻 band 推極窄（0.45/0.55 → 0.475/0.525）
  │     觸發：Trial 004 達 ep_rew_mean 首次轉正，未飽和
  │     假設：觸發率 >80%；若 ep_rew_mean 進一步↑ 仍未飽和、否則 0.45/0.55 為 sweet spot
  │     Action：--feedback.combined_v2_rsi_oversold 0.475 --feedback.combined_v2_rsi_overbought 0.525
  │     Outcome：RSI nonzero_ratio 0.861（趨近飽和），nonzero_mean 0.154（仍↑）；
  │              combined_v2_total nonzero_mean 0.0258（×3.9 vs T001）；
  │              ep_rew_mean 末 +2.18 / 平均 +2.55（vs T004 +0.45 平均 ×5.7）；
  │              **三個 reward 子模組（rsi/risk/sortino_ema）末段首次同時正向**；
  │              CAGR 由 -0.50 升至 0.0（部分 eval 已避開 liquidation）；
  │              邊際收益遞減（T003→T004 +3.86、T004→T005 +0.82）。
  │     Status：✓ Keep（連續第三 Keep；sweet spot 接近）
  │
  ├─◐ Trial 006 — RSI 門檻 band 極限測試（0.475/0.525 → 0.49/0.51）
  │     觸發：Trial 005 邊際收益快速遞減、RSI nonzero_ratio 0.861 趨近飽和
  │     假設：若 ep_rew_mean 仍↑ → 未飽和、續推；若 ↓ → 0.475/0.525 為 sweet spot
  │     Action：--feedback.combined_v2_rsi_oversold 0.49 --feedback.combined_v2_rsi_overbought 0.51
  │     Outcome：RSI nonzero_ratio 0.944（結構性飽和）；nonzero_mean 0.157（仍↑）；
  │              ep_rew_mean 末 +4.67 為五 trial 最佳，但平均 +2.64 ~= T005 +2.55（邊際耗盡）；
  │              EV 0.14 為五 trial 最佳（value head 顯著改善）；
  │              best-model 3-5 trades / Win Rate 1.0（低頻高品質）；CAGR 仍 0 trap。
  │     Status：◐ Keep + Saturate（價值仍↑、軸結構性飽和；下次轉軸）
  │
  ├─✗ Trial 007 — 轉軸：rsi_ratio 0.5 → 0.3（RSI 高密度下重檢 CV2-L05）
  │     觸發：Trial 006 確認 band 軸結構性飽和（RSI nonzero_ratio 0.944）
  │     假設：CV2-L05 在飽和密度下可能翻轉
  │     Action：固定 band 0.49/0.51 + --feedback.combined_v2_rsi_ratio 0.3
  │     Outcome：total_nonzero_mean 0.0265→0.0110 砍半；ep_rew_mean 末 +4.67→-0.84（-5.51）；
  │              EV 0.14→0.10；sortino_ema 量級結構性太小（~0.02 vs RSI 0.14）無法承接權重移轉。
  │              CV2-L05 升級為「密度條件無關之結構性通則」。
  │     Status：✗ Noise（rsi_ratio 為穩定無效軸；瓶頸 = sortino_ema 量級）
  │
  ├─✗ Trial 008 — penalty 軸：bankruptcy_penalty -2 → -5
  │     觸發：Trial 007 證實 rsi_ratio 為廢棄軸；轉至 penalty 軸
  │     假設：加重 penalty 使模型避險、可能跨入正 CAGR
  │     Action：bankruptcy_penalty -5（其他保持 sweet spot）
  │     Outcome：ep_rew_mean 末 +4.67→+1.19（-3.48）、平均 +2.64→-1.67；EV 0.14→-0.05；
  │              CAGR 0→-0.5；T006 「低頻高品質」mode 消失（trades 3.5→15.5、win_rate 1.0→0.43）。
  │              50× trap 對 penalty 強度不敏感；penalty 只累加 liquidation 損失。
  │     Status：✗ Noise（penalty -5 廢棄；-2 仍最佳）
  │
  ├─✓ Trial 009 — weights 軸：combined_v2_w_hold_pos 0.3 → 0.5
  │     觸發：penalty 軸近飽和；轉至 bucket weights 軸
  │     假設：提高 HOLD_POS 權重 → agent 持獲利倉更久、突破 T006 局部 optimum
  │     Action：固定 band/ratio/penalty sweet spot + --feedback.combined_v2_w_hold_pos 0.5
  │     Outcome：**ep_rew_mean +2.64→+8.43 mean (×3.2，超過名目 scaling ×1.67)**、末 +11.40 (×2.4)；
  │              total_nonzero_mean 0.0265→0.0410（+55%）；三 reward 子模組末段全部正向；
  │              **max_dd 0.98→0.85 顯著改善**；best-model 8-14 trades（脫離 0-trade Hold）。
  │              CAGR 仍 0（L-D10 結構 trap）。weights 為有效槓桿（×3 增益超線性）。
  │     Status：✓ Keep（強信號；本 campaign 第二大突破）
  │
  ├─✗ Trial 010 — weights 軸 overshoot：w_hold_pos 0.5 → 0.7
  │     觸發：Trial 009 證實 weights 為有效軸
  │     假設：若 reward ↑ 且 max_dd 持平/改善 → 仍未飽和；否則 overshoot
  │     Action：w_hold_pos 0.7（其他 sweet spot）
  │     Outcome：ep_rew_mean ×1.70（mean +8.43→+14.30）接近名目 ×1.40，無 T009 行為紅利；
  │              **max_dd 0.85→0.95、Win Rate 0.43→0.29、profit_factor 1.98→0.67、
  │              total_assets 1499-1711（vs 1848-1997）、risk/sortino_ema 末段轉負、EV 轉負**。
  │              agent 學到「hold-anything-for-big-reward」偽策略。
  │     Status：✗ Noise（overshoot）；**w_hold_pos = 0.5 為 sweet spot**
  │
  ├─◐ Trial 011 — weights transverse：w_open 0.6 → 1.0
  │     觸發：w_hold_pos sweet spot 鎖定；轉至同軸其他子鈕
  │     假設：提高 OPEN 桶權重 → 強化 entry 對應、品質指標 ↑
  │     Action：w_hold_pos 還原 0.5 + --feedback.combined_v2_w_open 1.0
  │     Outcome：ep_rew 持平（+9.15 mean / +10.65 last 約等 T009 基線）；
  │              **品質指標全面↑**：Win Rate 0.43→0.70、profit_factor 1.98→inf、
  │              Avg Holding ×5（0.006→0.031d）、max_dd 0.85→0.82；
  │              **EV 0.36 中段峰值 / 0.069 mean 為全 campaign 最佳**；
  │              risk/sortino_ema 末段轉負但伴隨真實品質改善（非 T010 偽策略）。
  │     Status：◐ Refine（reward 持平、品質與 value learning 突破；w_open=1.0 留用）
  │
  ├─◐ Trial 012 — weights 軸：w_close 1.0 → 1.5
  │     觸發：w_open 已 Refine；測 w_close
  │     假設：放大 CLOSE → 強化退場決策；若 max_dd 變差 → overshoot
  │     Action：固定 sweet spot + --feedback.combined_v2_w_close 1.5
  │     Outcome：ep_rew +9.15→+10.20 mean；**Win Rate 0.70→0.94（全 campaign 最佳）**、profit_factor inf；
  │              **但 max_dd 0.82→0.93 退步**、holding ×0.5（縮回 T009 中頻）、trades 11-16。
  │              Close 訊號放大讓平倉時機更精準，但 hold 期間 risk 控制反退步。
  │     Status：◐ Refine（條件最佳：追 Win Rate 用 1.5；追 max_dd 用 1.0）
  │
  ├─✗ Trial 013 — weights 軸完結：w_hold_flat 0.1 → 0.3
  │     觸發：weights 軸最後子鈕
  │     假設：HOLD_FLAT 鼓勵等待 → max_dd ↓；若 ep_rew 大降 → 干擾 entry
  │     Action：固定 w_close 1.0 + 其他 sweet spot + w_hold_flat 0.3
  │     Outcome：ep_rew -1.21 mean、EV 0.069→0.032 (mean) / 0.14→-0.02 (末)；
  │              **max_dd 0.82→0.95 大幅惡化**、holding ×0.33（轉中頻）、trades ↑。
  │              shadow_realized FOMO 機制反而 push 過早交易，喪失 T011 精選 entry 優勢。
  │     Status：✗ Noise（w_hold_flat=0.1 確認最佳）
  │
  └─✓ Trial 014 — Hold-out / cross-seed 驗證（CONVERGE）
        觸發：所有探索軸已完整探索並飽和
        假設：以 seed=123 重訓 T011 sweet spot；若跨 seed 穩健 → Converge
        Action：T011 sweet spot 配置 + --run.seed 123
        Outcome：ep_rew +7.45 mean / +11.24 末（T011 +9.15/+10.65，±20% 內）；
                 max_dd 0.84 vs T011 0.82（穩定）；Avg Holding 持平 0.029d；
                 **EV peak 0.43 為 campaign 最高**；total_assets 1915-1937；
                 CAGR 0 雙 seed 一致（L-D10 結構性確認）。Sweet spot 跨 seed 穩健。
        Status：✓ Converge（campaign 正式結案；見 reports/final_report.md）
```

> **Campaign 程序未完成（2026-05-25 修訂）**：14 trials 完整探索 4 軸
> （band / ratio / penalty / weights），sweet spot 跨 seed 穩健，
> 但 `_common.md §6` 規定的 test-split Hold-out **尚未執行**——T014 為 valid 重訓非 test evaluate。
> 結構性限制歸因 **由 leverage ceiling 改為 L-D12 direction-prediction collapse**
> （baseline.md 2026-05-25 修訂）。詳見 [reports/final_report.md](./reports/final_report.md)。

## Lesson 索引

| ID | 通則 | 來源 |
|----|------|------|
| CV2-L01 | combined_v2 四桶設計達成 reward 無死區（nonzero 0.975）；分類正確、學習動態健康 | Trial 001 |
| CV2-L02 | RSI shaping 在 BTC 1min 觸發率僅 ~12%（多數 bar RSI∈[0.30,0.70] 中性區）→ 稀疏強脈衝 | Trial 001 |
| CV2-L03 | sortino EMA 在 1min per-step return 下訊號極弱（~0.004）；稠密但近零噪音 | Trial 001 |
| CV2-L04 | 50× 曝險下 combined_v2 同樣無法突破 liquidation trap（CAGR 全負）——印證 baseline.md L-D10 | Trial 001 |
| CV2-L05 | **`rsi_ratio` 是穩定無效軸**（密度條件無關）：在稀疏（13%）與飽和（94%）密度下都失效；瓶頸 = sortino_ema 量級 ~0.02 太小無法承接權重 | Trial 002 + 007 |
| CV2-L06 | **RSI band 是有效槓桿**（與 rsi_ratio 分屬獨立軸）：放寬 band 把觸發率 0.12→0.94，ep_rew_mean 由 -3.97 推至末 +4.67 | Trial 003-006 |
| CV2-L07 | RSI 放寬 band 後 nonzero_mean 不降反升（0.094→0.157）：agent 學會在更稠密訊號中挑高品質 bar | Trial 004-006 |
| CV2-L08 | T005 達三 reward 子模組（rsi/risk/sortino_ema）末段同時正向：學習信號從單一 RSI 主導轉為三向協同 | Trial 005 |
| CV2-L09 | RSI band 在 BTC 1min 結構飽和於 0.49/0.51（中性區僅 ~6%）；更窄已無物理意義 | Trial 006 |
| CV2-L10 | bankruptcy_penalty 對 50× trap 不敏感（L-D10 證據）：加重至 -5 反而拖累 ep_rew、CAGR、EV，penalty -2 為當前最佳；T006 「低頻高勝率」mode 在更陡 penalty 下崩潰 | Trial 008 |
| CV2-L11 | **`combined_v2_w_hold_pos` 為強有效槓桿**：0.3→0.5 名目 scaling ×1.67、實際 ep_rew ×3.2；差額 ×1.9 為 agent 真實行為移轉（增加 HOLD_POS 狀態停留時間） | Trial 009 |
| CV2-L12 | weights 軸首次同時改善 reward 與 risk profile：max_dd 0.98→0.85；best-model 由 0-trade Hold 轉為 8-14 trades 活躍策略（雖仍 trap-bound） | Trial 009 |
| CV2-L13 | **w_hold_pos = 0.5 為 sweet spot**（0.7 overshoot）：reward 接近名目 scaling 但 max_dd / Win Rate / profit_factor / risk-sortino_ema 全面退步；agent 學「hold-anything」偽策略。判斷 weights overshoot 的訊號 = 行為紅利消失 + 多重 risk metric 同向退步 | Trial 010 |
| CV2-L14 | **在 weights 軸上，品質指標（Win Rate / profit_factor / Avg Holding / max_dd / EV）才是真信號**，ep_rew_mean 可能持平甚至略降但行為品質顯著躍升（w_open 0.6→1.0 即此例） | Trial 011 |
| CV2-L15 | w_close 1.0→1.5 為條件性最佳：**Win Rate 0.70→0.94（campaign 最佳）但 max_dd 0.82→0.93 退步**；trade-off 軸——追 Win 用 1.5、追 max_dd 用 1.0 | Trial 012 |
| CV2-L16 | w_hold_flat 0.1 為最佳（0.3 退步）：shadow_realized 反向 PnL 訊號在更高權重下變成 FOMO 機制，push agent 過早交易 → max_dd ↑、EV ↓、holding ↓ | Trial 013 |
| CV2-L17 | **weights 軸完整探索結論**：w_open 1.0 + w_hold_pos 0.5 + w_hold_flat 0.1 + w_close 1.0/1.5（trade-off）為 BTC 1min 50× combined_v2 sweet spot；偏離 sweet spot 任一子鈕都導致 overshoot 或品質退步 | Trial 009-013 |

## Abandoned 分支

- **`combined_v2_rsi_ratio` 軸**（CV2-L05 強化）：在 BTC 1min 任何 RSI 密度下都無效；
  瓶頸是 sortino_ema 訊號量級 (~0.02)，要改需動 `risk_return_scale`（非本 campaign 範疇）。
- **`w_hold_pos > 0.5`**（CV2-L13）：overshoot，產生「hold-anything」偽策略。
- **`bankruptcy_penalty < -2`**（CV2-L10）：加重至 -5 拖累所有指標。
- **`w_hold_flat > 0.1`**（CV2-L16）：FOMO 機制 push agent 過早交易。

> **重要修訂（2026-05-25）**：先前認定「reward shaping 全軸窮盡」的解釋
> 在 baseline.md L-D12 更新後**重新歸因**——並非 reward 維度本身飽和，
> 而是在 direction-prediction anti-signal 下任何 reward 改寫都無效。
> sweet spot 仍是 combined_v2 在 anti-signal regime 下的局部最優，
> 但「全軸窮盡」不應理解為 reward design 已徹底探索。
