# Research Tree — btcusdt_1min mcts_v5_bigwindow

> Campaign 假設：前次 mcts_oracle 結案的 root cause A（observation 缺訊號）是用
> **per-bar 邊際 oracle-MI** 與 **slide_window=20 + v3/v4 特徵** 得到的。本 campaign
> 重測：**v5 全特徵聯集 + 放大 slide_window + 序列聯合預檢（MI 變分下界）** 是否
> 改寫該結論。Gate 過才投 V*-potential-shaping RL（Phase 2）。

```
root: [mcts_oracle closure root cause A — per-bar marginal oracle-MI 0.0135, GBM +1.43pp]
  │   （以 per-bar / slide_window=20 / v3+MTF 量測，未測序列聯合 + 大窗口）
  │
  └─✗ G1 序列聯合預檢（Phase 1 gate, valid split）| GateFail
        假設：v5 全特徵 + window=60 序列藏有 per-bar 看不到的時序訊號
        結果：GBDT & tinyTF 全 D（30–300）MI_LB<0、acc<majority、sharpe_gross≤0、
              sig_p≈1；序列 ≤ per-bar；過擬合簽名排除 capacity 不足 → 序列/大窗口
              無增量，證偽假設、證實並延伸 root cause A（L-V5G01）
        Decision → GateFail → [report](reports/gate_001.md)
```

  └─✗ G2 Walk-forward × 多 TF 預檢（gate 002）| GateFail（診斷精緻化）
        假設：固定分割不公平 + 高 TF resample 可能浮現訊號
        結果：WF median MI_LB 從 gate001 −0.05 拉回 ≈0~+0.03（使用者「固定分割不公平」
              直覺正確）；gross Sharpe 全 fold/TF 一致正＝**微弱真 edge**；但 net Sharpe
              全 TF 深負且 **leverage-invariant** → 牆=edge≪成本(7bps)，非 leverage/非零訊號
              （L-V5G02）。15min 最不差（1 fold sig_p=0.027）
        Decision → GateFail → [report](reports/gate_002.md)
```

  └─✗ G3 信心門檻執行（gate 003, K=6）| GateFail（鎖死）
        假設：只在高把握（max-proba>τ）時交易，高信心子集 net 可轉正
        結果：τ sweep 至 0.9，net 隨 τ 趨 0 但**從不穩健 > 0**；正格子 coverage<0.5%、
              ~3 trades/fold、IQR≫median＝噪音；gross 高 τ 不飆高＝信心無法辨識高 edge bar
              → 數 bps edge 連峰值信心都扣不掉成本（L-V5G03）。Q1：K4→6 median 穩定
        Decision → GateFail → [report](reports/gate_003.md)
```

  └─✗ G4 殘差能量 ablation（gate 004）| 方向軸零增量
        GBDT+tinyTF × D-sweep，with/without 殘差欄：MI_LB Δ 符號對半、gross Δ≈0
        → vol 特徵方向死、≤ Trailing_RV（L-V5G04） → [report](reports/gate_004_residual_ablation.md)

  └─✗ G5 capacity + regime（gate 005）| regime 否證、capacity 邊際
        (A) dir_hit 跨 regime 均勻 54% → 否證「不同 regime 需不同提取器」；
        (B) 1min sweet-spot d128（>d64 但飽和、net 仍負）→ 54% 是資訊極限非容量（L-V5G05）
        → [report](reports/gate_005_capacity_regime.md)

  └─✗ G6a pooled 多標的（gate 006a）| 助泛化不助 edge
        BTC-only vs 池化4標的：MI_LB −0.23→~0（正則化）但 gross 降、net 仍 −145
        → majors 同類型 OHLCV 無新訊號 → [report](reports/gate_006a_pooled_multisymbol.md)

  └─◐ G6b cross-sectional 橫斷面（gate 006b）| **第一個正向**
        BTC v5 + 18 CS 特徵：MI_LB 0.0136→0.035（WF **翻倍**）= 真實新資訊；
        net −88→−64；但 gross 平（增益在校準）→ cross-asset 訊號真實（L-V5G06）
        → [report](reports/gate_006b_cross_sectional.md)

  └─◐ G6c 信心門檻 × augmented（gate 006c）| **史上最接近**
        augmented 全 τ 優於 baseline；τ=0.7 net −3.2→**−1.2**（15% cov）；仍未穩健 net>0
        → 距破牆一哩，需加深 CS 抬 gross → [report](reports/gate_006c_confidence_xsec.md)
```

## 狀態（CAMPAIGN CLOSED — OHLCV NoGo，cross-asset 為前進軸）

- ✗ G1-G6a：單一標的 OHLCV 衍生方向 edge 結構性 NoGo（窮盡特徵/窗口/序列/容量/regime/pooling），
  天花板 ~54% dir_hit、edge≪7bps 成本、leverage-invariant。
- ◐ **G6b/c：cross-sectional 跨標的橫斷面 = 第一個真實新訊號**（MI_LB WF 翻倍，
  augmented+gate net −1.2 / 15% cov），距破成本牆一哩。
- → **衍生焦點 cross-asset 新 campaign**（`exp/btcusdt_1min-cross_asset`）：加深 CS 抬 gross →
  過 gate → 投 RL（d128 network + 棄權機制）。詳見 [closure.md](closure.md)。
