# Research Tree — btcusdt_1min_ppo_actionadv

```
ppo_actionadv（PPO action-advantage readiness，Phase 0）→ 結案 NoGo（L-AA01）
├─ 前導事實
│  ├─ hgb_reval 2026-07-30：v5-139 分方向/幅度通道；SGO=RSI_20@h30；不平衡免疫（L-IMB01 複現）
│  ├─ R-CT01/R-DC01：監督鏈唯一過 tape 載體；2022+ frozen test 已二次消費（edge 死亡）
│  └─ 新鮮尾端盤點：v5 特徵止於 2025-05-02；OHLCV raw 至 2026-06-11（未建特徵，本案不觸）
├─ Phase 0（全 DEV，outer 窗=DEV-heldout）
│  ├─ design freeze（c32b55c）＋3 處 freeze 後修正揭露
│  │  ├─ G0 規格修正：p⊥r 使 oracle-vs-null 恆假 → G0a/G0b
│  │  ├─ 成本表算術修正：反轉 4c→2c（公式不變，smoke 抓出）
│  │  └─ G0b RSI 尺度：v5 存 RSI/100，中線 50→0.5（首讀作廢重讀）
│  ├─ --smoke ALL PASS（幾何錨定/成本 9 格/無未來標籤/軌跡確定性/P-RL-02/null 重現）
│  ├─ --audit G0：PASS（G0a frac_pos 0.653；G0b gross +1.29 > null p95 0.85；maker2 已 −0.05）
│  └─ --probe（HGB 5-seed×3 heads×四臂×H60/H240×4 折＋shift/vol null＋ridge）
│     ├─ D：pooled mean −0.22/med +1.10；G1a/b/c FAIL；4/4 折在 shift-null 內
│     ├─ inv：pooled +3.10（entry_dist 內嵌 return 資訊；G1b 僅 2/4，非 finding）
│     ├─ S：+1.05/−0.74；DS：−0.69/+0.54，折勝 D 僅 2/4
│     └─ H240 續行臂符號混沌；ridge 全面更差
├─ 假說判定
│  ├─ H-D：FAIL（G1 全滅＋輸 inv＋G5 null 內）
│  └─ H-S：FAIL（G4 pooled 改善為負）
└─ 出口
   ├─ PPO env campaign 不開（P-RL-10）；部署首選維持 R-CT01/R-DC01
   ├─ 前進路徑=新模態過 oracle-MI gate（L-MG01），非學習語義改裝
   └─ 新鮮尾端不觸發重建；結論止於 DEV readiness
```
