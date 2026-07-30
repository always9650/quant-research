# Research Tree — btcusdt_1min_ppo_actionadv

```
ppo_actionadv（PPO action-advantage readiness，Phase 0）
├─ 前導事實
│  ├─ hgb_reval 2026-07-30：v5-139 分方向/幅度通道；SGO=RSI_20@h30；不平衡免疫（L-IMB01 複現）
│  ├─ R-CT01/R-DC01：監督鏈唯一過 tape 載體；2022+ frozen test 已二次消費（edge 死亡）
│  └─ 新鮮尾端盤點：v5 特徵止於 2025-05-02；OHLCV raw 至 2026-06-11（未建特徵，本案不觸）
├─ Phase 0（本案，全 DEV，outer 窗=DEV-heldout）
│  ├─ design freeze（c32b55c）＋ G0 規格修正（p⊥r 使 oracle-vs-null 恆假；改 G0a/G0b）
│  ├─ actionadv_probe.py --smoke   → [pending]
│  ├─ --audit zero-fit（G0a 容量天花板 / G0b 冠軍固定規則 vs shift null）→ [pending]
│  └─ --probe HGB 四臂（inv/D/S/DS × H60/H240 × 4 folds）＋ shift/vol-matched null → [G0 過才跑]
├─ 假說
│  ├─ H-D：D 過 G1 且勝 inv 與 shift null（G3）→ [pending]
│  └─ H-S：D+S 穩定勝 D（G4）→ [pending]
└─ 出口
   ├─ PASS → 另立 PPO env campaign（env/action 實作＋小型 learning diagnostic；不授權 full sweep）
   └─ FAIL → PPO 不開訓；結論止於 readiness（無新鮮 test 可宣稱）
```
