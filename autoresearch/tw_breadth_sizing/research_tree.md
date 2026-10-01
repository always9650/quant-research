# TWD-PTF-001 — Decision Graph

格式：`<節點> | trial | 讀數 | 決策 | 下一步`（壓縮單行，見 `autoresearch/research_tree_example.md`）

```
ROOT  L-TSM05 測了「弱市棄權」並失敗；L-TSM06 指著「弱市加碼」從未被測
│
├─ S0  Stage 0 錨點重測（g2_5_market_gate 一行不改）     | BSZ-S0 | ⌛ | — | 錨點能否重現
│
├─ A   Stage A  K1 可行性：breadth 五分位 × 逐年樣本     | BSZ-A  | ⌛ | — | K1 觸發則整卡當場結案
│
└─ 1   Stage 1  連續 tilt w = 1 + λ(1 − 2u)，λ=1 主格    | BSZ-1  | ⏸ | — | 待 A 通過
   ├─ 1a  三道 null（shuffle / roll / scaled）           | BSZ-1  | ⏸ | — |
   ├─ 1b  λ 劑量反應 0.25 / 0.50 / 0.75 / 1.00           | BSZ-1  | ⏸ | — |
   └─ 1c  mom60 對照臂（不選、不裁決）                    | BSZ-1  | ⏸ | — |
```

圖例：⌛ 進行中 ｜ ⏸ 待前置 ｜ ✓ 完成 ｜ ✗ 關閉（附理由）
