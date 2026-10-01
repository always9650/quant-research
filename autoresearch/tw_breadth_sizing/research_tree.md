# TWD-PTF-001 — Decision Graph

格式：`<節點> | trial | 讀數 | 決策 | 下一步`（壓縮單行，見 `autoresearch/research_tree_example.md`）

```
ROOT  L-TSM05 測了「弱市棄權」並失敗；L-TSM06 指著「弱市加碼」從未被測
│
├─ S0  Stage 0 錨點重測（g2_5_market_gate 一行不改）  | BSZ-S0 | ✓ 錨點全部逐位重現（Δ≤0.1） | 儀器與資料鏈完整 | —
│
├─ A   Stage A  K1：breadth 五分位 × 逐年樣本        | BSZ-A  | ✓ 237 日 / top-2-year 61.6% | K1 PASS | 放行 Stage 1
│  └─ A'  同一把尺量在 L-TSM06 自己的面上           | BSZ-A  | ✗ 140 日 / 85.7% 集中 2021–22 | **錨點的面會被 K1 擋下** | → L-BSZ02
│
└─ 1   Stage 1  連續 tilt，λ=1 主格                  | BSZ-1  | ΔSharpe +0.22、maxDD −43.9（未惡化）、Q1 +22.9 | P-BSZ-01 MISS（GREY 帶） | —
   ├─ 1a  N1 w 重排                                 | BSZ-1  | ✓ 超過 p95（0.5% draw ≥） | 過 | —
   ├─ 1a' N2 breadth 環狀位移（決定性）              | BSZ-1  | ✗ +0.42 vs p95 +0.73，25% offset ≥ | **沒有擇時內容** | ✗ 關軸
   ├─ 1a" N3 同曝險 scaled                          | BSZ-1  | Sharpe 恆等 baseline；maxDD −48.4 vs tilt −43.9 | 對 Sharpe 無鑑別力 | 記入誠實邊界
   ├─ 1b  λ 劑量反應 0.25→1.00                      | BSZ-1  | ✓ 3/3 遞增，但 null 同步遞增 | 命中卻不構成證據 | —
   ├─ 1c  mom60 對照臂                               | BSZ-1  | ΔSharpe +0.45 但同樣 UNDER N2；test 僅 +0.09 | 與主格同病 | —
   └─ 1d  test 對照面                                | BSZ-1  | ΔSharpe +0.03 | 不跨面複製 | ✗ 關軸
```

**裁決草案 Converge。** 關掉「signed breadth 當 sizing 分母」整條軸（棄權由 L-TSM05 關、連續 tilt 由本卡關）。

**未開的 thread（in-sample 發現，不在本卡宣稱）**：U 型暗示有資訊量的可能是 `|breadth − 中位|`
（市場分歧度）而非帶符號的 breadth。交 HypothesisLead，若開卡只能在 forward 面測（L-TWX09）。

圖例：⌛ 進行中 ｜ ⏸ 待前置 ｜ ✓ 完成 ｜ ✗ 關閉（附理由）
