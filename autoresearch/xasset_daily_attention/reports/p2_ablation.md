# P2 — C 臂歸因消融（7d，h=5，K=3，patience 12，null 10 offsets）

目的：即使 Phase 1 NoGo，P2 正控制證明架構有力，故完成 attribution：時間窗 T、macro/conditioning token、token 身分對應三者是否對真標籤有任何貢獻。

| 設定 | label | mi_med | null95_med | folds_pass | gS_med | nS_med |
|---|---|---|---|---|---|---|
| T=5 | cs5 | -0.0013 | -0.0059 | 0 | -0.5495 | -0.6239 |
| T=5 | pool5 | -0.0240 | -0.0007 | 0 | nan | nan |
| T=5 | r5 | -0.0169 | -0.0105 | 0 | -0.4959 | -0.5250 |
| T=20（基準，pat12） | cs5 | -0.0043 | -0.0052 | 0 | -0.9621 | -1.1182 |
| T=20（基準，pat12） | pool5 | -0.0796 | -0.0097 | 0 | nan | nan |
| T=20（基準，pat12） | r5 | -0.0207 | -0.0111 | 0 | -1.1028 | -0.8826 |
| T=60 | cs5 | -0.0030 | -0.0051 | 0 | -0.6751 | -1.0235 |
| T=60 | pool5 | -0.0653 | -0.0090 | 0 | nan | nan |
| T=60 | r5 | -0.0155 | -0.0105 | 0 | -0.8271 | -0.8815 |
| T=20 去 macro+cond token | cs5 | -0.0037 | -0.0053 | 0 | -0.3646 | -0.7134 |
| T=20 去 macro+cond token | pool5 | -0.0592 | +0.0003 | 0 | nan | nan |
| T=20 去 macro+cond token | r5 | -0.0152 | -0.0100 | 0 | -0.7500 | -0.7811 |
| T=20 打亂 token 對應 | cs5 | -0.0032 | -0.0048 | 0 | -0.2970 | -0.5012 |
| T=20 打亂 token 對應 | pool5 | -0.0308 | -0.0064 | 0 | nan | nan |
| T=20 打亂 token 對應 | r5 | -0.0167 | -0.0097 | 0 | -0.7630 | -0.9221 |

各設定 encoder val CE（f0/f1/f2，ln3 = 1.099）：T5 1.100/1.140/1.089；T20 1.079/1.152/1.100；T60 1.078/1.125/1.098；去 macro 1.089/1.130/1.086；打亂 1.096/1.136/1.114。

## 判讀

1. **時間軸非訊號源**：T 5→20→60 的 r5/cs5 MI 中位皆在 null 帶內且無單調上升（對照 L-CAA09 快照充分）。
2. **總經 token 零貢獻**：去掉 macro+conditioning token 後 MI 與 val CE 無可辨差異，皆 ≤ null。
3. **token 身分零貢獻**：打亂非目標 token 對應後同樣無差 → attention 未從任何跨 token 對應學到東西。
4. 所有 15 個 (設定×label) 格點 folds_pass ≤ 1/3，encoder val CE 全 ≈ ln3 或更差（監督訊號不可學）。

## STOP 裁決

Phase 2 三消融全零增量 → 依 design「拿掉 macro 無差 → 在此層 STOP」。**Phase 3（端到端組合目標）與 Phase 4（經濟 gate）不進**。Campaign 收口，見 closure.md。
