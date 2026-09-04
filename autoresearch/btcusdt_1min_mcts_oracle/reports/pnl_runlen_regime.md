# 補遺 S1 — 盈虧 × 持單長度 按進場點 vol regime 分層（純離線描述統計）

**執行：2026-09-03 ｜ spec：[PROMPT_rule_exit_regime.md](../PROMPT_rule_exit_regime.md) §S1
（預註冊 958fadc）｜ 工具 `tools/mcts_oracle/pnl_runlen_regime.py`（自問答輪 scratchpad
`pnl_vs_runlen.py` 搬入＋backward-only regime）｜ 零訓練；frozen test（ts ≥ 2022-01-01）未觸
（宇宙載入 assert）；資料 [pnl_runlen_regime.tsv](pnl_runlen_regime.tsv)（130 列）。**

**紅線聲明**：mfe 三臂出場 future-defined，僅認識論對照，不構成可執行宣稱；census 8 臂為規則自身出場
（可執行口徑），但 L-S6-01 已錨定其淨 edge 為負。本補遺全部為**事後量、不可交易**的描述統計。

陳述標示：〔S〕spec 凍結／〔E〕執行中發現／〔I〕執行者推論。

## 1. 儀器記錄（判準未動；本補遺無 kill 判準）

- 〔S〕regime：15min Wilder ATR(20)/Close rolling percentile（8640 bars = 90 天、min_periods 480）三分位；
  進場點 regime = 執行 bar 前一根已完成 15min bar。〔E〕regime 於 fold train∪valid 連續宇宙上計算，
  故 valid 段無 warmup 損失；F3 train 起點 warmup 僅 3 筆標 `na_warmup`（TSV 保留列，本文不列）。
- 〔E〕儀器事件：worktree 內 `uv run` 自建了缺 pyarrow 的 venv 導致首跑 ImportError；改以主 repo venv
  重跑，程式碼未改。與判準無關。
- 〔S〕長尾 = 該臂該窗全體 run 長 ≥ q75；tail_share 為各 regime 內落入長尾的比例（全體恆 ≈0.25）。

## 2. 主表（F3 train；net 單位 bp；ρ = Spearman(len, net)）

| 臂 | regime | n | win | med net | ρ | tail share | tail win | tail med net |
|---|---|---|---|---|---|---|---|---|
| donch_N20 | all / low / mid / high | 3177 / 1337 / 879 / 947 | .251 / .248 / .254 / .258 | −59.8 / −48.6 / −62.6 / −91.4 | +.60 / +.63 / +.57 / +.61 | .26 / .28 / .27 / .24 | .64 / .65 / .59 / .69 | +59.7 / +61.9 / +53.1 / +75.8 |
| donch_N55 | all / low / mid / high | 1256 / 496 / 368 / 387 | .304 / .329 / .296 / .284 | −90.7 / −64.6 / −93.1 / −141.8 | +.64 / +.69 / +.62 / +.64 | .25 / .27 / .23 / .24 | .74 / .82 / .71 / .67 | +181.6 / +213.1 / +207.5 / +152.2 |
| zz_kz3 | all / low / mid / high | 2801 / 1063 / 768 / 955 | .301 / .322 / .277 / .298 | −67.8 / −52.1 / −71.4 / −101.5 | +.66 / +.67 / +.67 / +.67 | .25 / .28 / .25 / .23 | .72 / .72 / .68 / .76 | +105.6 / +82.1 / +72.1 / +154.9 |
| sr_breakout_1h | all / low / mid / high | 3808 / 1503 / 1103 / 1194 | .290 / .287 / .288 / .295 | −49.3 / −37.5 / −49.4 / −81.3 | +.38 / +.38 / +.40 / +.38 | .29 / .28 / .28 / .31 | .54 / .55 / .54 / .53 | +13.6 / +14.9 / +7.7 / +19.5 |
| sr_bounce_4h | all / low / mid / high | 1431 / 648 / 412 / 371 | .386 / .358 / .410 / .407 | −40.7 / −38.4 / −36.8 / −72.0 | +.17 / +.14 / +.10 / +.27 | .28 / .24 / .30 / .32 | .55 / .52 / .51 / .63 | +43.0 / +4.9 / +6.2 / +139.3 |
| kline_hammer | all / low / mid / high | 1434 / 551 / 408 / 462 | .506 / .456 / .500 / .563 | +1.5 / −5.4 / −1.0 / +22.3 | −.23 / −.25 / −.21 / −.25 | .94 / .93 / .96 / .93 | .48 / .42 / .48 / .54 | −3.9 / −11.3 / −5.6 / +14.9 |
| kline_engulf | all / low / mid / high | 1883 / 643 / 548 / 689 | .486 / .425 / .487 / .544 | −2.8 / −8.0 / −2.4 / +13.7 | −.28 / −.24 / −.28 / −.32 | .25 / .22 / .27 / .27 | .37 / .34 / .37 / .40 | −28.0 / −32.1 / −27.7 / −24.7 |
| kline_invham | all / low / mid / high | 1179 / 458 / 352 / 366 | .514 / .472 / .545 / .538 | +3.6 / −3.1 / +10.5 / +11.9 | −.26 / −.26 / −.33 / −.20 | .93 / .93 / .91 / .93 | .49 / .45 / .51 / .52 | −2.7 / −7.3 / +2.0 / +7.4 |
| donch_mfe（future） | all / low / mid / high | 3149 / 1323 / 871 / 941 | .669 / .587 / .687 / .766 | +15.4 / +6.4 / +15.5 / +38.4 | +.49 / +.52 / +.50 / +.48 | .25 / .25 / .26 / .24 | .86 / .80 / .87 / .92 | +47.2 / +29.3 / +41.3 / +74.0 |
| zz_mfe（future） | all / low / mid / high | 2783 / 1060 / 761 / 947 | .663 / .580 / .690 / .732 | +13.9 / +6.1 / +13.5 / +31.3 | +.51 / +.52 / +.49 / +.52 | .25 / .24 / .26 / .26 | .86 / .83 / .85 / .91 | +44.7 / +22.5 / +34.9 / +75.1 |
| engulf_mfe（future） | all / low / mid / high | 1882 / 642 / 548 / 689 | .704 / .595 / .714 / .798 | +13.8 / +4.8 / +11.1 / +32.3 | +.48 / +.51 / +.48 / +.51 | .27 / .27 / .26 / .27 | .87 / .80 / .84 / .96 | +31.4 / +15.0 / +24.3 / +71.7 |

〔E〕hammer/invham 的 tail share ≈ 0.93–0.96：run 長 65–73% 恰為 300（timeout），q75=300 → 「≥q75」
幾乎涵蓋全體，長尾切分對此二臂無鑑別力（engulf q75 略高故正常）。此為儀器的四分位在離散長度
分佈下的退化，如實標示，不回改。

## 3. 跨 regime 讀數摘要（F3 train／F3 valid／pooled valid F1–F4 三窗一致者才列）

1. 〔E〕**ρ 符號跨 regime 全部不變**：通道族（donch/zz/sr）三 regime 皆正、K 線族三 regime 皆負、mfe
   三 regime 皆正；三窗（F3 train / F3 valid / pooled valid）皆如此（TSV 130 列無一例外，
   sr_bounce_4h 於 F3 valid low 僅 +0.09 但仍正）。
2. 〔E〕**通道族**：high-vol 之 median net 最負（donch_N20 −91.4 vs low −48.6；zz −101.5 vs −52.1）而
   長尾 net 最大（zz high tail +154.9 vs low +82.1；sr_bounce high +139.3 vs +4.9），勝率跨 regime 幾乎
   不動（.25–.33）。pooled valid：同型（donch_N20 high med −64.3 vs low −42.1；zz high −73.9 vs −43.3）
   但長尾 net 量級縮至 +32~+82。
3. 〔E〕**K 線族**：high-vol 之勝率與 median net 最高（F3 train hammer .563/+22.3、engulf .544/+13.7、
   invham .538/+11.9；F3 valid hammer .567/+24.5、invham .582/+53.5）；**但 pooled valid F1–F4 不穩**
   （hammer high +2.7、engulf high +6.0、invham high **−20.4**；low 三臂皆負）。
4. 〔E〕**mfe（future-defined）**：high-vol 全面最強（勝率 .73–.80、median +31~+38），low 最弱
   （.58–.60、+5~+6）——構造性（mfe 極值隨 vol 放大）。

## 4. 逐預測裁決

| 預測（凍結） | 裁決 |
|---|---|
| **P-S1-1** 長尾贏家佔比隨 vol regime 變化（high-vol 長尾 net 更大但勝率更低）；ρ 符號跨 regime 不變 | **部分兌現**：ρ 符號不變 ✓（130/130 列）；high-vol 長尾 net 更大 ✓（通道族/mfe）；「勝率更低」✗——通道族勝率跨 regime 平（.25–.33），K 線族 high-vol 勝率反而**更高** |

## 5. 執行者推論〔I〕

- K 線族 high-vol 的正 median 是本補遺唯一「看起來像可條件化」的讀數，但 pooled valid 三臂中 invham
  high −20.4 且 hammer/engulf 僅 +2.7/+6.0，量級在 14bp 成本同階、跨折不穩，**不構成 regime gate
  候選**；且此為 F3 主讀數揀選後的事後觀察（多重比較未校正）。
- 通道族「越長越贏」與 K 線族「越短越贏」在三個 vol regime 中結構不變 → 出場參數方向不因 regime
  而異，支持 §A 以單一格點（不按 regime 分段）掃描即足以代表。
- frozen test 未觸；零訓練。
