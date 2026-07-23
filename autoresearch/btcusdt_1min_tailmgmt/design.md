# design.md — BTCUSDT 尾部管理設計輪(entry-layer,2026-07-23)

**狀態:FROZEN(commit 即凍結;歸因讀數與兩支預註冊桿全 literal,
inner-val 限定,test 零接觸)**

> 對象 = supp C1 揭露的肥左尾(Q1 −11~−72;DEF2×240 mean 2/4 折
> 貼零/負)。**邊界聲明(硬性)**:本輪**不做任何出場決策/出場
> 規則**——L-XO01 已終局關閉叢集內出場決策軸(SL 家族 med/Q1 雙
> 面已死);本輪全部桿件作用於**進場層**(選擇過濾與相對權重),
> `trade.leverage` 不碰(用戶 2026-05-08 指示);L-AS01 為 TW 執行
> 域結論,不約束本輪,但其「統計層活經濟層死」教訓要求 Phase 2
> 必附成本/增益比。BTC p_side-sizing 已死(exit_oracle 讀數 4),
> 本輪桿件為 **vol 條件**,未測軸。

## 1. 載體(全凍結,零 fit)

- 事件集(inner-val 面):XT = DEF2×240(preds/xt_DEF2_240_f{k}.npz
  之 s_iv + τ*_XT literal)/ DC = 方向高容量點(npz p_iv +
  τ_dir^cap literal [0.618, 0.534, 0.646, 0.627])/ TH = R-TH01
  (τ*_TH literal);叢集去重、h60 Close、mk2;
- vol 座標 = trailing RV60(exit_oracle 同式);
- A/B 分離沿 exit_oracle E literal(A 56780 / purge 1440 / B 56780):
  **Phase 1 歸因限 A 面;Phase 2 桿件驗證限 B 面**。

## 2. Phase 1:尾部歸因(A 面,描述性)

per (事件集 × fold):
- net 分佈 vs RV60 十分位:每分位 med / mean / Q1 / Q05 / n;
- 左尾集中度:淨值最差 5% 事件的 (a) RV 分位直方 (b) 叢集長度
  (c) 時段(UTC 小時四分段)分佈;
- Spearman(RV60, net)、Spearman(RV60, |net|);
- 讀數判讀(不 gate):左尾是否可由進場時可觀測變數(RV 分位)
  識別 ≥ 50% 集中度。

## 3. Phase 2:兩支預註冊桿(B 面驗證;只此兩支,不加不改)

- **L1 vol-parity 權重**:w_i ∝ 1/RV60_i(fold 內歸一化,總預算
  不變);讀數 = 加權 vs 等權的 mean / Q1 / med Δbps;
- **L2 極端 vol 排除**:剔除 entry RV60 落全折 rolling 分佈頂端
  十分位者(進場層過濾);讀數 = 剩餘集 mean / Q1 / med vs 原集,
  **null = 隨機等量排除**(200 draws,seed 20260728,per fold)
  ——排除增益須 > 隨機排除帶 p95 才算真(非機械縮樣本效應);
- **判準(預註冊)**:桿件「活」:= B 面 ≥3 折 mean 改善為正 且
  Q1 改善為正 且 med 不轉負 且(L2 需)> 隨機排除 null p95;
  活 → 記錄件(**不自動投 test**;test 驗證屬後續獨立決策);
  死 → 尾部不可由 vol 座標於進場層管理,記錄結案(下一候選
  座標留白,不在本輪擴增)。

## 4. 紀律

零 fit;test 零接觸;工具 `tools/feature_diagnostics/
gbdt_tailmgmt_probe.py`(--stage attr / lever);輸出
`autoresearch/btcusdt_1min_tailmgmt/{results_attr.tsv,
results_lever.tsv, closure.md}`;/worktree;commit 分層。
