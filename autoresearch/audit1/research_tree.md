# audit1 研究樹 — 22 臂密度–經濟重估（Track L）＋ 時鐘檢定功效稽核（Track C）

零訓練 / 零 RL / 零 inference / 零 frozen 新讀取。承接 label_hygiene1 結案留下的兩個 open thread。

```
audit1（branch worktree/audit1）
│
├─ Track L — 密度–經濟線的 22 臂重估
│  ├─✓ AU1-L0 | 17 個 S5 臂全在凍結 TSV 裡，但 lh1 只用了 3 個 | 三道 gate PASS；第四道 G-UNIQ 抓到 mfe_d1W300_n2≡n3 全程權重相同 → 池 21 | Keep → [report](reports/au1_l0_audit.md)
│  ├─✓ AU1-L1 | 在 16 個獨立 S5 臂上重畫線，6b 五臂 hold-out | CV 0.08→0.545；Track I 5.7%/105 落帶外；bps_day ≈ 1/cover（R² 0.958–0.998）；總損益 CV 0.041 | Keep → [report](reports/au1_l1_line.md)
│  ├─✓ AU1-L2 | Track I 是否被關在行為角落？ | 不是（唯一超出的是「更常空手」那側）；且「虧損通道＝曝險時間」是存活混淆（偏相關翻號） | Keep → [report](reports/au1_l2_behaviour.md)
│  ├─✓ AU1-L3 | 兩家族唯一沒量過的機制：bc_weight 質量 | w0 在 18/22 臂 = 1.0（公式空轉）；n:3→8 跨過 clip 邊界 ⇒ 該比較不是單變因 | Keep → [report](reports/au1_l3_bcweight.md)
│  └─✓ AU1-L4 | 裁決 + baseline diff + L1b 觸發條件 | L-LH1-01/L-S5-03/L-S6B-02 三處修訂；L1b 0/3 條件、且 Track I 模型已刪需重訓 → 不觸發 | Keep → [report](reports/au1_l4_verdict.md)
│
└─ Track C — 時鐘歸屬檢定的功效稽核
   ├─✓ AU1-C0 | 三份已發表 DST 讀數逐值複現 | 108/108 PASS；登記三者 N（151k / 64k / 4.3k） | Keep → [report](reports/au1_c0_recon.md)
   ├─✓ AU1-C1C2 | 這個儀器需要多少樣本？ | 無「placebo 過但功效不足」中間帶；bookDepth 與極值皆過（餘裕 16.7×/4.5×/2.9×），標籤差 1.5–1.9× | Keep → [report](reports/au1_c1_power.md)
   └─✓ AU1-C3 | 放大母體重測標籤時鐘（train+valid × 4 源 × n{2,3,5,8}） | 64/64 讀數 amp_excess < 1.5 ⇒ 不是母體不夠，是沒有東西可解析；標籤時鐘軸收口 | Saturate → [report](reports/au1_c3_labelclock.md)
```

## 預登記預測結果（6 項）

| 預測 | 裁定 |
|---|---|
| P-AU1-1a `per1000seg` CV 0.08 是 3 點假象 | **成立** |
| P-AU1-1b 密度/`per1000seg` 的 R² 顯著低於曝險或換手座標 | **推翻（反向）**——密度是全域最佳座標 |
| P-AU1-1c n=8 臂離群 2.1× 不複現 | **成立** |
| P-AU1-2（已揭露，不計命中） | 形式化：`bps_day` 下 6b 兩臂較不糟，但**總損益三者相同** |
| P-AU1-3 cover-normalised 改排序、`early_stop` 比 density 更能排序 | **成立**（後者 4/5 口徑） |
| P-AU1-4 6b「動作 0 權重質量」≥1.5× 但排不動殘差 | **兩半皆成立**（2.11× / 1.68×；Spearman +0.097） |
| P-AU1-5 最小 N ≫ 4,276；極值邊際或不過需降級 | **前半成立、後半推翻**——極值餘裕 2.9–4.5×，**不需降級** |
| P-AU1-6 不存在把 net 排到 R² > 0.7 的單一座標 | **argmax 口徑推翻（最高 0.839）、median 口徑成立** |
