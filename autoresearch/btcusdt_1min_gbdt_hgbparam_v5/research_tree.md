# research_tree — btcusdt_1min_gbdt_hgbparam_v5(gbdt 監督 probe 第八輪)

```
gbdt 一~七輪(wf → 3class → 3class_v5 → w1v5 → actionlabel → tte → tte_reg → hgbparam)
├── L-3C03(第三輪):v5-139 不破 v3-94 —— 但判定在單一凍結超參數點上做出
├── L-HP01(第七輪):HGB 超參數軸關閉 —— 但搜索在 v3-94 載體上做出
└── 本 campaign(交互項保險絲):唯一未測 cell = 兩軸交互;假說 = v5 的失敗是否部分為工作點錯配 artifact(139 欄需更強正則?)
    ├── 設計凍結(6e89f19):2×2 消費 {v3-94, v5-139} × {C00, per-pv tuned};H01–H30 原文沿用 + S31–S36 特化補充臂(seed 43,高 l2×低葉×高 min_leaf 象限,l2 至 200)/ junk-139 完整對稱選擇協定(選擇端 artifact 的直接 null)/ v3 側 0 fits 全引 TSV / GT-V2 四條件主 gate(冠軍對冠軍 + junk 超越)+ GT-V1 交互項記錄件 + GT-Q qdiag(v5 X × τ 首測 cell)/ 跨載體配對 Δ-null
    ├── smoke 七項 ALL PASS:採樣器雙復現、32 cells 引用 assert、跨 pv inner 日曆對齊、v5 C00 f0 + junk 重生成 bit-identical、dry-run ratio 1.43、posctrl ln3
    ├── v5 選擇(37+27 fits,34min):fold-0 排序高 l2 補充臂制霸(S36/S31/S34 前三,C00 27/37);winner S36(d3/11 葉/l2 69.9)inner Δ 僅 +0.00339,top-8 平坦;fold0 vs fold1-3 排序 Spearman +0.524(MTF 死區 caveat 實證)
    ├── junk 選擇(37+27 fits,33min):**高 l2 偏好在純噪音 +45 維完整複現**(S31/S36/S32 前四)→ 維度計數效應非 v5 訊號解鎖;winner H23 inner Δ +0.00450 > v5 臂 = 選擇端 curse 的直接量測;fold0 排序 Spearman +1.000(擾動確為 v5/MTF 特有)
    └── 判定:NoGo(test 26 + null 20 + qdiag 6+2,~19min)
        ├── v5 C00 test 8/8 + junk f0 2/2 bit-identical(引用面 32 cells 另有讀檔 assert)
        ├── GT-V2 0/4:v5_tuned − v3_C00 h60 med −0.00618 / h30 −0.01244(null p95 +0.03845);Q1 −0.01494;**條件 4:v5 tuned-gain −0.00030 < junk tuned-gain +0.00198**(表面調參增益連噪音 artifact 帶都進不去)
        ├── GT-V1 交互項 med −0.00182(fold IQR 0.023,折間翻號)→ 工作點錯配假說直接否證
        ├── GT-Q 未觸碰:S36 ratio 0.9635/0.9964 > C00-on-v5 0.8613/0.9528 —— L-TT03 第四次確認;C00-on-v5 f0 0.8613 載體觀察經 post-hoc f1 0.9528 否決兩折確認形(fold-0 特異)
        └── 經濟翻譯分支未觸發;錨不換;排序基準維持 v3-94 + C00
```

結論:**L-HP02** —— v5 表徵軸雙重終局(L-3C03 獲超參數不變性背書);
「v5 最優工作點確實偏移(高 l2)但天花板不動」;交互軸家族
(L-3C05 / L-KEMB-03 系)第三例 null;junk 對稱選擇協定量出選擇端
curse 帶(inner +0.0045 / test +0.0020),為未來任何「加維度 + 調參」
宣稱的門檻。詳見 [closure.md](closure.md)。
