# gbdt_hgbparam_001 — HGB 超參數軸探索詳報(gbdt 第七輪)

設計:[../design.md](../design.md)(FROZEN 2026-07-18,commit 3b50478)
判定:**K-OF(凍結判定樹字面)— GT-H1 0/3、GT-H2 fail;容量軸關閉,
前六輪結論獲容量免疫背書(L-HP01)**。gate 原始輸出:
[gate_output.md](gate_output.md)。

## 0. 執行摘要

| stage | fits | 耗時 | 結果 |
|---|---|---|---|
| smoke ×2(worktree + 主環境) | 2 full + dry | ~5min | ALL PASS(採樣器復現、inner assert、posctrl ln3、C00 f0 bit-identical、成本校準 ratio 1.33) |
| A:31 config × fold0 inner(h60) | 31 | 15.3min | top-8 = H22/H23/H25/H13/H10/H26/H29/H01(全部比 C00 輕) |
| B:top-8 + C00 × fold1–3 inner | 27 | ~13min | winner **H22**(inner med +0.10741,Δ vs C00 +0.00627);posctrl@H01 MI=1.0926≈ln3 |
| test:winner + C00 × 4 折 × h{30,60} | 16 | 5.3min | **C00 8/8 bit-identical**;配對 Δ h60 med −0.00217、h30 med −0.00408 |
| null:配對 Δ-null(20 offsets × 雙真 kwargs,cap 120k) | 40 capped | 4.5min | Δ p5/p95 = −0.02307/+0.01891 |
| qdiag 翼:C00 f0 錨 + winner f0/f1 | 6 | 0.6min | C00 錨逐位復現(0.9528);winner 0.9703/0.9847(反向) |

實測單 fit(C00 full)31s,全程計算 ~45min(遠低於 design 預算 4.5–5h,
成本模型 ratio 1.33 的裕度來自本機較快)。

## 1. Stage A:fold-0 inner 排序 = 「欠擬合側」假說反向

31 config 排序(results_inner.tsv stage=a)重點:

- **top-8 全部比凍結點輕**:H22(d3/8 有效葉/120 it/lr 0.024,有效
  boosting 單位 ~2.8)0.14368、H23 0.13387、H25 0.13223、H13 0.13222、
  H10 0.13033、H26 0.13000、H29 0.12895、H01 0.12743;其有效單位
  2.5–16(多數 < 凍結點 12)、葉數 8–20。
- **C00 = 第 13/31(+0.12039)**,位於輕配置高原的中後段。
- **高 boosting/高容量墊底**:H02(371 單位換算 lr·iter 最高組之一)
  0.06917、H14 0.07696、H20(180 單位)0.08177、H05(371 單位)
  0.08242、H18 0.08576——效應近單調,capacity↑ → inner IC↓。

→ design §0 開放問題 (1)「凍結點是否在欠擬合側」的答案是**否,方向
相反**:12 個有效單位已在平坦高原上,再往上加 boosting/容量單調有害。
「400×0.03 對 460k×94 偏保守」的表面直覺被直測否證。

## 2. Stage B:winner H22 與高原幾何

4 折 inner median:H22 +0.10741 > H23 +0.10717 > H26 +0.10637 > H13
+0.10492 > H10 +0.10464 > H01 +0.10347 > H25 +0.10329 > H29 +0.10273 >
**C00 +0.10114**。

- top-8 全數 > C00,但全距僅 0.0063 ——與配對 Δ-null 帶(±0.02)相比,
  **整個 top-8 對 C00 的 inner 增益都在 null 噪音幅度以內**。
- 高原「頂部」由最輕配置佔據 = 選擇壓力朝輕方向,但幅度不構成訊號。

## 3. Test:配對 Δ 翻負(winner's curse 直測)

per-fold 配對 Δ(H22 − C00,results_test.tsv):

| h | f0 | f1 | f2 | f3 | med | Q1 |
|---|---|---|---|---|---|---|
| 60 | −0.00430 | −0.00003 | +0.00306 | −0.00439 | **−0.00217** | −0.00432 |
| 30 | −0.00695 | −0.00974 | +0.00169 | −0.00121 | **−0.00408** | — |

- inner Δ +0.00627 → test Δ −0.00217,**收縮 −0.0084**(inner→test
  shrinkage 讀數,design §3 預登記)——train 側取 max 的 curse 方向
  如設計預期為保守(壓 winner 不抬 winner)。
- C00 test 面 8/8 與第三輪 results.tsv 逐位重合(L-3C05 三度執行)。

## 4. Gate 與判定

- **GT-H1.1** fail:Δ60 med −0.00217 ≯ null p95 +0.01891(且 <0)
- **GT-H1.2** fail:Δ60 Q1 −0.00432 ≯ 0
- **GT-H1.3** fail:Δ30 med −0.00408 < 0
- **GT-H2** fail:winner ratio f0 0.9703(≮0.90)、f1 0.9847(≮0.95);
  C00 錨 0.9528 逐位復現。**更輕的 winner 壓縮條件 IQR 更少**——τ 條件熵
  對容量雙向不敏感,L-TT03 天花板機制第三次確認,tte 復活條件未觸碰。
- **判定 = K-OF**(inner Δ>0、test fail)。註記:inner Δ +0.0063 本身
  在 Δ-null 帶內,K-OF 與 K-R 的語意在本輪收斂——「平坦高原 + 輕度
  winner's curse」,兩讀法同指容量軸關閉。

## 5. 對前六輪的含意(design §6 預登記翻譯)

- 前六輪全部統計層數字(best-single 0.067 天花板、3C score 排序、
  L-3C03 v5 對比、τ 通道 GT1/GT2)獲**容量軸免疫背書**:凍結點不是
  artifact 來源;在 30 點隨機搜索 + 8× 成本封頂範圍內無更優點,且
  容量增加方向單調有害。
- 經濟層 NoGo 未被觸碰(GO 分支的 IC→bps 翻譯未觸發)。
- **錨不換**:HGB_KW 維持原值;未來輪次引用六輪結論可註
  「已通過容量軸檢驗」。
- 與 TW 監督 bias-variance(資料越多過擬合越重)、L-3C03(高維假象)、
  composite ceiling(XGBoost 二次組合 OOS<單因子)同族:**跨市場第三例
  「容量不是瓶頸、且反向有害」**——資訊論天花板(觀測資訊量 + regime
  非穩態)解釋鏈再加固。

## 6. 方法學(可複用件)

1. **嚴格 train 側 inner-val 選擇 + 配對 Δ-null**:test 側立論對象為
   單一預先固定 config,null-of-max 不需要;winner's curse 方向翻為
   保守且收縮量(−0.0084)成為直接讀數。成本:40 個 capped fits。
2. **帶種子採樣器 + 全精度 literal 凍結 + 復現 assert**:random search
   與預登記紀律相容的實作模板。
3. **cost_mult 成本模型(∝ iters × 有效葉數)+ 50k dry-run 校準**:
   ratio 1.33,預算可信;`max_leaf_nodes` 預設 31 會在 depth≥6 時反綁
   ——depth 軸要生效必須同抽葉數軸(本輪已處理,未來調參 probe 沿用)。
4. **bit-identical 三重錨**(C00 test 8/8 + qdiag 錨 + smoke f0)
   跨環境(worktree venv / 主 venv)穩定。
5. posctrl 欄位 retry(tied-column 退化)必須內建——第三/四輪教訓
   在新工具重演一次(本輪 stage b 首跑即中,修復後 ln3)。

## 7. 原始數據

- [results_inner.tsv](../results_inner.tsv)(58 rows:stage a 31 + b 27)
- [results_test.tsv](../results_test.tsv)(16 rows,frozen_ref 欄)
- [results_null.tsv](../results_null.tsv)(20 offsets)
- [results_qdiag.tsv](../results_qdiag.tsv)(3 rows)
