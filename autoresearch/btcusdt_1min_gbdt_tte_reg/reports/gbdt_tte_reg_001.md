# gbdt_tte_reg_001 — 極值時點回歸 probe 詳報(gbdt 第六輪)

**執行:2026-07-17;design FROZEN b41bcf2;probe 71ef36b;
Stage 0 = 4.2 min、Stage 1 = 21.0 min(遠低於預估 ~3h,regressor 快於
classifier);G0 PASS(3/4 組)→ 全網格;判定 K2b(見 closure.md)。**

原始數據:[results_stat.tsv](../results_stat.tsv)(72 stat rows)、
[results_econ.tsv](../results_econ.tsv)(200 econ rows)、
[cosource.tsv](../cosource.tsv)(100 rows)、
[results_qdiag.tsv](../results_qdiag.tsv);gate 全文:
[gate_output.md](gate_output.md)。

## 1. Stage 0:cosource 與 G0

### 1.1 同源基線(零 fit,預登記預測 3/3 命中)

| 預測 | 實測 | 判 |
|---|---|---|
| τ_u 主同源 = \|r_W\|、與有號 r_W ≈ 0 | corr(τ_u,\|r_W\|) raw +0.46~+0.48、corr(τ_u,r_W) ≈ 0.00 | **命中(翻面確認)** |
| corr((τ₊−τ₋)/W, r_W) ≈ 0.8+ | W30 +0.796 / W60 +0.791 | **命中(有號編碼=方向 proxy,否決證據在案)** |
| filtered 母體 τ± 方向同源走高 | 0.70 → 0.72–0.74 | 命中(輕微) |

τ₊@W60 raw 行與第五輪 cosource.tsv **位元級重合**(+0.6961/−0.0016/
−0.4719)= 標籤機械與 fold 幾何零漂移鐵證。c-過濾 coverage:W30 0.693、
W60 0.768。τ_u 邊際右偏(filt med 24/30、45.5/60)與 RW null 幾何
(smoke:med 47/60)同形——「主導極值靠窗末」大體是隨機漫步幾何,
非 BTC 特有結構。

### 1.2 G0(rt_net,aligned h=W;凍結 400-iter entry,8 fits)

| 組 | ORACLE rt med | (ORC−FIX) Q1 | G0 |
|---|---|---|---|
| W30 dual | +7.65 | +15.54 | PASS |
| **W30 single** | **−2.11** | +5.34 | **G0a fail → 該 GT3 面出局** |
| W60 dual | +17.89 | +25.03 | PASS(與第五輪 oracle 交叉重合) |
| W60 single | +3.81 | +11.93 | PASS |

**Q-E(side-matching headroom 分解)**:W60 上 ORACLE_dual − ORACLE_single
≈ +14 bps/RT、W30 上 single 直接翻負——**拿掉側配,出場擇時上界坍掉大宗
甚至歸零**。側配資訊本質上就是方向資訊(τ± 的同源=±0.70 方向),與
L-AL01 家族一致。entry precision(pred≠0 ∩ y≠0):h30 0.706 / h60 0.769
(E2 母體錯配量化,Q-G)。

## 2. Stage 1 統計層(18 gate cells)

**GT1 18/18、GT2(雙分層)18/18、GT-D 1/18。**

- GT1:rank IC med +0.082(v5/τ_u)~ +0.156(τ₋/W30)vs null p95
  0.024–0.050——**第三次「統計活」**,且雙分層 GT2(有號 r_W + |r_W|
  五分位並取,較第五輪 A1 更嚴)全過:τ± 有號分層 0.047–0.083、|r_W|
  分層 0.158–0.175;τ_u 兩分層皆 0.12–0.17。
- **GT-D(本輪假說主讀數)**:

| 臂 | span ratio(v3 med) | 對照 |
|---|---|---|
| squared | **0.170–0.171** | **= 第五輪序數期望值 0.17(精確複製)** |
| absolute τ± | 0.334–0.345(×1.8) | 唯一過門檻 cell:v5/W60/τ₊ **0.414**(門檻 0.4) |
| absolute τ_u | 0.202–0.203(×1.3) | — |

  1. **先驗 #1 命中**:L2 回歸 = 序數期望值同構,連數值都重合——
     標籤形態(分類 vs 回歸)在 squared 幾何下無關。
  2. **c-過濾歸因(§0 先驗 5)**:squared-filtered ≈ 0.17 = 第五輪
     unfiltered → 過濾**沒有**打開離散度;離散度增益全部來自 loss 形態
     (absolute),歸因乾淨。
  3. **L-TT03 候選成立(系統性)**:absolute > squared 在全部 9 個配對
     cell(×1.3–1.9),條件中位數確實比條件均值離散——但天花板 ~0.41,
     18 cells 僅 1 個貼線通過。
- **qdiag(條件分佈高熵直接量測)**:predicted IQR p50 = 0.667 vs
  邊際 IQR 0.700(**95%**),frac<half = 0.2%——條件分佈幾乎=邊際分佈。
  這解釋了 absolute 的天花板:median 回歸再怎麼跳,條件不確定性本身
  沒被特徵壓縮,離散度就開不到標籤自身的量級。
- posctrl_reg 4/4 雙讀數過(ic 0.72;span 0.77–0.90)→ GT-D fail 歸因
  於訊號,非讀數(第五輪缺的 power check 本輪補上且過)。
- Q-F(v5 交互):IC 面 v5 ≈ v3(L-3C03 第五次);span 面 v5 略高
  (+0.03–0.07),唯一 GT-D pass 落在 v5——量級小、單 cell、不改判定,
  記錄不立案。
- Q-A(W30 vs W60):IC/span/同源結構全部同形,無顯著差異;W30 的
  單通道 oracle 上界更差(G0a fail)。

## 3. 經濟層(GT3 0/8;第十次經濟死)

aligned 配對(h=W)、rt_net med:

| W | FIXED | MARG_dual | MARG_single | TAU 最佳臂 | ORACLE_dual |
|---|---|---|---|---|---|
| 30 | −8.49 | −9.12 | −8.16 | −8.43(single_abs) | +7.65 |
| 60 | −8.39 | −9.08 | −8.52 | −8.76(dual_abs) | +17.89 |

- 全部 TAU 臂 −8.4~−9.7;**TAU − MARG 每 RT 差 −0.6 ~ +0.7 bps**
  (absolute 臂略優於 squared 臂 +0.2~+0.7bps——離散度×1.8 兌換成
  <1bps,量級對齊 L-TT01 算術);TAU − FIXED Q1 全負(結構讀數也無)。
- 即使 GT-D 過線的 (v5/W60/τ₊/abs) 也救不了 GT3:離散度 0.41 × IC 0.15
  攤在 5bps 成本上仍是零頭。經濟死因維持根因 A(進場流無 edge)+
  成本結構,出場自由度非約束。

## 4. 判定(按凍結判定樹)

**K2b**(GT-D 有 cell 過 × GT3 全死):機制歸因精修——「期望值收縮」
不是唯一約束;loss 幾何可以把離散度推 ×1.8,但 (i) 條件分佈≈邊際
(qdiag)封死離散度天花板,(ii) 進場流無 edge + 5bps 成本封死經濟。
**L-TT01 軸關閉判定不推翻**(K2b 凍結語意);17/18 cells 收縮依舊 +
squared=0.17 精確複製,實質上同時構成 L-TT01 的二次加固。
詳細 lessons 與軸語意 → [closure.md](../closure.md)。
