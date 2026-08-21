# Stage 5 — G2 MI probe 報告（期望校準，非否決 gate）

**日期**：2026-08-21 ｜ **spec**：[PROMPT_stage5_costmult_demo.md](../PROMPT_stage5_costmult_demo.md)
§3 G2 + §7 執行 addendum（執行前 commit）｜ **臂集**：全 36 G1 存活臂 × F1–F4
（144 cells，2.5hr）｜ **工具**：`s5_g2_mi_probe.py`｜ **資料**：valid 逐 fold，
test 2022+ 凍結未碰。全表：[stage5_g2_mi.tsv](stage5_g2_mi.tsv)

## §1 執行摘要

1. **MI 層：統計顯著、量級極微**。mi_nat 絕對值 −0.065～+0.064 nats（vs
   oracle-MI gate 門檻 0.3 差 5–50×），但幾乎全臂 4/4 folds 超自身 circular-roll
   null p95（excess +0.02～+0.30——null 為負值因破壞對齊後 CE 惡化）；mi_bal
   多數同過。AUC one-vs-rest 0.53–0.71（d1 慢臂最高 ~0.70）。**根因 A 第五度
   背書**：市場 obs 對 demo 標籤僅有微量統計資訊。
2. **交集天花板（G3 歸因基準，核心讀數）：經濟面全滅**——**144/144 cells
   pred_net < 0、capture 全負**（d1 臂 −0.9～−2.9：probe 路徑不僅賺不到 demo
   的錢，還倒虧 demo net 的 1–3 倍）。段級交集率超 shift-null p95 僅 42/144
   cells，全部集中在 d15 短窗臂（excess 僅 3–7pp）；**全部 d1 臂與 d15W20 臂
   hit ≤ null**（G1 容錯冠軍 he_d1W300 hit 0.04–0.09 vs null 0.07–0.13，
   比隨機對齊還差）。
3. **破碎機制**：demo 段稀疏（he_d1W300 每 fold ~570 段）而 probe argmax 路徑
   碎成 ~16k 段——段級包含（±2 bar）幾乎不可能成立，且高頻翻倉把成本燒穿
   （pred_net −24萬 bps/fold 量級）；進場延遲中位 190–278 bar ≈ 模型與 demo
   段邊界無對齊。統計活（AUC 0.68）/經濟死同構 = L-DH01/L-FF01/L-AS01 家族
   簽名重現。
4. **G1×G2 反向結構**：G1 容錯排名（he_d1W300 最穩）與 G2 交集排名（d15W4
   最高）幾乎相反——短窗臂段密、隨機路徑也易落入段內（null 同高），慢臂段稀、
   包含判準嚴。兩讀數量的是不同的東西：G1=demo 可執行性、G2=demo 可預測性。
5. **依 spec 判準：G2 無 kill（期望校準）**。天花板結論：**G3 若出現任何正
   交集/正經濟讀數，超出本表 null 水位的部分應全額歸因 BC 行為先驗（歸納
   偏置），而非市場可預測性**——這正是 Stage 4 h240 的存活機制（BC 錨刻入
   低換手行為），G2 以獨立儀器確認該歸因框架。

## §2 臂級總表（4-fold 均值；完整見 TSV）

| 臂群 | mi_nat（excess vs null） | AUC+1 | hit（null） | hitP | capture | delay med |
|---|---|---|---|---|---|---|
| ft_d15W4_n{2,3,5} | −0.03（+0.09~+0.13） | 0.56–0.64 | 0.25–0.33（0.19–0.26） | **4/4×3** | −0.09~−0.17 | 1 bar |
| mfe/he_d15W4 | −0.02~−0.01（+0.11~+0.17） | 0.57–0.66 | 0.23–0.29（0.17–0.27） | 2–4/4 | −0.08~−0.40 | 1–2 bar |
| ft/mfe/he_d15W20 | −0.07~+0.00（+0.02~+0.26） | 0.53–0.68 | 0.13–0.31（0.20–0.27） | 0–4/4 | −0.19~−0.37 | 1.5–13 bar |
| ft_d1W{60,300} | −0.04~+0.01（+0.03~+0.20） | 0.57–0.66 | 0.07–0.09（0.09–0.10） | 0–1/4 | −1.05~−1.59 | 13–70 bar |
| mfe_d1W{60,300} | −0.03~+0.06（+0.17~+0.30） | 0.68–0.71 | 0.06–0.08（0.10–0.12） | 0/4 | −0.94~−1.48 | 27–128 bar |
| **he_d1W300_n***（G1 冠軍） | −0.02~+0.01（+0.17~+0.19） | 0.66–0.68 | **0.06（0.09）** | **0/4** | **−2.4~−2.6** | 207–234 bar |
| he_d1W60_n* | +0.02~+0.06（+0.23~+0.25） | 0.69–0.70 | 0.05（0.07–0.09） | 0/4 | −1.2~−1.8 | 38–40 bar |

（hitP = 4 folds 中 seg_hit_rate > 自身 shift-null p95 的 fold 數；capture =
pred 路徑重放 net / demo net0；多空 hit 對稱無偏——長短差 <2pp 全臂）

## §3 對 G3 的含義

- **天花板 = null 水位**：市場 obs 無法定位 demo 段（尤其慢頻臂）。G3 的交集
  統計必配 circular-shift null（spec 既定）之外，本表提供每臂的「純監督基線」
  ——BC 後模型若 hit 顯著超出本表對應值，即為行為先驗的可測貢獻。
- **期望設定**：G3 的活路徑不是「學會預測 demo」而是「BC 錨把低換手結構刻進
  policy 後，靠每段 (n−1)×cost buffer 存活」（= Stage 4 h240 機制 + Stage 5
  容錯 buffer）。對應的臂選擇仍以 **G1 容錯**為主軸：
  1. `he_d1W300_n3`（G1 容錯冠軍代表；n2/n5 讀數同質，取中位 n 一臂即可）
  2. 對照組（spec 既定）：crypto_universal TSMOM。
  3. G2 交集最高的 `ft_d15W4_n2` 不建議入 G3：G1 顯示其 j=5 全 fold 轉負，
     clone 殘差無 buffer（L-S4-04 風險），且其 hit 超額僅 3–7pp 屬短段密度效應。
- probe 自由 argmax 路徑全滅（144/144 負）同時提供 G3 的**下界對照**：任何
  「不帶 BC 錨」的市場驅動路徑預期為深負。
- mfe/he 實現倍數多類版（選配）：僅對最終入選 G3 的臂執行（BC 樣本權重用）。

## §4 方法備註

- MI = Barber–Agakov MI_LB（H(y)−CE）；mi_nat 自然權重、mi_bal (1/3)/π_y 加權
  對 ln(k)（k=在場類數；極高覆蓋臂 valid 段 flat 類可缺席）；null = 20 個
  deterministic circular-roll offsets（roll proba 對 label）各配自身 p95。
- 交集 = argmax 路徑活躍區間 ⊆ demo 段（±2 bar）且區間單獨重放（gross−c_rt）>0；
  null 同 20 offsets。
- 特徵對齊零 lookahead：d1 ts 直接 join；d15 backward searchsorted 至最後一根
  已完成 15min bar（join 覆蓋 assert >0.98 全過）。
- HGB 自然先驗 fit（GBDT_KW，train 段全量），單一 fit 雙權重評估。
