# Stage 6 — G2' MI 期望反轉＋配對鑑別 probe 報告

**執行：2026-08-25 ｜ spec：[PROMPT_stage6_ta_demo.md](../PROMPT_stage6_ta_demo.md)
§4 G2' + §8 addendum（預註冊 ec521b8；用戶裁決臂集=2 存活教材臂＋8 被 kill
可執行 base 臂純方法學讀數）。G2' 無 kill（期望校準）。儀器沿 s5_g2_mi_probe
協定逐字；smoke（stride 20）先行全過後全量執行。**

**一句話總結：MI 期望反轉呈「族分裂」——通道/趨勢狀態族大幅反轉
（donch_N20 mi_nat +0.35、zz +0.14，前者超 oracle-MI gate 0.3），事件錨定
反轉族（K 線）不反轉（MI_LB 深負）；配對鑑別 probe 四配置全「可分」
（AUC 0.69–0.80，P-S6-4 反預測→G3 可積極教 0）。與 G0' 合併給出 saga
終局雙面圖：「找得到但不值錢（TA nowcast 族）vs 值錢但找不到（oracle demo）」。**

---

## 1. Part A — MI probe（[stage6_g2_mi.tsv](stage6_g2_mi.tsv)，52 列）

儀器掃全部 13 個物化臂（addendum 10 臂＋3 個被 kill mfx 臂為補充列；
全部 methodology_only 除 2 存活臂）。valid 逐 fold 中位摘要：

| 臂 | mi_nat med | AUC(+1) | hit vs null | bar_cov | 備註 |
|---|---|---|---|---|---|
| A_donch_N20_15min | **+0.347** | 0.884 | 0.054 ≈ 0.053 | 0.751 | 超 oracle-MI gate 0.3 |
| A_donch_N20_15min_mfx | +0.191 | 0.824 | 0.064 > 0.028 | 0.422 | |
| A_zz_kz3_15min | +0.144 | 0.845 | 0.066 ≈ 0.072 | 0.756 | |
| A_donch_N55_15min | +0.038 | 0.746 | 0.062 ≈ 0.056 | 0.572 | |
| A_kline_engulf_15min | −0.071 | 0.622 | 0.031 ≈ 0.029 | 0.072 | |
| A_kline_engulf_15min_mfx（存活臂） | −0.020 | 0.656 | **0.035 > 0.018** | 0.032 | 唯一穩定超 null 交集 |
| A_kline_hammer_15min_mfx（存活臂） | −0.035 | 0.668 | 0.019 ≈ 0.018 | 0.006 | |
| A_kline_hammer/invham_15min | −0.05~−0.08 | 0.57–0.62 | ≈ null | <0.02 | |
| A_sr_breakout_1h | −0.179 | 0.735 | 0.063 < 0.069 | 0.670 | |
| A_sr_bounce_4h | −1.048 | 0.503 | 0.072 < 0.080 | 0.737 | 長 run 錯校準極端 |

**讀數紀律（必讀）**：
- **capture 欄不可經濟解讀**：capture = pred_net / rule_net 而 8 個 base 臂
  rule_net < 0（G0'），負/負=正比值（如 donch_N20 「+10.6」= pred 虧損為規則
  的 10.6 倍）。G2' 本就無經濟宣稱；G3 若引用須以絕對 net 重述。
- **circular-roll null 在長 run 標籤下失去鑑別力**：mi_nat_p95 中位 −0.10~−0.86
  （roll 後 proba 對長恆定段錯位→CE 爆炸）→「超自身 null」對本臂集近乎
  恆真，**量級比較才有意義**（方法學教訓，入 L-S6-02）。
- **MI_LB 深負 = 校準崩壞非「負資訊」**（下界性質）；K 線臂深負主因=稀疏
  事件錨定＋15min K 線幾何不在 1min v5 特徵集內（結構性 obs 缺口）。

## 2. Part B — 等量下採樣期望反轉（[stage6_g2_pairtest.tsv](stage6_g2_pairtest.tsv)，60 列）

每臂配 S5 未濾 he_d1W300_n3（主對照）；存活臂另配 he_d1W60_n3。
Δmi_nat = A − ref（逐 fold；等量下採樣 per class × split，seed 固定）：

| 臂 vs he_W300_n3 | Δmi med | folds Δ>0 | | 臂 | Δmi med | folds Δ>0 |
|---|---|---|---|---|---|---|
| donch_N20 | **+0.323** | 4/4 | | engulf | −0.393 | 0/4 |
| donch_N20_mfx | +0.246 | 4/4 | | engulf_mfx（存活） | −0.361 | 0/4 |
| zz_kz3 | **+0.153** | 4/4 | | hammer | −0.852 | 0/4 |
| donch_N55 | −0.112 | 0/4 | | hammer_mfx（存活） | −0.618 | 0/4 |
| sr_breakout_1h | −0.047 | 2/4 | | invham / invham_mfx | −0.84~−0.90 | 0/4 |
| sr_bounce_4h | −0.657 | 0/4 | | 存活臂 vs he_W60_n3 | −0.10/−0.17 | 各 1/4 |

- **反轉成立＝通道/趨勢狀態族**（donch_N20、zz；4/4 folds、量級 5–100× S5
  對照）——標籤是 obs 歷史的**平滑狀態函數**（通道位置/zigzag leg 可由
  MS_Return/BB 族 nowcast 重建）。
- **反轉不成立＝事件錨定族**（K 線全族、sr）與**長記憶通道**（donch_N55：
  825min 通道極值超出特徵集有效記憶）。
- **對預登記對象（2 存活臂）P-S6-2 反預測**：兩教材臂 Δ 全負。

## 3. Part C — 配對鑑別 probe（[stage6_g2_pairdisc.tsv](stage6_g2_pairdisc.tsv)）

基底 he_W60_n5_k030（主）/n3_k030（副）；kept（乾淨趨勢）vs masked（被濾
反轉）段、進度對齊 p∈{10%,25%} 取 v5 特徵＋方向欄（masked 段方向由 s5 base
回收防標籤洩漏）；label-shuffled null 20 draws。

| 配置 | separable folds | 裁定（≥3/4 規則） |
|---|---|---|
| he_W60_n5_k030 p10 | 3/4（F4 落 null） | 可分 |
| he_W60_n5_k030 p25 | **4/4** | 可分 |
| he_W60_n3_k030 p10 | 3/3（F3 樣本不足除外） | 可分 |
| he_W60_n3_k030 p25 | 3/3 | 可分 |

AUC 0.69–0.80 vs null p95 0.51–0.66。**P-S6-4 預測「不可分」反預測——
0 類矛盾主張被否決；依 spec §4 凍結規則：G3 教材可積極教 0。**
**Caveat（預先揭露）**：可分性可能主要載於 vol/regime 條件（低 vol 段更易
通過 κ·B 濾波→分類器可從 vol nowcast 判別）而非「未來反轉預知」；與根因 A
相容——本讀數支持「教 0 有統計基礎」，不支持「方向可預測」。

## 4. P-S6 裁定彙總

| 預測 | 裁定 |
|---|---|
| P-S6-2（MI 期望反轉） | **族分裂**：nowcast 狀態族成立（donch_N20/zz 4/4）、事件錨定族與存活教材臂反預測。機制修正：「obs 函數」非充分條件，須「標籤可由既有特徵集重建」——15min K 線幾何是 1min v5 的結構性 obs 缺口 |
| P-S6-3（B 軌 mfe vs he MI） | 不可執行（Track B 教材量歸零；§8 已預記） |
| P-S6-4（配對鑑別「不可分」） | **反預測**：四配置全可分 → G3 可積極教 0（附 vol-regime caveat） |

## 5. 機制終局（與 G0' 合併）

saga 雙面圖在本 stage 閉合：
- **找得到但不值錢**：TA nowcast 族標籤 MI 高達 0.35（超 oracle gate）、
  AUC 0.88、bar_cov 0.75——「找得到」由構造解決；但 G0' 判規則自身無
  net edge（gross 負或 < 成本）。高 MI ≠ edge：標籤=obs 的確定函數時
  MI 量的是重建難度非資訊優勢。**oracle-MI gate 的適用前提由此收窄：
  gate 只對「標籤攜帶未來資訊」的假說有裁決力**（入 L-S6-02）。
- **值錢但找不到**：oracle/成本倍數 demo（S5）MI ≤ 0.065、G3 三分離。
- 兩面合併=根因 A 的完整形狀：BTC 1min OHLCV obs 中「可重建的結構」
  無 edge，「有 edge 的結構」不可重建。

## 6. G3 桌面（依 spec 執行待裁決；此處僅列選項不啟動）

1. **教材臂 BC 注入**（engulf_mfx / hammer_mfx；G1' 存活、交集超 null 唯一臂
   engulf_mfx）：G3 主判準 capture>1 對規則 replay＋教 0 vs 遮罩消融（Part C
   已給「可積極教 0」的統計基礎）＋position 消融前 2 名。機制預期：MI 深負
   →「找得到」面悲觀，L-S5-03 三分離複現風險高；教材價值集中事件後 30min。
2. **donch_N20 否決通道測試**（方法學臂）：規則可 nowcast（MI 0.35）＋規則
   net 為負 → G3 通道 B（RL 學否決壞觸發）的乾淨測試場；但 gross −30k 需
   否決掉絕大多數觸發才翻正≈退化 always-flat，機制預期悲觀。
3. **campaign 收口**：G0'+G2' 已閉合雙面圖；G3 任何臂的先驗勝率低。

## 7. 資產

- 工具：tools/mcts_oracle/s6_g2_mi_probe.py（Part A/B/C；--smoke stride 20）。
- 報表：stage6_g2_mi.tsv（52）/stage6_g2_pairtest.tsv（60）/
  stage6_g2_pairdisc.tsv（16）。
- 執行成本：Part C 9s；A+B 全量 12,452s（≈3.5h，nohup 離線）。
