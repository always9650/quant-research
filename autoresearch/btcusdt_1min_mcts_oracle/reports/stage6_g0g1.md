# Stage 6 — 普查＋G0'＋G1' 離線裁決報告

**執行：2026-08-25 ｜ spec：[PROMPT_stage6_ta_demo.md](../PROMPT_stage6_ta_demo.md)
（預註冊 commit 5ad2211，判準執行前寫死）｜ 工具 smoke 40/40 全過（含五卡截斷
不變性=禁重繪）｜ 資料：dev 宇宙 < 2022-01-01，frozen test 未觸。**

**一句話總結：Track A 8/8 可執行 base 臂 G0' 全滅（規則自身 costed replay 全負）、
Track B 0/36 存活（κ·B 尺度單調性在 BTC 1min 幾乎不存在→密度下限 kill）；
唯二存活 = 兩個 future_exit 教材臂（engulf_mfx / hammer_mfx）。**

---

## 1. 儀器修正記錄（普查階段攔截，kill 判準未動）

- **sr_breakout 實作 bug**：首版以「當前收盤」查最近水平（sup ≤ C[k] 構造上使
  breakdown 條件恆假）→ 普查 0 事件全 TF 異常暴露 → 修正為「前一根收盤」定
  參考水平（spec 附錄 A「由上而下穿越」語義）；修正後 smoke 40/40 重過、
  普查重跑（1h 3.18/day、4h 0.68/day 入頻帶）。commit 176a88a。
- **1min 成臂排除**：spec §2-A 凍結「1min 僅 documentation」；首版成臂邏輯漏
  排除（star@1min 1.13/day、dtb@1min 2.02/day 落帶內），同 commit 修正。

## 2. 事件頻率普查（§3；[stage6_census.tsv](stage6_census.tsv)）

50 (規則×TF) cells。頻帶 [0.3, 10]/day、排除 1min 後 in-band base 17 臂＋
mfx 11 = 28 > 24 → **cap 規則觸發**（每 (card,variant) 取最接近 2/day 的 TF）→
**Track A 定案 13 臂**（base 8 + mfx 5；[stage6_arms.json](stage6_arms.json)）：

| 臂 | 次/日 | | 臂 | 次/日 |
|---|---|---|---|---|
| A_kline_hammer_15min (+_mfx) | 1.11 | | A_donch_N20_15min (+_mfx) | 2.67 |
| A_kline_invham_15min (+_mfx) | 0.96 | | A_donch_N55_15min (+_mfx) | 1.06 |
| A_kline_engulf_15min (+_mfx) | 1.52 | | A_zz_kz3_15min | 2.33 |
| A_sr_bounce_4h | 1.18 | | A_sr_breakout_1h | 3.18 |

**普查陣亡兩族**：star（僅 1min 1.13 入帶；5min 0.21 < 0.3）、dtb（5min 0.269
差 0.031 低於下限）——單根/複合反轉型態在 ≥5min TF 頻率不足成臂。
sr_bounce 於 ≤15min 全部超上限（17.7–284/day）＝水平觸碰在低 TF 過密。

## 3. G0' — 規則自身 costed replay（真 gate）

[stage6_g0g1.tsv](stage6_g0g1.tsv)・[stage6_verdicts.tsv](stage6_verdicts.tsv)。
pooled valid（4 fold 加總，bps）：

| 臂 | gross | net0 | legs | 多/空 net | 死因型 |
|---|---|---|---|---|---|
| A_donch_N20_15min | −30,116 | −58,228 | 4,016 | −18k/−40k | gross 負 |
| A_donch_N55_15min | −13,926 | −25,308 | 1,626 | −1.5k/−24k | gross 負 |
| A_zz_kz3_15min | −3,092 | −27,396 | 3,472 | −0.5k/−27k | gross 負 |
| A_sr_bounce_4h | −8,092 | −19,768 | 1,668 | +0.7k/−20k | gross 負 |
| A_kline_engulf_15min | −1,596 | −16,870 | 2,182 | −6k/−11k | gross 負 |
| A_sr_breakout_1h | +8,950 | −22,242 | 4,456 | −0.3k/−22k | 成本 > gross |
| A_kline_hammer_15min | +4,749 | −5,541 | 1,470 | +1.4k/−6.9k | 成本 > gross |
| A_kline_invham_15min | +4,575 | −4,749 | 1,332 | +3.0k/−7.8k | 成本 > gross |

- **K-A1 8/8 全 kill**（K-A2 同時 7/8）。死因兩型：(a) 趨勢跟隨/突破族 gross
  本身為負（15min 域 whipsaw 磨損——Donchian 最負，反 P-S6-1 排序）；
  (b) K 線反轉族與 sr_breakout gross 正但 < 成本（hammer gross +4.7k vs 成本
  legs×7bp ≈ 10.3k）＝「統計活/經濟死」家族簽名（L-DH01/L-FF01/L-AS01 同構）。
- **多空分解**：空邊 8/8 全負（牛市 dev 域）；多邊僅 hammer/invham/sr_bounce
  微正但均不足覆蓋成本。凍結裁決「多空分開報不 kill」下此為 descriptive，
  但空邊全滅與 saga 既有結論一致。
- **mfx 教材臂 gross 翻正量化了出場未來資訊的價值**：engulf −1.6k → +25.1k
  （Δ≈+26.7k bps）、hammer +4.7k → +17.2k、invham +4.6k → +17.4k、
  donch_N55 −13.9k → +28.8k。同進場同成本，僅出場換成未來定義的 mfe 平坦區。

**Track B（構造檢查＋K-B0 密度頻帶 [30, 800] 段/fold）**：構造 assert（濾後每段
gross ≥ B）全過；**33/36 臂死 K-B0 下限**（濾後密度 0–11.5 段/fold，
mask_frac 0.48–0.99）；帶內僅 he_d1W60_n3_k030（36.3 段/fold）、
he_d1W60_n5_k030（123.5）、he_d1W60_n5_k015（4.75，仍 <30 出局）。
**W60 去留裁決（預註冊）兌現但死因反預測**：預測「太密 >800」，實際
「太疏 <30」——κ·B 尺度的段內逆行約束（n3κ030=12.6bp / n5κ030=21bp 容忍）
把 300min 段全滅（he_d1W300 全格點密度 ≤0.75）、60min 段僅最寬容忍存活。
**「單調至 κ·B 粒度」的慢頻段在 BTC 1min 波動下幾乎不存在**——與構造保證
n(1−2κ)>1 綁定的形狀約束，在此資料域自我消滅教材量。

## 4. G1' — 容錯（真 gate；[jitter](stage6_g1_jitter.tsv)・[param](stage6_param_jitter.tsv)）

- **Track B 帶內 2 臂皆死 K1'**：he_d1W60_n5_k030 r_s30 = 0.43、n3_k030 = 0.34
  （< 0.5）——60min 短段對 30min 延遲重疊率不足，**L-S5-01「容錯=段長」機制
  逐字複現**（濾波改變不了段長座標的物理）。
- **Track A mfx 5 臂中 3 死**：invham_mfx 死 K1'（s30 轉負 −1,742）、
  donch_N55_mfx 死 K3'(lo)（N=44 重生成 retention <0.5）、donch_N20_mfx 承
  base 全負同滅。
- **存活 2 臂（全漏斗 2/49）**：

| 臂 | net0 | folds+ | r_s5/s15/s30/s60 | segjit30 | param lo/hi ret | flags |
|---|---|---|---|---|---|---|
| A_kline_engulf_15min_mfx | +9,788 | 4/4 | 0.78/0.58/0.58/**−0.06** | +6,455 | 1.16/0.73 | — |
| A_kline_hammer_15min_mfx | +6,900 | 3/4 | 0.83/0.67/0.52/**−0.12** | +4,631 | 1.28/0.93 | short_side<0 |

  60min 深延遲雙雙轉負（報告層）＝教材價值集中於事件後 ~30min 窗。
  **兩臂皆 future_exit=true**：進場可觀測（K 線事件+前置趨勢）、出場未來定義
  （mfe 平坦區）——僅教材/量尺用途，不可入執行路徑、非執行宣稱（spec §6 紅線）。

## 5. P-S6 預測裁定（預登記 vs 實際）

| 預測 | 裁定 |
|---|---|
| P-S6-1（存活排序 Donchian≥zz>SR>dtb>K線；K線 ≤1 臂存活） | **反預測**：8/8 可執行臂全滅無排序可言；Donchian gross 最負；唯一產生存活（mfx 教材）臂的反而是 K 線事件族；dtb 死於普查 |
| P-S6-5（W60 κ005 密度 >800 出局） | **反預測**：死因在下限（κ005 密度=0 全滅）非上限；「太疏」非「太密」 |
| P-S6-2/3/4（MI 期望反轉/mfe vs he MI/配對鑑別） | 未執行（G2' 待裁決）；註記：Track B 0 存活 → MI 期望反轉之 B 對照按 spec 用 S5 未濾臂 |

## 6. 機制歸因（事後診斷，非 gate）

1. **TA 可執行臂的死與 saga 根因 A 一致但屬不同層**：這裡死的不是「obs 缺
   訊號」而是「規則本身無 net edge」——TA 理論五族在 BTC dev 域（15min–4h）
   的事件後 drift 若非負（趨勢/突破族）就是小於來回成本（反轉族 gross
   +4.6k~+9.0k vs 成本 9.3k~31k）。observable-defined 進場消滅了定位缺口，
   但沒有創造 edge。
2. **未來出場資訊價值 ≈ +12k~+43k bps/軌**（mfx − base gross 差）：與 L-XO01
   （出場 oracle premium）同構的另一量測——出場端未來資訊仍是主要利潤源。
3. **Track B 形狀約束的自我消滅**：κ·B 容忍與構造保證綁定 → 容忍隨 B 縮小
   （6.3–21bp），而 BTC 1min 300min 路徑的自然逆行遠大於此 → 教材量歸零。
   「移除傾角磨損」與「保留足量教材」在此參數化下不可兼得；存活密度僅出現在
   （短段 × 最寬 κ）角落，又被 L-S5-01 段長機制殺於 K1'。

## 7. G2' 桌面（依 spec ⛔ STOP，臂集待用戶裁決）

存活臂集 = {engulf_mfx, hammer_mfx}（皆教材臂）。可選：
- **(a)** 僅此 2 臂進 G2'（MI 期望反轉：A 臂標籤 vs S5 未濾同構臂、等量下採樣；
  配對鑑別 probe 因 Track B 全滅改於 S5 he 基底段執行或停用——需裁決）；
- **(b)** 擴充臂集（如納入被 kill 的可執行 base 臂作純方法學 MI 讀數、或放寬
  Track B κ 參數化重生成——後者屬 spec 變更需新 addendum）;
- **(c)** campaign 就此收口（2/49 存活且皆 future_exit，G3 經濟基準=規則自身
  的 capture>1 對教材臂語義成立但無部署意義）。

## 8. 資產

- 工具（force-add，flag 無涉訓練路徑）：s6_ta_scanner.py（五卡+普查+物化）、
  s6_shape_labels.py（κ/m 濾波）、s6_g01_replay.py（裁決儀）、
  test_s6_smoke.py（40 checks 含截斷不變性）。
- 資料（本地，gitignored）：Datas/s6_labels_{fold}_{split}_d{1,15}.parquet ×16
  （36 臂三分教材含 mask=2）、Datas/s6_ta_targets_{fold}_{split}{,_plo,_phi}
  .parquet ×24。
- 報表：stage6_census.tsv／stage6_arms.json／stage6_g0g1.tsv／
  stage6_g1_jitter.tsv／stage6_param_jitter.tsv／stage6_verdicts.tsv／
  stage6_survivors.json。
