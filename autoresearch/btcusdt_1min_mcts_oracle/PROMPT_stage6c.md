# Stage 6c — 七類狀態條件化 gate 審計（offline-only；2026-08-31 用戶裁決啟動）

**問題**：七類 action schema（−3 賣空/−2 持空/−1 開空/0 觀望/+1 開多/+2 持多/+3 平多）＋mask
相對現行 4 值標籤，**在統計層是否有顯著差異**？
**定位**：這是 gate-1 泛函修正的實測（B1–B4 battery），**不含任何訓練**。G3 已收口注入軸
（L-S6B-02）；本 stage 審計的是「G2 pooled mi≈0 中有多少是區間標籤邊際化稀釋的量測 artifact」。
若全 cell 落 null → 七類軸不經訓練即關閉（顯著差異=無）；任一 cell 顯著且 sign-carried →
呈報用戶裁決是否開訓（開訓需新 addendum）。

## §1 臂集（預註冊排序鍵）

沿 S6b §9.1 凍結排序：主臂 **donch_he_d1W60_n3_c40**（通道 A 主載體，唯一正資產 pedigree）；
副臂 zz_he、engulf_he（robustness，離線邊際成本近零）。標籤源
`Datas/s6b_labels_F3_train_d1.parquet`；特徵與 harness 沿 `s6b_g2_mi_probe` 逐字轉接
（同 RL 觀測特徵、同 fold F3、同 shuffle-null 機制）。

## §2 七類重編碼（標籤序列的確定性函數，不引新資訊）

由 4 值區間標籤 run 結構導出 per-bar 狀態：run 起點 = 開倉（±1 → 七類 ∓1/＋1）、run 內部 =
持倉（±2）、run 終點 = 平倉（±3）、背景 0 = 觀望（0）。轉折鄰域容錯 ±2 bar 沿 S5/S6b。
**聲明**：此重編碼與現行「3-action＋position state＋mask」同構——它不創造資訊，
只把 gate-1 探針從 pooled 泛函改為狀態條件化泛函。

## §3 Battery（B1–B4）

| # | Cell | 泛函 | Baseline / Null |
|---|---|---|---|
| B1a | **entry cell**：state=flat（0）之 bar，預測 ±tol 窗內是否開倉與方向（3-way） | HGB，同 RL 觀測 | multi-offset circular-shift null；對照 G2 Part C（AUC 0.50–0.59）——本 cell 為其複測 |
| B1b | **exit cell（新量測）**：state=持倉（±2）之 bar，預測 run 是否於 ±2 bar 內終結（binary） | HGB＋餵入 in-run 已持續 bar 數 | **persistence baseline**（B2：以 run 長度邊際分佈猜「還沒完」）之超額；shift-null |
| B3 | **sign vs \|·\| 分解**：B1a 改為 direction-blind（「有無轉折」）重跑，比較 AUC | 若 blind ≈ directional → 資訊全在 timing/vol，非 sign | 同上 |
| B4 | 教材 costed replay | **引用既有**：G0' 規則 base 8/8 負＋exec 變體 18/18 負，不重跑 | — |

exit cell 是 G2 唯一未單獨量過的格（Part C 只量了 entry）；he 平倉由未來資訊定義，
先驗預期 null，但這一格從未被乾淨量測過——本 stage 的邊際資訊量主要在此。

## §4 預測預登記（執行前寫死）

- **P-6C-1**：entry cell 複現 G2 Part C——donch/zz AUC ≤0.60，engulf 邊緣（≈0.59），全不脫 null。
- **P-6C-2**：exit cell 之 persistence 超額 ≈ 0（he 平倉錨定未來資訊，觀測不可及）。
- **P-6C-3**：任何浮出 null 的讀數在 B3 分解下塌縮為 direction-blind（vol/timing 假象，
  κ×R 先例）。
- **P-6C-4（總裁決預測）**：七類 vs 4 值**無統計層顯著差異**——差異來源若存在，
  只會出現在 exit cell（P-6C-2 被反轉），屆時才有訓練討論的資格。

## §5 裁決形狀與紅線

全 cell 落 null → 七類軸關閉（記 lesson，一行入 baseline 索引），不訓練。
任一 cell 顯著（shift-null p<0.05 且 B3 sign-carried）→ 呈報，開訓另立 addendum＋用戶裁決。
frozen test 不讀；F3 only；程式碼走 worktree；commit 分層。
產出：`reports/stage6c_cells.tsv`、`stage6c_read.md`。

---

## §6 6c-B addendum — mfe exit cell 聚焦版（2026-08-31 用戶裁決選項一；本節於執行前 commit）

**動機**：6c 的 B1b 死於 he 構造（run 恆 60），「出場可預測性」實際上一次都未被量測。
mfe 出場時點隨路徑變動 → persistence baseline 首次非退化。**純離線，零訓練。**

### §6.1 臂集（單一變數對照原則）

主臂 `donch_mfe_d1W60_n3_c40`（與 6c 主臂 `donch_he_n3_c40` 僅換出場族，其餘全同——
差異唯一可歸因於 exit family）；副臂 `zz_mfe_n3_c40`、`engulf_mfe_n3_c40`（欄位迴圈，
邊際成本近零）。標籤源同 §1 parquet（mfe 欄已確認存在）。
**條件性第二步（預登記、預設不跑）**：僅當主臂 exit cell 脫 null 時，開 d15W300 parquet
驗證 S5 mfe_d1W300 pedigree（唯一歷史超 null 交集讀數）是否隨視窗增強；屆時另處理特徵對齊。

### §6.2 執行序

1. **前置結構審計（必做第一步）**：mfe 三臂 run 長度分佈（min/med/max/直方）；
   若大量頂到 W=60 上限，persistence baseline 半退化，讀數須按「觸頂/未觸頂」分層。
2. **B1b-mfe exit cell**：同 §3 B1b 配方（持倉態 bar、run 於 ±2 bar 內終結、
   train 段 hazard curve 作 persistence baseline、報超額、shift-null）；harness 沿
   `stage6c_cells.py` 零 lookahead 對齊不動。
3. **B3 紀律**：任何脫 null 的超額配 direction-blind／vol 分解對照，非 sign-carried 即塌縮。
4. **ctrl good/bad（mfe 口徑）**：good/bad 由 mfe 出場的實現淨損益重新定義後複測
   （出場族改變經濟，entry 品質分辨須同口徑重量）。

### §6.3 紅線與先驗

mfe 出場由未來路徑定義（future_gate）——**永不入執行路徑**；本 cell 為純認識論量測，
不構成可執行報酬宣稱。先驗：L-XO01（出場 oracle premium = vol-matched null 正中）＋
L-XT01（極值 nowcast 洩漏前科）。

### §6.4 預測預登記（執行前寫死）

- **P-6CB-1**：mfe run 長度可變（分佈於 [1,60]），baseline 非退化；存在部分觸頂質量。
- **P-6CB-2**：exit cell persistence 超額落 null；或浮出但經 §6.2.3 分解塌縮為 vol/timing。
- **P-6CB-3**：ctrl good/bad（mfe 口徑）維持 null（AUC 不脫 shift-null p95）。

### §6.5 裁決形狀

全兌現 → 6c 收口從「構造性論證」升級為「實測完備」，七類/出場軸關閉維持，
全族掃描（選項二）依用戶另行裁決。P-6CB-2 反轉且 sign-carried → 呈報用戶，
開訓需新 addendum。產出：`reports/stage6c_b_cells.tsv`、`stage6c_b_runlen.tsv`、
`stage6c_b_read.md`；於 `worktree/s6c-cells` branch 續作，commit 分層。

---

## §7 6c-C addendum — mfe 家族 top-5 全 battery（2026-08-31 用戶裁決；本節於執行前 commit）

**任務**：S6b 4 源 × mfe × n{2,3,5} × κ{30,40,50} 中按預註冊鍵選 top 5 未審臂，
執行完整 battery（B1a/B1b/B3/B4）。純離線，零訓練。

### §7.1 選臂鍵（確定性，零裁量；已於 commit 前計算並凍結）

- 母體：mfe 存活臂 63（demo_mfe_d1W60 家族 9 臂已被 G0 密度 gate 全殺）扣除 6c-B
  已審 6 臂（3 源 × n3_c40 × 兩窗）→ 57 臂。
- 主鍵：mean r_m4 = mean(net_m4_bps/net0_bps, F1–F4 train, g0g1.tsv) 降冪
  （提前空間 pedigree；註：mfe 族 r_m4 全 <1，與 G0/G1「r_m4>1 僅 he 族」一致，
  此處僅作相對排序）。
- 覆蓋制：每源取最高 1 臂（4 源假設載體覆蓋；demo 源為其**首次**狀態條件化審計）＋
  第 5 席取全域次高。

**凍結臂集**：
| # | 臂 | mean r_m4 | 席位 |
|---|---|---|---|
| 1 | `s6b_donch_mfe_d15W300_n2_c50` | 0.970 | donch 最高 |
| 2 | `s6b_zz_mfe_d15W300_n2_c40` | 0.898 | zz 最高 |
| 3 | `s6b_engulf_mfe_d1W60_n5_c30` | 0.712 | engulf 最高 |
| 4 | `s6b_demo_mfe_d15W300_n5_c30` | 0.194 | demo 最高（源首審） |
| 5 | `s6b_donch_mfe_d15W300_n3_c50` | 0.967 | 全域次高 |

### §7.2 Battery（沿 §3/§6 配方逐字）

每臂：run 長度審計（w_cap 依窗：d1W60=60、d15W300=20 blocks；觸頂分層）→
B1a entry（3-way + ctrl good/bad mfe 淨損益口徑 c_rt=14bp）→ B1b exit
（persistence hazard baseline + 超額 + shift-null）→ B3 分解（direction-blind、
sign Δ、vol-proxy+dur 追平檢查）→ B4 引用 g0g1.tsv 該臂 costed replay 列
（net0/net_m4，不重跑）。harness 沿 `stage6c_b_cells.py`，d15W300 對齊沿 6c-B
條件步既有實作。

### §7.3 預測預登記（執行前寫死）

- **P-6CC-1**：5/5 臂 entry AUC 高（觸發偵測）且 ctrl good/bad 落 null——
  n/κ 掃過 {2,5}×{30,50} 極端不改變三口徑不可分結論。
- **P-6CC-2**：5/5 臂 exit 超額 ≤ 6c-B d1W60 量級（≤0.07）且經 B3 塌縮為
  vol/duration；d15W300 臂超額 ≈ 0（沿 6c-B 條件步讀數）。
- **P-6CC-3**：demo 源首審與規則源同型（無 sign-carried cell）——S5 錨家族
  不因源構造不同而逃逸。
- **P-6CC-4**：無任一臂觸發開訓分支（顯著且 sign-carried）。

### §7.4 裁決形狀

全兌現 → mfe 家族沿 n/κ/源三軸的狀態條件化完備性建立，選項二全族掃描的
剩餘價值歸零，7 類/出場軸收口為終局。任一預測反轉 → 呈報用戶。
產出：`reports/stage6c_c_cells.tsv`、`stage6c_c_runlen.tsv`、`stage6c_c_read.md`；
於 `worktree/s6c-cells` 續作，commit 分層，零訓練，frozen test 不讀，F3 only。

---

## §8 6c-D addendum — S6b mfe 餘部 + S6 TA census 全 battery（2026-08-31 用戶裁決；本節於執行前 commit）

**任務**：(a) S6b mfe 存活臂餘部 **52 臂**（63 − 6c-B 已審 6 − 6c-C 已審 5）；
(b) **S6 TA census 13 臂**（`stage6_arms.json` 全列；標籤源 `Datas/s6_ta_targets_F3_*.parquet`）。
完整 battery B1a/B1b/B3/B4。純離線，零訓練。

### §8.1 B3′ 判準升級（修 6c-C 揭露的粒度漏洞；候選 L-S6C-03 的實測封口）

任一臂 directional−blind gap >0.02 且顯著時，加跑 **rule-recompute control**：
僅用「規則狀態 proxy 特徵集」預測進場方向——凍結 proxy 集：close 相對 rolling
max/min 的距離（視窗取該臂規則原生尺度：d1 用 {20,60,300}、d15/census 用規則
TF 原生 N）、上/下軌距離比、最近 swing 符號。若 proxy AUC ≥ directional − 0.02
→ 判 sign = 規則重算（非新訊號），該臂不觸發呈報。proxy 追不平 → 殘留 sign，呈報。
**census 臂之 B1b 同樣適用 B3′**：翻倉出場 = 反向觸發 = 規則可觀測，出場 AUC
須經同一 control 歸因後才可解讀。

### §8.2 Battery 配方

沿 §7.2 逐字（run 審計含 w_cap 分層 → B1a + ctrl good/bad mfe 淨損益口徑
c_rt=14bp → B1b persistence 超額 + shift-null → B3 + B3′ → B4）。census 臂註記：
(i) 標籤語義先驗證（翻倉編碼、run 結構）再套 battery，構造不同處如實分層，
不硬套 s6b 假設；(ii) B4 引用 `stage6_census.tsv`／`stage6_g0g1.tsv` 該臂
costed 列（L-S6-01 規則無淨 edge 錨），不重跑；(iii) ctrl good/bad 口徑對 census
臂改用**規則自身出場**之實現淨損益（可執行口徑——census 出場非 future-defined，
此為本輪首個可執行口徑的 good/bad 量測）。

### §8.3 預測預登記（執行前寫死）

- **P-6CD-1**：S6b mfe 餘部 52/52 exit/ctrl/econ 三面複現關閉（exit 超額 ≤0.07 且
  塌縮；ctrl 可量測者全 null；demo_mfe_d15 ctrl 構造性不可量測同 6c-C）。
- **P-6CD-2**：d15 臂 directional gap 復現，但 B3′ proxy 追平 → sign=規則重算，
  L-S6C-03 實測封口，零臂呈報。
- **P-6CD-3**：census 臂 entry 高 AUC（觸發偵測）且 nowcast-state 族（donch/zz/sr）
  > event-anchored 族（kline）；ctrl good/bad（可執行口徑）全 null——「好壞不可分」
  首次在可執行出場口徑上覆核。
- **P-6CD-4**：census 臂 exit AUC 高但被 B3′ 追平（反向觸發=規則重算）；
  persistence 超額經歸因後無觀測殘留。
- **P-6CD-5**：0/65 臂觸發（B3′ 歸因後）開訓分支。

### §8.4 裁決形狀

全兌現 → S6+S6b 標籤家族的狀態條件化審計**終局完備**（he/mfe/翻倉三種出場、
4+5 源、n/κ/m 全參數、d1/d15/15min-4h 全粒度），6c 系列收口，選項二殘值歸零。
任一臂 B3′ 後仍有殘留 sign 或 ctrl 脫 null → 呈報用戶。
產出：`reports/stage6c_d_cells.tsv`、`stage6c_d_runlen.tsv`、`stage6c_d_read.md`；
於 `worktree/s6c-cells` 續作，commit 分層，零訓練，frozen test 不讀，F3 only。
