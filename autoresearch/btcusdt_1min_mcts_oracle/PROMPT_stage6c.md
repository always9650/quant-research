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
