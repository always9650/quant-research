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
