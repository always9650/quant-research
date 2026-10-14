# TWD-DAT-004 E1-seeds 研究報告

**日期**：2026-10-14 | **Config**：tw_daily 橫斷面（`tools/tw_xsec`，非 RL） | **Campaign**：`hh830_e1_seed_noise` | **Trial**：E1-seeds（A 組 60＋B 組 3） | **研究類型**：Data（exploratory）

---

## 1. 實驗設定

| 欄位 | 值 |
|------|-----|
| Trial ID | `TWD-DAT-004/E1-seeds`：`t0/a_{old,full,lock}_s00..19.json`、`t0/b_{old,full,lock}_s00.json`、`t0/b_determinism.json` |
| 研究類型 | Data（exploratory；已花的 inner-val 面） |
| Git Hash | 設計凍結 `5fb7efc` → 儀器 `52532bc`（T0 的 `git_head`）→ T0 落地 `b9e5abb` |
| 時間戳 | 2026-10-14 02:16（UTC，第一筆 T0） |
| 假說卡 / 實作 | HH-830（產卡 HH-803，源自 HH-800 裁決第 2 題）；收尾 HH-879 |
| Branch | `research/TWD-DAT-004` |
| Platform | `PLATFORM_VERSION` 1.8.1；T0 `code_hash` 全部 `e94e287e…`（63 筆一致） |
| data_manifest_hash | `tw_xsec_exec.pkl` `9b6f5b19…`、`us_daily.pkl` `ebadd242…`、`tw_daily.bars`（`end=2026-09-04`）content sha `a1248da7…` |

### 資料來源與驗證

- 輸入檔都經 `modules.input_pin` 的凍結 sha（`FROZEN_E_GROUP_SHA256`）檢查，與 HH-790（TWD-DAT-003）相同。
- **`research-datas` share 在 host-mac-a 上讀不到（Permission denied）**，所以 MANIFEST 只跟本機鏡像比對過：
  `sync_mirror.py --ensure` exit 0，鏡像 gate `f507be23…`。正本與鏡像的一致性沒有在本機直接核對；
  完整性改由上一條的 input_pin sha 保證（sha 不符時腳本會直接拒跑）。

### 訓練命令

```bash
uv run python autoresearch/hh830_e1_seed_noise/tools/e1_seed_sweep.py --group A --pools old        # 先跑 K1／K2
uv run python autoresearch/hh830_e1_seed_noise/tools/e1_seed_sweep.py --group A --pools full,lock
uv run python autoresearch/hh830_e1_seed_noise/tools/e1_seed_sweep.py --group B
uv run python autoresearch/hh830_e1_seed_noise/tools/nav_capture.py      # 逐日報酬，逐筆對 T0 value assert
uv run python autoresearch/hh830_e1_seed_noise/tools/summarize.py        # → t0/summary.json
uv run python autoresearch/hh830_e1_seed_noise/tools/figures.py          # → reports/fig_*.png
```

### 參數 Diff（vs TWD-LBL-002 E1，`--pool-def aprime`，N=100、k=5、rank 臂、續抱 f=0、@58.5）

| 參數 | 前次值 | 本次值 |
|------|--------|--------|
| HGB `random_state` | 0（寫死於 `g2_aprime_overfit.make_hgb`） | 0–19（以替身函式傳入，其餘逐字相同） |
| 池 `fixes` | `()` | 三臂：`old`＝`()`；`full`＝`common.POOL_FIXES`；`lock`＝`("lock_same_track",)` |
| B 組配方 | — | HH-783 凍結：`early_stopping=False`、`max_iter=126` |

---

## 2. 超參數快照

| | A 組（研究配方） | B 組（凍結配方，`configs/forward_freeze/e1_xsec_n100k5.yaml`） |
|---|---|---|
| `max_depth` | 3 | 3 |
| `learning_rate` | 0.05 | 0.05 |
| `min_samples_leaf` | 100 | 100 |
| `l2_regularization` | 1.0 | 1.0 |
| `max_iter` | 200 | 126 |
| `early_stopping` | `'auto'`（10% 隨機驗證列） | `False` |
| `random_state` | 0–19 | 0（決定性檢查另跑 1） |
| 特徵 | `rankize` 後的 E1 stack（HH-790 `build_stack`） | 同左 |
| 折 | inner-val 4 折（2021-05-04～2024-03-15） | 同左 |

A 組 `n_iter_`（早停實際棵數，80 個 fold-fit）：old 中位 126（P10–P90 92–161，範圍 74–193）；full 116（94–154）；lock 118（94–161）。
早停棵數的中位剛好等於凍結配方的 126。三池各折的中位落在 105～138。

---

## 3. 讀數分析＋對齊原則表

### 3.1 觀察

![累積淨值](fig_nav.png)

- 累積淨值：舊池與修正池的種子中位線在整段 inner-val 幾乎重疊，期末 ×4.04 與 ×4.11。兩條 P10–P90 帶大幅重疊，
  且從 2021-06 起都高於 0050（期末 ×1.12）。本研究沒有另跑 circular-roll null，**null 帶以種子帶代替**：種子帶回答的問題是
  「同一配方換一次 refit，讀數會落在哪裡」，這正是本研究要量的雜訊底。它不回答「訊號是不是比隨機選股好」，
  那個問題由登錄表的 sticky-rnd p95（−8.5，D1(b) 的門檻）負責。

![逐折](fig_folds.png)

| 折（inner-val） | old 中位（P25–P75） | full | lock | 種子 σ（old） |
|---|---|---|---|---|
| fold 1 2021-05～2022-01 | +91.75（80.84–99.80） | +89.07（85.54–97.87） | +95.44（88.25–113.81） | 12.29 |
| fold 2 2022-01～2022-09 | +16.16（0.51–21.92） | +15.19（9.93–21.31） | +13.35（7.65–20.03） | 13.40 |
| fold 3 2022-09～2023-06 | +26.81（18.82–33.24） | +28.76（21.76–33.06） | +25.25（15.64–31.35） | 9.24 |
| fold 4 2023-06～2024-03 | +80.31（76.34–85.09） | +84.99（69.99–91.00） | +78.76（70.15–83.68） | 11.49 |
| 逐折 Q1（每種子四折 P25） | +25.00 | +22.81 | +22.70 | — |

- 逐折讀數的種子 σ 約 9～13 pp，比四折中位 M 的 σ（6.7）大，因為取中位會平均掉一部分雜訊。
- fold 2（2022 空頭）最弱：舊池種子 P25 只有 +0.51，修正池則是 +9.93。逐折 Q1 在 60 個 run 中全部為正
  （最小值：old +1.97、full +14.23、lock +4.44）。
- base 臂（描述用，不設門檻）的種子中位：old +39.49（σ 6.32）、full +36.67（σ 9.88）、lock +36.02（σ 6.63）。
  配對 Δ_base,full 中位 −1.24（+9／−11），P10 −16.54。

### 3.2 推理

- 單一 refit 的雜訊 σ 約 7 pp（M），而配對換池 Δ 的 P10–P90 寬約 25 pp。所以 TWD-DAT-003 用單一種子量到的
  四個池變體 Δ（rank −12.8～+0.3、base −16.4～−3.6）**全部落在雜訊的尺度裡**：
  full −2.75 是 20 個配對 Δ 中第 9 低；lock −12.82 是第 2 低（偏左尾，但 lock 的中位只有 −3.34）；
  base 臂 floor_raw_prev 的 −16.4 接近本研究 Δ_base,full 的 P10（−16.54）。
- 換池在 inner-val 動了 4.8% 的 aprime 池籍、2.4% 的 N100 成員（inner-train 段分別是 8.1% 與 4.5%）。
  top-5 讀數隨之產生的配對位移，中位只有 −1.12（full）、−3.34（lock），小於 refit 雜訊。
- 凍結配方（關早停）是決定性的：seed 0 與 seed 1 的 `predict_proba` 逐列完全相同。但「換池」本身仍會換掉訓練列，
  決定性的配方因此仍會對資料擾動產生 refit 位移。Δ_B,full = +12.29，和 A 組配對 Δ 的 P90（+14.77）同量級。
  可見「決定性」只消除了 RNG 雜訊，沒有消除資料擾動造成的雜訊。

### 3.3 對齊原則表

本研究不是 RL，不命中 `_common.md` §3 的 P-RL 原則表，此節不適用。

---

## 4. 評估結果

### 本次指標（M＝rank 臂 hold f=0 k=5 inner-val 四折中位，年化 %，@58.5 bps；20 種子）

| 池 | 中位 | 平均 | σ（ddof=1） | P10 | P25–P75 | P90 | 逐折 Q1 中位 | base 中位 | B 組（seed 0） |
|---|---|---|---|---|---|---|---|---|---|
| old | +53.28 | +52.13 | 6.72 | +42.38 | 48.29–58.26 | +59.11 | +25.00 | +39.49 | +47.46 |
| full | +52.56 | +52.89 | 8.71 | +42.03 | 47.99–59.09 | +63.16 | +22.81 | +36.67 | +59.75 |
| lock | +51.54 | +50.37 | 7.13 | +40.68 | 46.44–56.11 | +58.41 | +22.70 | +36.02 | +56.25 |

（裁決只用中位與分位。）

| 配對 Δ（對 old，同種子） | 中位 | +／− | P10 | P90 | 可分離？ |
|---|---|---|---|---|---|
| full − old | −1.12 | 9／11 | −10.81 | +14.77 | 否（\|中位\| < 5，同號 11 < 15） |
| lock − old | −3.34 | 6／14 | −8.91 | +12.08 | 否（\|中位\| < 5，同號 14 < 15） |
| B 組 full − old | +12.29（單點） | — | — | — | 落在 A 組 [P10, P90] 內 |

池籍變動（對舊池，aprime 遮罩／N100 成員）：full inner_train 8.09%／4.46%、inner_val 4.84%／2.38%；
lock inner_train 2.80%／4.30%、inner_val 1.79%／2.30%。

### 交叉核對

| 核對 | 結果 |
|---|---|
| K1：舊池 seed 0 = +49.56846，四折與 HH-790 `t0/e1_old.json` 逐位相同 | ✓（差 0.0；base 臂 +44.06 亦相同） |
| full／lock seed 0 = HH-790 的 +46.82／+36.75 | ✓ |
| B-old = HH-783 `reconcile` +47.46 | ✓ |
| `nav_capture.py` 的每個 run 重算 M，與 T0 `value` 逐筆 assert 相等 | ✓（60／60） |
| `summarize.py` 從 T0 重算的上表與實作 run 的讀數相同 | ✓ |

### 凍結預測逐條對照（design.md §5）

| # | 預測（凍結） | 讀數 | 判定 |
|---|---|---|---|
| P1 | 6 ≤ σ_seed ≤ 15 pp | σ_old = 6.72 | **命中** |
| P2 | 舊池種子中位 ∈ [+30, +46]；≥ +49.6 表示 seed 0 沒有偏高 | +53.28 | **未命中**（落在「seed 0 沒有偏高」那一側） |
| P3 | full 與 lock 都不可分離 | full −1.12（11／20）、lock −3.34（14／20） | **命中** |
| P4 | 決定性（最大差 = 0）**且** Δ_B,full ∈ [−8, +4] | 最大差 0；Δ_B,full = +12.29 | **前半命中、後半未命中** → P4 未命中 |
| P5 | D1 通過，E1 留在登錄 | 見 D1 | **命中** |
| K1 | 舊池 seed 0 未逐位重現 → 停 | 逐位重現 | 未觸發（通過） |
| K2 | σ_old > 25 → 停在 A 組 | 6.72 | 未觸發 |
| K3 | 種子 0–19、不調參、只讀 inner-val | 照做；63 trials，看完沒有加種子 | 遵守 |

---

## 5. 決策（草案，裁決權在 ResearchReviewer）

| 規則 | 條件 | 讀數 | 判定 |
|---|---|---|---|
| D1(a) | 修正池 M 種子中位 ≥ +18.1 | +52.56 | ✓ |
| D1(b) | 修正池 M 種子 P10 > −8.5 | +42.03 | ✓ |
| D1(c) | 修正池逐折 Q1 種子中位 > 0 | +22.81 | ✓ |
| **D1** | 三條都過才留在登錄 | — | **E1 留在登錄**（campaign NoGo 不變） |
| **D2** | 錨點＝修正池種子中位＋IQR | **+52.6（IQR +48.0～+59.1）** | 取代 +49.6 |
| **D3** | Δ_B,full ∈ A 組 Δ_full [P10, P90] → 雜訊量級 | +12.29 ∈ [−10.81, +14.77] | **雜訊量級，不另作解讀**；前向模型照 HH-800 在修正池上重凍結 |

- **Decision**：Noise（換池效應不可分離）＋ D1 Keep（E1 留在登錄、錨點更新）
- **下一步**：見 design.md §10。前向 kill 帶用 A 組 full 的種子 IQR（+48.0～+59.1）作為「預期範圍」的寬度基準，
  不用 B 組單點 +59.75。E3／E5a 用同一方法測種子底，交 HypothesisLead 評估。

![裁決診斷](fig_verdict.png)

---

## 6. 完整診斷

1. **被攻擊的共同假設「單種子讀數＝配方期望值」不成立，但偏差方向與卡片預期相反。** 卡片預期 seed 0 是事後挑出的
   高抽樣（P2：中位 +30～+46）。實際上 seed 0（+49.57）在 20 個種子裡排第 7 低，種子中位 +53.28 比它高。
   L-TWX07、L-DAT01 這兩條建在單種子上的 lesson，它們的 E1 數字是「略偏低的一次抽樣」，不是「灌水」。
   本研究是 exploratory，不改 lesson；這一點交 Librarian／HypothesisLead 判斷要不要加註。
2. **「事後最佳格」的選擇偏誤本研究沒有量。** 本研究只在 N100k5 這一格重抽種子。其他格（N、k）如果也做多種子，
   N100k5 是否仍是最佳，不在範圍內（K3）。D2 的錨點只說明「這一格配方」的期望，不說明「網格最佳」的期望。
3. **P4 後半未命中的機制。** 凍結配方沒有 RNG，但換池會改訓練列，GBDT 的分裂點隨之移動；四折中位這個統計量在
   折數 = 4 時本來就粗，單一折的移動就可能讓中位跳動 10 pp 以上（B 組 fold 2：old +5.04 → full +24.76）。
   所以 Δ_B,full = +12.29 不能讀成「修正池讓凍結模型更好」。它和 A 組的種子擾動落在同一個量級。
4. **前向 kill 帶的意涵。** 前向觀察期的讀數會同時受「重凍結那一次 refit」與「前向資料」兩種擾動。只拿單一 B 讀數
   當中心，會把 ±10 pp 量級的 refit 擾動誤當成訊號衰退或增強。kill 帶的寬度要至少容納 A 組種子 IQR（約 11 pp）。
5. **inner-val 已花。** 這些讀數全部來自已經用過的 inner-val 面，不是樣本外證據。D1 留在登錄的意思只是
   「單種子讀數沒有騙人」，不是「E1 有前向 edge」。

---

## 7. 附件

- 設計（凍結）：`../design.md`（§1–§7 commit `5fb7efc`，早於第一筆結果；§8–§10 為卡片 7–9）
- T0：`../t0/a_*_s*.json`（60）、`../t0/b_*_s00.json`（3）、`../t0/b_determinism.json`、`../t0/nav_daily_rank.csv.gz`（700 天 × 60 runs ＋ `bench_0050`）
- 彙總：`../t0/summary.json`（`tools/summarize.py` 從 T0 重算）
- 圖：`fig_nav.png`、`fig_folds.png`、`fig_verdict.png`（`tools/figures.py`）
- T1：`t1_brief.md`
