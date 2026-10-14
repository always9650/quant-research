# TWD-DAT-005 池修正位移分流 研究報告

**日期**：2026-10-14 | **Config**：tw_daily 台股（橫斷面／strong_move／board_pool 各原配方，非 RL） | **Campaign**：`tw_pool_fix_triage` | **Trial**：S1 普查＋S2 T1（20 條）＋S3 T2（7 條 × 2 臂 × 20 種子） | **研究類型**：Data（exploratory）

---

## 1. 實驗設定

| 欄位 | 值 |
|------|-----|
| Trial ID | `TWD-DAT-005/S1`：`t0/s1_{k3_lockflags,pool_change,select_change}.json`；`S2`：`t0/s2_<lesson>.json`（20 筆）；`S3`：`t0/s3_<lesson>_{old,full}_s00..19.json`（280 筆）＋`t0/s3_summary.json`；`S4`：`t0/s4_summary.json` |
| 研究類型 | Data（exploratory；全部是已花面：inner-train／inner-val／DEV／FROZEN） |
| Git Hash | 設計凍結 `23118a5`（2026-10-14 10:58 +0800）→ 登錄 m `de3adad`（11:21，單獨 commit，早於任何修正池讀數）→ S1 `54071f9` → S2 `dafdcae` → S3 `2f6f84a`／`4858bd6`／`5715abf`／`7f3fdeb` → S4（本 commit） |
| 時間戳 | 2026-10-14（台北）；第一筆修正池讀數晚於 `de3adad` |
| 假說卡 / 實作 | HH-834（HypothesisLead 產卡 HH-833，源自 HH-780 裁決 finding #1）；子段 HH-896（S1）、HH-895（S2）、HH-894＋HH-910（S3）、HH-893（S4） |
| Branch | `research/TWD-DAT-005` |
| Platform | `PLATFORM_VERSION` 1.9.0；每筆 T0 帶 `code_hash`、`wrapper_sha256`、`git_head`、`data_manifest_hash`、`platform_version` |
| data_manifest_hash | `tw_daily.bars`（`end=2026-09-04`，經 `modules.input_pin`）content sha `a1248da7…`；`tw_xsec_exec.pkl` `9b6f5b19…`；`us_daily.pkl` `ebadd242…`（L-TWX06）；`tw_strong_move_panels.pkl` `47848904…`（g4／bp）；`chips.daily` 3,484,955 列（L-BP） |

### 資料來源與驗證

- 每段開跑前 `sync_mirror.py --ensure` exit 0（S4 本段亦同）。px_last 照 HH-790 由 exec frame 經 `attach_px_last` 取得。
- 修正池一律在 campaign wrapper 內以 `pool_mask(fixes=)`／`hygiene_mask(px_turn=, px_floor=)`／`am_pool(fixes=)` 建出；
  每支 wrapper 都 assert 舊池（`fixes=()`）與原函式逐位相等。
- **K4 範圍**：本分支相對 merge-base `5486c88`，`tools/`、`modules/`、`configs/`、`tests/` 零 diff；`design.md` 自凍結後只追記 §8（S1）與 §9–§11（本段，卡片 7–9）；`registry.yaml` 自 `de3adad` 起零 diff。

### 訓練命令

```bash
uv run python autoresearch/tw_pool_fix_triage/tools/s1_census.py     # 池籍對稱差、K3
uv run python autoresearch/tw_pool_fix_triage/tools/s1_select.py     # 選股籍（P2）
uv run python autoresearch/tw_pool_fix_triage/tools/s2_{g3,g2,bsz,g4,g1rules,bp,xsec}.py   # T1，每組各一支 wrapper
uv run python autoresearch/tw_pool_fix_triage/tools/s3_tail.py       # T2 tail 組（LightGBM），20 種子 × 2 臂
uv run python autoresearch/tw_pool_fix_triage/tools/s3_xsec.py       # T2 xsec 組（HGB）
uv run python autoresearch/tw_pool_fix_triage/tools/s3_report.py     # → t0/s3_summary.json
uv run python autoresearch/tw_pool_fix_triage/tools/s4_figures.py    # → t0/s4_summary.json、reports/fig_*.png
```

### 參數 Diff（vs 各 lesson 原 campaign 的已發表配方）

| 參數 | 前次值 | 本次值 |
|------|--------|--------|
| 池 `fixes` | `()`（舊池） | `full`＝`POOL_FIXES`（`turnover_raw`＋`floor_raw_prev`＋`lock_same_track`）；T1 另跑三個單項（只報不判）；legacy／hygiene／am_pool 無 lock 項 |
| 模型 `random_state`（只 T2） | 0（寫死） | 0–19（以替身函式傳入；numpy rng 照原腳本） |
| 其餘（label、特徵、超參數、折、成本 @58.5／@38、輸入 pin） | — | 不變 |

---

## 2. 超參數快照

本卡不訓練新模型。T2 的七條沿用原配方逐字：

| 組 | lesson | 模型 | 隨機源 |
|---|---|---|---|
| tail | L-TSM01–04 | LightGBM（`g2_tail_clf.py`；`subsample=0.8`、`colsample_bytree=0.8`） | `random_state` 0–19 |
| xsec | L-TWX05–07 | HGB＋早停（`tw_xsec/g2_probe`、`g2_aprime_axes`、`g2_aprime_hedge`） | `random_state` 0–19（早停隨機切 10% 驗證） |

決定性檢查（seed 0 vs 1 的 `predict_proba` 最大差）：LightGBM 0.208；HGB 0.099／0.109／0.154。全部 ≠ 0，七條都走 20 種子。
K5：單次 fit 最長 28 s（< 300 s），未觸發。

---

## 3. 讀數分析＋對齊原則表

### 標配圖的替代（本卡為校準件）

本卡沒有策略淨值、也沒有自己的折，所以三張標配圖中有兩張換成同一職責的圖：

| 標配圖 | 本卡替代 | 理由 |
|---|---|---|
| 累積淨值 vs null 帶 | `fig_delta_m.png`：\|Δ\|/m 分布 vs 0.25·m／m 帶 | 本卡的「null」是「位移落在裕度內」，判準帶就是 D1 的 0.25·m 與 m；32 條 lesson 各有自己的單位，除以 m 後才能放在同一軸 |
| 逐折 bar（Q1／中位） | `fig_lessons.png`：逐 lesson 帶號 Δ/m（T2 為種子中位＋IQR） | 分流的單位是 lesson，不是折；T2 的 IQR 扮演逐折 bar 的「離散」角色 |
| 裁決診斷圖 | `fig_verdict.png`：T2 可分離平面＋級別條數 vs 卡片期望 | 同職責，不替代 |

### 3.1 觀察

![|Δ|/m 分布](fig_delta_m.png)

- 有 Δ 的 17 條 T1 中，15 條落在 0.25·m 以內；L-BP02 在 0.29·m（動搖）；L-TWX02 在 5.84·m（翻）。
- L-TSM06 的 |Δ|/m＝0.243，在穩帶內，但它的號誌子條件翻面，所以記翻（§6.2）。
- 6 條可測 T2 的 |Δ 中位|/m 分布在 0.08–1.02，比 T1 寬得多；但同號數全部 < 15（fig_verdict）。

![逐 lesson](fig_lessons.png)

- 位移最大的兩條 T1 都是尾端讀數：L-TWX02（k＝1，A′ 漲幅榜 rank#1）與 L-BP02（外資淨買超 IC）。動能 top-10 類（L-TSM05／07／08／10／11、L-BP01／06）全部穩。
- FROZEN 讀數全部穩：L-TSM13、15、16 的 |Δ|/m ≤ 0.002；L-TSM14 的 FROZEN 腿（只報不判）198.7 → 198.3。FROZEN 面池籍只動 0.13%。
- T2 的種子 IQR 全部跨零，寬度 0.5–6.5·m；L-TSM01、L-TSM04、L-TWX07 的 IQR 超出 ±1.6·m（截斷）——這三條正是 σ_seed ≥ m 的「原讀數單種子不可讀」。

### 3.2 推理

- **池籍動得多，讀數動得少。** aprime 池 2019 年對稱差 14.8%、ML 臂 inner-train 8.4–8.6%，但 14 條 T1 的 |Δ| < 0.25·m。
  被換掉的池格大多不會進入 top-k 或分位數尾端；動能類載體的選股籍變動比值 R 只有 0.84–1.17（等比例稀釋）。
- **會咬人的是「分數本身用到成交量／成交額」或「只看單一名字」的讀數。** L-TWX02 的位移 −13.3 bps/day 有 −11.0 來自 turnover 項；
  S1 唯一 R > 2 的載體是 am_volsurge（3.33，成交量相對中位）。卡片的機制假說押在 lock 項（13:00 漲停附近的名字），
  實測 lock 項是 aprime 面的次要來源（L-TWX02 −2.8；L-TSM13、14、04 以 lock 為主但量級都在穩帶）。
- **T2 的換池效應全部淹在種子雜訊裡**，與 TWD-DAT-004（E1）同型：同號 11–14/20；四條 |Δ| ≥ 0.25·m 但同號不足。
  L-TSM04、L-TSM01、L-TWX07 的 σ_seed(old) 分別是 m 的 1.37、2.03、1.64 倍——這三條 lesson 的原讀數本身是單種子抽樣，不是池的問題。
- **floor_raw_prev 項處處 ≈ 0**（T1 單項 |Δ|/m 最大 0.17，在 L-TWX02；S1 池籍 ≤ 0.08%），與 L-DAT01「價格門檻冗餘」一致。

### 3.3 對齊原則表

本研究不是 RL，不命中 `_common.md` §3 的 P-RL 原則表，此節不適用。

---

## 4. 評估結果

### 本次指標（全卡 32 條 lesson 的最終級別；L-TSM04 以 S3 的 X＝mom20 − LightGBM 計為一條）

| lesson | 層 | 優先序 | m | Δ（T2＝種子中位） | Δ/m | 同號（T2） | 級別 | 出處 |
|---|---|---|---|---|---|---|---|---|
| L-TSM10 | T1 | 1 | 3 bps/場 | +0.091 | +0.03 | — | 穩 | `s2_t1.md` §1 |
| L-TSM11 | T1 | 1 | 46.9 %/yr | −4.001 | −0.09 | — | 穩 | 同上 |
| L-BP01 | T1 | 1 | 2.1 pp/yr | +0.168 | +0.08 | — | 穩（R8） | 同上 |
| L-BP06 | T1 | 1 | 17.8 pp/yr | −0.322 | −0.02 | — | 穩 | 同上 |
| L-TSM05 | T1 | 1 | 0.3 pp | +0.006 | +0.02 | — | 穩（R8） | 同上 |
| L-TSM07 | T1 | 1 | 3.1 pp | +0.204 | +0.07 | — | 穩（R8） | 同上 |
| L-TSM08 | T1 | 1 | 2.5 pp/yr | −0.587 | −0.23 | — | 穩（貼 0.25·m） | 同上 |
| L-TWX03 | T1 | 1 | 6.3 pp | — | — | — | 無法重現（R7：無產生腳本） | 同上 |
| L-TSM06 | T1 | 2 | 0.021 ρ | −0.0051 | −0.24 | — | **翻**（號誌子條件） | 同上 §3 |
| L-TWX01 | T1 | 2 | 25.45 bps/day | — | — | — | 無法重現（K1 差 0.0091 > 0.005） | 同上 §2 |
| L-TSM14 | T1 | 3 | 3.6 pp/yr | +0.732 | +0.20 | — | 穩 | 同上 |
| L-TSM15 | T1 | 3 | 1.25 pp | ≈0 | ≈0 | — | 穩 | 同上 |
| L-TSM16 | T1 | 3 | 1.25 pp | ≈0 | ≈0 | — | 穩 | 同上 |
| L-BP02 | T1 | 4 | 0.0043 IC | +0.00124 | +0.29 | — | **動搖** | 同上 §3 |
| L-BP03 | T1 | 4 | 0.0372 | −0.00099 | −0.03 | — | 穩 | 同上 |
| L-TSM09 | T1 | 4 | 24.3 bps/場 | +0.401 | +0.02 | — | 穩 | 同上 |
| L-TSM13 | T1 | 4 | 65.4 pp/yr | +0.158 | +0.002 | — | 穩（K2 ✓） | 同上 |
| L-TWX02 | T1 | 4 | 2.28 bps/day | −13.318 | −5.84 | — | **翻**（\|Δ\| ≥ m） | 同上 §3 |
| L-TWX04 | T1 | 4 | 0.0047 | −0.0003 | −0.06 | — | 穩 | 同上 |
| L-TSM01 | T2 | 1 | 0.5 pp/yr | −0.373 | −0.75 | 13 | 不可分離；單種子不可讀 | `s3_t2.md` §2 |
| L-TSM02 | T2 | 1 | 85 bps/trade | −26.340 | −0.31 | 13 | 不可分離 | 同上 |
| L-TSM03 | T2 | 1 | 5.4 pp/yr | −1.233 | −0.23 | 12 | 不可分離 | 同上 |
| L-TSM04 | T2 | 1 | 2.8 pp/yr | +2.005 | +0.72 | 13 | 不可分離；單種子不可讀 | 同上 |
| L-TWX06 | T2 | 1 | 0.18 × | +0.0152 | +0.08 | 11 | 不可分離 | 同上 |
| L-TWX07 | T2 | 1 | 0.8 pp | +0.815 | +1.02 | 14 | 不可分離；單種子不可讀 | 同上 |
| L-TWX05 | T2 | 4 | 0.0471 AUC | —（參考 −0.0023） | — | — | 無法重現（K1：A(408) 0.73358 對 0.7332） | 同上 |
| L-TWX08、09、10，L-TSM12，L-BP04、05 | T0 | — | — | — | — | — | T0（讀數路徑不經池） | `s1_census.md` §4 |

**合計：T0 6／穩 14／動搖 1／翻 2／不可分離 6／無法重現 3（共 32）**；另列「原讀數單種子不可讀」3 條（L-TSM04、L-TSM01、L-TWX07，與不可分離並列、不另計）。

池籍對稱差（full，aprime，÷ 舊池 sym-days）：2019 14.8%、2020 9.6%、2021 6.9%、2022 6.5%、2023 2.8%、2024 0.6%、FROZEN 0.13%；ML 臂 inner-train 8.4%（A′）／8.6%（strong_move）。

### 交叉核對

| 核對 | 結果 |
|---|---|
| `s4_figures.py` 從 T0 重建的 32 條級別與 S3 交棒彙總（HH-834 [進度] 15:20）逐條相同 | ✓（程式內 assert） |
| 穩 14 ＝ S2 的穩 15 扣 L-TSM04（mom20 腿暫定，S3 改判不可分離） | ✓ |
| S2 各 wrapper 舊池＝原函式逐位；舊池讀數過 K1（20 條中 18 條） | ✓ |
| S3 seed 0 old 重現發表值（7 條中 6 條） | ✓（L-TWX05 A(408) 腿 ✗） |
| `registry.yaml` 自 `de3adad` 起零 diff；`design.md` §0／§7 自 `23118a5` 起零 diff | ✓ |

### 凍結預測逐條對照（design.md §0 第 5 欄）

| # | 預測（凍結） | 讀數 | 判定 |
|---|---|---|---|
| P1 | 池籍對稱差 2019–22 各年 3%～10%；FROZEN ≤ 1% | 2019 **14.8%**、2020–22 6.5–9.6%、FROZEN 0.13% | **未命中**（2019 超上界；其餘命中；「不成立」訊號 2019 < 2%／FROZEN > 2% 都未出現） |
| P2 | k 小載體選股籍比值 R ≥ 2×（L-TSM10 或 L-TSM11 至少一條） | L-TSM10 0.89、L-TSM11 1.79 | **未命中**（也非「≤ 1× 均勻」：L-TSM11 1.79） |
| P3 | T1：0 條翻；動搖 ≤ 3 條、集中在 2019–22 的 k 小或分位數讀數；FROZEN 讀數全部穩 | 翻 2（L-TSM06、L-TWX02）；動搖 1（L-BP02，層 4 全期池平均面）；FROZEN 全穩 | **未命中**（主句 0 翻不成立 → 觸發 D2；動搖條數命中、「集中」子句未命中；FROZEN 子句命中） |
| P4 | T2 全部「不可分離」 | 可測 6 條全部不可分離；L-TWX05 無法重現 | **命中**（6/6；1 條不可測） |
| P5 | 結論可寫成「31（+1）條已分流：x 穩／y 動搖／**0 翻**／z 不可分離」 | 「32 條已分流：T0 6／穩 14／動搖 1／翻 2／不可分離 6／無法重現 3」 | **未命中**（翻 ≠ 0，且有 3 條未結） |
| K1 | T1 無法重現 ≥ ⌈20/3⌉ = 7 → 全卡停 | T1 無法重現 2（L-TWX01、L-TWX03）；T2 1（L-TWX05） | 未觸發 |
| K2 | 0050 腿逐折數字一變就停 | L-TSM13 0050 腿 51.812964…（4 子窗）全變體逐位相等；L-TSM05／07／08 ma60／0050 序列逐位相等 | 未觸發 |
| K3 | aprime 2019 鎖漲停旗標 old/new ≥ 2× | 21,337／1,203 ＝ 17.7× | 通過 |
| K4 | 不改共用碼預設、verdict、`lessons.yaml`；不碰 2026-09-03 之後；m 不改；種子封頂 20 | 照做（§1 資料來源與驗證） | 遵守 |
| K5 | T2 單次 fit > 300 s → 只跑 3 條 | 最長 28 s | 未觸發 |

先驗「60/40 偏向 P3 成立」：落在 40 那一側。

---

## 5. 決策（草案，裁決權在 ResearchReviewer）

| 規則 | 條件 | 讀數 | 判定 |
|---|---|---|---|
| D1 | 逐條分級（T1 看 Δ；T2 看種子中位＋同號） | §4 本次指標 | T0 6／穩 14／動搖 1／翻 2／不可分離 6／無法重現 3 |
| D1 動搖處置 | 建議 Librarian 加附註「池修正位移 Δ、m」，verdict 不動 | L-BP02：Δ ＝ +0.0012、m ＝ 0.0043 | 建議加附註 |
| D1 翻處置 | 提報 ResearchReviewer＋另開重測卡（通道 B），C-5 必要 | L-TWX02、L-TSM06 | 提報（性質見 §6.1–6.2） |
| D1 單種子不可讀 | σ_seed ≥ m → 另列，本卡不處置 | L-TSM04（1.37）、L-TSM01（2.03）、L-TWX07（1.64） | 交 ResearchReviewer |
| **D2** | ≥ 1 條翻 → 「池層已清」維持不可宣稱，C-5 升為必要；重測卡由 HypothesisLead 產 | 翻 2 | **「池層已清」不可宣稱；C-5 必要** |
| **D3** | 前向一律凍結當年的池（HH-709 ②），登錄用修正池（HH-800） | — | 不受本卡影響 |

- **Decision**：Triage（exploratory，不改任何 verdict）；D2 觸發。
- **下一步**：見 `design.md` §11（卡片 9）。

![裁決診斷](fig_verdict.png)

---

## 6. 完整診斷

1. **L-TWX02 是「量級翻、號誌更強」。** claim 是「A′ 漲幅榜 rank#1 as-quoted net 為負」，修正池下從 −2.28 變成 −15.60 bps/day，
   buyable-only 從 −2.11 變成 −16.00。D1 的「|Δ| ≥ m」不分方向，所以照字面記翻；claim 的定性方向反而更站得住。
   ResearchReviewer 需要裁定的是「量級的 −2.28 是否寫進了任何下游門檻」：若 lesson 只用號誌，重測卡可以很小（只補發表值）。
   這條也是 k ＝ 1 尾端載體被 turnover 項直接改寫的唯一實例。
2. **L-TSM06 是「形狀子句失效」。** 決定性 Spearman 從 +0.0210 變成 +0.0159（|Δ| ＝ 0.243·m，略低於 0.25·m，仍為正）；
   registry `signal` 的另一子條件「mom60 dev_all 五分位階梯 ≥ 3/4 負步」在 full 下變成 2/4（Q3→Q4 由 180→165 變 148→180）。
   三個單項都不會讓它翻，只有組合會。也就是說 claim 裡「單調階梯」那半句建在一個池敏感的分位邊界上，Spearman 半句不受影響。
3. **P2 與 P3 的組合不在卡片「期望」列出的情境內。** 卡片寫的是「P2 成立但 P3 不成立 → 打開『池修正 × 選股尾端』新軸」。
   實測 P2 未成立（動能類 R ≈ 1），但仍有 k ＝ 1 與分位形狀讀數翻。比較貼切的軸是 **「以成交量／成交額為分數或只看單一名字的讀數 × 池 turnover 項」**
   （am_volsurge R ＝ 3.33；L-TWX02 的 turnover 單項 −11.0 佔 full −13.3 的 83%）。交 HypothesisLead 評估，本卡不開格。
4. **3 條無法重現的原因各不相同，都不是池的問題。**
   - L-TWX01：tw_daily 輸入漂移（G0 當時 1,443 檔、3,204,608 列；現庫 1,470 檔、3,258,340 列），`ingested_at` 全為 NULL，選不出當時的庫狀態。差 0.0091 bps，容差 0.005。
   - L-TWX03：找不到產生讀數的腳本（R7）；四種日線重建最接近 43.97 對 43.7。
   - L-TWX05：A(408) 腿 seed 0 為 0.73358、發表 0.7332；20 種子範圍 0.7317–0.7341，發表值在種子帶內——單種子列印對種子雜訊。參考 Δ 也落在不可分離。
5. **隨機 null 共用 rng（R8）**：L-BP01、L-TSM05／07、L-TSM13–16 的 Δ 含 MC 重抽成分。L-BP01 的 null 腿 MC 雜訊約 1 pp/yr（m ＝ 2.1），它的「穩」建在單次抽樣上。
   其餘條的判定讀數是決定性的，MC 只影響旁條件。
6. **已花面。** 全部讀數來自已用過的面。「穩」的意思只是「換池沒有讓已發表讀數越過自己的裕度」，不是新的樣本外證據。

---

## 7. 附件

- 設計（凍結）：`../design.md`（§0／§7 commit `23118a5`，早於第一筆結果；§8 S1 追記；§9–§11 為卡片 7–9）
- 登錄表：`../registry.yaml`（`de3adad`）
- 分段報告：`s1_census.md`、`s2_t1.md`、`s3_t2.md`
- T0：`../t0/s1_*.json`（3）、`../t0/s2_*.json`（20）、`../t0/s3_*_s*.json`（280）、`../t0/s3_summary.json`、`../t0/s4_summary.json`
- 圖：`fig_delta_m.png`、`fig_lessons.png`、`fig_verdict.png`（`../tools/s4_figures.py`，只讀 T0）
- T1：`t1_brief.md`
