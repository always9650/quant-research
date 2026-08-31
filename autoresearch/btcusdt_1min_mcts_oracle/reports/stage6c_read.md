# Stage 6c — 七類狀態條件化 gate 審計報告（B1a/B1b/B3/B4）

**執行：2026-08-31 ｜ spec：[PROMPT_stage6c.md](../PROMPT_stage6c.md)（預註冊
eff7c24，預測 P-6C-1..4 執行前凍結）｜ 工具
`tools/mcts_oracle/stage6c_cells.py`（harness 逐字轉接 s6b_g2_mi_probe /
s5_g2_mi_probe：同 v5 1min 觀測特徵 cache（139 feats）、同 F3 切分
（train < 2021-01-01 / valid 2021-01-01~07-01）、同 `align_features` 零
lookahead 對齊（label ts == grid ts assert 全過）、同 GBDT_KW HGB（內部
early-stopping split）、同 deterministic 等距 circular-shift null——本檔
99 offsets ≥ spec 下限 20，p 解析度 1/100）｜ 純離線，無任何 RL 訓練｜
frozen test 未觸（F3 only，dev < 2022）。smoke（stride 20）先行全過，
全量 307s。**

**一句話總結：三 cell 把 G2 pooled mi≈0 解剖成三個成分——(a) entry cell
AUC 0.94–0.97 遠脫 null（p=0.01）＝**entry-timing 成分確為區間標籤邊際化
稀釋的量測 artifact**（P-6C-1 字面反預測），但 B3 分解 blind ≈ directional
（|Δ| ≤ 0.0095 < 0.02，3/3 臂）＝訊號在 timing 非 sign（P-6C-3 兌現），且
歸因 control（好/壞觸發，G2 Part C 對位）0.48–0.53 全 null＝高 AUC 全來自
「觸發偵測」（規則＝價格的確定性函數，可觀測為構造性）、經濟 gate 分毫未動；
(b) **exit cell（本 stage 唯一新格）超額恆 0**——run 長恆等 60 bars（he 出場
= s+W 時鐘），persistence baseline AUC = 1.0 精確成立，觀測無可貢獻空間
（P-6C-2 以構造性恆等形式兌現）；(c) B4 經濟面引用維持全負。依 §5 凍結形狀：
**無任何 cell 同時「顯著且 B3 sign-carried」→ 七類軸不經訓練關閉**。**

---

## 1. 儀器記錄（判準未動）

- Null offsets 由 20 增至 99（同一等距公式；spec 寫「≥20」，取細解析度使
  min p = 0.010）。
- **歸因 control cell `B1a_ctrl_goodbad`（儀器新增，非 spec 判準格）**：
  B1a smoke 讀數（0.93）與 G2 Part C 記載（0.50–0.59）巨幅不一致，依「查
  對齊而非遷就」紀律加測：僅取觸發前鄰 flat bars（每觸發起點 s 之
  t ∈ {s−2, s−1}，good/bad 對稱取樣，避免 bad span 內 bars 的不對稱），
  目標 = 該觸發 good vs bad。此格即 G2 Part C 的 state-conditional 對位——
  結果完全複現 Part C（下表），證明不一致源於**條件母體不同**（Part C 條件
  在觸發上、B1a 條件在 flat 上），非對齊錯誤。
- B1b 補充欄 `auc_obs_only`（不餵 duration 的觀測單獨 fit）：非 spec 判準，
  供歸因（見 §3.2 caveat）。
- 資料/程式路徑：worktree branch `worktree/s6c-cells`（基於 autoresearch
  tip eff7c24）；`Datas/`、`oracle_signals/` 以 symlink 引用主 repo 同一
  資料（未入版控）。

## 2. 七類重編碼統計（[stage6c_states.tsv](stage6c_states.tsv)）

4 值標籤 {−1,0,+1,3} 依 6b §9.3 collapse 3→0 後取非零 run：起點 ±1／內部
±2／終點 ±3／背景 0。F3 per-bar 狀態數：

| arm（F3） | split | −3 | −2 | −1 | 0（觀望） | +1 | +2 | +3 | 其中 active-0 | runs | run 長 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| donch_he_n3_c40 | train | 224 | 12,992 | 224 | 1,739,881 | 239 | 13,862 | 239 | 161,040 | 463 | **恆 60** |
| donch_he_n3_c40 | valid | 45 | 2,610 | 45 | 254,337 | 50 | 2,900 | 50 | 25,200 | 95 | 恆 60 |
| zz_he_n3_c40 | train | 208 | 12,064 | 208 | 1,745,041 | 169 | 9,802 | 169 | 144,060 | 377 | 恆 60 |
| zz_he_n3_c40 | valid | 45 | 2,610 | 45 | 255,237 | 35 | 2,030 | 35 | 21,900 | 80 | 恆 60 |
| engulf_he_n3_c40 | train | 142 | 8,236 | 142 | 1,752,181 | 116 | 6,728 | 116 | 97,440 | 258 | 恆 60 |
| engulf_he_n3_c40 | valid | 35 | 2,030 | 35 | 256,317 | 27 | 1,566 | 27 | 13,140 | 62 | 恆 60 |

**結構性事實（對 B1b 有決定性）**：collapse 後全部 run 長度恆等 60 bars
（min=med=max=60，6 split × 3 臂零例外）——he 出場 = s+W（W=60）的構造必然
（貪婪無重疊、無相鄰合併）。**平倉時點是開倉時點的確定性時鐘函數。**

## 3. 三 cell 讀數（[stage6c_cells.tsv](stage6c_cells.tsv)）

### 3.1 B1a entry cell（flat bars，±2 bar 窗內開倉與方向，3-way）＋ 歸因 control

| arm | n_tr | n_va | va +1/−1 | **macro AUC** | auc_p1 | auc_m1 | null p95 | p |
|---|---|---|---|---|---|---|---|---|
| donch | 1,738,441 | 254,337 | 100/90 | **0.9619** | 0.9788 | 0.9545 | 0.6451 | **0.010** |
| zz | 1,743,601 | 255,237 | 70/90 | **0.9743** | 0.9790 | 0.9810 | 0.6618 | **0.010** |
| engulf | 1,750,801 | 256,317 | 54/70 | **0.9350** | 0.9467 | 0.9471 | 0.6367 | **0.010** |

**歸因 control（good vs bad 觸發，pre-trigger flat bars）與 G2 Part C 記載並列**：

| arm | ctrl n_tr | ctrl n_va(±) | **ctrl AUC** | null p95 | p | G2 Part C F3 記載 |
|---|---|---|---|---|---|---|
| donch | 6,292 | 190+/840− | **0.5345** | 0.5372 | 0.070 | 0.5404（p95 0.5767，null） |
| zz | 5,556 | 160+/730− | **0.4958** | 0.5525 | 0.550 | 0.5122（p95 0.5528，null） |
| engulf | 3,762 | 124+/438− | **0.4840** | 0.5711 | 0.680 | 0.5407（p95 0.5641，null） |

讀法：entry cell 高 AUC（0.94–0.97）與 G2 Part C（0.50–0.59）不矛盾——
**兩者量的是不同條件母體**。B1a 的訊號 = 「±2 bar 內有無規則觸發」＝規則
（Donchian 突破 / zigzag / 吞噬）本身是價格歷史的確定性函數，觸發前 1–2 bar
其 15min 條件已完全落在觀測內（「可觀測進場」的構造性兌現，非洩漏；決策點
對齊零 lookahead 沿 G2 assert）。而**經濟上唯一要緊的「好/壞選擇」在同一
觀測下 0.48–0.53 全 null（3/3 臂，p ≥ 0.07）＝逐字複現 G2 Part C F3**。
G2 pooled mi≈0 中的 entry-timing 成分確係邊際化稀釋 artifact；good/bad
成分不是——它是真缺席。

### 3.2 B1b exit cell（hold bars，run 於 ±2 bar 內終結；本 stage 唯一新量測格）

| arm | n_tr | n_va(±) | **HGB AUC** | **persistence AUC** | **超額** | null p95 | p | auc_obs_only | p_obs |
|---|---|---|---|---|---|---|---|---|---|
| donch | 26,854 | 190+/5,320− | 1.0000 | **1.0000** | **+0.0000** | 0.4821 | 0.050 | 0.9828 | 0.050 |
| zz | 21,866 | 160+/4,480− | 1.0000 | **1.0000** | **+0.0000** | 1.0000 | 0.200 | 0.9690 | 0.200 |
| engulf | 14,906 | 124+/3,472− | 1.0000 | **1.0000** | **+0.0000** | 0.4821 | 0.020 | 0.9747 | 0.020 |

- **超額恆 0 是構造性恆等，非量測結果**：run 長恆 60 → hazard 是 in-run
  duration 的階梯函數（d ≥ 57 ⟺ 終結），train 段 hazard curve 即完美預測器
  （persistence AUC = 1.0 精確）。觀測對 exit cell **定義上**無可貢獻空間；
  P-6C-2「超額 ≈ 0」以最強形式成立。spec §3 「he 平倉由未來資訊定義」須
  精確化：未來資訊 gate 的是**哪些 run 存在**（好/壞選擇），給定開倉後平倉
  時點是確定性時鐘——exit cell 在 he 族是 observation-free by construction。
- **Caveat（供後續引用）**：(i) `auc_obs_only` 0.97–0.98 ＝觀測幾乎完美編碼
  in-run 相位（進場落 15min 邊界＋恆 60min 時長 → v5 時間欄與短窗特徵可讀出
  時鐘），但對 duration baseline 增量為 0，無獨立價值宣稱；(ii) 對相位週期
  性標籤（每 run 固定 2 正例於固定相位），circular-shift null 近退化（zz
  null p95 = 1.0，roll 至相位對齊處自動復現）——L-S6-02「circular-roll null
  對長 run 標籤失鑑別力」家族的相位版，故本格判準以**超額**為準、
  shift-null 僅並列。

### 3.3 B3 sign vs |·| 分解（B1a 改 direction-blind）

| arm | blind AUC | null p95 | p | dir-mean（(auc_p1+auc_m1)/2） | **Δ = blind − dir** | 判定（凍結 \|Δ\|<0.02） |
|---|---|---|---|---|---|---|
| donch | 0.9761 | 0.5651 | 0.010 | 0.9667 | **+0.0095** | blind ≈ directional |
| zz | 0.9722 | 0.6493 | 0.010 | 0.9800 | **−0.0078** | blind ≈ directional |
| engulf | 0.9423 | 0.6698 | 0.010 | 0.9469 | **−0.0046** | blind ≈ directional |

3/3 臂 |Δ| ≤ 0.0095 < 0.02 → **B1a 浮出 null 的讀數塌縮為 direction-blind
＝資訊在 timing 非 sign**（方向欄對 AUC 零邊際：知道「有觸發」之後，方向是
局部型態的平凡讀出，不構成獨立鑑別結構）。

### 3.4 B4 教材 costed replay（引用既有，不重跑）

出處 [stage6b_g0g1.md](stage6b_g0g1.md)＋[stage6_g0g1.md](stage6_g0g1.md)：

- S6 G0' Track A：**規則 base 8/8 可執行臂 costed replay 全負**（K-A1 8/8
  全 kill；趨勢/突破族 gross 自身負、反轉族 gross 正但 < 成本；L-S6-01）。
- S6b G0 可執行參考變體（ATR 閘）：**18/18 全負**，pooled valid net −7,959
  ~ −42,553 bps、0/4 folds 正；ATR 閘幾乎不 binding。
- 含義錨定：即使 B1a 的觸發偵測 100% 精確，執行「跟隨全部觸發」＝上列全負
  讀數；翻正只能靠好/壞選擇——而該 gate 於 §3.1 control 三度確認不可分。

## 4. P-6C-1..4 逐條裁決

| 預測（凍結） | 裁決 |
|---|---|
| **P-6C-1** entry cell 複現 G2 Part C——donch/zz ≤0.60、engulf ≈0.59、全不脫 null | **字面反預測**：macro AUC 0.935–0.974，p=0.010，遠脫 null（null p95 0.64–0.66）。歸因：預測把 Part C 的條件母體（觸發上的 good/bad）錯錨到 B1a 的條件母體（flat 上的有無觸發）；control cell 於 Part C 同母體下 0.484–0.535 全 null＝**Part C 結論本身分毫未動**。反預測的內容是「稀釋量」不是「經濟訊號」 |
| **P-6C-2** exit cell persistence 超額 ≈ 0 | **兌現（構造性強化）**：超額 = +0.0000 精確（3/3 臂）；run 長恆 60 → persistence AUC = 1.0，exit cell 在 he 族 observation-free by construction。唯一可能改變後續決策的格確定死 |
| **P-6C-3** 浮出 null 的讀數在 B3 下塌縮為 direction-blind | **兌現**：3/3 臂 \|blind − dir\| ≤ 0.0095 < 0.02。B1a 之顯著**非 sign-carried** |
| **P-6C-4** 七類 vs 4 值無統計層顯著差異；若有差異只會在 exit cell | **半反預測、經濟結論兌現**：統計層差異存在但位置與預測相反——在 entry cell（timing）不在 exit cell（構造性 0）。本 stage 主問題的答案：G2 pooled mi≈0 的 entry-timing 成分**確為邊際化稀釋 artifact**（狀態條件化後 0.94–0.97 浮出）；good/bad 成分與 exit 成分**不是 artifact，是真缺席**。訓練討論資格的唯一觸發（P-6C-2 反轉）未發生 |

## 5. §5 裁決形狀套用

凍結形狀兩分支：
- 「全 cell 落 null → 七類軸關閉」：字面不成立（B1a 顯著）。
- 「任一 cell 顯著（shift-null p<0.05 **且 B3 sign-carried**）→ 呈報開訓」：
  **不觸發**——B1a 顯著但 B3 判 blind ≈ directional（非 sign-carried）；
  B1b 超額 0；ctrl（唯一經濟語意格）null。

→ 合取條件無任一 cell 滿足，開訓分支關死；顯著性已完整歸因為「規則觸發的
構造性可觀測」（其經濟值由 B4 錨定為全負、其選擇 gate 由 control 錨定為
不可分）。**裁定：七類軸不經訓練關閉。**七類 schema 相對 4 值標籤的全部
統計層差異＝把「規則寫在標籤裡」這件事重新量了一遍；它不含任何 RL 可利用
的新資訊。

**Lesson（一行入 baseline 索引）**：
L-S6C-01 — 狀態條件化泛函把 G2 pooled mi≈0 解剖為三成分：entry-timing 可
重建（AUC 0.94–0.97，規則=價格函數，B3 判 timing 非 sign）／good-bad 選擇
真缺席（0.48–0.53 null，三度複現 Part C）／exit=he 時鐘構造性確定
（persistence AUC=1.0，超額恆 0）；七類 vs 4 值無經濟層差異，軸不經訓練
關閉；帶走方法論——區間標籤 pooled MI≈0 不等於「全部成分不可測」，
先做狀態條件化分解再下不可重建結論。
