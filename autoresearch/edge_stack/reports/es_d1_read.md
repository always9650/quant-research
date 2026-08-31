# es_d1_read — 三口井獨立性與疊加 gate 0（D1）

> 日期：2026-08-31　|　spec：`autoresearch/edge_stack/PROMPT_edge_stack.md`（P-ES-1..4 分析前凍結）
> 工具：`tools/edge_stack/es_d1_build_series.py`（重建+對帳）、`es_d1_analyze.py`（四項讀數）
> 紀律：零新 frozen 讀取——W1 逐字複用 `final_oos.build()`、W2 逐字重放 `alloc_b1_seqwin --frozen 1`
> 路徑、W3 直接消費既有 `results_e3_m1m4.tsv` 的逐 event `net_chain`（maker-chain 2/6bps 會計）。

## 0. 最重要的結構性發現（讀數前置）

**W3（R-CT01）的 E3 tape 窗 = 2018-07-10 → 2021-12-31（walk-forward 四個 test fold，264 事件日），
與 W1（2024-12-11→2026-06-11）、W2（2024-01-11→2026-04-09）的 OOS 窗零重疊。**

- 三井交集 = **0 天**（<180 → 依 spec §1 降級 pairwise 最大重疊窗）。
- 但 pairwise 亦僅 **W1×W2 有重疊（485 天）**；W1×W3 = W2×W3 = **0 天**。
- 在 frozen test 紀律下（W3 的 2024+ tape 從未消費、不得新讀），**任何含 W3 的相關/左尾/疊加
  主讀數皆結構性不可量測**。spec §3 的 P-ES-2/P-ES-3 以 W3 為關鍵載體——此三口井組合的
  「疊加值多少」在既有已消費 OOS 讀數上**無法變成數字**，這本身就是 gate 0 的主結論之一。
- 補充讀數（不入主裁決）：W1 為零參數確定性規則，其 dev 窗（2018-2021）日序列可與 W3 重疊；
  該窗對 W1 是 **in-sample**（G1 曾以聚合統計掃過），對 W3 是 OOS tape。下文標註 `W1dev(IS)×W3`。

## 1. 重建對帳表（spec §0：誤差 <10% 才進相關性分析）

| 井 | 對帳量 | 重建 | closure 記載 | 誤差 | 判定 |
|---|---|---|---|---|---|
| W1 crypto_universal | OOS ann% / Sharpe | +12.589 / 0.2192 | +12.59 / 0.219（uni_007） | 0.01% / 0.07% | **PASS** |
| W2 cross_asset_alloc | frozen ann% / Sharpe | +24.187 / 0.6457 | +24.2 / 0.646（cae_alloc_016 tf=1） | 0.06% / 0.05% | **PASS** |
| W3 R-CT01 | per-fold chain_med | +14.369/+3.805/+6.668/+9.980 | 同左（closure literal） | 0.00% | **PASS** |
| W3 R-CT01 | per-fold chain_mean | +6.242/−2.112/+18.140/+4.528 | 同左 | ≤0.01% | **PASS** |
| W3 R-CT01 | per-fold n_ev | 2308/6684/117/289 | 同左 | 0.00% | **PASS** |

三井全 PASS，無井剔出（spec §4 第三分支未觸發）。完整表：`_es_d1_recon.tsv`。

序列口徑（`es_d1_series_{w1,w2,w3}.tsv`，date/ret 兩欄）：
- **W1**：`final_oos.build()` 組合 net@maker 4H bar 報酬按 UTC 日加總；548 天。
- **W2**：seqwin frozen tf=1 tilt 日 net 序列（W=48/V=6/τ=1.5，成本含 turnover）；820 天。
- **W3**：逐 event `net_chain`（NaN=進場未成交排除，8,625/9,398 filled）按日等名目加總
  （日報酬 = Σ net_chain/1e4；mean 口徑另存 `_es_d1_w3_meanagg.tsv` 供敏感度）；263 天。

## 2. 四項讀數

### 2.1 相關矩陣（`es_d1_corr.tsv`）

| pair | 窗 | n | Pearson | p | Spearman | p |
|---|---|---|---|---|---|---|
| **W1×W2** | 2024-12-11→2026-04-09 | 485 | **−0.024** | 0.60 | **−0.101** | 0.026 |
| W1×W3 | — | 0 | NA（零重疊） | | | |
| W2×W3 | — | 0 | NA（零重疊） | | | |
| W1dev(IS)×W3（補充） | 2018-07-10→2021-12-31 | 263 | +0.165 | 0.007 | +0.126 | 0.041 |

唯一可量測對 W1×W2 相關 ≈ 0（Pearson 不顯著；Spearman 微負）。**去相關真實**。

### 2.2 左尾共現（q10；`es_d1_tail.tsv`）

| pair | cooc | 獨立 null | 倍數 | shift-null mean / p95（250 offsets） | 超 p95？ |
|---|---|---|---|---|---|
| **W1×W2** | 12/485 = 0.0247 | 0.0102 | **2.42×** | 0.0106 / 0.0186 | **是** |
| W1×W3、W2×W3 | NA（零重疊） | | | | |
| W1dev(IS)×W3（補充） | 0.0342 | 0.0105 | 3.25× | 0.0104 / 0.0190 | 是 |

W1×W2 左尾共現顯著超兩種 null（獨立乘積 2.42×、超 circular-shift p95），
但**低於 L-PD01 當時的 3–5× 量級**——crypto 系統性左尾共振存在、幅度中等。
（補充窗的 W1dev×W3 3.25× 已進 L-PD01 量級下緣，但屬 in-sample 佐證，不入裁決。）

### 2.3 equal-risk 疊加（`es_d1_stack.tsv`；僅 W1+W2 可入疊加）

疊加法（spec 凍結）：各井日報酬 ÷ 自身 rolling 20d vol（shift(1) 防前視）後等權；√365 年化。

| 量 | 值 |
|---|---|
| 疊加窗 | 2024-12-21→2026-04-09（475 天） |
| **Sharpe_stack（equal-risk）** | **0.241** |
| Sharpe W1 / W2（normed，同窗） | **0.298** / 0.021 |
| Sharpe W1 / W2（raw，同窗對照） | 0.013 / 0.281 |
| max(單井 normed) | 0.298 |
| **stack > max(單井)？** | **否**（ratio 0.808） |
| ρ(normed) / N_eff=2/(1+ρ) | −0.125 / **2.29** |

誠實註記（全部如實）：
1. **N_eff≈2.3 的去相關是真的，但疊加 Sharpe 仍輸最佳單井**——因為兩井在共同窗的單井
   Sharpe 太弱且互補失效：共同窗截掉了 W1 最強的 2026-04-10→06-11 段（該段 W1 累積 +22.5pp；
   W1 全窗日 Sharpe 0.212 → 共同窗 −0.05~+0.01）。窗口敏感度高，475 天下所有讀數 t 值皆
   與零不可區分。
2. vol-normalization 大幅翻轉兩井同窗排序（W1 raw 0.013→normed 0.298；W2 raw 0.281→normed
   0.021）；raw 50/50 疊加同樣不勝最佳 raw 單井（0.088 vs 0.199）。兩種口徑同向：**共同窗上
   疊加無增益**。
3. 預測中疊加增益的主要來源（W3，最正交載體）**根本進不了疊加**（零重疊）。

### 2.4 頻率帳（`es_d1_freq.tsv`；用戶約束 ≥2–3 次/週）

| 井 | 讀數 |
|---|---|
| W1 | sign 翻轉 **11.7 次/週**；\|Δpos\|>5% 名目 **14.7 次/週**；rebalance 事件 7.0/週（24h×9 syms） |
| W2 | rebalance 事件 **0.36 次/週**（實測間隔 20 交易日，**非 spec 預測的每日調權**）；訂單腿 5.9/週 |
| W3 | filled events **188.7/週**（歷史 tape 窗讀數；僅 45.7 週母體） |
| STACK（現行可部署 W1+W2） | **17.6 次/週**（defA）/ 20.6（defB）→ **≥2–3/週達標** |

## 3. P-ES-1..4 逐條裁決

| 預測 | 裁決 | 依據 |
|---|---|---|
| **P-ES-1** 三井 pairwise 相關 <0.3；W1×W2 最高 | **部分成立／部分不可裁決** | 唯一可量測對 W1×W2 = −0.02/−0.10 < 0.3 ✓（且比預期更好：近零偏負）。「W1×W2 為三對中最高」**不可裁決**（另兩對零重疊）；補充 in-sample 佐證反而 W1dev×W3（+0.17）> W1×W2（−0.02），與預測的排序方向相反（僅佐證級） |
| **P-ES-2** 左尾共現超 null 但 <3–5× | **成立（於可量測對）** | W1×W2 2.42× 獨立 null、超 shift-null p95；幅度 < L-PD01 的 3–5× ✓。含 W3 的兩對不可量測 |
| **P-ES-3** equal-risk 疊加 > max(單井)，增益主要來自 W3 | **否證** | 可量測疊加（W1+W2）0.241 < 0.298（ratio 0.81）；raw 口徑同向（0.088 < 0.199）。且預測的增益主來源 W3 結構性進不了疊加——本條在字面與機制上皆未成立 |
| **P-ES-4** 頻率達標（W1 24h×9 + W2 每日調權） | **結論成立、歸因錯誤** | 達標 ✓（stack 17.6/週 ≫ 2–3）；但機制與預測不同：**W2 並非每日調權**（20 交易日一次、0.36 事件/週），達標幾乎全由 W1 廣度（11.7 翻轉/週）貢獻 |

## 4. spec §4 裁決形狀套用

- 「相關低 + 左尾未共振 → 疊加立案」：**不觸發**——相關低 ✓ 但左尾共現顯著超 null（2.42×）。
- 「左尾超 null 且量級同 L-PD01（3–5×）→ 假分散判定、campaign 收口」：**不觸發**——2.42× 低於
  L-PD01 量級帶。
- 「重建對不上 → 剔井」：**不觸發**（三井全 PASS）。

**D1 gate 0 落點在 spec 兩個乾淨分支之間，且疊加試算否證（P-ES-3）**：
W1×W2 去相關真實（N_eff≈2.3）、左尾共振中等（2.42×），但 equal-risk 疊加在唯一可量測的
共同窗**不勝最佳單井**；而三井疊加的核心賣點（W3 正交增益）**以既有已消費 OOS 讀數不可量測**
（W3 tape 窗 2018-2021 與 2024+ 零重疊）。

**建議裁決（交用戶，本輪不自行前進）**：
1. 疊加**不立案**（P-ES-3 否證於可量測範圍）；亦**不收口為假分散**（未達 L-PD01 量級）。
2. 若要把「三井疊加值多少」變成數字，正解不是權重法（下一階段前提未成立），而是**先補 W3 的
   2024+ OOS 讀數**——那是一次新的 frozen tape 消費（calib_pi0.5107 規則凍結、只需新窗 tape），
   必須新 spec + 用戶裁決；或按 spec §2.4 註記走「加井數」路線補第四口井。
3. 頻率約束本身已由 W1 單井廣度達標（11.7 翻轉/週），不構成回 1-min 的理由（與 spec 預登記一致）。

## 5. 產出物

| 檔 | 內容 |
|---|---|
| `es_d1_series_{w1,w2,w3}.tsv` | 三井 OOS 日報酬（date/ret） |
| `es_d1_corr.tsv` / `es_d1_tail.tsv` / `es_d1_stack.tsv` / `es_d1_freq.tsv` | 四項讀數 |
| `_es_d1_recon.tsv` | 對帳表 |
| `_es_d1_w1_dev_daily.tsv` / `_es_d1_w3_meanagg.tsv` | 補充：W1 dev 窗序列（in-sample 標註）/ W3 mean 口徑 |
| `tools/edge_stack/es_d1_{build_series,analyze}.py` | 重建與讀數工具（零新 frozen 讀取） |

外部依賴註記：`Datas/`（1min npy + `Datas/universal/` 4H/1day cache）與
`autoresearch/cross_asset_alloc/_a1_samples_v3.pkl` 為主 repo untracked 資產，worktree 以
symlink 引用（不入 commit）。W2 重放含 HistGBR（random_state=0）重訓，數值對帳誤差 <0.1%。
