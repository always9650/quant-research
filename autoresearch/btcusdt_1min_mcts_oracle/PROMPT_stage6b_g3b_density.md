# Stage 6b §10 — G3b 密度洞補格 addendum（well_cap1 Track I 預註冊 spec）

> **本檔於任何訓練前 commit。** 行使 `PROMPT_stage6b.md` **§9.5**「後續放寬條件增臂
> （用戶保留選項）：須新 addendum 預註冊排序鍵後執行」條款。
> 用戶裁決 2026-09-09：同意重開注入軸，**只補 well_session1 P2 量到的唯一密度洞格點**。
> 判準逐字引用 `PROMPT_stage6_ta_demo.md` **§4 G3** 與 `PROMPT_stage6b.md` **§9.2**
> （引用不複製；本檔不得新增、放寬或改寫任何 kill 判準）。

## §10.0 承接事實（不重新推導）

| # | 事實 | 出處 |
|---|------|------|
| 1 | 密度洞是**格點洞不是結構洞**：demo `he` d1W60 的 n 外推後，**n=8 的 4-fold 平均 valid 密度 = 867.8 / 940.0 / 980.2 段/fold（κ=30/40/50）**，是整個 (n,Δ,W) 網格中唯一落入 [510, 1200] 帶者；n=12 掉到 457–505、n=5 是 1381–1622 | L-WS1-01 / [ws1 P2](../well_session1/reports/ws1_p2_density.md) |
| 2 | 同 cell 的 **n=3 錨臂已跑過**：`s6b_demo_he_d1W60_n3_c40`，密度 **1897.5**，F3 s42 3M → best valid net **−406.0** / train −32.7 / final −586.6、**EARLY_STOP 72/75**、gate 0/75 | L-S6B-02 / [stage6b_g3](reports/stage6b_g3.md) |
| 3 | 密度→經濟單調律實測點：510 段 → −29（觸零）／1058 → −58／**1898 → −406（破產）**／2796 → −210（全破產） | L-S5-03 / L-S6B-02 |
| 4 | good% 隨 n 單調升（n=8：81.2 / 87.9 / 91.7 %）、bad① 恆 0（S5 構造保證 gross ≥ B）、bad② MAE>κR 是唯一失敗模式且單調降、bad③ he 段長恆 = W 不 bind | ws1 P2 |

## §10.1 臂集（單臂；預註冊排序鍵）

| # | 臂 | 假設載體 | 選臂鍵 |
|---|---|---|---|
| 1 | **`demo_he_n8_c40`** | 密度洞補格（唯一落帶格點） | 密度 **940.0** = 全網格唯一落入 [510,1200] 帶者（ws1 P2）；相對已跑的 `demo_he_n3_c40`（1897.5）**唯一改動 = n: 3 → 8** |

**嚴格單變因**：F3、seed 42、3M steps、`configs/btcusdt_1min_s5.yaml`（λ_BC 1.0→0.1@1.5M
恆值）、ckpt 間距 163,840、demo 映射（§9.3 逐字：3→0 collapse、bc_weight 公式、cover>0.99、
類分佈 assert）全部凍結不動。執行器 `tools/mcts_oracle/s6b_run_g3b.sh` 是 `s6b_run_g3.sh` 的
複本，只改預設臂、輸出 TSV（`stage6b_g3b_results.tsv` / `stage6b_g3b_agreement.tsv`）與 demo
標籤來源（ext 標籤），**不改任何訓練參數**。

**標籤來源**：`Datas/s6b_labels_ext_F3_train_d1.parquet`（`--n-list 2 3 5 8 --deltas 1` 產出，
flag-gated ext 模式，既有 cache 與凍結 stats TSV 皆未覆蓋）。

**對帳已通過（硬性 gate，2026-09-09）**：s5 144 欄 / s6b 576 欄 / stats 576 列全部逐 bit 相同；
新臂 27,352 個 good 段的 §2 三條件 0 違反；密度 940.0 精確複現 ws1 P2。
見 [wc1x P0](../well_cap1/reports/wc1x_p0_audit.md)。

## §10.2 判準（凍結；引用不複製）

- 主判準、A/B 通道歸因、教 0 vs 遮罩消融、position 消融、L-S2-04 三件套、集中度 <50%
  ——**全套沿 `PROMPT_stage6_ta_demo.md` §4 G3 凍結原文**。
- **絕對量重述（§9.2 紀律）**：demo 錨臂無規則 base 分母 → **經濟裁決一律絕對量**：
  pooled valid `net > 0` **且** 超 circular-shift null p95 **且** train 段重放為正
  （L-S2-04 (c)）。
- 配套讀數：ckpt 帶（18 顆/3M）argmax 掃描與 ±1 鄰點穩定（L-S2-04 (b)）、歸因集中度 <50%、
  demo 一致率三點（mid 0.82M / tail 1.47M / final）、**EARLY_STOP 計數**（破產迴路指標，
  本輪主要可證偽點）、§9.4 退火段（ck ≤ 1,474,560）vs 弱錨段（ck > 1.5M）相位讀數。
- **kill 判準一經寫定不得因讀數回改。**

## §10.3 預登記預測（訓練前凍結）

| ID | 預測 |
|---|---|
| **P-I-1** | 克隆率 ≥ 90 %（S4/S5/6b 四度前例）——「教得會」不是問題 |
| **P-I-2**（主要可證偽點） | **破產迴路消失**：EARLY_STOP ≤ 5/75（對照 n=3 的 72/75）——密度單調律預測 868–980 段不進破產帶 |
| **P-I-3** | pooled valid best net 落在 **−25 ～ −100 /day**（L-S5-03 密度線性內插 (510,−29)–(1058,−58) 給 −45 ～ −52，外加 ±2× 帶寬）；顯著優於 n=3 的 −406 |
| **P-I-4** | econ gate 仍**不過**（net ≤ 0）——「填洞可避開破產迴路、不可翻正」 |
| **P-I-5** | 弱錨段（ck>1.5M）不優於退火段（ck≤1.474M），沿 P-6bG3-4 |

**若 P-I-4 被推翻**（net > 0 且過三件套）→ 密度洞假說成立，**S5/6b 注入軸全部 NoGo 需重新
定性**；**立即 STOP 回報**，不自行擴臂——擴臂（n=12、κ=50、F4、seed 複製）須用戶裁決。

## §10.4 紅線

`test_start_date = 2022-01-01` 凍結不讀（F3 valid 止於 2021-07-01，全程在凍結窗前）；
教材紅線（`future_gate=true` 不入執行路徑、B 非可執行報酬宣稱）；demo 臂 future-defined 進場
→ 通道 B 命題不適用（沿 6b 報告 §8 聲明）；禁並行訓練（同時只跑一個 `main.py`）；
3M steps 不壓縮（短訓不可作 baseline）；commit 分層（spec／code／report）；程式碼走 worktree。
