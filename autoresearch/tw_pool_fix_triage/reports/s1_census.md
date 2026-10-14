## TWD-DAT-005 S1 普查與登錄（HH-896）

- 設計：`design.md`（凍結 `23118a5`）§0 S1、§7.2–§7.5。**本段不算任何修正池的讀數**（那是 S2／S3）。
- 登錄表：`registry.yaml`，單獨 commit **`de3adad`**，早於本頁所有池籍／選股籍數字（K3 旗標計數在登錄前已跑；它不是 lesson 讀數，是 §7.5 的閘門）。
- 工具：`tools/s1_census.py`（池籍、K3）、`tools/s1_select.py`（選股籍）；T0：`t0/s1_k3_lockflags.json`、`t0/s1_pool_change.json`、`t0/s1_select_change.json`
  （各含 `code_hash`、`data_manifest_hash`、`platform_version` 1.9.0）。
- 輸入 pin（同 HH-790 E1）：`tw_daily.bars` end=2026-09-04、content sha `a1248da7…`；`tw_xsec_exec.pkl` `9b6f5b19…`；`px_last` 由 exec frame 經 `attach_px_last` 取得。
  所有修正池都在 campaign wrapper 內以 `pool_mask(fixes=)`／`hygiene_mask(px_turn=, px_floor=)` 建出，共用碼預設未動（K4）。
  重建的 `hygiene` 與 `am_pool`（g3 的 inline 池）在 `fixes=()` 下對原函式逐位相等（程式內 assert）。

### 1. K3 反向陷阱：通過

| aprime 2019 `locked_at_1300` 旗標 | 舊池（跨軌分母） | `lock_same_track` | 舊／新 |
|---|---|---|---|
| 全格（L-TWX10 口徑） | **21,337**（＝L-TWX10 逐位） | 1,203 | **17.7×** |
| aprime 前置池內（legacy ∧ bar-complete） | 4,118 | 384 | 10.7× |

門檻 ≥ 2× → 通過，lock 修正有接上，S2／S3 可開。新池 1,203 與 L-TWX10 的「真旗標 1,053」差 150：t−1 取 tw_daily 格（`same_track_prev_close`）而非 1min 格，HH-789 已記錄的差異方向。

### 2. P1 池籍對稱差（full，aprime 面，÷ 舊池 sym-days）

| 年 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | FROZEN 2025-01..2026-08 |
|---|---|---|---|---|---|---|---|
| full | **14.8%** | 9.6% | 6.9% | 6.5% | 2.8% | 0.6% | **0.13%** |
| turnover_raw | 9.5% | 6.1% | 4.3% | 3.8% | 1.7% | 0.5% | 0.11% |
| floor_raw_prev | 0.00% | 0.08% | 0.02% | 0.00% | 0.00% | 0.00% | 0.00% |
| lock_same_track | 4.6% | 3.1% | 2.4% | 2.5% | 1.1% | 0.1% | 0.01% |

**P1：部分命中。** 預測「2019–22 各年 3%～10%；FROZEN ≤ 1%」——2020–22 與 FROZEN 命中，**2019 為 14.8%，超出上界**。
「不成立」的兩個訊號（2019 < 2%＝沒接上；FROZEN > 2%＝第三軌）都沒有出現。floor 項近乎零，與 L-DAT01 的冗餘說法一致。
legacy 面（無 lock 項）：2019 9.8%、2022 3.8%、FROZEN 0.35%。

ML 臂的 **inner-train 段**（HH-790 漏量的那段）：A′ 幾何 8.4%，strong_move 幾何 8.6%，對照 inner-val 4.8%／5.0%。
也就是說 refit 的訓練列比評估面多動了約 1.7 倍。

### 3. P2 k 小載體選股籍變動比值 R（k=10，零參數）

R ＝ (日, 入選名) 對稱差 ÷ 舊入選數，再 ÷ 同池同面的池籍對稱差。lesson 層取載體的**最小值**（跑之前寫在 `s1_select.py` 的規則裡）。

| lesson | 載體（池，面） | 選股籍變動 | 池籍 | R |
|---|---|---|---|---|
| L-TSM10 | gap（am_pool，DEV） | 6.5% | 3.8% | 1.70 |
| L-TSM10 | gap（am_pool，test） | 3.2% | 1.8% | 1.79 |
| L-TSM10 | mom20_prev（am_pool，DEV） | 3.4% | 3.8% | **0.89** |
| L-TSM10 | am_volsurge（am_pool，DEV） | 12.7% | 3.8% | 3.33 |
| L-TSM11 | gap（am_pool，test） | 3.2% | 1.8% | **1.79** |
| L-TSM04 | mom20（aprime，inner-val） | 5.5% | 5.0% | 1.10 |
| L-TSM05 | mom20／mom60（aprime，inner-val） | 5.5%／4.2% | 5.0% | 1.10／0.84 |
| L-BP06 | mom20（aprime−ETF，test） | 3.4% | 2.9% | 1.17 |
| L-BP01 | mom20@aprime／@pub_volume／@pub_loss（test） | 3.4%／1.0%／3.1% | 2.9%／1.3%／1.7% | 1.17／0.78／1.81 |

**P2：未命中。** 預測 R ≥ 2（L-TSM10 或 L-TSM11 至少一條），實測 L-TSM10 為 0.89、L-TSM11 為 1.79。
「≤ 1×＝均勻撒在池裡」也不成立（L-TSM11 1.79）。修正對 k 小載體略偏尾端（gap 1.7–1.8×），但沒有到預測的 2×；動能載體（mom20／mom60）幾乎是等比例（0.84–1.17）。
不在規則內、只報不判：am_volsurge（L-TSM10 的決定性讀數是它的五分位，不是 top-10）R = 3.33，也是唯一超過 2 的載體——它的分數是成交量相對中位，turnover 項的修正直接影響它。

### 4. T0 正式排除與 S1 改判

- **T0 確認（6 條）**：L-TWX08、L-TWX09、L-TWX10、L-TSM12、L-BP04、L-BP05。靜態追蹤確認讀數路徑不經過 `pool_mask`／`hygiene_mask`／`locked_at_1300`（證據見 `registry.yaml` 的 `code_path.evidence`）。
- **T0 → T1 改判（3 條）**：L-TSM07、L-TSM08、L-TSM16。讀數腳本（`g2_5_market_gate.py:135`、`g4_frozen.py:70`）經過 `pool_mask('aprime')`，依 §7.2 機械改判（裁定 R1）。
- **L-TSM09／10／11** 走 g3 自己的 `am_pool`（inline 複製 hygiene，不呼叫 common），維持 T1，修正由 wrapper 重建池套用（R2）。
- 結果：33 筆（L-TSM04 分兩腿）＝ **T0 6／T1 20／T2 7**。卡片預期 9 條 T0；K1 全卡停門檻改為 ⌈20/3⌉ = **7** 條無法重現。
- 其他裁定 R3–R10 見 `registry.yaml` 的 `rulings`（L-BP03 取逐年最低 0.9872、L-TWX04 m 照字面 0.0047 等）。

### 5. 可行性：S2 不能縮到第 1 層

卡片的縮減條件是「P2 比值 ≤ 1× **而且** 池籍 < 1%」。兩個條件都不成立：L-TSM11 的 R 是 1.79；DEV 面的池籍是 1.8%～8.6%，只有 FROZEN 面低於 1%。
所以 **S2 要跑全部 20 條 T1**，優先序照卡片。FROZEN 面（L-TSM13、L-TSM15、L-TSM16、L-TSM14 的 FROZEN 腿）池籍只有 0.12%，預期最穩。

### 6. 交給 S2／S3 的注意事項

1. **重現資料**：
   - L-TWX01、L-TWX03、L-TWX04 的 G0 讀數是 408 檔、截到 2026-08-27 的樣本，不是現行的 1,189 檔。
   - L-TWX03 找不到產生它的腳本，預期會記為 K1「無法重現」（R7）。
   - 本 S1 的面板網格從 2019-01-02 開始（對齊 exec），所以 L-TWX03 在 2015–2018 這段的池籍沒有量到。
2. **隨機 null 共用 rng**：L-BP01、L-TSM05／07／08、L-TSM13–16 的 Δ 會混入 MC 重抽的成分。照原 seed 跑、不改設計，並在讀數旁註明（R8）。
3. **L-TWX06 的 label 側**：`g2_aprime_axes.py:153` 另有一處跨軌的 `locked_at_1300`，lock 修正也要打到這裡。
4. **L-TWX07**：m = 0.8 pp，小於 HH-830 量到的單種子雜訊，很可能落入「原讀數單種子不可讀」。
5. **快取**：`g2_meta.load_all` 不檢查快取的池定義，所以 wrapper 不能重用 `--cache`。
6. **legacy 面的 turnover_raw**：`rolling(20)` 對 px_last 缺值會多踢 20 天，legacy 面的池籍變動有一部分是這個「完備性」效果，不全是價格軌造成的（草稿 Q1，只報不拆）。
