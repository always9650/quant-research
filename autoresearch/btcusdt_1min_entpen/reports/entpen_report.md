# BTC 1MIN v3（stable-47）× bankruptcy_penalty / ent_coef 軸清帳 — 結案報告

> 日期：2026-07-09。預登記協定：[`../design.md`](../design.md)（commit 773a8bc，訓練前凍結）。
> P0 interim 判定：[`P0_penalty_judgment.md`](./P0_penalty_judgment.md)（commit a782dba）。
> 性質：清帳/關軸 campaign。先驗 = RL NoGo 不變（根因 A 缺 edge）。
> **終判：兩軸皆關。活訊號（連續 ≥2 eval Trades>0 ∧ Sortino>0）在全部 4 runs × 91 個
> eval 中觸發 0 次。**

## 1. 設定

- 觀測 = B 臂 stable-47（`Fit_Model.yaml` drop 47 欄，campaign 期間維持，結案已還原）。
- 共通：`configs/btcusdt_1min.yaml` + v3 cache + baseline §A 冠軍 CLI + 2M timesteps +
  `evaluation_interval 5` × `n_eval_episodes 3`（新 flag，commit e2c90d1）→ 每 81,920 steps
  一次 eval、每 eval 3 個隨機 57K-bar valid 片段平均。
- 對照 baseline = `runs/btcusdt_1min_v3_ablation_B_s{42,123}`（penalty −10、ent_coef 0.05、
  eval 每 163,840×1）。eval 節奏不同 → 全部 **steps 對齊**比較。

## 2. Runs 總表（含 ablation 對照）

| run | penalty | ent_coef | 崩潰時點 | 最後交易 eval | 交易期經濟 | 活訊號 evals |
|-----|---------|----------|----------|--------------|-----------|--------------|
| ablation_B_s42 | −10 | 0.05 | 819,200 | 655,360 | Sortino 全負 | 0 |
| ablation_B_s123 | −10 | 0.05 | 819,200 | 655,360 | Sortino 全負 | 0 |
| P0_s42 | **−2.5** | 0.05 | **1,474,560** | 1,392,640 | Sortino 全負、CAGR ~−1.0 | 0 |
| P0_s123 | **−2.5** | 0.05 | **1,310,720** | 1,228,800 | 同上 | 0 |
| P1_e015_s42 | −2.5 | **0.15** | **>2M（未崩）** | 1,966,080 | 21 交易 evals Sortino 全負 | 0 |
| P1_e030_s42 | −2.5 | **0.30** | **>2M（未崩）** | 1,966,080 | 除 1 個 lucky 外全負 | 0 |

註：
- P0_s42 於 ~1.57M 因機器重啟截斷（19/24 evals）；截斷前已連續 2 eval 進入 always-hold
  吸收態（歷史 0 恢復），崩潰時點讀出不受影響。
- P1_e030 @163,840 出現 Trades=1.33、Sortino +30.9、CAGR +0.23 的 lucky 早期 eval
  （L-V01 型：極少交易 + 隨機 valid 片段運氣），非連續、不構成活訊號。
- P1_e030 @1,966,080 Trades=25.67 但 Sortino/CAGR=0.00，為聚合 edge-case anomaly，
  不影響判定（Sortino 非 >0）。

## 3. entropy 軌跡（`train/entropy_loss` 還原；masked 2-action 有效上限 ln2 ≈ 0.693）

| run | 393K | 590K | 786K | 983K | 1.2M | 1.6M | 2M | 形態 |
|-----|------|------|------|------|------|------|-----|------|
| ablation_B（−10, 0.05） | ~0.1–0.18 | — | — | ~0 | 0 | 0 | 0 | 819–983K 歸零 |
| P0（−2.5, 0.05） | 0.33–0.40 | 0.17–0.20 | 0.05–0.09 | 0.02–0.03 | ~0 | 0 | （0） | 歸零延後 ~1.6× |
| P1_e015（−2.5, 0.15） | 0.59 | 0.59 | 0.58 | 0.55 | 0.54 | 0.52 | 0.42 | 平台緩降，未歸零 |
| P1_e030（−2.5, 0.30） | 0.66 | 0.66 | 0.66 | 0.66 | 0.66 | 0.66 | 0.66 | 硬釘構造上限 |

**entropy 歸零時點與 eval 崩潰時點在所有崩潰 runs 中持續重合**（ablation 6 runs + P0 2 runs）。

## 4. ent_coef 響應曲線（崩潰時點）

```
ent_coef   0.02      0.05(−10)   0.05(−2.5)     0.15(−2.5)   0.30(−2.5)
崩潰       540K      819K        1.31–1.47M     >2M          >2M（entropy 釘死）
```

- 預登記外插（0.02→540K、0.05→900K → 過 2M 需 ~0.14）方向正確：0.15 實際把崩潰推出 2M 窗。
- 響應是單調的「時鐘平移」：**任一點的交易期經濟皆不隨崩潰延後而改變**。

## 5. 判定（依凍結判準與決策樹）

### P0：bankruptcy_penalty −10 → −2.5

- **崩潰時點質變成立**（1.31–1.47M vs baseline 帶 819–983K 零重疊、兩 seeds 一致）→
  依協定 P1/P2 沿用 −2.5。
- **經濟無質變**：交易期 Sortino 全負、CAGR ~−1.0、零活訊號。
- 機制發現：terminal penalty 縮小 4×（不動 ent_coef）就把 entropy 衰減時間常數與崩潰
  時點同步拉長 ~1.6–1.8× → **entropy 時鐘的驅動項是 advantage 幅度**，ent_coef 只是
  其中一個旋鈕。

### P1/P2：ent_coef 上方向

- 0.15：未崩（平台 ~0.5 緩降）、21 個交易 evals Sortino 全負。
- 0.30：entropy 整整 2M 釘死在 0.663 ≈ ln2 構造上限、持續交易、經濟全負。
- 落入決策樹 **b 分支加強形**（預期「0.15 崩、0.30 釘住放血」；實際 0.15 已足以釘過 2M，
  結論同向更強）→ **「entropy 是時鐘不是門」成立，關軸**；d 分支（活訊號）未觸發 →
  P2 加密 runs 不需要。a 分支的 {0.07, 0.10} 中段補點條件（兩點皆崩）未成立，不執行。

### 終判

> **bankruptcy_penalty 軸與 ent_coef 上方向軸雙雙關閉。**
> 兩軸都能精確控制 always-hold 相變的「時間」，但對交易期的負 EV 本體零影響——
> agent 在 entropy 被強制維持的整段時間裡做的事就是持續虧損的交易。
> 這是根因 A（觀測缺 edge）的第 N 次獨立複現：exploration 的量與 exploitation 的
> 期限都不是瓶頸，被 exploit 的訊號不存在才是。RL NoGo 不變；唯一前進 = 新資料模態
> 過離線 oracle-MI gate（L-MO19：免費路徑已窮盡）。

## 6. Lesson（記入 baseline.md §C）

**L-EP01**：BTC 1MIN 50× 的 entropy 崩潰（→always-hold）是**時鐘不是門**——崩潰時點可由
`bankruptcy_penalty` 量級（advantage 幅度通道，−10→−2.5 延後 ~1.6–1.8×）與 `ent_coef`
（0.05→819K–1.5M、0.15→推出 2M、0.30→釘死 ln2）在 540K→∞ 全範圍精確調度，且 entropy
歸零時點與 eval 崩潰時點在 8/8 崩潰 runs 重合；但交易期經濟（Sortino 全負、CAGR −1.0）
對此完全不變。**延後/阻止 entropy 崩潰 = 延長放血，不 = 打開 edge**。terminal reward
項量級對齊（佔 ep reward ~30%→~10%）是正確的 reward hygiene 但不改變終局。兩軸關閉後，
PPO 端可調參數已無「仍未飽和」殘項（transformer_hidden_dim / pooling_mode 除外，
先驗極低）。方法學：eval 解析度 `evaluation_interval 5` × `n_eval_episodes 3`（新 flag）
把 lucky-eval 稀釋且崩潰時點解析度加倍，成本可接受，建議後續 BTC 1MIN campaign 沿用。

## 7. 產出物

| 檔案 | 內容 |
|------|------|
| `design.md` | 預登記協定（commit 773a8bc） |
| `reports/P0_penalty_judgment.md` | P0 interim 判定（commit a782dba） |
| 本文 | 結案報告 |
| `modules/params.py` / `modules/callback.py` | `run.n_eval_episodes` flag（commit e2c90d1，預設 1 行為不變） |
| `P0_s{42,123}_eval.tsv` / `P1_e{015,030}_eval.tsv` + `*_entropy.tsv` / `ablationB_*` | steps 對齊數據（gitignore，本地留檔） |
| `runs/btcusdt_1min_v3_entpen_*` | 4 runs tfevents（不入 git） |
| `modules/Fit_Model.yaml` | 已還原 BB_Width×3 預設 |
