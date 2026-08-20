# Stage 4 p3 — Δ=1（1MIN env）h∈{30,60} DQfD+BC 加測裁決報告

> 前作：[stage4_hsweep_bc.md](stage4_hsweep_bc.md)（15min h-sweep：機制成立、h240/F3
> seed 複製、F4 轉移失敗、不升格）。用戶指令（2026-08-20）：嘗試 (Δ=1, h∈{30,60})
> 訓練並輸出結果。執行：2026-08-20 17:30–22:40（~5.2hr），worktree `s4-d1-hsweep`，
> 2 訓練 × 3M steps sequential。
> 讀數 TSV：[stage4_d1_results.tsv](stage4_d1_results.tsv)（54 列）、
> [stage4_d1_agreement.tsv](stage4_d1_agreement.tsv)（6 列）。

## TL;DR

**P1（機制）以更強形式複製——終態一致率 98%**（h30 98.3% / h60 98.2%，獨立基線
~50%；15min 版 69–88%）：Δ 越細，BC 錨把 demo 行為刻得越徹底，policy 幾乎是 demo
的克隆。**P2（經濟）全滅且是 saga 最徹底的一次**：兩臂 18+18 顆週期 ckpt **全負、
全段破產截斷（36/36 early_stop）**，best/final 全執行器 −128～−721 bps/day，
**連 train 段重放都是負值且破產**（h30 −50.8 / h60 −17.9）——對照 demo 同段 DP
net +3.28M / +2.53M bps。訓練期累計破產 h30 124 次 / h60 148 次。

**核心讀數：一致率 98% 仍全段破產。** 「教得會」與「付得起」在 Δ=1 完全解耦——
殘差 ~2% 的不一致 bar + 每回合 14 bps 成本 + 1min 決策頻率，足以把上帝視角行為的
克隆燒到破產。h-sweep 劑量反應同向複製（h60 帶中位 −236 vs h30 −472，h 越慢放血
越少），與 15min 版兩平門檻排序、Stage 1 修正儀「Δ=1 全列崩塌」先驗三方一致。

**裁決：Δ=1 注入軸 NoGo（零 gate、零 fold-win），Stage 4 結論不變**（h240/15min
的 regime 條件性先驗仍是注入軸唯一正讀數；R-CT01/R-DC01 部署候選維持）。

## §1 設計與執行者裁量（全記錄）

- demo：`s2_make_demo.py --delta 1 --h-list 30 60`（新 flag，預設行為不變）→
  `Datas/s4_demo_F3_d1_h{30,60}.parquet`。自洽 assert 全過：(i) DP≡1min 重放 1e-8；
  (ii) 換倉間隔 med 43/81 bars ≥ h；(iii) **h60 valid DP 與 premium grid 逐 bp 吻合
  （544,357 bps）**；h30 grid 無 cell（Stage 1 網格 h∈{Δ,15,60,240,1440}），僅 DP 自洽。
- env：1MIN、obs = `BTCUSDT_1min_v5.npy`（**139 特徵 1min 標準組成：OHLC-only、
  MTF 7 specs、weekday/hour/minute**——與 15min arm（volume on、無 MTF、無時間欄）
  的 obs 組成差異屬 Δ=1 固有座標差，非受控變數，判讀時注意）；fold F3
  （`wf_folds.json` 1min 精確 rate 0.8717552467）；紅線全沿 Stage 4（bankruptcy 0.2、
  `raw_pnl_dense`、shaping 關、h 不進 env、1×/PR0.99、taker 7bps/side）。
- **裁量①（forcing 幾何換算，wall-clock 對等）**：W 16×15min=4hr → 240×1min；
  p_start 0.02 → 0.00133（維持 p·W≈0.32 → 初始強制佔比 ~24%；TB 實測 0.234/0.229）。
  BC λ 排程原封不動（1.0→0.1@1.5M 恆 0.1；`bc_cover` 全程 1.0）。
- **裁量②（eval 節奏）**：evaluation_interval 5→20（1min 全 valid 260k bars/eval，
  36 evals 會超過訓練本體；~9 evals/3M）。ckpt 帶（18 顆/臂）為主要讀數儀不受影響。
- 裁決儀：`s4_arm_replay --bar-min 1 --folds-json`（新 flag；15min 預設路徑回歸驗證
  與凍結 TSV 逐位吻合）；讀數落獨立檔 `stage4_d1_results.tsv`（不動凍結的 198 列版）。

## §2 預登記預測對照（開跑前押注，見對話紀錄）

| # | 預測 | 實測 | 判定 |
|---|---|---|---|
| P1 | 機制複製但可能低於 15min 版 | 複製且**更強**：終態 98.2–98.3%（15min 76–88%） | ✓（方向）/低估幅度 |
| P2 | 經濟全滅（Δ=1 先驗 + 兩平門檻） | 36/36 ckpt 負 + 全破產；best/final 全負；train 段亦負 | ✓ 正中 |
| P3 | 破產顯著 >0，h30 尤甚 | 訓練累計 h30 124 / h60 148；valid 重放 36/36 破產截斷 | ✓（h60 訓練期未較少） |
| P4 | 觀測：1min+BC 錨下熵是否塌縮 | 熵 0.96 → 0.36–0.42@1.5M → 0.53 nats 終態；**無 always-hold 塌縮、也非 ln3 平台** | 新型態（見 §4） |

## §3 讀數

### 3.1 機制（P1）——[stage4_d1_agreement.tsv](stage4_d1_agreement.tsv)

| run | 退火中(0.82M) | 退火尾(1.47M) | 終態(3M) | 獨立基線 |
|---|---|---|---|---|
| d1 h30 | 97.3% | 93.1% | **98.3%** | ~50% |
| d1 h60 | 85.4% | 97.7% | **98.2%** | ~50% |

換倉間隔（valid argmax）：h30 20–38 bars、h60 63–79 bars（demo 43/81）——慢頻帶
學進去了，但 h30 policy 比 demo 快 ~2×（殘差不一致偏向多動）。

### 3.2 經濟（P2）——[stage4_d1_results.tsv](stage4_d1_results.tsv)

| 臂 | 帶（18 ckpt argmax) | best（argmax/hyst 最好值） | final | train 段（best） | 訓練破產 |
|---|---|---|---|---|---|
| h30 | **0/18 正**、med −471.8、[−721,−373]、**18/18 破產** | −543.1（全執行器 −543～−606） | −442～−540 | **−50.8（破產）** | 124 |
| h60 | **0/18 正**、med −236.1、[−574,−128]、**18/18 破產** | −214.1（全執行器 −214～−521） | −182～−367 | **−17.9（破產）** | 148 |

（AL 欄 +63～+151 為各截斷覆蓋段的 always-long，僅供對照；econ gate 0/54、
fold-win 0/54。）對照 demo 同 cell oracle：train 段 DP net h30 +3,280,387 bps /
h60 +2,531,406 bps；valid 段 (1,60) grid = 3,014 bps/day。capture ≈ 0⁻（負）。

**關鍵對比：train 段 98% 克隆 vs train 段重放破產。** demo 是逐 bar 查表的上帝
行為；policy 對它 98% 一致，但殘差 ~2% 不一致 bar（1.77M bars × 2% ≈ 3.5 萬個）
的錯位進出場 + 每回合 14 bps，把 oracle premium 全部燒掉再倒貼。Δ=15 時同樣的
BC 錨（一致率 83–88%）留得住正 train 重放（+413～+453），Δ=1 時 98% 都不夠——
**經濟對「殘差不一致」的容忍度隨決策頻率變細而歸零**。

### 3.3 h-sweep 劑量反應（與 15min 版合看）

帶中位：d1_h30 −472 → d1_h60 −236 → （15min）h60 −145 → h120 −15.9 → h240 +25.2。
五點單調——**同一條成本結構曲線**，Δ=1 只是把 15min 版的結論外推到更深的負值區；
「頻帶必須匹配成本結構」（L-S4-01「教對課」條件）在更細粒度上再次成立。

## §4 熵型態（L-S2-02 檢驗，記錄件）

L-S2-02 主張「熵崩潰是 1min 決策頻率的產物」（歷史 1min 訓練塌縮 → always-hold）。
本輪 1min + BC 錨：熵 0.96 → 0.36 → 0.53 nats，**沒有塌縮到 always-hold**（全程
有交易、終態 1,208–2,413 trades），也沒有 15MIN 的 ln3 平台——BC 錨支配了熵動態
（policy 收斂到 demo 克隆的低熵解而非退化解）。L-S2-02 需加註：1min 熵終局在
BC 錨下改寫，「崩潰時鐘」不是頻率的必然，而是「1min + 無錨」組合的產物。

## §5 裁決

1. **Δ=1 注入軸 NoGo**（econ gate 0/54、兩臂全帶破產）；不開 seed 複製、不開
   其他 fold/h。Stage 4 裁決不變：注入軸唯一正讀數仍是 15min h240/F3 的 regime
   條件性先驗（不升格）；R-CT01/R-DC01 維持。
2. **對用戶假說（feature 壓縮/MA 平滑）的回饋**：本輪是反向證據的收尾——1min
   原生 obs（無「壓縮」）+ 98% 行為克隆，結果比 15min 更糟。瓶頸不在表徵解析度
   或學習能力，在成本結構×決策頻率×obs 無擇時訊號（根因 A）。
3. **L-S4-04（lesson 候選）**：機制天花板隨 Δ 變細而升高（BC 錨 98% 克隆），但
   經濟對殘差不一致的容忍度同時歸零——「教得會」與「付得起」是兩個獨立軸；
   注入類實驗選 cell 時，兩平需求（成本結構）是先於機制設計的硬約束。
4. test 2022+ 未觸碰；全部讀數 dev 段（F3 train/valid ≤2021-07）。

## 產出

- code：`d3f4a31`（--delta / --bar-min / --folds-json 參數化，預設行為回歸驗證）、
  `a460e4e`（config + runner）
- demo：`Datas/s4_demo_F3_d1_h{30,60}.parquet`；TSV：本報告兩檔
- checkpoints：`saved_models/s4_bc1m_F3_h{30,60}_s42/`；TB：`runs/s4_bc1m_F3_h*`；
  訓練 log：`logs/s4_d1_run.log`
