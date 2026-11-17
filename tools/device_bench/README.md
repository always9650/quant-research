# Device Bench — 跨設備效能量尺

回答兩個問題：

1. **某台機器值不值得加入研究運算？**（現有機器的派工決策）
2. **要買哪台機器？**（未來採購的比較基準）

兩題用同一支工具、同一把尺，結果可直接互相比較。

---

## 快速開始

```bash
# 0. 先自我檢查（數秒，不跑訓練）
uv run python tools/device_bench/selftest.py

# 1. 完整量測（每台機器各跑一次）
uv run python tools/device_bench/run_all.py --tag host-mac-a
uv run python tools/device_bench/run_all.py --tag host-mac-b
uv run python tools/device_bench/run_all.py --tag host-cuda

# 2. 把各機的 bench_out/results/device_bench_*.json 收到同一個目錄，然後
uv run python tools/device_bench/merge.py --results-dir bench_out/results --baseline host-mac-a
```

### 不需要 SCP 任何資料

資料集是**由固定 seed 決定論生成**的，clone 專案後直接跑即可。新機器（甚至還沒買的機器，
借測時）不必先搬 npy。三台機拿到的輸入逐位相同，時間才真的可比。

> 唯一需要 SCP 的情況：想用真實 v5 cache 做一次交叉驗證，確認合成資料沒有低估
> 真實 workload。此時 `Datas/BTCUSDT_1min_v5.npy` 與同名 `.txt` **必須成對傳輸**，
> 只傳 npy 會讓欄位順序錯亂。

### 不會碰到既有資料

所有產物（含合成資料集）都落在 `--out-dir`（預設 `bench_out/`）之下。本工具
**不讀寫** `Datas/` / `logs/` / `runs/` / `saved_models/`，可與進行中的 campaign
同機共存——但量測時請確保機器閒置，否則數字沒有意義。
`synth_data` 另有硬性防呆：目錄名為 `Datas` 時直接拒絕寫入。

---

## 四層量測

| 層 | 量什麼 | 與 codebase 的耦合 | 可比範圍 |
|---|---|---|---|
| **L1** 微基準 | pandas vs numpy 熱路徑、policy forward（batch 1→2048）、GEMM、記憶體頻寬 | **零耦合** | **跨 SPEC_VERSION、跨年份** |
| **L2** env.step | 純環境迴圈 fps + cProfile 成本歸屬 | 綁 SPEC_VERSION | 同版規格內 |
| **L3** 端到端 | 完整訓練 fps，掃 device × threads 矩陣 | 綁 SPEC_VERSION | 同版規格內 |
| **L4** 並行吞吐 | N 條同時跑的 aggregate fps 與 knee point | 綁 SPEC_VERSION | 同版規格內 |

分層的理由：L2 以上會隨 `modules/env` 演進而失去跨時間可比性，**L1 不會**。
採購時想知道「這顆 CPU/GPU 比現有的快多少」，看 L1；想知道「實際能多跑幾條」，看 L4。

### 決策數字

```
trials/day      = peak_aggregate_fps × 86400 / 3,000,000     ← 產能
單條 trial 小時  = 3,000,000 / best_l3_fps / 3600            ← 延遲
```

兩者可能指向不同機器：一台單條較慢但並行度高的機器，總產能仍可能勝出。
`merge.py` 會把兩者都正規化成相對 baseline 的倍率。

---

## 判讀重點

### GPU 判定（`gpu_verdict`）

本專案 rollout 用 `DummyVecEnv` 單一環境，**每一步只做 batch=1 的前向**——這是 GPU
最不友善的型態（kernel launch 延遲主導）。但 PPO update 的 minibatch 是 2048，
對 GPU 極友善。兩段方向相反，孰勝孰負只能實測。

L3 因此一定會跑 `cpu_*` 對照組（透過 `CUDA_VISIBLE_DEVICES=""`，不改任何程式碼），
`gpu_verdict` 直接給出 `gpu_helps_N.NNx` / `gpu_hurts_N.NNx` / `gpu_neutral_N.NNx`。

L1 的 `fwd_b1_us` 與 `fwd_b2048_us` 則是同一件事的硬體側證據。

### pandas 佔比是**區間**不是點估計

`env.step()` 每步會做數次 `df.iloc[]`。它佔多少成本，兩種估法偏誤方向相反：

- **下界** = L1 量到的無偏單次成本 × cProfile 數到的每步呼叫次數（只涵蓋列舉到的
  進入點，必然偏低）
- **上界** = cProfile 的 tottime 佔比（profiler 對每次呼叫收固定 overhead，
  而 pandas 呼叫堆疊極深，必然偏高）

報告同時列出兩者。要不要投入 env 去 pandas 化，應該看這個區間，不是看單一數字。

### L4 的並行峰值對「跑多久」敏感——決策請用完整模式

實測（M1 mini）同一台機器兩種長度給出不同答案：

| 每 process 步數 | N=2 | N=4 | 判定峰值 |
|---|---|---|---|
| 16,384（`--quick`） | 394.0 fps | 562.7 fps（仍上升） | N=4 |
| 32,768（完整） | 479.1 fps | 444.4 fps（**回落**） | N=2 |

短跑會**高估**可用並行度：資源競爭要跑一陣子才浮現，只跑一次 rollout+update
量不到穩態。`--quick` 適合驗證工具本身能跑，**派工與採購決策一律用完整模式**。

### L4 固定 `threads=1`

多 process 若各自搶滿所有核心會互相 thrash，量到的是排程器抖動而非機器產能。
N=1 也用同樣設定，確保 scaling 曲線內部自洽——因此 **L4 的 N=1 不可與 L3 的
`*_threads_all` cell 直接相比**。

---

## 常用參數

```bash
--tag NAME              機器代號（必填），決定結果檔名與彙整時的識別
--out-dir PATH          產物根目錄（預設 bench_out/）
--skip l3 l4            只跑 L1+L2，數分鐘完成
--quick                 L3/L4 用較短長度；quick 結果只能與 quick 結果比較
--l2-steps N            L2 量測步數（預設 20000）
--l4-concurrency 1 2 4  覆寫並行度階梯；超過邏輯核心數的值會自動裁掉
--regen-data            規格變更後強制重建合成資料集
```

`x86` 等有 CUDA 的機器會自動多跑 GPU/CPU 對照，不需要額外參數。

---

### 跨機彙整有可比性 gate

`merge.py` 不只檢查 `SPEC_VERSION`，還會比對決定「量到的是不是同一件事」的欄位：
`synth_seed` / `processor_version` / `n_bars` / `n_features` / `n_columns`，
以及 L3/L4 的 quick/full 模式。任一不符即拒絕彙整，並指名是哪台機器、哪個欄位不同。

**為什麼需要**：合成資料集的欄位是向 processor 動態索取的，因此同一版規格在特徵集不同的
分支上會產生不同寬度的 observation。實測 `main` 與 `tooling/device-bench`：

| processor | main | tooling/device-bench |
|---|---|---|
| v1 | 60 | 55 |
| v2 | 74 | 78 |
| v3 | 103 | 94 |
| v5 | 不存在 | 139 |

連 V1 都不一致——V1 檔案本身相同，但它依賴的 core 特徵模組被改過。observation 寬度會
改變網路輸入維度，進而改變 fps。若這種結果被靜默併入對照表，會產生看似合理、實則不可比
的數字，而這張表的用途是**數年後的採購決策**。

通過 gate 後，共用的欄位會寫進對照表開頭的「本表比較的是什麼」段落，讓表格自證比較基礎。

只跑 L1+L2（`--skip l3 l4`）的結果不貢獻 L3/L4 欄位，不會被擋。

## 修改規格時

`spec.py` 的常數是**凍結值**，刻意不從 `configs/*.yaml` 讀取——profile 會隨研究演進
而變動，但量尺一旦浮動，跨時間比較就失去意義。

任何欄位變動都**必須**同步提升 `SPEC_VERSION`。`merge.py` 會拒絕混用不同版本的結果。

---

## 環境需求

除 `pyproject.toml`（`uv.lock`）既有套件外**無新增依賴**。`psutil` 若已安裝會提供更準確的
記憶體統計，缺席時自動改用 `ps`（macOS / Linux 皆預裝）；GPU 統計需要 `nvidia-smi`，
缺席時該欄位留空而不中斷量測。

**不需要資料庫連線。** `DataLoader` 的 `create_engine()` 是惰性呼叫，只有在找不到 npy
時才會走 SQL；合成資料集必定存在，所以新機器不必設定 `.env` 的 PostgreSQL 連線參數。
配合「零 SCP」，一台全新機器要跑出數字只需要：clone → `uv sync` → `run_all.py`。
