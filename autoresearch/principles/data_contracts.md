# 資料契約

> 細節：`databackground.md`（各 config 的 kline 數、epoch 計算）、`_common.md` §7.1（walk-forward）。

## 1. dev / frozen 邊界（零 frozen 讀取）

| universe | dev | frozen（test） | 狀態 |
|---|---|---|---|
| BTCUSDT 1min / 15min | < 2022-01-01 | ≥ 2022-01-01 | 凍結不碰 |
| 台股日／分 | 2019-01-29 .. 2024-12-10 | ≥ 2024-12-11 | **前四個 TW campaign 已讀過**（L-TWX09）；「有收益」只在 forward 面確認 |
| crypto_universal 4h U9 | dev | OOS 已耗用 | 冠軍凍結 |
| cross_asset_alloc | dev | test ≥ 2024-01 已耗用 | frozen-GO |

任何讀到 frozen 面的程式路徑必須 flag-gated 預設關；report 明示「frozen 未讀」。

## 2. Fold 定義

- BTC walk-forward F1–F4：`autoresearch/btcusdt_1min_mcts_oracle/wf_folds.json`（F1 valid 2020-01..07 含 2020-03 崩盤 …）；
  15min 版 `wf_folds_15min.json`。DataLoader 語義：`train_full = Date < train_end_date`、`train = train_full[:N×rate]`、`valid = 尾段`
- 台股：四折 TEST 面為主讀數面；inner-val 只做 early-stop / 校準 / θ 反推；名字層 hold-out = 固定 20% 名字、四折同組
- 跨 Δ（bar 尺度）比較必以 wall-clock 對齊（L-S5-01）

## 3. 時間與價軌（台股）

- `tw_min.klines.ts` 為台北 wall clock 貼 UTC 標籤：一律 `ts::time`，禁 bar 序號、禁時區轉換
- 前收與漲跌停一律 `Datas/tw_min_close_panel.pkl`（L-OP07）；同軌相除（L-TSM12）
- 分鐘級量只在 volume>0 bar 上定義（2025 前無成交分鐘未回補）

## 4. 快取正本與 MANIFEST（2026-09-21 起）

```
research-datas 分享（NAS PCIeSSD/ResearchDatas）= Datas/ 的唯一真相
  Datas/<artifact>            processor 輸出（.npy / .pkl / .parquet / .npz）
  Datas/MANIFEST.yaml         每個 artifact：producer、config_hash、processor_version、sha256、rows、cols、built_at、built_on
本機 $HOME/.cache/rlhf/Datas  真目錄鏡像（含 MANIFEST.yaml）；熱迴圈只讀本機
research-runs 分享（disk2TBHDD/ResearchRuns）= runs/ saved_models/ logs/ 的落點（每機一個子目錄）
```

規則：
- `data_manifest_hash` = `sha256("<path>|<內容身分>" 逐行排序)`。單檔的內容身分就是 sha256；
  **打包檔取「成員身分」**（`sha256("<成員路徑>|<成員 sha256>" 逐行)`），不取打包檔自己的 sha256——
  後者在合併實際執行前不存在，且壓縮位元組會隨函式庫版本漂移，會讓這顆 hash **開跑前算不出來、跨機不可比**。
  打包檔自身的 sha256 記在 `file_sha256`，供取用前做完整性檢查
- `campaign.yaml` 記 `data_manifest_hash`（當時 MANIFEST 的快照）**與逐檔 `data_artifacts`**；執行前以 `data_artifacts` 逐列比對現行 MANIFEST，
  不符**拒跑並留言**（同 device_bench `merge.py` 拒絕不可比量測）。整體 hash 會因無關檔變動而變，不當 gate（§4.3）
- **單一寫入者**：只有資料處理 job 寫 share 的 `Datas/`（先寫暫名再 rename）；其餘一律唯讀
- 小檔多的快取（每檔一 pickle）打包成 parquet / npz 再放 share
- `Datas/` 之外的資料路徑（`configs/`、design 引用）必須存在於 MANIFEST，否則視為未登記

### 4.1 本機鏡像（2026-09-29 起）

share 直讀慢約 **30×**（SMB 約 40 MB/s vs 本機 1287 MB/s），只適合抽查，不適合熱迴圈。
每台機器持有一份鏡像，規則：

- **鏡像只由 `tools/data_manifest/sync_mirror.py` 寫入，jobs 唯讀，且任何一層都不得是 symlink**
  （根目錄與樹內每一層皆然——只擋根目錄時，子目錄指向別處仍會無聲穿透）。
  HH-92／HH-96 實測兩台的 `$HOME/.cache/rlhf/Datas` 都是指向**使用者個人 clone** 的 symlink，
  後果是 MANIFEST 不在鏡像裡（照字面比對 hash 會找不到檔）、agent 讀寫人的工作區（違反單一寫入者），
  host-cuda 甚至拿到**同名不同內容**的 `BTCUSDT_1min_OHLCV.npy`（host-mac-b 版 `27036bba…` 而非**當時**（2026-09-29）的正本
  `4e9d41e7…`）而全程無聲。**這裡記的是當時的狀態，不是現行正本**：此後正本又換了兩次——2026-09-30 HH-108 →
  `f733ebf0…`、2026-10-14 HH-878 → `27036bba…`（使用者裁決）。現行正本一律以 share MANIFEST 為準，換版史見
  [`../data_revisions.yaml`](../data_revisions.yaml)（§4.4）
- **鏡像的 `MANIFEST.yaml` 就是比對基準**：`sync_mirror.py` 每次同步一律把 share 的 MANIFEST 複製進鏡像，
  所以 `campaign.yaml` 的 `data_manifest_hash` 比對讀的是 `$HOME/.cache/rlhf/Datas/MANIFEST.yaml`，
  **不需要掛載 share**
- **鏡像按需長大**：`--only <路徑或 glob>` 只拉該 job 要的 artifact，不預先同步 44 GB
- **job 開跑前跑 gate**：`sync_mirror.py --check --only <該 job 讀的 artifact>`；
  有 missing 或 mismatch 就是非 0 結束碼，**拒跑並留言**

### 4.2 鏡像會過期；開工先 `--ensure`（2026-09-30 起，HH-115）

**share 的 MANIFEST 是唯一真相**（使用者裁決 2026-09-30：以資料為準）。§4.1 有個缺口：
**過期的鏡像自己是自洽的**——舊檔對得上舊 MANIFEST，所以「只驗鏡像」永遠會通過。
HH-108 於 2026-09-30 01:16 換掉 share 正本（`data_manifest_hash` `2eead3de…` → `f507be23…`）後，
兩台鏡像照樣 `--check` exit 0、agent 無聲讀到舊資料；唯一能擋的 `campaign.yaml` `data_manifest_hash`
90 份全是 `null`，實際上沒有東西擋。

- **開工的標準動作是 `uv run python tools/data_manifest/sync_mirror.py --ensure`**（不是 `--check`）：
  核心集合與 share 不一致或已過期就補齊、再覆驗；相符則一個字都不寫。
  host-mac-a 實測相符時 0.42 s（sha 快取命中）／2.3 s（快取冷）
- **核心集合放 `tools/data_manifest/core_set.txt`**（一行一個精確檔名）。現況＝BTCUSDT 1min 研究最小集
  （`BTCUSDT_1min_v5.{npy,txt}`、`BTCUSDT_1min_OHLCV.{npy,txt}`，依 share MANIFEST 的 `size_bytes`
  合計 **4,924,909,080 B／4.92 GB**）。研究主線換資料時才改；改完在 PR 寫明新的總位元組數——
  每台機器每次開工都要為它付一次 sha256
- **`--ensure` 保證的是「離開時鏡像裡每一個檔都對得上鏡像裡那份 MANIFEST」**，所以核心集合的語意是
  「**至少**要有哪些檔」，不是「只檢查哪些檔」：同步的集合是「核心集合 ∪ 鏡像現有但已對不上新
  MANIFEST 的檔」。只補核心集合卻把新 MANIFEST 整份寫進鏡像，等於發一張兌現不了的保證——
  集合外的舊檔會被 `--check` 判成 exit 3（檔壞了）而不是 exit 4（過期），且 `--ensure` 修不掉
- **`--check` 讀得到 share 就多比一次 hash**：不同 → **exit 4（過期）**。
  讀不到 share 照舊只驗鏡像，但報表與 stderr 會**明講「未能與 share 比對」**，不假裝通過
- **glob 只選正本**：含萬用字元的 `--only` 會排除衝突敗方（`superseded_by` 有值）、未解衝突的各版
  （`conflict: true` 且無人指它為勝方）、`.pre-*`／`.to<日期>` 這類舊切片，以及 §4.4 歸檔的 `.rev-<sha8>` 舊版。
  **精確檔名不受影響**——`crypto_universal` 要讀 `…to20260611.npy` 仍可直接指名
- **同一台機器多個 agent 同時開工**：`--ensure` 整段握獨佔 `flock`，後到的等前一個做完，
  不會兩邊各下載一次 4.66 GB

### 4.3 研究用資料逐檔釘選（2026-10-14 起，HH-923）

**整體 `data_manifest_hash` 不能用來判斷兩個研究是否讀了同一份資料。** 它涵蓋 MANIFEST 全部 4,000 多個條目，
任何無關檔案變動都會讓它變：HH-878 重寫 4 個打包檔、拿掉 6 個舊切片條目，hash 由 `f507be23…` 變成 `17ea9337…`，
而 `BTCUSDT_1min_v5.npy` 一個位元組都沒動；反過來，同名檔換內容時，只看整體 hash 也看不出換的是哪一個。
截至 2026-10-14，campaign 的 `data_manifest_hash` 幾乎全是 `null`，同名的 `BTCUSDT_1min_OHLCV.npy`
在三個月內出現過三種內容（§4.4），讀過它的 campaign 沒有一個記得自己讀的是哪一版。

- **比較基準是逐檔的 `data_artifacts`**：campaign 與每筆 confirmatory T0 紀錄列出讀到的每個 artifact
  （MANIFEST 的 `path` ＋ 該版 `sha256`），格式見 `../schemas/campaign.schema.yaml`、`../schemas/t0_record.schema.yaml`
  - 打包檔讀成員：列**成員**的路徑與 sha（`universal/BTCUSDT_4hour.npy`），不列打包檔；
    整包讀才列打包檔，sha 取 MANIFEST 的 `sha256`（成員身分），`file_sha256` 選填
  - 重建產物（不在 MANIFEST 的 pkl、cache npz）：列產物本身的 sha ＋ `rebuilt_from`（來源 artifact 或 code）
  - `data_artifacts_hash` = 只對這張清單套 §4 的公式（`sha256("<path>|<sha256>" 逐行排序)`），
    與 forward_freeze 快照的 `data_manifest_hash` 同一算法；**清單不含整包讀的打包檔時**兩者可互相比對
    （整包讀時這裡取 MANIFEST 的成員身分 sha、快照取檔案位元組 sha，輸入不同，hash 不可直接比）
- **整體 `data_manifest_hash` 仍記**（當時 MANIFEST 的快照，供追查），但不再當開跑 gate：
  **gate 是 `data_artifacts` 的每一列都等於現行 MANIFEST 同 path 的 sha**，再加上 §4.1 的 `sync_mirror.py --check --only <這些 path>`
- **gate 不符 → 拒跑並留言**，先查 `../data_revisions.yaml` 是哪一次換版：
  要延續舊讀數就照該條 `old_retrieval` 取回舊版（不改 pin）；要改用新版就是**新的一次比較**，
  pin 改成新 sha、在 design／T0 寫明「與舊讀數的資料不同」，不得把兩版的讀數放在同一張表當成同一份資料
- **兩個研究讀的是同一份資料 ⇔ 共同 path 的 sha 全部相同**。path 相同、sha 不同＝不同資料，報告必須明講
- **舊 campaign 不回填猜測值**：沒有逐檔紀錄的一律寫「未記錄」；只能用證據回填
  （log 印出的 sha、cache 內的 `src_sha256`、forward_freeze 快照、`modules/input_pin.py` 的 pin），並在旁註明出處
- forward_freeze 快照（`data/forward_freeze/<model>/snapshot.json`）的 `files[].sha256` 已滿足本節；
  但它對打包檔取**檔案位元組** sha（d1_w2_tilt 的 `universal.npz` 是 `b514ab01…`），與 §4 的成員身分不同——
  打包檔重寫（§4.4 `repack`）後從現行 share 重建快照會得到不同的 hash，即使成員一個都沒變

### 4.4 正本換版：同名檔案換內容（2026-10-14 起，HH-923）

MANIFEST 裡同一個 path 的 sha 改變＝**換版**。換版只能由使用者裁決（agent 不自行換正本），
且在執行換版的同一張 issue 內完成以下三件事，缺一不得標完成：

1. **在 `autoresearch/data_revisions.yaml` 追加一條紀錄**：`path`、舊 sha → 新 sha、日期、裁決者、原因、issue、
   舊版取回方式、已知讀過舊版的 campaign（讀不出版本寫「未記錄」）。只追加、不改舊條目
2. **舊版必須可取回，且是耐久的**：以下三選一，記在該條 `old_retrieval`
   - share 上的後綴檔（例：`BTCUSDT_1min_OHLCV.host-mac-a.npy`），**仍登記在 MANIFEST**（`sync_mirror` 才拉得到、才驗得了）。
     新歸檔一律命名 `<stem>.rev-<舊 sha 前 8 碼>.<ext>`（例：`BTCUSDT_1min_OHLCV.rev-f733ebf0.npy`）、經 `_incoming/<host>/` 登記：
     glob 不會撈到它（§4.2），而它的 sha 在 staging，下一次 apply 的 §4.5 檢查就會放行
   - DVC（`dvc add` 推到 `.dvc/config` 的 garage remote，`.dvc` 檔入庫並寫出路徑）
   - forward_freeze 快照（已帶扁平副本與 sha）

   只存在某台機器的 `~/jobs/` 或鏡像裡的副本是**暫存**（`durable: false`），不算可取回：
   鏡像下一次 `--ensure` 就會被覆寫。換版 issue 要嘛當場歸檔，要嘛另開工作歸檔並寫在 `[結果]`
3. **CHANGELOG 記一行**（哪個 path、舊→新 sha 前 8 碼、`data_revisions.yaml` 條目 id）

不算換版、但同樣追加紀錄的兩種情形：
- **`repack`**：打包檔重寫、成員路徑與 sha 不變（內容身分不變，只有 `file_sha256` 變）。讀成員的研究不受影響；
  以檔案位元組 sha 釘選的（forward_freeze 快照）會受影響
- **`delist`**：條目自 MANIFEST 拿掉、檔案仍在 share。釘選到它的研究 gate 會失敗；照紀錄裡的 sha 驗檔後讀取

### 4.5 `reconcile.py --apply` 前的正本覆蓋檢查（2026-10-14 起，HH-923）

HH-878 的 apply 用 `_incoming/` 重建 MANIFEST，**apply 前 MANIFEST 記的正本 `f733ebf0…` 不在任何
`_incoming/<host>/` 裡**，被 host-mac-b／host-cuda 版直接覆蓋，dry-run 沒有任何提示；share 上就此沒有這個版本。

- **apply 前必核**：對每個 apply 會改變 sha 的 path，現行 MANIFEST 的 sha 是否出現在某個 `_incoming/<host>/` 的版本裡。
  不在 → dry-run 報告必須明寫「**會覆蓋一個不在任何 staging 的正本**」並列出 path 與 sha，
  且未先依 §4.4 第 2 條歸檔舊版前不得 apply
- **工具已內建（2026-10-14 起，HH-925）**：`reconcile.py` 的 dry-run 與 `--apply` 都會做這個核對；
  有不在 staging 的正本會被覆蓋時回 **exit 4、不寫入**，報告頂端列出 path 與新舊 sha。歸檔後以
  `--allow-overwrite-unstaged <path>` 逐檔放行。報告另列 `swap`／`repack`／`delist` 清單，照抄進 §4.4 的紀錄。
  用法與判準見 `tools/data_manifest/README.md`
- apply 若造成換版，同一張 issue 內做完 §4.4 的三件事

## 5. 1MIN 的開發規範

開發、單元測試、smoke 一律 `kline_freq ≥ 1HOUR`；`1MIN` 只在正式訓練且明確需要時用（SQL 載入極慢）。
