# Stage 0 — 基準重測（BTC1M-EXE-007）

平台 `1.5.0 (5c00c80)`；`data_manifest_hash`
`f507be23a3063df787f76ff88f3f415fc641d099fc8a803090631790dc9188bc`；
執行 2026-09-30，host-mac-a。無任何模型重訓。

## 錨點對照

| 錨點 | 原值（parent closure） | 重測值 | Δ | 可能原因 |
|---|---|---|---|---|
| `chain_med` f0 | +14.369 | +14.369 | **0** | — |
| `chain_med` f1 | +3.805 | +3.805 | **0** | — |
| `chain_med` f2 | +6.668 | +6.668 | **0** | — |
| `chain_med` f3 | +9.980 | +9.980 | **0** | — |
| `chain_med` med₄ | +8.324 | +8.324 | **0** | — |
| `chain_mean` med₄ | +5.385 | +5.385 | **0** | — |
| `n_clu`（0b） | [2401, 7024, 117, 298] | [2401, 7024, 117, 298] | **0** | — |
| `net_clu@mk2`（0b） | ["+7.48","−1.79","+17.40","+5.57"] | 同 | **0** | — |
| G1 / G2 / decision | True / True / R-CT01 | 同 | **0** | — |

`results_e3.tsv` 與 `results_e3_m1m4.tsv` 重跑後與 committed 版
**byte-identical**（sha256 實測，非僅數值相等）。

**全部 15 個錨點（0a 七列 + 0b 八列）都寫在 `results_stage0.tsv`**，含
`frozen_byte_identical` 那一列，對照表因此自足、可被後人逐列重驗。
（首輪 CR-M6／RR-L2：先前該檔只有 0b 的八列，0a 的六個錨點與 byte-identical
結論只活在散文裡，審查者手上沒有 tape 就無從確認。）重跑方式：

```bash
uv run python autoresearch/btcusdt_1min_fbtime/tools/fbtime_probe.py --stage stage0a
uv run python autoresearch/btcusdt_1min_fbtime/tools/fbtime_probe.py --stage stage0b
```

`stage0a` 會呼叫 parent 的 frozen `gbdt_calibtape_probe.stage_read`，而該函式
**會寫回 parent 自己的 campaign 目錄**。因此 stage0a 在呼叫前先對兩個 frozen
檔取 sha256、結束後**無論相同與否一律從備份還原**，再把「是否 byte-identical」
當成一個讀數寫進 TSV —— Stage 0 不可以是那個弄髒自己基準線的東西。

**0a 的六個錨點讀的是重跑產物，不是還原後的 committed 檔。** `results_e3.tsv`
在還原**之前**就已讀進 DataFrame，`chain_med` / `chain_mean` 由該份計算。這一點
必須是這樣才有意義：若改在還原之後讀，那六列比的會是「committed 檔 vs closure
硬編 literal」，無論重跑漂移多遠都恆為 Δ=0，與同表的 `frozen_byte_identical`
自相矛盾（第二輪 CR-M1／RR-L3）。本表的 `retest` 欄因此是真正的重測值。

> 本檔的 `results_stage0.tsv` 產於上述修正**之前**的程式路徑，本輪**不為此重跑
> 任何讀數**（tape 未再消費一次）。兩者輸出可證相同：`frozen_byte_identical =
> True` ⇒ 重跑產物與 committed 檔 byte-identical ⇒ 讀哪一份都是同一組數。
> 已實測驗證這條蘊含鏈：把 `ct.stage_read` 換成 (a) no-op，修正後的
> `stage_stage0a` 重生本檔 **byte-identical**；(b) 注入人為漂移（`chain_med`
> 全折 +1.0），六列 `delta` 同步變為 **+1.000**——修正前這六列在同一情境下
> 仍會印 +0.000。差別因此只在**將來**：重跑一旦漂移，錨點會自己失敗，
> 不再只由 `frozen_byte_identical` 單獨承擔訊號。

## 兩個層次為什麼都要跑

- **Stage 0a** = `gbdt_calibtape_probe.py --stage read` 逐字重跑。它消費
  committed 的 `results_e3_events.tsv` + aggTrades tape，**完全不讀 npy**。
  單跑 0a 會讓「資料已有更動」這一軸根本沒被測到，Δ=0 會是假保證。
- **Stage 0b** = T1 錨點對**現行** `Datas/BTCUSDT_1min_v3.npy` + committed
  npz 重導出。這才是資料漂移的真正探針。frozen `build_e3_events` 內是
  `assert`，不一致會 crash 而非留下讀數，故 0b 以**報告代替 assert**
  （使用者裁決：「不因不一致而停——位移本身就是讀數」）。

## Δ 全為 0 的原因（不是運氣）

E3 鏈的三個輸入全部未被 HH-108 觸碰：

| 輸入 | 路徑 | HH-108 是否改動 |
|---|---|---|
| 價格陣列 | `Datas/BTCUSDT_1min_v3.npy`（`gbdt_3class_probe.NPY`） | **否**（HH-108 重產的是 `BTCUSDT_1min_v5.npy`） |
| 模型輸出 | `autoresearch/btcusdt_1min_gbdt_topq/preds/v3_C00_h60_f{0..3}.npz` | 否（committed） |
| tape | `Datas/l2/aggTrades/*.zip` × 264 | 否 |

三者 sha256 皆對 share 正本 `MANIFEST.yaml` 相符（`sync_mirror.py --check`
264/264 相符、0 missing、0 mismatch）。因此本鏈對 v5 重建為**零暴露**，
Δ=0 是可預期的結構性結果，**不能**被讀成「儀器對任意資料更動都穩健」。

## 已知雜訊（不影響判定）

`stage_metrics2` 收尾印出的 `P1r2 maker-chain: valid folds 0/4 … FAIL` 與
`P2 … nan` 是 frozen 程式碼寫死篩 `set == "E1"`，而 E3 事件的 `set` 欄是
`"E3"`，故該行恆為空集合。**這是 parent 既有的顯示瑕疵，不是失敗**；真正
的判定在 `gbdt_calibtape_probe.stage_read` 自己算的 G1/G2 區塊。本 campaign
不修 frozen 檔（會破壞 Stage 0 的 byte-identical 性質），如需修正另開 PR。

## 資料取得

264 個 aggTrades 日檔**全部已在 share 正本**（`/mnt/research-datas`），
總量 2.24 GiB，經 `sync_mirror.py --only`（264 筆精確檔名）同步到本機鏡像、
再以 `--check --only` 同一批 gate 通過。**未向 Binance 下載任何檔案**，
原卡的 L-MG01 DNS 繞道與「先量下載量再下載」風險項因此不成立。
