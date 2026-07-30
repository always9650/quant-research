# Report — btcusdt_1min_ppo_actionadv Phase 0（PPO action-advantage readiness）

> 日期：2026-07-30。design FROZEN（c32b55c；兩處 freeze 後修正均於 design §2/§5.3/§6 揭露：成本表反轉格算術修正 4c→2c、G0 規格修正、G0b RSI 尺度換算）。
> 資料：`BTCUSDT_1min_v5.npy` DEV 2017-08～2021-12（dev rows 2,290,888；決策格點 38,121）。**全部讀數皆為 DEV-heldout，非 OOS、非可交易宣稱**；2022-01-01～2025-05-02 frozen test 零接觸。
> 工具：`tools/feature_diagnostics/actionadv_probe.py`（smoke ALL PASS → --audit → --probe）。

## 0. 問題與方法（摘要）

以 PPO 同語義檢驗既有 v5 特徵是否含（a）成本後方向 action advantage（H-D）、（b）方向之上 inventory+幅度/regime state 對換倉/abstain 的增量（H-S）。action = target position `{-1,0,+1}`；target = 兩分支同於 `t+H` 強平的 `A_H(a;p) = (a−p)·r_H·1e4 − c·(|a−p|+|a|−|p|)`；H=60 gate、H=240（time-stop π0）僅報告。inventory 由 seeded 隨機倉位漫步產生（p⊥市場，四欄 assert）。HGB 3 value heads（`g3.HGB_KW` 逐字、5-seed ensemble）＋ `LCB = margin − 1.0·σ` ＋ trailing 720-event rolling 分位容量（q∈{0.01,0.05,0.20}，inner-val 選點、heldout 單讀）。null：20-offset 特徵 circular shift（FAST_KW 重訓）＋ 200-draw vol-matched。

## 1. Zero-fit target audit（G0：PASS，進入 probe）

| 項目 | 讀數 |
|---|---|
| G0a 容量天花板 | oracle maker2 advantage>0 的 event 比例 **0.653**（門檻 0.05）→ PASS |
| G0b 最小可辨識性 | 規則 `a=−sign(RSI_20−0.5)` gross mean **+1.290 bps** > shift null p95 0.848（null mean 0.042）→ PASS |
| oracle 上界（僅校正用） | h60 maker2 mean 53.4 bps、top-5% mean 405.6；h240 mean 107.8 |
| G0b 成本面 | 同規則 maker2 mean **−0.049 bps**——無條件執行清不了成本；一切希望繫於容量選點 |
| (p,a) 母體圖像 | 空倉開倉均值皆負（0→±1：−1.12/−2.88 maker2）；平空為正（−1→0：+1.62）＝牛市 dev 的 drift+成本拖累 |

實作註記：首次 audit 因 RSI 尺度誤套（v5 存 RSI/100，中線 50 誤用未除百）使規則退化恆 +1、G0b 誤 FAIL；修正（RSI_MID=0.5、smoke 尺度 assert）後重讀如上，該次錯誤讀數作廢（design §6 揭露）。

## 2. DEV-heldout 主結果（H=60、maker2、HGB；每折 q 由 inner-val 選出，無 fallback）

| arm | f0 mean/med | f1 mean/med | f2 mean/med | f3 mean/med | pooled mean/med (n) |
|---|---|---|---|---|---|
| inv | +20.14/+6.71 | −41.08/−8.82 | +16.45/+5.05 | +20.32/−3.11 | **+3.10/+1.39** (394) |
| D | +2.51/+0.94 | −12.73/+5.00 | −1.02/−0.14 | +12.39/+12.53 | **−0.22/+1.10** (676) |
| S | −1.51/−3.22 | −24.08/−3.31 | +9.18/+5.80 | +4.14/−2.19 | +1.05/−0.74 (859) |
| D+S | +8.29/+1.66 | −24.45/−3.19 | +14.60/+6.57 | −5.60/−12.57 | **−0.69/+0.54** (518) |

- 每折 event-level Q1 全面深負（−23～−87 bps）：肥左尾與 tailmgmt/gbdt saga 一致。
- Ridge baseline 更差（D 四折 mean −11.5/−30.2/+0.9/−4.1）；非線性未被線性替代。
- H=240 續行臂符號混沌（D：−6.5/+34.5/−10.0/+17.3；DS：+33.7/−16.9/+50.2/−20.6），無穩定續行 edge。

### Null 對照（G5）

| fold | D real vs shift-null p95 | DS real vs shift-null p95 | D real vs vol-null p95 |
|---|---|---|---|
| 0 | 2.51 < 15.54 | 8.29 < 9.60 | 2.51 < 7.67 |
| 1 | −12.73 <（null p95 −1.70） | −24.45 <（−2.35） | −12.73 < 12.50 |
| 2 | −1.02 < 5.27 | 14.60 > 11.26 | −1.02 < 2.57 |
| 3 | 12.39 < 22.12 | −5.60 < 14.09 | 12.39 < 15.62 |

D 四折全數落於 shift null p95 內；DS 僅 fold2 一折越線（1/4，不足以動搖任何 gate）。

### G2 完整揭露

- coverage 貼合所選 q（0.048–0.086 @q=0.05；0.20–0.25 @q=0.20）；僅 S-f2（0.086）與 DS-f3（0.084）輕微超出 q+50% 帶（LCB 過濾＋rolling 分位在分數漂移段的機械效應），如實標記。
- 執行 action 分布無單邊塌縮（各折 −1/0/+1 混合；見 results_actionadv.tsv `n_a_*`）；turnover=1（執行即換倉，定義使然）。
- abstain 段 best-switch gross mean ≈ −4.7～+2.5 bps（多為小負）：容量規則未把正 EV 段藏進 hold。

## 3. Gate 判定（凍結 §6）

| Gate | 內容 | D | D+S | 判定 |
|---|---|---|---|---|
| G1a | pooled med>0 且 mean>0（n≥200） | med +1.10 ✓ / mean −0.22 ✗ | med +0.54 ✓ / mean −0.69 ✗ | **FAIL** |
| G1b | ≥3/4 折 med 與 mean 皆>0 | 2/4（f0,f3） | 2/4（f0,f2） | **FAIL** |
| G1c | 四折 mean 的 Q1 ≥0 | −3.95 | −10.31 | **FAIL** |
| G3（H-D） | D 過 G1、勝 inv、勝 shift null | mean −0.22 < inv +3.10；4/4 折在 null 內 | — | **FAIL** |
| G4（H-S） | D+S pooled 改善>0 且 ≥3/4 折勝 D | — | pooled −0.69 < −0.22；折勝 2/4 | **FAIL** |
| G5 | 增益不得落於 null p95 內 | 4/4 在內 | 3/4 在內 | **NoGo 確認** |

**H-D 不成立；H-S 不成立。**

## 4. 解讀

1. **方向資訊真實但薄到不可部署**：G0b 證明冠軍特徵存在統計上真實的方向對齊（gross +1.29 bps/event、null p95 之上），但同規則 maker2 已為負；HGB＋LCB＋容量選點也無法把它濃縮成成本後穩定為正的換倉集（每折 ~100 events 的 mean 被 ±40–90 bps 的尾部主導）。統計層活、經濟層死——與 L-FF01（tw 1min）/L-AS01 同構，再次背書根因 A（observation 資訊量不足）。
2. **inv-only 不是資訊真空**：`inv_entry_dist_bps` 即「入場以來報酬」，本身是 return 特徵；inv 臂 pooled +3.10 且 3/4 折 mean 越過 vol-null p95，但 G1b 僅 2/4、median 不穩、左尾深，不構成 finding。其真正含義：**D 的市場特徵在 inventory 內嵌報酬之上加不出增量**（D pooled 反而低於 inv）。
3. **state/幅度通道無序列決策殘差**：D+S 相對 D 折勝 2/4、pooled 更差——幅度/regime state 沒有提供 PPO 需要的換倉/abstain 增量，vol 通道「用途=sizing 而非方向」的既有結論在 action-advantage 語義下同樣成立。
4. **H=240 續行臂**確認無較慢時間尺度的救援。
5. Oracle 上界（53 bps）與實得（≈0）的 ~50× 落差重演 MCTS-oracle/exit-oracle 的老圖像：缺口在 observation，不在 policy 容量。

## 5. 限制

- inventory 分布由隨機漫步產生（策略誘導的 p 分布會不同）；但 Phase 0 問的是可學性，非部署分布。
- maker-chain tape 臂未重跑（DEV 段無 aggTrades tape）；maker2 Close 臂為 chain proxy，且比 tape 版寬鬆——寬鬆臂已全滅，收緊只會更死。
- 每折選中 event 數 ~100（q=0.05），fold-mean 標準誤 ~4–9 bps；本案 gate 以四折符號穩定性與 null 帶處理此噪音，結論對噪音方向穩健（所有臂皆未接近通過）。

## 5.5 補充診斷（post-closure，用戶要求）：置信度分層混淆矩陣與平均 bps

`actionadv_confmat.py`（重建同 literal outer 模型，全 heldout 事件、無選點；`results_confmat.tsv`）。要點：

- margin 排序在 p50–p99 帶有效但薄：D 臂 3-class 命中率 0.34 → 0.428（p95–99，基準 0.386）、maker2 +6.80 bps。
- **top 1% 系統性有毒**：D/S/DS 的 p99–100 全深負（maker2 −35.6/−19.2/−21.7）且命中塌回 0.34-0.39——「最高信心=最錯」的 L-FT01 簽名在 DEV 內生存在；q=0.05 容量的經濟失敗即 p95–99 正貢獻被 top1% 深負吃光。
- 混淆矩陣近對稱：top5% pred=+1 時 y=+1 41.5% vs y=−1 40.1%，無一格的不對稱足以清償 2 bps。
- 唯一強正 cell = inv 臂 top1%（+34.0 maker2、hit 0.531、pred −1 命中 68%，n=81）：極端 entry_dist 回歸，支持 §4.2 判讀；未過 gate、不構成宣稱。
- 先驗記錄：若未來重啟任何載體，容量規則需預登記「confidence 上帶截斷（取 p95–99、棄 top1%）」假說；本案不回頭改讀。

## 6. 結論與出口

Phase 0 判定：**NoGo——不開 PPO env campaign**（P-RL-10/P-METHO-01：可學性 gate 未過，不投 RL）。既有 v5 observation 在 PPO 的 action/inventory 語義下，方向與換倉/abstain 兩個假說均無成本後可遷移增量；監督鏈的死因（根因 A）不因改變學習對象（action advantage vs 分類）而改變。

新鮮尾端：v5 特徵止於 2025-05-02（=frozen test 終點）；OHLCV raw 至 2026-06-11 存在 ~13 個月未讀尾端，但需重建 v5 特徵管線。因 Phase 0 NoGo，不觸發尾端重建；本案全部結論止於 DEV readiness。
