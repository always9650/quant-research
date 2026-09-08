# Closure — well_clock1（兩時鐘井：1-min 反應速度 × oracle-conditional 稀有事件 × 事件驅動時鐘）

> **Status: CLOSED — 全 null，1-min 於 W1 方向層收口（2026-09-08）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 3908bbb（用戶六點裁決 2026-09-07）。
> 把「決策 = 觀測 = 執行同一 1-min 時鐘」拆成三個時鐘各自量測：P1 相位掃描平坦、P2 事件不可辨識（Q_A 過 Go 為 onset 選擇機械效應）、P3 事件時鐘 ≤ 更新過程 null（epoch 單位反破壞 W1）。

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | 對齊 / funding / v5 PIT 全 PASS；**偏差記錄**：固定 θ 校準 valid 間距偏 1.5–3.5× → 改 trailing-90d PIT × 全域 k（8/9 格在 ±25 %）；H24 q0.90 valid onsets 150/58/60、H168 ≤ 23（未讀） |
| P1 | nokeep Δ(±60) +0.09 / −0.06 在 CI95 內、不單調、曲線極差 0.26 < shuffled-sign p95 0.56–0.68；φ=+5 −0.17 孤立（鄰點在 CI 內）；full 於 φ ≤ −120 轉差 = keep 錯位 artifact；純執行延遲翻倉 8,528 段 δ 1→240 min Δ 全在 ±1 bps、斜率 −0.006 bps/h |
| P2 | Q_B 去 vol + vol-matched main +0.0029（< +0.01）、lead ≥ 15 0/18、全欄深負；P3_plant +0.24～+0.55；Q_C pooled MI ≈ 0、pooled \|IC\| ≤ 0.08；**Q_A 4/4 過 Go（AUC 0.81）但單邊低門檻 pseudo-onset 同 AUC 0.65–0.79、lead 60 歸零、onset 前路徑逆向且隨門檻單調 = run 首根定義洩漏**；U9 4h S0 副讀數全 null |
| P3 | epoch 變體 Δ −0.9～−1.4（事件時間 lookback 打散 168h 結構）；wall 變體 T1 +0.26 < T4 p95 +0.48、鄰域 ×0.5 / ×2 ≈ 0、T3 −0.04、T2 −0.36；T4 mean +0.29 = 換倉相位運氣（T0 六相位極差 0.315）；P3b 全負 |

## 預測對照（凍結 P-1～P-6）
| 預測 | 結果 |
|---|---|
| P-1 相位曲線平坦、翻倉斜率 ≤ 2 bps/h | **成立**（−0.006 bps/h） |
| P-2 Q_A ≤ null | **字面反預測、機制性**：Q_A > null 但由 onset 選擇效應產生（pseudo-onset 對照同構、lead 衰減、逆向 dip）；非可交易資訊 |
| P-3 Q_B 全欄 > null、去 vol ≤ +0.01、lead ≥ 15 全 null、植入可解 | 去 vol / lead / 植入**成立**；「全欄 > null」不成立（對照已 vol-matched，全欄反而過擬合） |
| P-4 事件時鐘 ≤ T4、P3b ≤ +0.01 | **成立** |
| P-5 pooled 與 onset IC 同噪音級 | pooled 成立；onset-only IC 0.4 = 洩漏 artifact 非訊號 |
| P-6 出水 | **否** |

## P4 兩時鐘裁決表（落點 = 第一列）
P1 平坦 ∧ Q_B ≤ null ∧ P3 ≤ null → **1-min 於方向層收口（L-WC1-01）**：快時鐘合法角色 = 執行（R-L201，且本井證明 1 分鐘與 4 小時成交無差）+ 日曆棄權 shadow + 風控；1-min 訓練母體的問題不是「噪點稀釋」而是「無訊號」；前進 = well_gen12 新 observation 模態 gate（spec 88abcf8）。

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**時鐘軸**（分鐘級相位 / 執行延遲 / 事件驅動決策時鐘 × W1；onset-conditional 稀有事件可辨識性 × 1-min OHLC）。
- Lesson：**L-WC1-01**（見 baseline §C）。方法學：onset-conditional MI / IC 必配單邊低門檻 pseudo-onset + lead 衰減 + onset 前有號路徑三檢查；事件時鐘校準須 PIT trailing（固定 θ 跨 regime 失效）；取代型時鐘臂的 null 必含換倉相位 jitter（T4）。

## Open threads
- 「機會稀少」命題的最後形式：1-min 觀測在**已知**事件起點時讀得到方向（dip 反轉），在**不知道**時讀不到起點——這正是分層 semi-MDP 需要的「慢層告知事件」；但慢層（W1 4h）並不產生 onset 訊號，兩層之間沒有可傳遞的資訊。新模態若能給出 onset（強平串聯 C5 / DVOL C1 是最貼近的候選），P2 的 Q_A 讀法可直接重用。
- 換倉相位對 W1 的 ±0.3 Sharpe 運氣帶（小時級）是 live 監測應記錄的自由度，不是可最佳化的參數（P1 已證分鐘級平坦、L-WG11-01 鄰域規則）。

## 工具 / 資料
`tools/well_gen/wc1_{common,p0_audit,p1_phase,p2_oracle,p2_supp,p2_supp2,p3_clock}.py`（import wf1_run / wg7–wg10 common；零模型 + HGB 讀出；flag-gated 不進訓練管線）；輸出 `reports/wc1_p{0,1,2,3}_*.md/.tsv`、`wc1_p2_supp{,2}.md`。1-min U9 來源 `Datas/{SYM}_1min_OHLCV.npy`（只用 ≤ 2024-12-10）。
