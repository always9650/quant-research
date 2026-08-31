# well_gen1 — Research Tree

```
well_gen1（北極星新井生成第一輪；_common.md §★ 協定；spec 9bac7a3，P-WG-1..4 凍結）
├── 登記表：5 格（C1 棄權-meta / C2 關係 / C3 多尺度 / C4 vol-label / C5 path-sig）
│   本輪執行 C1-C3；C4/C5 登記延後
├── 紀律：全讀數 dev < 2024-12-11、零 frozen 接觸；null ≥20 offsets 實跑
├── C3 ms-agree（固定h→多尺度一致）：**PASS 最強**
│   Sharpe 0.849→1.189（>null p95 0.867）、ann +78→+93%、曝險 65%、
│   per-exposure 1.323 亦升（非純曝險縮減）                        [wg1_read.md §1]
├── C1 meta-abstain-W1（平均IC→條件棄權）：**PASS**
│   pooled ΔSharpe +0.139 > null +0.057、3/4 折；S1 歸因：載體=短期過熱迴避
│   （trend_r6 −0.45）非 vol-regime → 與 W1 overlay 不重複；壞年保險結構    [§2]
├── C2 lead-lag（單標的→關係）：**PASS（統計層）**
│   6/7 特徵 |IC|≈3×null、符號 8/8；S2 控制：own-lag partial 後 −0.030>null
│   0.017 存活（非自身反轉代理）；⚠經濟化未測（IC 0.04@24h 成本刀鋒）      [§3]
├── 預測：P-WG-1/2 否證（有利向）、P-WG-3 成立且強於預測、P-WG-4 成立（3/3）
├── 誠實邊界：全 dev 零 OOS；W1 OOS 已消費→改良變體只剩 live-forward 驗證路徑；
│   三格皆 crypto-touching（L-ES-02 同帶）=W1 載體增強多於完全獨立新井
└── ⛔ 待裁決：(a) well_gen2 升格輪（C3+C1 疊 W1 完整載體＋C2 經濟化）
             (b) 真獨立新井輪（C4/C5/非 crypto 資產類別）  (c) 並行
```
