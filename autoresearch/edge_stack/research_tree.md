# edge_stack — Research Tree

```
edge_stack（變厚槓桿二：三口井疊加）
└── D1 well-independence gate 0（spec 1434a43，P-ES-1..4 凍結）
    ├── 重建對帳：W1/W2/W3 全 PASS（誤差 ≤0.07%；無井剔出）        [es_d1_read.md §1]
    ├── 結構性發現：W3 tape 窗 2018-2021 與 W1/W2 2024+ 零重疊
    │   → 三井交集 0 天；含 W3 的相關/左尾/疊加主讀數不可量測      [es_d1_read.md §0]
    ├── 讀數（僅 W1×W2 可量測，485 天）：
    │   ├── 相關：Pearson −0.024 / Spearman −0.101（去相關真實）
    │   ├── 左尾 q10 共現：2.42× 獨立 null、超 shift-null p95（<L-PD01 3–5×）
    │   ├── equal-risk 疊加：0.241 < max 單井 0.298（ratio 0.81）→ P-ES-3 否證
    │   └── 頻率：stack（W1+W2）17.6 次/週 ≥ 2–3 達標（歸因在 W1 廣度，非 W2）
    └── 裁決模板留空（2026-08-31）→ 路線 B 先行（零 frozen 讀取）；路線 A 草案 ⛔待裁決（spec §7）
        └── D2 第四口井 W4=cross_asset_equity equity sleeve（spec §6 addendum 8d571f5，P-ES-5..8 凍結）
            ├── 重建對帳：7/7 PASS（cae_004 L=250 全列，誤差 ≤0.03%）              [es_d2_read.md §1]
            ├── 結構性發現：**W4 與 W2 非獨立井**——W2 book 含 25 檔美股同 TSMOM 載體
            │   （相關 +0.23/+0.30 + 左尾 2.94× 超 p95 雙證據）→ 井計數須按載體資產去重 [§0]
            ├── W4×W1 −0.09 / 左尾 0.78×（crypto vs equity 動量真去相關）✓
            ├── 三井疊加（W1+W2+W4，475 天）：0.622 > stack2 0.241 但 < W4 單井 0.932
            │   → P-ES-7 二度否證；N_eff 2.76；W4 帶 selection caveat（非 held-out）
            ├── 頻率：W4 0.43 單/週；stack 18.0/週 達標不變（仍 W1 承擔）
            └── 裁決：**equal-risk 等權疊加軸於現有井收口**（D1+D2 兩輪同構：等權稀釋強井，
                去相關不足補償）；剩餘資訊瓶頸全集中 W3 2024+ 窗 = 路線 A（⛔待裁決）
```
