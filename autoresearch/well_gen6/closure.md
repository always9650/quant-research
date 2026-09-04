# Closure — well_gen6（真 PIT universe 軸，W1 載體）

> **Status: CLOSED（2026-09-04）**。零訓練、dev ≤ 2024-12-10；封存窗 2024-12-11→2026-06-11 PIT 池經用戶授權一次性讀取並**已消費**。
> 定性：**PIT 軸 = W1 家族的容量與誠實度延伸，不是新井**。

## 終態結論
| Gate | 結果 |
|---|---|
| G1 倖存者 | U9 1.33 vs PIT_top9 0.98：帳面含 ~0.35 Sharpe 倖存者成分，全在 2021；edge 本身真（4/4 折、超 pooled roll null） |
| G2 廣度 | N 20→134 Sharpe 平坦 0.92（sign）/1.06（overlay）、B_eff 3.4–4.3 = 容量延伸非 Sharpe 提升 |
| G3 下市漂移 | 下市前 30 日 short 腿正 ≈ +1.7%/yr（PIT_all），非折序來源 |
| G4 獨立性 | PIT_tail/young corr_U9 0.75–0.78、皆未脫 null → 不成新井 |
| SEALED | 全 PIT 池 ≤ null p95（U9 sign −0.12/overlay +0.36）；PIT_top9 ≈ U9 = 倖存者屬 2021 獲 OOS 佐證；PIT_top40×overlay +0.05 最差、top20/40/80 非單調 |

## 裁決（用戶，2026-09-04）
- **PIT_top40 × overlay：由「觀察清單」降為「記錄件」**（封存窗最差且 N 非單調 = 噪音非容量訊號）。不進 live、不並列 W1v2。
- **W1 live 期望改以 PIT 池讀數為準**（baseline crypto_universal §A 已加下修註記）：U9 帳面下修 ~0.35 Sharpe。
- PIT 作為新井候選關閉；下一口井生成 = 自監督預訓練探針（`autoresearch/ssl_pretrain_probe/`）。

## 飽和軸
- point-in-time universe 廣度（N 20→516）、PIT_tail / PIT_young 子池、下市漂移作為 edge 來源。

## Lesson
- **L-WG6-01**（已入 baseline §C-5）：TSMOM 池宣稱的正確零點是 rolled-sign pooled null（p95 0.45–0.89 dev、0.8–1.9 封存窗 = 多頭 beta 漂移），不是零；universe 廣度買的是容量不是 Sharpe。

## 殘值 / 工具
- `tools/well_gen/wg6_{fetch,run}.py`；語料 `Datas/external/pit_universe/*_4h.parquet`（860 USDT-M 永續含下市，gitignored）→ 供 ssl_pretrain_probe 作自監督語料重用。
- 未量測：封存窗內下市分解（工具沿用 dev 26 檔）；屬記錄件不補跑。
