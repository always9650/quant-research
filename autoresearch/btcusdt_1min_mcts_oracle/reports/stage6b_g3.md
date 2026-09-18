# Stage 6b — G3：PPO+BC 四臂最小集裁決報告

**執行：2026-08-27 20:28 → 08-28 15:39（sequential 佇列 19.2h，~4.8h/臂含
全 ckpt 掃描）｜ spec：[PROMPT_stage6b.md](../PROMPT_stage6b.md) §9（預註冊
addendum f427a68，判準＝S6 spec §4 凍結原文＋絕對 net 重述紀律）｜ 工具
smoke 6/6＋整合檢查（c535d8b）｜ 配方凍結沿 S5（btcusdt_1min_s5.yaml、3M
steps、λ_BC 1.0→0.1@1.5M、F3 seed 42）。dev < 2022-01-01。**

**一句話總結：4/4 臂 econ gate 全敗（0/300 列、fold_win 0/300、best train
段亦全負＝L-S2-04 (c) 四度不成立）；統一機制＝「虧損 ∝ 活躍度」（規則臂
net-flat 相關 +0.93/+0.93/+0.98），相位（退火/弱錨）不是有效座標；通道 A
紙上量尺（r_m4>1）零兌現、通道 B 行為終態＝全量棄權非選擇性否決（engulf
final 0 trades flat 1.000）；demo 特許臂密度 1898 落破產帶（EARLY_STOP
72/75、net −406~−587）＝L-S5-03 密度單調第三度復現。依 spec §9.5 假設層
完備性論證：G3 注入軸關閉，campaign 收口。**

---

## 1. Gate 裁決（[stage6b_g3_results.tsv](stage6b_g3_results.tsv)，300 列）

| 臂（F3 s42） | best valid net | best train net | final valid | ckpt 帶（18 顆主 executor） | gate |
|---|---|---|---|---|---|
| donch_he_n3_c40（通道 A 主載體） | −9.0（flat 0.997） | −4.5 | −36.3 | 全負 −9.0~−230.5 | 0/75 |
| zz_he_n3_c40（通道 A 次載體） | −61.3 | −49.4 | −208.6 | 全負 −41.6~−218 | 0/75 |
| engulf_he_n3_c40（通道 B 唯一弱可分載體） | −5.2（186 tr） | −3.5 | **0.00（0 trades，flat 1.000）** | 多顆 0.0＝零交易 ckpt | 0/75 |
| demo_he_n3_c40（S5 錨對照，特許臂，密度 1898） | −406.0 | −32.7 | −586.6 | −63.8~−483；**EARLY_STOP 72/75** | 0/75 |

- AL 對照 valid +27.9（demo 臂窗 +64~+115）；全臂全 ckpt 無一正讀數，
  capture>1 主判準（絕對 net 重述後＝RL net>0 且>規則 base）無資格起算。
- **L-S2-04 (c)（train 段重放為正）4/4 不成立**——in-sample 都虧，
  「找不到＋成本流血」與 G2 天花板（hit 可定位但標籤不可重建）一致。

## 2. 相位比較（§9.4 預登記讀數；P-6bG3-4 裁定）

| 臂 | 退火段 best/med | 弱錨段 best/med | 字面排序 |
|---|---|---|---|
| donch | −27.8／−77.9 | −9.0／−25.5 | 弱錨較不虧 |
| zz | −41.6／−81.3 | −83.0／−135.1 | 退火較不虧 |
| engulf | 0.0／−17.8 | 0.0／−0.2 | 弱錨較不虧（皆有零交易 ckpt） |
| demo | −63.8／−305.5 | −231.5／−302.9 | 退火 best 較不虧 |

**裁定：字面 2/2 分裂＝相位不是有效座標；有效座標是活躍度**——規則臂
net 與 flat_share 相關 +0.93／+0.93／+0.98：哪一段做得少、哪一段就虧得少。
弱錨段唯一系統性行為變化＝規則臂滑向棄權（donch flat 0.85→0.997）。
**P-6bG3-4 機制主張成立、字面預測不裁**：兩相皆無正行為，「弱錨段不會
產生更好行為」正確，但退火段同樣沒有——不是「BC 段較佳」，是「兩段都
只在選流血速度」。§9.4 升級條款不觸發（弱錨段較不虧的載體是棄權而非
RL 增量）。

## 3. 克隆與教材語意（[agreement](stage6b_g3_agreement.tsv)）

- **demo 臂克隆真實成立**：agreement 0.946–0.992 vs indep 基線 0.347、
  excess +0.60~+0.64、dir_agreement 0.964–0.995（n_dir 2000+）——
  「教得會」四度兌現（P-6bG3-2 ✓），隨即以 −400~−587/day＋破產迴路
  （EARLY_STOP）付學費＝**L-S5-03「教得會＋付不起」在密度 1898 的
  逐字復現，密度單調律（510→觸零/1058→−58/2796→破產）插值成立**。
- **規則臂克隆讀數退化（方法學 caveat）**：教材 flat 0.98+ 使 agreement
  ≈ flat 基線（excess 0.0，抽樣窗 n_dir=0；zz 例外 excess +0.043、
  60 根方向 bar dir_agreement 1.0）——**agreement 儀器對稀方向教材無鑑
  別力**，規則臂「克隆率≥90%」形式成立但無資訊量；P-6bG3-2 於規則臂
  記「不可判」。

## 4. 通道歸因（§9.2 gate 全負 → 報告層描述）

- **通道 A（提前）**：零兌現對象——donch/zz 全 ckpt net<0 且 train 亦負，
  無任何正增量可分解到進場提前；離線量尺 r_m4 1.06–1.38 是教材路徑自身
  的性質，未轉移到 policy 行為（oracle-實得落差家族 L-XO01/L-AA01 再現）。
  trade-level 進場延遲分佈未跑（gate 全負，§9.2 簡化條款）。
- **通道 B（否決）**：engulf 臂終態＝**全量棄權**（final 0 trades）——
  RL 沒有學「否決哪些」，學會「全部不做」；Part C 弱可分（0.593）零變現
  （P-6bG3-5 ✓ 超額兌現）。S6 G2' 桌面對否決通道的悲觀預期（「否決掉絕
  大多數觸發才翻正≈退化 always-flat」）在行為層逐字兌現。
- active-0 教材（85% 教材質量）的行為效果＝把「棄權」教得更快更徹底——
  積極教 0 成功了，但成功的內容是教會 policy 這個遊戲不值得玩。

## 5. P-6bG3 裁定彙總

| 預測 | 裁定 |
|---|---|
| P-6bG3-1（4/4 gate 不過；demo 破產帶） | **兌現**：0/300；demo EARLY_STOP 72/75、net −406~−587 |
| P-6bG3-2（克隆 ≥90%） | **demo 臂兌現**（excess +0.64、dir 0.995）；規則臂**不可判**（agreement 儀器退化 flat 基線，方法學 caveat 入 §3） |
| P-6bG3-3（通道 A 增量 ≤ r_m4 幅度） | **兌現（強化）**：增量非「小」而是零——無正讀數可歸因 |
| P-6bG3-4（弱錨段不優於退火段） | **機制主張成立、字面不裁**（2/2 分裂）：相位非有效座標，活躍度才是（net-flat corr 0.93–0.98） |
| P-6bG3-5（engulf 否決不變現） | **兌現（超額）**：非選擇性否決而是全量棄權（final flat 1.000） |

## 6. 完備性論證與收口（spec §9.5 預寫形狀兌現）

- **通道 A 族（donch/zz he 36 臂）**：最強兩載體（r_m4 榜首格點）gate
  全敗＋train 負 → 其餘 34 臂（更低 r_m4／更偏格點）預測同負。
- **通道 B 族（12 不可分臂）**：唯一統計弱可分載體行為層全量棄權 →
  不可分臂預測同負或同棄權。
- **demo 錨族**：密度 1898 破產＝L-S5-03 密度單調律延伸；特許 18 臂
  （密度 1381–5008）全數預測破產帶。
- **d15W300（72 臂）＋15min env 擴充：永久遞延**（工程投資跟讀數走，
  d1 側無正讀數）。
- **G3 注入軸關閉；Stage 6b campaign 收口。**後續增臂（用戶保留選項）
  須新 addendum 預註冊。

## 7. 機制終局（併入 saga 圖景）

Stage 6b 全漏斗（G0→G3）把「可觀測進場＋未來驗證教材＋積極教 0」的
賭注走完：統計層四象限（G2）已判「找得到的是觸發時點、找不到的是觸發
品質」；行為層（G3）補上最後一格——**品質資訊缺席時，教材的淨行為效果
只剩下成本幾何，policy 的最優解收斂到棄權**（規則臂）或**忠實克隆後
破產**（demo 臂）。與根因 A 的關係：這不是新死因，是根因 A 在「教 0
構造」下的第三種表現形＝「教什麼會什麼，除了賺錢」。

## 8. 資產

- 工具（worktree s6b-g3-tooling，force-add）：s6b_make_demo.py（4 值標籤
  →demo，active-0 全額 bc_weight）／s6b_run_g3.sh／test_s6b_g3_smoke.py。
- 報表：stage6b_g3_results.tsv（300）／stage6b_g3_agreement.tsv（12）。
- 模型/日誌（本地 gitignored）：saved_models/s6b_g3_*_F3_s42 ×4（各 19
  ckpt）、runs/、logs/。demo parquet：Datas/s6b_demo_F3_*_d1.parquet ×4。
- 執行成本：訓練 2.2–2.5h/臂＋ckpt 掃描 2.3–3h/臂；佇列全程 19.2h。

## 9. Post-hoc addendum（2026-09-18，用戶問「買賣點轉換 t±n 精度」；記錄件、不改 gate）

工具 `tools/mcts_oracle/s6b_transition_timing.py`（demo 臂 `s6b_demo_he_d1W60_n3_c40` F3 s42，final 與 best@983k 兩顆 ckpt；train 前 200,000 bars = 139 天、valid 全段直到 EARLY_STOP；argmax rollout；狀態 = 持倉符號 vs demo 目標狀態）→ [tsv](stage6b_transition_timing.tsv) / [econ](stage6b_transition_timing_econ.tsv)。

| | train 139 天（final / best） | valid（final / best） |
|---|---|---|
| 逐 bar 狀態一致率 | **0.464 / 0.584** | **0.399 / 0.392**（獨立基線 ≈ 0.35） |
| 轉換 recall@0 / 1 / 2 / 3 | 3.7 / 7.0 / 8.8 / 10.5 % ／ 6.7 / 14.2 / 18.6 / 21.4 % | 0 / 1.0 / 2.6 / 3.3 % ／ 0.5 / 1.2 / 2.2 / 3.2 % |
| 轉換 precision@3 | 5.8 / 9.8 % | 1.5 / 1.2 % |
| recall@30 | 31 / 49 % | 24 / 29 % |
| 六類轉換（F→L/F→S/L→S/S→L/L→F/S→F）recall@3 | 8–11 % / 18–26 %（無多空不對稱） | 0–5 % |
| 配對延遲（|Δ| ≤ 3） | 提前 23–32 % / 準時 32–35 % / 延後 36–42 %，中位 0 | 樣本 < 20 |
| 每日轉換次數 demo vs model | 18.5 vs **33.8 / 40.5** | 15–16 vs **34.3 / 44.9** |
| gross bps/day demo vs model | 1,860 vs **243 / 522**（段內 298 / 560、段外 −55 / −38） | 2,141–2,251 vs **−332 / −46** |
| 成本 bps/day（7 bp/腿）demo vs model | 130 vs 237 / 283 | 106–113 vs 240 / 315 |

**兩個修正性讀數**：
1. **§3 的「克隆率 0.946–0.992 / dir 0.995」是起點記憶，不是克隆。** 一致率按 2,700-bar 區塊切：train 前 3–7 塊（前 6–13 天）0.97–0.997，第 8 塊起衰減，第 20 塊之後中位 **0.38–0.42 ≈ 獨立基線**。`base_trading_env.reset()` 每個 episode 固定從 `slide_window` 起步，且 demo 臂 episode 常在破產前結束 → 訓練分佈高度集中在 train 段開頭，policy 把前幾天背起來；`demo_agreement.py` 恰好只量前 2,700 bars。**L-S5-03 / L-S6B-02 的「教得會」讀數（同一儀器、同一 2,700-bar 窗）需重讀為「起點可背」**；「教得會 ≠ 付得起」的第二半（付不起）不受影響，第一半要改寫。
2. **net < 0 的算術**：模型不是「每次漲幅付不起成本」，是**轉換次數 2 倍、漲幅只抓到 13–28%**——demo 每天 18.5 次轉換賺 1,860 bps（段內每筆 ≥ 42 bp 由構造保證），模型每天 34–45 次轉換只賺 243–522（train）/ −46～−332（valid），其中 92–98% 的轉換與 demo 轉換 ±3 bar 內對不上；段外交易 gross 為負。valid 一致率 ≈ 隨機 → 不是 overfit 到 train 的形，是 train 主體也沒學到，只有 episode 起點被記住。

**方法學（L-S6B-03）**：(i) 克隆率必須在 train 段隨機抽的多個窗（或整段）量測，且排除 episode 固定起點的前 N 天；(ii) 轉換層 recall@n / precision@n 比逐 bar 一致率有鑑別力（flat 主導時逐 bar 一致率 ≈ 基線）；(iii) 固定起點 reset 在高破產率教材下會造成訓練分佈塌縮到段首——若要重測 BC 克隆，reset 須隨機起點（flag-gated，需新 spec）。
