# Research Tree — well_carry2（BTC4H-MAC-002；funding carry 橫斷面；零訓練）

ROOT：HH-100 假說卡（HypothesisLead 開、使用者 2026-09-30 改派＝批准）。縫隙＝`principles/cost_model.md` P-ECON-01 §1 條款 3 明文要求把「持倉成本結構」立成獨立提案類別，而 L-CR1-01 的 B1 現貨對沖腿是 saga 唯一自帶正 premium 的非方向載體（L-ES-03 疊加前提）。只換一軸：槽位選擇由 per-symbol 絕對門檻 → U9 橫斷面排序 top-k。spec 凍結見 `design.md`（§1–§6 於第一筆結果前 commit）。dev 窗 < 2024-12-11，零 frozen 讀取、零 RL。

├─✓ Stage 0 | parent 錨點基準重測 | 三支 `wcr1_*` 工具在 1.5.0 / `5c00c80` 下重跑，產出與 committed 報表 **byte-identical**，19 個錨點 **Δ 全為 0**（B1 τ=1.5 +12.1816% / Sharpe 7.5699 / corr(W1) +0.0675 / 在倉 0.3386；A 臂 0/16；B 臂 gate 2/3）。原因：parent 的輸入 `universal.npz` `built_at` 2026-09-14，HH-108 只重產 `BTCUSDT_1min_*`，未觸及 4h／funding 這層 → [p0](reports/wcr2_p0_baseline.md)
├─○ K1 | 交易所信用 haircut 一票否決（先算） | 待填
├─○ P1 | 橫斷面 top-k 臂 + random-k null | 待填
├─○ P2 | 壓力模型（3σ funding 反轉 + 強平缺口）、獨立性、集中度 | 待填
└─○ 裁決 | 待 ResearchReviewer → [closure](closure.md)
