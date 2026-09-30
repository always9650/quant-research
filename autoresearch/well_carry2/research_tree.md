# Research Tree — well_carry2（BTC4H-MAC-002；funding carry 橫斷面；零訓練）

ROOT：HH-100 假說卡（HypothesisLead 開、使用者 2026-09-30 改派＝批准）。縫隙＝`principles/cost_model.md` P-ECON-01 §1 條款 3 明文要求把「持倉成本結構」立成獨立提案類別，而 L-CR1-01 的 B1 現貨對沖腿是 saga 唯一自帶正 premium 的非方向載體（L-ES-03 疊加前提）。只換一軸：槽位選擇由 per-symbol 絕對門檻 → U9 橫斷面排序 top-k。spec 凍結 `85a7140`（早於第一筆結果）。dev 窗 < 2024-12-11，零 frozen 讀取、零 RL。

├─✓ Stage 0 | parent 錨點基準重測 | 三支 `wcr1_*` 工具在 1.5.0 / `5c00c80` 下重跑，產出與 committed 報表 **byte-identical**，19 個錨點 **Δ 全為 0**（B1 τ=1.5 +12.1816% / Sharpe 7.5699 / corr(W1) +0.0675 / 在倉 0.3386；A 臂 0/16；B 臂 gate 2/3）。原因：parent 的輸入 `universal.npz` `built_at` 2026-09-14，HH-108 只重產 `BTCUSDT_1min_*`，未觸及 4h／funding 這層 → [p0](reports/wcr2_p0_baseline.md)
├─✓ K1 | 交易所信用 haircut（先算，最省算力的一票否決）| 候選臂 B1 τ=1.5 break-even h\* = **36.0% 名目／18.0% 資本**＝h_ref(6.25%) 的 2.9 倍 ⇒ **不開火**。**B0 恆在 carry 是唯一被判死的臂**（5.6% 資本、0.9 倍）——haircut 打在在倉庫存上，恆在持倉用三倍信用曝險換同一份收入 → [k1](reports/wcr2_k1_haircut.md)
├─✗ P1 | 橫斷面 top-k 臂 + random-k null | 儀器恆等式先過（X0 七欄對上 parent cells，殘差 ~1e-5 來自 `%.4f` 落盤精度）。**X1_3 年化 +6.34% vs parent X0 +12.18%**，在倉比 0.353 vs 0.339（資本佔用幾乎相同）；random-3 null 中位 +5.98% / p95 +6.22%（Sharpe p95 7.44 > X1_3 的 7.38）⇒ **排序只值 +0.36 個百分點，放棄擇時要付 5.84 個百分點**。無遲滯版 `X1n_*` 被現貨 10 bps/腿 的換手吃掉（cost −4.98%/yr、legs 39.8/幣/年） → [p1](reports/wcr2_p1_xsec.md)
├─✗ P2 | 壓力、獨立性、集中度 | 凍結壓力（3σ 費率反轉 + 強平缺口）後 **X1_3 Sharpe 1.00 / 年化 +3.34%**、**parent X0 Sharpe 2.23 / +8.97%**（正好落在卡片「期望」的 1.5–3.0 / 8–16%）。K2 2021 佔 46.9%、K3 corr(W1v2) +0.039 皆不開火，但 X1_3 對 W1v2 尾部共現 **1.98×**（parent 1.36×）——恆定佔槽表示去槓桿日一定在場 → [p2](reports/wcr2_p2_verdict.md)
└─● 裁決草案 | **GateFail**（凍結預測 5 中 3 不中；沒有 kill 條件開火，擋下來的是報酬本身）。飽和軸新增「funding carry 橫斷面排序」；提議 lesson **L-CR2-01**（交 Librarian）；開擇時軸 thread（動態 τ／費率 regime／負費率側／保證金最小化）→ [closure](closure.md)、[T1 簡報](reports/brief.md)
