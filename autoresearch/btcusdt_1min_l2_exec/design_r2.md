# design_r2.md — L2 執行裁決 round 2:全事件日加抽 + maker-chain 臂(2026-07-23)

**狀態:FROZEN(commit 即凍結;輪 1 design 的記名加抽修訂,
只擴樣本與新增預註冊臂,不改 M1–M4 定義與事件集構造)**

## 1. 修訂內容

1. **抽樣 → 全事件日**:每折取「含 ≥1 個 E1 事件之日」**全部**
   (輪 1 的 15 天/折抽樣廢止;預估 ~250–320 日檔,~2–4GB);
   E2 每日上限 50 維持(seed 20260727);跨日界事件同輪 1 剔除
   並計數。
2. **新增 maker-chain 臂(P1r2 主判準,部署現實會計)**:
   - 進場:maker 限價 @ entry Close,60s definite fill;未成交 =
     無交易(排除率記錄);
   - 出場:maker 限價 @ exit Close,300s definite fill → 成本
     2bps RT;未成交 → taker @ tape(exit 分鐘末 5s VWAP ∓
     half-spread)→ 成本 6bps RT(1 maker + 5 taker);
   - `net_chain` = 上述鏈式會計;named 近似:maker 出場單實務會
     更早掛出,300s 後窗為保守下界。
3. **輪 1 的混成成本臂(全 taker 出場)保留雙報**(連續性)。

## 2. P1r2 判準(預註冊)

- 有效折 = E1 n_events ≥ 100(輪 1 floor 沿用);有效折 < 3 → 不判;
- **PASS := med-over-valid-folds(E1 net_chain med)> 0**,
  Q1/mean/進場排除率全欄雙報(此為部署會計層,無選擇問題,
  不設 null;訊號層 null 已由 s1t/supp 裁決);
- E2 同報不 gate;P2(fill 率)按全樣本更新數字,判準不變。

## 3. 紀律

工具沿 `l2_exec_pilot.py` 加 `--stage plan2 / metrics2`(fetch 共用,
冪等);輸出 results_{manifest2,events2,m1m4_r2,summary_r2}.tsv;
輪 1 TSV 不覆寫;/worktree;下載與零 fit 分析可並行於其他零 fit
工作(無訓練)。
