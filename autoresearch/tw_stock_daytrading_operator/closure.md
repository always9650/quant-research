# tw_stock_daytrading_operator — closure（2026-09-11，第二輪結束；campaign 保持「量測完成、待前向」）

## 狀態
- 第一輪（情報化）：pilot 3 部 + y0000 10 部，字幕優先管線，claims_ledger 35 條，L-OP01（T1 閘門不穩、不放量）。
- 第二輪（空方執行層量測，`design.md` 凍結）：D001 ✓、T001 ◐/✗、T002 ✗、T003 ✗、T004 ✗。報告 `reports/short_exec_measurement.md`。

## 結論（成本結構，不是 alpha）
| 路線 | 零滑價淨（gap top-10 空方，bps/場） | 帶滑價 | 死因 |
|---|---|---|---|
| A 現沖 43.5 | DEV pooled +17.6；2024 −48.5；2025–26 −79.2 | −36 ~ −137 | 鎖死率 regime 變數（0.4% → 26%），break-even 7.9%；尾部 +543 bps（跳空 +252 ＋ 券差費 +292/日） |
| B 融券 58.5 | +27.7（2/12 格） | −33.9（0/12） | 多付 15 bps 稅；融券可得性／平盤下放空／標借未建模 |
| H-OP-02 breakdown | A −21.9 / B −36.4 | −82 / −97 | 比同名隨機分鐘差 49 bps（順勢確認 = 反向） |
| H-OP-03 價位分箱 | 五箱 −10 ~ −28（多方日內腿） | — | R29 死，H-OP-01 不開 |

**L-TSM11 不變並收緊**：空方的答案不只由滑價決定；滑價之前，現沖的鎖死尾部已是 regime 函數，融券的稅差已吃掉三分之一毛利。

## 新增 Lesson → baseline.md
L-OP02（鎖死尾部可量測且非常數）、L-OP03（路線 B 不可宣稱）、L-OP04（breakdown 確認成本 49 bps）、L-OP05（價位分箱死）、L-OP06（BFIF8U/intraday-fee 資料源 vs 標借）。

## Open threads（本 campaign 不再開）
- 唯一乾淨面 = 2026-09-03 之後前向；若要前向量測空方，只剩「路線 B + 零滑價假設 + 借得到券」三個條件同時成立的 gap k=10，每日快照鎖死率與券差費率一併存。
- 停放：管線 T1 修法（拿掉閘門全進 T2 為首選；修完重做同輸入重跑 + 位移兩對照，判準 0.6 不變）；43 部無字幕 ASR；chips.daily 每日 cron（NetGetStocks）。
- 資料：`Datas/tw_daytrade_borrow_fee.pkl` 可續補（`fetch_daytrade_borrow_fee.py --start YYYY-MM`）；`TWT93U`/`MI_MARGN` 融券代理仍未接。

## 工具
`tools/tw_daytrading_operator/`（主 repo，gitignored；worktree 以 symlink 引用）：`fetch_daytrade_borrow_fee.py`、`short_exec.py`、`short_census.py`、`price_bucket_census.py`。快取 `Datas/tw_operator_short_exec_{dev,spent2025}.pkl`。
