# tw_stock_daytrading_operator — closure（2026-09-11，第二輪結束；campaign 保持「量測完成、待前向」）

## 狀態
- 第一輪（情報化）：pilot 3 部 + y0000 10 部，字幕優先管線，claims_ledger 35 條，L-OP01（T1 閘門不穩、不放量）。
- 第二輪（空方執行層量測，`design.md` 凍結）：D001 ✓、T001 ◐/✗、T002 ✗、T003 ✗、T004 ✗。報告 `reports/short_exec_measurement.md`。

## 結論（成本結構，不是 alpha）
| 路線 | 零滑價淨（gap top-10 空方，bps/場） | 帶滑價 | 死因 |
|---|---|---|---|
| A 現沖 43.5 | DEV **−67.0**；2025–26 **−79.7**；八個年度全負（−34 ~ −117） | −121 / −138 | 鎖死率每年 7–34%（DEV 18.3%）≫ break-even 7.1%；尾部 +600 bps（隔日開盤回補 +310 ＋ 券差費 +288/日）。**不是 regime 問題**（第一版趨勢為日線還原價 artefact） |
| B 融券 58.5 | +27.7（2/12 格） | −33.9（0/12） | 多付 15 bps 稅；融券可得性／平盤下放空／標借未建模 |
| H-OP-02 breakdown | A −29.2 / B −36.4 | −89 / −97 | 比同名隨機分鐘差 49 bps（順勢確認 = 反向） |
| H-OP-03 價位分箱 | 五箱 −14 ~ −27（多方日內腿，分 K 軌分箱） | — | R29 死，H-OP-01 不開 |

**L-TSM11 收緊**：空方的答案不只由滑價決定；滑價之前，現沖的鎖死尾部每年都把路線 A 打成負值，融券的稅差已吃掉三分之一毛利、且鎖死日同樣買不回。

## 新增 Lesson → baseline.md
L-OP02（鎖死尾部每年致命）、L-OP03（路線 B 不可宣稱）、L-OP04（breakdown 確認成本 49 bps）、L-OP05（價位分箱死）、L-OP06（BFIF8U/intraday-fee 資料源 vs 標借）、**L-OP07（`tw_daily.bars` 是除權息還原價；`locked_at_1300` 跨軌）**。

## Open threads（本 campaign 不再開）
- 唯一乾淨面 = 2026-09-03 之後前向；若要前向量測空方，只剩「路線 B + 零滑價假設 + 借得到券」三個條件同時成立的 gap k=10，每日快照鎖死率與券差費率一併存。
- 停放：管線 T1 修法（拿掉閘門全進 T2 為首選；修完重做同輸入重跑 + 位移兩對照，判準 0.6 不變）；43 部無字幕 ASR；chips.daily 每日 cron（NetGetStocks）。
- **跨 campaign 資料稽核（L-OP07）**：`tw_xsec.common.locked_at_1300` 與 `hygiene_mask` 的 `raw_close ≥ 5` 都拿還原價當 raw。
  > **更正（2026-10-13，HH-776，依復現審查 #7）**：舊寫法「aprime 池 2019–2022 多剔 4–6% 名字」的歸因不成立。`≥5` 軸已由 HH-101 量到 ≤ 0.02 bps（兩池差 0.018% 名字）；位移主要來自 lock 軸（locked_at_1300 的 9.5% 門檻）；turnover 軸對 E3／E5 的位移 ≤ 0.03 bps（HH-775），lock 軸對 ML 臂的影響仍未定（HH-830）。tw_xsec / strong_move / board_pool 皆已結案 NoGo，方向性影響待評估後再決定是否重跑；修法 = 前收改 `Datas/tw_min_close_panel.pkl`。
- 資料：`Datas/tw_daytrade_borrow_fee.pkl` 可續補（`fetch_daytrade_borrow_fee.py --start YYYY-MM`）；`TWT93U`/`MI_MARGN` 融券代理仍未接。

## 工具
`tools/tw_daytrading_operator/`（主 repo，gitignored；worktree 以 symlink 引用）：`fetch_daytrade_borrow_fee.py`、`short_exec.py`、`short_census.py`、`price_bucket_census.py`。快取 `Datas/tw_operator_short_exec_{dev,spent2025}.pkl`。
