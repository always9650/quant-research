# universal/*_1day 延伸 runbook（HH-878）

`universal.npz`（sha `b514ab01…`）是 HH-774 凍結輸入，**不覆寫**。延伸另存新檔，檔名帶截止日。

## 每 120 天（D1 W2 tilt 重訓前）補一次

1. 決定截止日：`E` = `us_daily.bars` 最新 date；`C` = 最近一個**已收完**的 UTC 日（今日 -1）。
2. 設定唯讀資料庫憑證 `netgetstocks_ro`（內部工具，未公開）
3. 解開舊 pack 當對帳基準：`python tools/data_manifest/unpack.py /mnt/research-datas/Datas/universal.npz --to <scratch>`
4. `python tools/universal_probe/universal_extend.py --equity-end E --crypto-end C --out-dir <new> --old-dir <scratch>/universal --report report.json`
5. 檢查 report：equity `ret_diff_rows` 必須為 0；crypto 只允許已解釋的差異（見下）。有未解釋的差異 → 停。
6. 打包（加在第 4 步指令後面）：`--pack <dir>/universal_ext_<C>.npz`。
   成員路徑 `universal_ext_<C>/{SYM}_1day.{npy,txt}`、依路徑排序，index 不含 mtime，印出 `pack_sha256`；
   同樣的資料位元組重打 sha 一致。複製到 share、登錄 MANIFEST（寫入 share 由使用者做）。
   `--crypto-end` 必須早於今天（UTC）、`--equity-end` 不得晚於今天，否則程式拒絕執行。

## 已解釋的重疊期差異（2026-10-14 首次對帳）

- equity 股利標的：新序列整段乘一個常數（as-of `adj_close`，之後又發了股利；0.99～1.0），**日報酬一致**（|Δ|<1e-5）。
  無股利標的（AMD/AMZN/NFLX/NOW）逐列完全相同。**不要把 level 直接和舊 pack 拼接**，用日報酬或整段取新。
- 各標的最後一列（舊 2026-06-15 equity／2026-06-11 crypto）：舊檔是未收完的 bar（volume／crypto 的 H、C 不同），新檔為完整日。
- crypto 其餘差異僅 Volume：舊日線的 1min 來源在 1/1 與 2024-12-11 等日缺少少量分鐘（價格 OHLC 不變）。
