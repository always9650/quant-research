# TWD-DAT-002 阻塞與偏離紀錄

## B-1 `research-datas` 分享在 host-mac-a 讀不到（未解，已繞過）

`Datas/tw_min_close_panel.pkl`（L-OP07 指定的修法資料）**取不到**。

分享**有掛載**，但根目錄對本機帳號 permission denied：

```
$ df -h | grep research-datas
//user@nas/research-datas  290Gi 65Gi 225Gi 23%  /System/Volumes/Data/mnt/research-datas
$ ls /mnt/research-datas/
ls: /mnt/research-datas/: Permission denied          # 亦即 /System/Volumes/Data/mnt/research-datas
$ stat -f '%Sp %Su:%Sg' /System/Volumes/Data/mnt/research-runs
drwx------ user:staff                        # research-runs 正常
```

- `research-datas` 與 `releases` 皆 permission denied；**只有 `research-runs` 正常**
- 三者都是同一個 SMB 帳號 `smb-user`、同一個 autofs map（`/etc/auto_smb`）
- 已排除 sandbox 因素（關閉 sandbox 後同樣 denied）
- 後果：`sync_mirror.py --ensure` 仍 **exit 0**，但印
  `⚠ 未能與 share 比對（[Errno 13] …MANIFEST.yaml）：只驗了鏡像本身，無法判斷是否過期`。
  也就是**開工自檢目前無法保證鏡像未過期**，而且集合外的 artifact（本卡要的 pkl）**拉不下來**

**這是 `[Ops]` 級別、需要使用者在本機處理的事**（ACL / SMB 帳號權限），agent 不做 NAS 權限變更。
本卡未因此停工，因為有等價替代（見下）；但**其他需要集合外 artifact 的台股卡會直接卡住**。

### 繞過方式（等價重建，非換資料）

`tw_min_close_panel.pkl` 的 `["last"]` 面板＝逐 (symbol, date) 的 raw 最後成交價。
它的生產者 `tools/tw_xsec/build_exec.py` 取的就是

```sql
(array_agg(close ORDER BY ts DESC))[1] AS px_last   FROM tw_min.klines
```

消費者 `tools/tw_tristate/common.py:93` 讀的就是同一個 `["last"]`。
因此本卡直接對 `tw_min.klines` 跑同一條 SQL 重建該面板——
**同一個數字的等價重建，不是用另一份資料湊合**。

覆蓋已驗證（`tools/s0_probe_coverage.py`）：

| 年 | tw_min.klines bar 數 | 檔數 |
|---|---|---|
| 2019 | 27,900,937 | 1,116 |
| 2020 | 34,345,305 | 1,132 |
| 2021 | 38,760,823 | 1,154 |
| 2022 | 34,403,589 | 1,171 |

bug 窗（2019–22）完整，raw 軌不缺資料。

> 順帶修正一條過時註解線索：`tools/tw_xsec/common.py:11-13` 的
> 「tw_min.klines bars are NOT backfilled before ~2025」若被讀成「2025 年前沒有歷史」是錯的
> ——歷史完整，稀疏的是**盤中每分鐘的 bar 密度**（只有成交才有 bar）。
> 該註解的實際主張（「所以不能用 row number 當 09:01-09:30，要用 wall clock」）仍然正確。

## B-2 NetGetStocks 擷取端不在 host-mac-a（未驗證，建議交回）

使用者要求順手驗證 `yfinance` 版本未鎖（`>=0.1.70`）與 `auto_adjust` 預設。
**NetGetStocks repo 不在本機**（`~/Documents` 下沒有），RLHF_Quant 的
`requirements.txt` / `pyproject.toml` 也沒有 `yfinance`，故**無法讀擷取端程式碼**。

改以**經驗證據**回答（強度更高，見 `stageA_feasibility.md` §1）：
ratio 的台階落在除息日、最後一次配息後精準停在 1.0000
⇒ `auto_adjust=True` 成立；`ON CONFLICT DO NOTHING` 的係數不一致也看得到實例
（2330 2022-08-22/23 一日來回）。

建議：把「鎖 `yfinance` 版本 + 明寫 `auto_adjust=False` + 另存還原係數欄」
開成 NetGetStocks 側的 issue，本卡不改擷取端。
