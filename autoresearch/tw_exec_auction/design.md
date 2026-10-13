## TWI-EXE-002 設計（exploratory，HH-781）

exploratory 不需預註冊。本檔記錄量測的定義，和結果放在同一個 commit，**不是**預註冊。

1. **問題**：E 組（E3、E5a、E5b、E6）在零滑價下為正，在 0.5×sd 滑價下為負，兩者差約 50 bps。這個滑價模型是假設出來的。本研究要回答：換一種成交方式（集合競價、tick 成本、TWAP）能省下多少？
2. **資料**：只用現有快取（sha 見 `reports/auction_vs_vwap.json` 的 `input_sha256`），不重查 DB。
3. **面**：DEV 2019-01-29..2024-12-31，fold 幾何沿用 `tools/tw_xsec/folds.py`（K=4 TEST 面＝已花面），**不碰 FROZEN（2025-）**。
4. **價格定義**
   - 13:30 收盤集合競價＝exec `px_last`（當日最後一筆 volume>0 成交）。
   - 09:00 開盤集合競價＝當日 ≤ 09:15 第一根有成交 1 分 K 的 open（5 分 bin 的 `o`）。快取沒有獨立的 09:00 bar，開盤競價成交落在 09:01 這根（見 T1 §方法）。
   - 窗內 VWAP 沿用研究碼：`vwpc`（13:00–13:25）、`vw15`（09:01–09:15），皆在還原軌。
5. **籃子**
   - E5b＝`tw_tristate_t001_masks["ref gainer1300 rank1-10"]`。
   - E4 arm1（對照）。
   - E5a／E3 的池＝`hygiene & ~locked_1300_up` 等權。E5a 的特徵是從 DB 現算的，E3 的分數存成 list，兩者都重建不出原籃子，只能用池當代理。
6. **成本**：@38.0。tick 成本＝每腿半個 tick（`tools/tw_tristate/common.tick_size`），兩腿合計。
   研究的滑價分三個強度：0（零滑價）、0.25×rs（半強度）、0.5×rs（全強度）。
