# closure.md — btcusdt_1min_tailmgmt(entry-layer 尾部管理,2026-07-23 結案)

**判定:L-TM01(NoGo)= 肥左尾不可由 vol 座標於進場層管理。**
design FROZEN 51db7ee;零 fit;inner-val 限定 test 零接觸;
兩支預註冊桿 B 面全死(XT L1 2/4 最佳,其餘 0–1/4)。

## 1. 一句話

supp C1 的肥左尾(Q1 −11~−72)**不是高 vol 時段的產物**:
corr(RV60, net) 微正(+0.01~+0.26)、corr(RV60, |net|) 正
(0.11–0.44)——vol 放大**兩尾**且淨貢獻偏正;最差 5% 事件僅
~40% 落在 RV 頂端兩個十分位(f1 崩跌折 0.54–0.61 為唯一例外)。
左尾的本質是**方向錯誤本身**(根因 A 的分佈面表現),進場時
可觀測的 vol 座標切不開它。

## 2. L-TM01 內容

1. **L1 vol-parity 權重死**:w∝1/RV 在 f1/f2 傷 mean(−4.2/−5.0
   bps)——高 vol 事件其實是 mean 的正貢獻者;
2. **L2 頂端十分位排除死**:排除增益過不了隨機等量排除 null p95
   (機械縮樣本效應);
3. **方法學**:任何「尾部管理」宣稱必先過歸因(worst-5% 對候選
   座標的集中度 ≥50%)再談桿件;vol 座標在 BTC 這批載體上歸因
   即不過線;
4. 邊界遵守:零出場決策(L-XO01 不重開)、leverage 不碰、
   p_side-sizing 維持死。

## 3. 尾部問題的存留狀態

- 進場層 vol 座標:**關**(本輪);
- 出場層規則/決策:**關**(L-XO01);
- 尚未關的方向(記錄,不立案):組合層分散(跨叢集/跨 operating
  point 的相關性結構未量測)、L2 佇列/成交剖面座標(bookTicker
  不免費)、以及接受肥尾以 med 產品形態部署(sizing 固定、依
  R-L201 maker 鏈)——三者皆屬新決策。

## 4. 檔案

design.md / results_attr.tsv / results_lever.tsv;工具
`tools/feature_diagnostics/gbdt_tailmgmt_probe.py`(attr/lever,
零 fit,重用 preds/xt npz 與凍結 npz 流)。
