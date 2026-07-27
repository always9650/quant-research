# calib_tape — E3 單讀全數字報告(calib_pi0.5107 maker-chain 部署會計)

design FROZEN 2026-07-27(813b32f);工具
`tools/feature_diagnostics/gbdt_calibtape_probe.py`;數據 `results_e3.tsv` /
`results_e3_m1m4.tsv`。零 HGB fit;tape 面單讀一次,無回頭、無第二讀。

## 1. smoke 錨(全過才消費 E3)

| 錨 | 結果 |
|---|---|
| T1 test 面叢集重導出 | 4/4 bit-identical:n_clu [2401, 7024, 117, 298]、net_clu@mk2 string [+7.48, −1.79, +17.40, +5.57](= tau_calib star literal) |
| T2 tape 會計路徑 | 凍結 `results_events2.tsv` 重跑 `stage_metrics2` → summary **與 per-event m1m4 皆 byte-identical**(E1 chain med-over-folds +4.22 / E2 chain_med [+15.246, +8.773, +6.189, +4.770] 重現) |

## 2. E3 事件母體

τ(π̄) = [0.605, 0.475, 0.645, 0.645] 叢集頭 9,840 → 跨日界剔除 442(4.5%)
→ **9,398 events / 264 個 UTC 全事件日**(E1 式全量,無 per-day cap、無抽樣)。

## 3. E3 maker-chain 讀數(單讀)

| fold | n_ev | 進場排除率 | ent_def60 | exit_def300 | chain_med | chain_q1 | chain_mean |
|---|---|---|---|---|---|---|---|
| 0 | 2,308 | 12.2% | 0.878 | 0.940 | **+14.369** | −14.431 | **+6.242** |
| 1 | 6,684 | 7.1% | 0.929 | 0.968 | **+3.805** | −21.108 | **−2.112** |
| 2 | 117 | 4.3% | 0.957 | 0.949 | **+6.668** | −27.383 | **+18.140** |
| 3 | 289 | 3.5% | 0.965 | 0.959 | **+9.980** | −45.074 | **+4.528** |

彙總:**chain_med 4/4 正、med₄ +8.324;chain_mean med₄ +5.385、正折 3/4
(f1 −2.112)**;n_ev 4/4 ≥ 100。

tape 誠實度欄(與 r2 既有讀數同構):spread proxy med [1.44, 0.75, −0.05,
−0.16] bps;taker 出場計價縫隙 delta med [−0.73, −0.35, −0.01, +0.04](全
|·| ≤ 0.8bps);m4 逆選擇漂移 med [−0.10, −1.19, −2.31, −2.49]。

## 4. 判準逐條(G1/G2,凍結)

| 條 | 判準 | 讀數 | 結果 |
|---|---|---|---|
| G1① | chain_med 4/4 > 0 且 med₄ > 0 | [+14.37, +3.81, +6.67, +9.98];+8.324 | **PASS** |
| G1② | med₄(chain_mean) > 0 | +5.385 | **PASS** |
| G1③ | 4/4 n_ev ≥ 100 | 2308/6684/117/289 | **PASS** |
| G2① | med₄(chain_med) > +7.481 | **+8.324**(+0.843) | **PASS** |
| G2② | med₄(chain_mean) > +2.651 | **+5.385**(+2.734) | **PASS** |

**判定樹:G1 + G2 全過 → R-CT01 立案,部署首選換為 calib_pi0.5107**
(仍不加冕、不可交易宣稱)。

## 5. 對照面(E3 vs E2 = R-DC01,同一 tape、同一會計)

| 量 | E2(R-DC01,50/day cap 抽樣) | E3(calib_pi0.5107,全量) |
|---|---|---|
| chain_med per fold | [+15.25, +8.77, +6.19, +4.77] | [+14.37, +3.81, +6.67, +9.98] |
| chain_med med₄ | +7.481 | **+8.324** |
| chain_mean per fold | [+3.53, +1.77, +17.75, +1.47](**4/4 正**) | [+6.24, −2.11, +18.14, +4.53](3/4 正) |
| chain_mean med₄ | +2.651 | **+5.385** |
| chain_q1 | −18.9 ~ −47.5 | −14.4 ~ −45.1 |
| tape 樣本 | 4,598 ev(E2 cap 制) | **9,398 ev**(全量,約 2×) |

## 6. 讀數解讀(入 closure)

1. **兩個 med₄ gate 皆以正差通過**,且 E3 為全量母體(無 cap、無抽樣),
   樣本約 E2 的 2×——容量更大、彙總經濟更好。
2. **f1 mean 仍負(−2.112)**:E3 未繼承 R-DC01 的「med+mean 4/4 雙正」
   性質(該性質不在本 campaign 凍結 gate 內,誠實雙報)。f1(MTF 死區折)
   第八次同型出現:maker-chain 讓 f1 的**中位數**經濟過線(+3.805),
   但肥左尾拖累均值依舊——L-TC01「校準修不了 f1 regime 差」在 mean 面
   維持成立,僅 med 面被 2/6bps 成本結構救回。
3. **肥左尾原樣**:chain_q1 −14 ~ −45(與 L-TM01/R-L201 一致);tape
   會計不改變尾部形狀,只改變成本與 fill 組成。
4. **進場排除率 3.5–12.2%** 是部署現實的一部分(maker 60s 未成交 = 無
   交易);f0 排除率最高(12.2%),但 chain_med +14.37 仍為四折最強。
5. **與 tau_calib test 面(Close 會計)的對照**:f1 clu@mk2 mean −1.79 →
   tape chain_med +3.805 / chain_mean −2.112。差異來源 = (i) med vs mean
   彙總;(ii) maker 進場 gate 的組成效應;(iii) 2bps maker 出場占多數
   (exit_def300 0.94–0.97)。Close 會計的 mean 面結論與 tape mean 面
   一致——tape 沒有推翻統計層,是成本域結構(8bps → 2/6bps)改變了經濟。
