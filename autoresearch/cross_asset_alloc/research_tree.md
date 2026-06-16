# cross_asset_alloc — Research Tree

> root 繼承自 cross_asset_equity closure：crypto long_short + equity long_only TSMOM vol-parity
> = saga 首個「OOS 正 + 成本穩健 + 可實作」跨資產結果。本 campaign 問「模型配置能否贏啟發式」。

```
● root | cae closure：固定等權/vol-parity 近上界 → 測模型配置
├─✓ cae_alloc_000 | Stage 0 切分+四benchmark | equal-weight 6/6 窗壓過 vol-parity；vol-parity<null p50；opt上界~2.0集中於少數名字 | Keep → [report](reports/cae_alloc_000.md)
│   └─✓ 主對手裁示：equal-weight 為主 gate（vol-parity 降次要參考）
├─⌛ Stage A1 | Path A k=1 輪動 固定方向 sup∥RL | (待跑)
├─⏸ Stage A2 | Path A 開放方向 multi_longShort（前置 mask 驗證 gate） | (待)
├─⏸ Stage B1 | Path B 組合權重 固定方向 sup∥RL | (待)
├─⏸ Stage B2 | Path B 開放方向 | (待)
└─⏸ Final | 凍結 test 評一次 | (待)
```
