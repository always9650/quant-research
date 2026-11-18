# cross_asset_alloc — Can a model beat equal-weight allocation?

Verdict `Go`, stage `forward`. All figures are historical simulations on past data; none is live trading.

## Question

An earlier campaign found that fixed equal-weight or volatility-parity allocation across a basket of per-asset time-series momentum (TSMOM) strategies was close to the best available. This campaign asks whether a model can beat that heuristic *allocation*. Trade direction stays with the zero-parameter TSMOM rule; the model only decides weights. Two designs were tested: Path A (single-asset rotation, i.e. stock picking) and Path B (portfolio weights that keep diversification and apply a soft tilt), each with a supervised learner and a reinforcement-learning (RL) arm.

## Pre-registered criteria

`design.md` (committed before any model result) fixed the splits, the benchmarks and the rule "each gate's valid window must beat the benchmark before moving on; the test window is evaluated only once, on the winner". After Stage 0, equal-weight was locked as the primary gate. `design.md` contains no numeric threshold. The numeric rule appears in `reports/cae_alloc_012.md`, labelled pre-registered but committed together with the test result: lock W=48, τ=1.5; GO if Δ(tilt − equal) > 0.10 and fold win rate > 50%. The 0.10 is the project-wide noise floor.

## Method

- Universe: 34 assets, 25 US equities (long-only) and 9 crypto (long/short), daily bars; five losing equities kept to limit survivorship memorisation.
- Carrier: TSMOM with L=120 / H=20; costs per side crypto 2 bps, equity 10 bps.
- Splits: A (primary) train 2018→2021-12-31, valid 2022→2023-12-31, test 2024-01-01→; B (ablation) shifted.
- Champion: gradient-boosted trees (HistGBR, max_depth 3, 200 iterations, learning rate 0.05) predict risk-adjusted forward return; weights ∝ softmax(z/τ), τ=1.5; rolling walk-forward, training window W≥48 rebalances (≥2.6y), V=6.

## Result

Frozen test 2024-01-11→2026-04-09, 7 folds (`reports/cae_alloc_012.md`, `reports/cae_alloc_014.md`):

| | Sharpe | Sortino | Annualised | MaxDD |
|---|---|---|---|---|
| Path B tilt | +0.645 | +0.755 | +24.2% | −38.9% |
| Equal-weight TSMOM (gate) | +0.517 | +0.606 | +19.9% | −49.5% |
| Buy-and-hold, equal-weight | +0.833 | +1.153 | +19.9% | −28.9% |

Δ Sharpe +0.129, fold win rate 71% (5/7); development Δ was +0.128. Sensitivity settings were all positive: W60 τ1.5 Δ+0.262. Binomial p(≥5/7)≈0.23.

## Verdict and what it changed

`Go`, limited to one axis: a soft weight tilt with diversification kept and direction fixed (`closure.md`). Closed axes: model stock picking and model direction (NoGo), RL (RL ≤ supervised), feature enrichment and temporal-window inputs (saturated), vol-parity (worse than equal-weight), concentrated tilt τ<0.75 (NoGo).

Limits stated in `closure.md`: this is a win inside the framework, not over the market — buy-and-hold had Sharpe 0.83 vs 0.65 for the tilt; the 7 folds are a small sample in a benign regime with no bear market; a cost stress test was not run; the edge is modest (+4.3%/yr) and supervised-specific. Proposed next step: forward monitoring. A later record in `design.md` rebuilt the inputs and reproduced the test readings bit-for-bit.

Multiple comparisons (a note appended to `closure.md` after closure): before the frozen test the campaign ran 12 development steps in about 14 hours, including sweeps of τ and the training window on validation data. The champion setting and the numeric GO rule were fixed after seeing those readings, and no multiple-comparison correction was applied. The frozen reading was taken once on the locked setting, so it is not inflated by that search; but with 7 folds (p≈0.23) it is one confirmation in the same direction as development, not a family-wise significant result. The same test window was later reused for one more candidate (`reports/cae_alloc_016.md`, NoGo), so it no longer counts as untouched.

## Sources

Source documents are mostly in Traditional Chinese. This campaign has no figures.

- [`design.md`](design.md) — frozen design, splits, benchmarks
- [`closure.md`](closure.md) — readings, limits, closed axes
- [`campaign.yaml`](campaign.yaml)
- [`research_tree.md`](research_tree.md)
- [`reports/cae_alloc_012.md`](reports/cae_alloc_012.md) — frozen test result
- [`reports/cae_alloc_014.md`](reports/cae_alloc_014.md) — Sortino, drawdown, buy-and-hold comparison
- [`reports/cae_alloc_000.md`](reports/cae_alloc_000.md) — Stage 0 benchmarks
- [`cae_alloc_012_frozen_test_v3.tsv`](cae_alloc_012_frozen_test_v3.tsv) — per-fold readings
