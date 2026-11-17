# btcusdt_1min_frozen_test — Two BTC 1-minute champions fail on held-out data

Verdict `NoGo`, stage `confirmatory`. All figures are historical simulations on past data; none is live trading.

## Question

Do the two best BTCUSDT 1-minute strategies from earlier campaigns, R-CT01 and R-DC01 (deployment-candidate recipe IDs), keep their edge on a held-out period never used for development?

## Pre-registered criteria

No numeric pass/fail threshold was written down, and there is no separate design file. What was frozen before the read was the setup, described as "zero new degrees of freedom" (`report.md`): the existing fold-3 model, thresholds re-derived from published values (R-CT01 τ = 0.645, R-DC01 τ = 0.627), costs of 2 bps and 10 bps round trip, no retraining inside the window, and a single-use lock (the script refuses to run once `results_ft.tsv` exists). The retraining read (Read #2) was added afterwards; the report first listed it as out of scope.

## Method

- Data: BTCUSDT 1-minute bars, 2022-01-01 → 2025-05-02 (1,217 days, 1,752,341 bars).
- Model: a gradient-boosted tree classifier (HGB) predicting the direction of the next 60 minutes. A bar triggers an entry when the model's confidence is at least τ; consecutive signals count as one entry. Exit 60 bars later at the Close.
- R-CT01 sets τ from an isotonic calibration of the score (target 0.5107). R-DC01 uses a higher-capacity threshold set by a cap on selected bars (1372).
- Costs: "mk2" = 2 bps round trip (maker, optimistic); "tk10" = 10 bps (taker, stress). Fills are not modelled.
- Portfolio: non-overlapping trades, full compounding, no leverage.
- Read #2 (R-CT01 only): retrain every 115,000 bars (~80 days), 16 folds.

## Result

| Strategy | Cost | Sharpe | CAGR % | Max DD % | PF | Event median (bps) | Trades |
|---|---|---|---|---|---|---|---|
| R-CT01 static | mk2 | +0.049 | +1.01 | +24.86 | +1.006 | +1.10 | 2577 |
| R-CT01 static | tk10 | -2.928 | -45.59 | +88.17 | +0.715 | -6.90 | 2577 |
| R-DC01 static | mk2 | -0.250 | -5.74 | +49.85 | +0.978 | +0.95 | 4015 |
| R-DC01 static | tk10 | -4.244 | -64.05 | +97.23 | +0.681 | -7.05 | 4015 |
| R-CT01 retrained | mk2 | -0.683 | -10.55 | +36.06 | +0.892 | +4.74 | 1224 |
| R-CT01 retrained | tk10 | -2.392 | -33.32 | +74.95 | +0.656 | -3.26 | 1224 |

Static rows: `results_ft.tsv`; retrained rows: `results_ft_retrain.tsv` (both FULL period). `report.md` and the top-level README round some values (e.g. Sharpe −2.93, −4.24).

The per-event median fell from roughly +7.4 to +8.3 bps in development (`report.md`) to +1.10 / +0.95 bps. Retraining lifted it to +4.74 bps, but the left tail stayed (event Q1 -33.03 bps) and the profit factor fell below 1. In the confidence-bin diagnostic (`results_ft_bins.tsv`), the static model's most confident bars were wrong more often than right after 2022: hit rates 0.4781, 0.4306, 0.3784 for bins from 0.70 to 0.85.

## Verdict and what it changed

`NoGo`. Neither strategy shows a tradable edge on the held-out period, and retraining did not restore it: the edge looks gone, not merely stale. Lesson L-FT01 records that the 2022+ window is now spent; any later tuning or point selection on it is in-sample.

## Sources

Source documents are mostly in Traditional Chinese. This campaign has no figures.

- [`report.md`](report.md) — full readings
- [`campaign.yaml`](campaign.yaml)
- [`results_ft.tsv`](results_ft.tsv), [`results_ft_trades.tsv`](results_ft_trades.tsv) — Read #1
- [`results_ft_retrain.tsv`](results_ft_retrain.tsv), [`results_ft_retrain_folds.tsv`](results_ft_retrain_folds.tsv) — Read #2
- [`results_ft_bins.tsv`](results_ft_bins.tsv) — confidence-bin diagnostic
- [`results_devwin_tau.tsv`](results_devwin_tau.tsv), [`results_devwin_bins.tsv`](results_devwin_bins.tsv) — training-window ablation (development data only)
- [`../btcusdt_1min_calib_tape/`](../btcusdt_1min_calib_tape/) — parent campaign that established R-CT01
- [`../btcusdt_1min_gbdt_extremum/`](../btcusdt_1min_gbdt_extremum/) — campaign that established R-DC01
