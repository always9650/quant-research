# T002 tables (auto-generated 2026-09-17 00:34)

draws 200, seed 0; costs 43.5 / 32.1 / 23.0 bps; slippage line = 0.5 rs(entry window) + 0.5 rs(exit window); fold TEST faces 2022-02-18..2022-10-31; 2022-11-01..2023-07-26; 2023-07-27..2024-04-17; 2024-04-18..2024-12-31.

## 0. 0050 sanity vs tw_xsec A′ §1.3

| series | DEV mean bps/day | full-span mean bps/day | A′ §1.3 (full span) | per-fold TEST %/yr | per-fold inner-val %/yr | A′ per-fold (inner-val) |
|---|---|---|---|---|---|---|
| 0050 24h close-close | +8.77 (n=1429) | +11.31 (n=1803) | +11.31 | -50.1 / +43.2 / +34.2 / +37.5 | +10.8 / -42.4 / +33.9 / +31.7 | +10.5 / -48.1 / +33.8 / +25.7 |
| 0050 same window o/n | +5.64 (n=1429) | +8.61 (n=1796) | +8.61 | -29.5 / +18.9 / +23.2 / +17.3 | +11.7 / -34.4 / +17.8 / +25.5 | +11.7 / -34.4 / +17.8 / +25.5 |

## 1.dev cache

pool-level double-sided lock exclusion (§3.4 / red line 4): hygiene 230.5 names/day, of which 0.20 (0.09%) were sealed at a limit before 09:30 and are never sampled; the day-trade pool 145.0 names/day.

cells 54,515; days 1431 2019-01-29..2024-12-31; names/day 38.1 (hygiene 20.0, day-trade 20.0); bars/cell 230; median rs 22 bps.

### leakage audit

| audit (L-S3-01) | result |
|---|---|
| drawn trigger minute inside 09:31-11:30 | 100% of draws |
| entry bar STRICTLY after the drawn minute | 100% of draws |
| stop trigger bar strictly after the entry bar | 100% of arm-draws |
| stop fill bar strictly after the trigger bar | 100% of arm-draws |
| stop trigger bars are all before 13:00 (the VWAP exit window is never pre-empted) | 100% by construction |
| stop fills that land inside 13:00-13:25 (trigger before 13:00, next print after it) | 0.14% of stops |
| fill price differs from the triggering bar's low (the stop price is NOT assumed filled) | 60.1% of stops |
| previous close / limit prices | 1min track (`tw_min_close_panel.pkl` via `handbook_pool`), same track as every price in the cache (L-OP07 / L-TSM12) |
| time windows | `ts::time` only, no bar ordinals, no tz conversion |

## 1.spent2025 cache

pool-level double-sided lock exclusion (§3.4 / red line 4): hygiene 248.4 names/day, of which 1.53 (0.62%) were sealed at a limit before 09:30 and are never sampled; the day-trade pool 177.1 names/day.

cells 13,945; days 365 2025-01-02..2026-08-06; names/day 38.2 (hygiene 19.9, day-trade 19.9); bars/cell 232; median rs 24 bps.

## 2. DEV grid — gross and net (bps/trade-day, equal weight over the day's names)

| pool | mode | arm | gross | CI5 | CI95 | pct_d_pos | fold_med | fold_Q1 | folds | draw_p5_p95 | net@43.5 | net@43.5_Q1 | net@43.5_slip | net@32.1 | net@23.0 | slip_bps | signs | yrs 19-24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hygiene_rand20 | weighted | (a) entry-bar low + trail | -0.8 | -0.9 | -0.6 | 0.358 | -0.7 | -0.7 | -1 / -0 / -1 / -1 | -1.2 / -0.2 | -44.2 | -44.2 | -72.1 | -32.8 | -23.7 | 27.9 | −−−−−− | -1 / -1 / -1 / -1 / -0 / -1 |
| hygiene_rand20 | weighted | (b) -2% + trail | -1.9 | -2.3 | -1.4 | 0.419 | -1.7 | -1.7 | -2 / -0 / -2 / -3 | -2.5 / -0.8 | -45.2 | -45.2 | -72.4 | -33.8 | -24.7 | 27.2 | −−−−−− | -2 / -1 / -3 / -2 / -1 / -3 |
| hygiene_rand20 | weighted | (c) -2 ticks fixed | -4.2 | -5.2 | -3.3 | 0.375 | -4.2 | -5.2 | -3 / -2 / -5 / -7 | -5.4 / -3.1 | -47.7 | -48.7 | -74.8 | -36.3 | -27.1 | 27.2 | −−−−−− | -4 / -3 / -6 / -3 / -3 / -7 |
| hygiene_rand20 | weighted | (b0) -2% fixed, no trail [NOT pre-registered] | -13.5 | -16 | -11.3 | 0.416 | -12.4 | -14.9 | -10 / -8 / -15 / -20 | -13.8 / -11.3 | -55.9 | -58.4 | -81.2 | -44.5 | -35.4 | 25.3 | −−−−−− | -10 / -13 / -18 / -10 / -11 / -19 |
| hygiene_rand20 | weighted | hold to 13:00-13:25 VWAP | -16.5 | -19.6 | -13.7 | 0.426 | -14.6 | -16.8 | -13 / -10 / -17 / -22 | -15.7 / -13.6 | -58.1 | -60.3 | -82.3 | -46.7 | -37.6 | 24.2 | −−−−−− | -11 / -17 / -24 / -13 / -12 / -20 |
| daytrade_rand20 | weighted | (a) entry-bar low + trail | -1 | -1.2 | -0.8 | 0.366 | -1.1 | -1.2 | -1 / -0 / -1 / -1 | -1.5 / -0.4 | -44.6 | -44.7 | -77.9 | -33.2 | -24.1 | 33.3 | −−−−−− | -1 / -1 / -2 / -1 / -0 / -1 |
| daytrade_rand20 | weighted | (b) -2% + trail | -2.3 | -2.8 | -1.8 | 0.411 | -2.6 | -2.8 | -3 / -0 / -2 / -4 | -3.3 / -1.5 | -46.1 | -46.3 | -78.5 | -34.7 | -25.6 | 32.4 | −−−−−− | -2 / -1 / -4 / -2 / -1 / -3 |
| daytrade_rand20 | weighted | (c) -2 ticks fixed | -5 | -6.1 | -4.1 | 0.383 | -5.4 | -6.9 | -4 / -3 / -7 / -9 | -6.6 / -4.2 | -48.9 | -50.4 | -81.2 | -37.5 | -28.3 | 32.4 | −−−−−− | -5 / -2 / -6 / -4 / -5 / -8 |
| daytrade_rand20 | weighted | (b0) -2% fixed, no trail [NOT pre-registered] | -16.8 | -19.6 | -14 | 0.415 | -16.3 | -19.3 | -13 / -10 / -19 / -25 | -17.7 / -14.9 | -59.8 | -62.8 | -90 | -48.4 | -39.2 | 30.2 | −−−−−− | -14 / -14 / -22 / -12 / -15 / -23 |
| daytrade_rand20 | weighted | hold to 13:00-13:25 VWAP | -21.4 | -25.4 | -18 | 0.426 | -20.8 | -21.6 | -20 / -12 / -22 / -28 | -22.2 / -19.5 | -64.3 | -65.1 | -92.9 | -52.9 | -43.8 | 28.6 | −−−−−− | -17 / -21 / -30 / -18 / -17 / -26 |
| hygiene_rand20 | uniform | (a) entry-bar low + trail | -0.7 | -0.8 | -0.5 | 0.375 | -0.8 | -0.8 | -1 / -0 / -1 / -1 | -1.1 / -0.1 | -44.3 | -44.3 | -69.7 | -32.9 | -23.7 | 25.4 | −−−−−− | -1 / -0 / -1 / -1 / -0 / -1 |
| hygiene_rand20 | uniform | (b) -2% + trail | -1.6 | -2 | -1.3 | 0.41 | -1.9 | -1.9 | -2 / -0 / -2 / -2 | -2.6 / -0.9 | -45.4 | -45.4 | -70.2 | -34 | -24.9 | 24.8 | −−−−−− | -1 / -1 / -3 / -2 / -1 / -2 |
| hygiene_rand20 | uniform | (c) -2 ticks fixed | -4.2 | -5.1 | -3.4 | 0.386 | -3.9 | -5.5 | -2 / -2 / -5 / -7 | -5.1 / -3.0 | -47.4 | -49 | -72.4 | -36 | -26.8 | 25 | −−−−−− | -4 / -4 / -6 / -2 / -3 / -6 |
| hygiene_rand20 | uniform | (b0) -2% fixed, no trail [NOT pre-registered] | -12.7 | -14.9 | -10.6 | 0.416 | -11.4 | -13.8 | -7 / -9 / -14 / -19 | -12.5 / -10.3 | -54.9 | -57.3 | -77.8 | -43.5 | -34.4 | 22.9 | −−−−−− | -8 / -14 / -18 / -8 / -11 / -17 |
| hygiene_rand20 | uniform | hold to 13:00-13:25 VWAP | -14.7 | -17.3 | -12.3 | 0.424 | -12.5 | -14.9 | -9 / -10 / -15 / -20 | -13.6 / -11.6 | -56 | -58.4 | -78.4 | -44.6 | -35.5 | 22.4 | −−−−−− | -9 / -17 / -22 / -10 / -12 / -18 |
| daytrade_rand20 | uniform | (a) entry-bar low + trail | -0.9 | -1 | -0.7 | 0.378 | -1 | -1 | -1 / -0 / -1 / -1 | -1.4 / -0.4 | -44.5 | -44.5 | -74.8 | -33.1 | -24 | 30.2 | −−−−−− | -1 / -0 / -2 / -1 / -1 / -1 |
| daytrade_rand20 | uniform | (b) -2% + trail | -2 | -2.4 | -1.6 | 0.426 | -2.7 | -2.7 | -3 / -0 / -3 / -3 | -3.1 / -1.6 | -46.2 | -46.2 | -75.7 | -34.8 | -25.6 | 29.5 | −−−−−− | -2 / -1 / -3 / -2 / -1 / -3 |
| daytrade_rand20 | uniform | (c) -2 ticks fixed | -5.1 | -6.1 | -4.2 | 0.371 | -5.5 | -7.1 | -3 / -4 / -7 / -8 | -6.8 / -4.5 | -49 | -50.6 | -78.4 | -37.6 | -28.5 | 29.5 | −−−−−− | -5 / -3 / -6 / -3 / -5 / -8 |
| daytrade_rand20 | uniform | (b0) -2% fixed, no trail [NOT pre-registered] | -16.1 | -18.9 | -13.7 | 0.414 | -14.2 | -16.9 | -11 / -11 / -17 / -24 | -15.9 / -13.2 | -57.7 | -60.4 | -85.9 | -46.3 | -37.1 | 28.2 | −−−−−− | -13 / -15 / -22 / -10 / -15 / -21 |
| daytrade_rand20 | uniform | hold to 13:00-13:25 VWAP | -19.4 | -22.5 | -16.6 | 0.419 | -17.5 | -18.7 | -16 / -13 / -19 / -26 | -18.9 / -16.3 | -61 | -62.2 | -88 | -49.6 | -40.5 | 27 | −−−−−− | -14 / -20 / -27 / -15 / -16 / -23 |

## 3. Exit diagnostics (mean over draws)

| pool | mode | arm | trades | stop_rate | hold_min | cost_mult_med | cost_ge_gross | zero_gross | limit_touch | fill_vs_stop_bps | no_next_fills |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hygiene_rand20 | weighted | (a) entry-bar low + trail | 28620 | 1 | 2 | 3.4 | 0.888 | 0.425 | 0.025 | 1.7 | 0 |
| hygiene_rand20 | weighted | (b) -2% + trail | 28620 | 1 | 11 | 1.95 | 0.746 | 0.275 | 0.025 | 3.6 | 0 |
| hygiene_rand20 | weighted | (c) -2 ticks fixed | 28620 | 0.722 | 27.7 | 1.27 | 0.622 | 0.053 | 0.025 | 4 | 0 |
| hygiene_rand20 | weighted | (b0) -2% fixed, no trail [NOT pre-registered] | 28620 | 0.136 | 169 | 0.62 | 0.35 | 0.005 | 0.025 | -2.4 | 0 |
| hygiene_rand20 | weighted | hold to 13:00-13:25 VWAP | 28620 | 0 | 179.4 | 0.64 | 0.357 | 0.005 | 0.025 |  | 0 |
| daytrade_rand20 | weighted | (a) entry-bar low + trail | 28600 | 1 | 2 | 2.88 | 0.858 | 0.38 | 0.025 | 1.1 | 0 |
| daytrade_rand20 | weighted | (b) -2% + trail | 28600 | 1 | 11 | 1.49 | 0.681 | 0.228 | 0.025 | 2.8 | 0 |
| daytrade_rand20 | weighted | (c) -2 ticks fixed | 28600 | 0.78 | 18.9 | 1.14 | 0.571 | 0.054 | 0.025 | 3.2 | 0 |
| daytrade_rand20 | weighted | (b0) -2% fixed, no trail [NOT pre-registered] | 28600 | 0.186 | 164.3 | 0.46 | 0.261 | 0.002 | 0.025 | -3.1 | 0 |
| daytrade_rand20 | weighted | hold to 13:00-13:25 VWAP | 28600 | 0 | 179.4 | 0.48 | 0.269 | 0.002 | 0.025 |  | 0 |
| hygiene_rand20 | uniform | (a) entry-bar low + trail | 28620 | 1 | 2 | 3.65 | 0.902 | 0.446 | 0.024 | 1.7 | 0 |
| hygiene_rand20 | uniform | (b) -2% + trail | 28620 | 1 | 11 | 2.16 | 0.777 | 0.297 | 0.024 | 3.8 | 0 |
| hygiene_rand20 | uniform | (c) -2 ticks fixed | 28620 | 0.696 | 33.8 | 1.32 | 0.64 | 0.052 | 0.024 | 4.4 | 0 |
| hygiene_rand20 | uniform | (b0) -2% fixed, no trail [NOT pre-registered] | 28620 | 0.111 | 140.1 | 0.7 | 0.387 | 0.006 | 0.024 | -2.3 | 0 |
| hygiene_rand20 | uniform | hold to 13:00-13:25 VWAP | 28620 | 0 | 148.2 | 0.72 | 0.392 | 0.006 | 0.024 |  | 0 |
| daytrade_rand20 | uniform | (a) entry-bar low + trail | 28600 | 1 | 2 | 3.14 | 0.878 | 0.405 | 0.024 | 1.1 | 0 |
| daytrade_rand20 | uniform | (b) -2% + trail | 28600 | 1 | 11 | 1.68 | 0.718 | 0.251 | 0.024 | 2.9 | 0 |
| daytrade_rand20 | uniform | (c) -2 ticks fixed | 28600 | 0.756 | 22.8 | 1.17 | 0.587 | 0.052 | 0.024 | 3.6 | 0 |
| daytrade_rand20 | uniform | (b0) -2% fixed, no trail [NOT pre-registered] | 28600 | 0.152 | 137.1 | 0.52 | 0.296 | 0.003 | 0.024 | -2.9 | 0 |
| daytrade_rand20 | uniform | hold to 13:00-13:25 VWAP | 28600 | 0 | 148.2 | 0.54 | 0.302 | 0.003 | 0.024 |  | 0 |

## 4. rule − hold vs two within-day permutation nulls (perm_* = exit MINUTE permuted; dur_* = holding DURATION permuted, the same-exposure null)

| pool | mode | arm | delta_mean | delta_fold_med | delta_fold_Q1 | folds | CI5 | CI95 | perm_p5 | perm_p50 | perm_p95 | vs_p95 | dur_p5 | dur_p50 | dur_p95 | vs_dur_p95 | signs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hygiene_rand20 | weighted | (a) entry-bar low + trail | 15.7 | 14 | 11.8 | +12 / +10 / +16 / +21 | 12.9 | 18.5 | 6.2 | 7.4 | 8.6 | 5.3 | 13.4 | 14.4 | 15.5 | -1.6 | ++++++ |
| hygiene_rand20 | weighted | (b) -2% + trail | 14.6 | 13 | 10.8 | +11 / +10 / +15 / +19 | 12.1 | 17.3 | 7.2 | 8.3 | 9.6 | 3.3 | 12.9 | 13.8 | 14.7 | -1.8 | ++++++ |
| hygiene_rand20 | weighted | (c) -2 ticks fixed | 12.3 | 10.5 | 9.4 | +9 / +8 / +12 / +15 | 10.2 | 14.7 | 5.3 | 6.4 | 7.6 | 2.9 | 11.6 | 12.7 | 14.1 | -3.6 | ++++++ |
| hygiene_rand20 | weighted | (b0) -2% fixed, no trail [NOT pre-registered] | 3 | 1.8 | 1.7 | +3 / +2 / +2 / +2 | 2.1 | 3.9 | 1.1 | 1.6 | 2.1 | -0.3 | 2.2 | 2.8 | 3.3 | -1.5 | ++++++ |
| daytrade_rand20 | weighted | (a) entry-bar low + trail | 20.4 | 19.7 | 18.8 | +19 / +12 / +21 / +27 | 17.2 | 24 | 8.6 | 10.1 | 11.5 | 8.2 | 19.2 | 20.4 | 21.6 | -1.9 | ++++++ |
| daytrade_rand20 | weighted | (b) -2% + trail | 19 | 18.2 | 17.1 | +17 / +12 / +19 / +25 | 16.1 | 22.5 | 9.6 | 11.4 | 12.9 | 5.3 | 18.4 | 19.6 | 20.7 | -2.5 | ++++++ |
| daytrade_rand20 | weighted | (c) -2 ticks fixed | 16.3 | 15.4 | 14.8 | +16 / +9 / +15 / +20 | 13.7 | 18.9 | 7.9 | 9.2 | 10.7 | 4.8 | 17.5 | 19.1 | 20.6 | -5.1 | ++++++ |
| daytrade_rand20 | weighted | (b0) -2% fixed, no trail [NOT pre-registered] | 4.6 | 3 | 2.3 | +7 / +2 / +2 / +4 | 3.4 | 5.8 | 2.1 | 2.9 | 3.6 | -0.6 | 4 | 4.8 | 5.7 | -2.7 | ++++++ |
| hygiene_rand20 | uniform | (a) entry-bar low + trail | 14.1 | 12.1 | 10 | +8 / +10 / +14 / +19 | 11.7 | 16.8 | 5.3 | 6.5 | 7.7 | 4.4 | 11.5 | 12.5 | 13.4 | -1.3 | ++++++ |
| hygiene_rand20 | uniform | (b) -2% + trail | 13.1 | 11.5 | 10 | +7 / +10 / +13 / +18 | 11.1 | 15.5 | 5.9 | 7.1 | 8.3 | 3.2 | 11 | 12.2 | 13.2 | -1.7 | ++++++ |
| hygiene_rand20 | uniform | (c) -2 ticks fixed | 10.5 | 8.8 | 8.3 | +7 / +8 / +9 / +13 | 8.9 | 12.6 | 4.4 | 5.4 | 6.3 | 2.6 | 9.2 | 10.7 | 11.9 | -3.1 | ++++++ |
| hygiene_rand20 | uniform | (b0) -2% fixed, no trail [NOT pre-registered] | 2 | 1.2 | 1.1 | +2 / +1 / +1 / +1 | 1.3 | 2.7 | 0.6 | 1 | 1.4 | -0.2 | 1.5 | 2 | 2.4 | -1.3 | ++++++ |
| daytrade_rand20 | uniform | (a) entry-bar low + trail | 18.5 | 16.5 | 15.3 | +15 / +13 / +18 / +25 | 15.8 | 21.4 | 7 | 8.3 | 9.4 | 7 | 15.9 | 17 | 18.4 | -2 | ++++++ |
| daytrade_rand20 | uniform | (b) -2% + trail | 17.4 | 14.8 | 13.5 | +14 / +13 / +16 / +24 | 14.7 | 20 | 7.7 | 9 | 10.4 | 4.4 | 14.9 | 16 | 17.3 | -2.5 | ++++++ |
| daytrade_rand20 | uniform | (c) -2 ticks fixed | 14.3 | 12.2 | 11.7 | +13 / +9 / +12 / +18 | 12.3 | 16.9 | 6.1 | 7.4 | 8.5 | 3.7 | 14.8 | 16.2 | 17.5 | -5.3 | ++++++ |
| daytrade_rand20 | uniform | (b0) -2% fixed, no trail [NOT pre-registered] | 3.3 | 2.2 | 1.9 | +5 / +2 / +2 / +3 | 2.4 | 4.2 | 1.4 | 2 | 2.5 | -0.3 | 3 | 3.5 | 4.2 | -1.9 | ++++++ |

## 5. Entry-window drift vs the M000 §4.1 band (hold arm, gross)

| pool | mode | entry_window | trades_per_draw | hold_gross | m000_band | diff |
|---|---|---|---|---|---|---|
| hygiene_rand20 | weighted | c03 (30..59) | 14287 | -19 | -19.5 | 0.5 |
| hygiene_rand20 | weighted | c04 (60..89) | 6812 | -15.7 | -15.8 | 0.1 |
| hygiene_rand20 | weighted | c05 (90..119) | 4187 | -13.4 | -12.9 | -0.5 |
| hygiene_rand20 | weighted | c06 (120..149) | 3186 | -11.1 | -11.3 | 0.2 |
| daytrade_rand20 | weighted | c03 (30..59) | 14278 | -24.5 | -27 | 2.5 |
| daytrade_rand20 | weighted | c04 (60..89) | 6808 | -20.6 | -22.1 | 1.5 |
| daytrade_rand20 | weighted | c05 (90..119) | 4181 | -17.7 | -18.5 | 0.8 |
| daytrade_rand20 | weighted | c06 (120..149) | 3186 | -15.8 | -16.5 | 0.7 |
| hygiene_rand20 | uniform | c03 (30..59) | 6867 | -18.7 | -19.5 | 0.8 |
| hygiene_rand20 | uniform | c04 (60..89) | 7141 | -15.9 | -15.8 | -0.1 |
| hygiene_rand20 | uniform | c05 (90..119) | 7144 | -13.2 | -12.9 | -0.3 |
| hygiene_rand20 | uniform | c06 (120..149) | 7138 | -11.4 | -11.3 | -0.1 |
| daytrade_rand20 | uniform | c03 (30..59) | 6868 | -24.4 | -27 | 2.6 |
| daytrade_rand20 | uniform | c04 (60..89) | 7133 | -20.7 | -22.1 | 1.4 |
| daytrade_rand20 | uniform | c05 (90..119) | 7134 | -17.8 | -18.5 | 0.7 |
| daytrade_rand20 | uniform | c06 (120..149) | 7131 | -15.7 | -16.5 | 0.8 |

## 6. Spent face 2025-01-02..2026-08-06 (gross, per year)

| pool | mode | arm | mean | 2025 | 2026 | net43_5 |
|---|---|---|---|---|---|---|
| hygiene_rand20 | weighted | (a) entry-bar low + trail | -1.2 | -1 | -1.4 | -44.7 |
| hygiene_rand20 | weighted | (b) -2% + trail | -3.1 | -2.7 | -3.9 | -46.6 |
| hygiene_rand20 | weighted | (c) -2 ticks fixed | -4.5 | -5.1 | -3.4 | -48 |
| hygiene_rand20 | weighted | (b0) -2% fixed, no trail [NOT pre-registered] | -13.5 | -14.9 | -11.4 | -57 |
| hygiene_rand20 | weighted | hold to 13:00-13:25 VWAP | -15.2 | -16.9 | -12.5 | -58.7 |
| daytrade_rand20 | weighted | (a) entry-bar low + trail | -1.1 | -0.9 | -1.5 | -44.6 |
| daytrade_rand20 | weighted | (b) -2% + trail | -3.3 | -2.5 | -4.6 | -46.8 |
| daytrade_rand20 | weighted | (c) -2 ticks fixed | -5.6 | -5.8 | -5.1 | -49.1 |
| daytrade_rand20 | weighted | (b0) -2% fixed, no trail [NOT pre-registered] | -15.1 | -15.2 | -15.1 | -58.6 |
| daytrade_rand20 | weighted | hold to 13:00-13:25 VWAP | -17 | -16.7 | -17.4 | -60.5 |
| hygiene_rand20 | uniform | (a) entry-bar low + trail | -0.9 | -0.8 | -1.1 | -44.4 |
| hygiene_rand20 | uniform | (b) -2% + trail | -2.4 | -2.1 | -2.8 | -45.9 |
| hygiene_rand20 | uniform | (c) -2 ticks fixed | -4.3 | -4.9 | -3.4 | -47.8 |
| hygiene_rand20 | uniform | (b0) -2% fixed, no trail [NOT pre-registered] | -11.5 | -13.3 | -8.8 | -55 |
| hygiene_rand20 | uniform | hold to 13:00-13:25 VWAP | -12.4 | -14.6 | -9 | -55.9 |
| daytrade_rand20 | uniform | (a) entry-bar low + trail | -1.1 | -0.9 | -1.3 | -44.6 |
| daytrade_rand20 | uniform | (b) -2% + trail | -2.7 | -2.1 | -3.6 | -46.2 |
| daytrade_rand20 | uniform | (c) -2 ticks fixed | -5.5 | -5.7 | -5.3 | -49 |
| daytrade_rand20 | uniform | (b0) -2% fixed, no trail [NOT pre-registered] | -12.8 | -13.3 | -12.2 | -56.3 |
| daytrade_rand20 | uniform | hold to 13:00-13:25 VWAP | -13.8 | -14.3 | -13 | -57.3 |
