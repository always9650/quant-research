# well_carry2 — Cross-sectional funding carry on nine crypto perpetuals

Verdict `GateFail` (failed its pre-registered gate), stage `confirmatory`. All figures are historical simulations on past data; none is live trading.

## Question

The parent campaign (`well_carry1`) earned +12.2% a year collecting funding on hedged positions (short perpetual, long spot) whenever a coin's 7-day average funding rate exceeded τ = 1.5 bp per 8 h. Does that return come from *whom* you collect from (ranking coins) or *when* (timing the funding level)? Only coin selection changed: threshold → top-k cross-sectional rank.

## Pre-registered criteria

Frozen in `design.md` §6.4 before any result; the main arm X1_3 (top-3) had to pass all of:

1. pre-stress annualised return ≥ +15.9% (P-1)
2. daily correlation with W1v2 (an existing momentum strategy) ≤ 0.15 (P-2)
3. post-stress daily Sharpe ≥ 2.0 (P-3)
4. annualised return > random-3 null p95 (P-8)
5. kill conditions K1 (exchange-credit haircut) and K2 (≥ 90% of carry from 2021) not firing.

The card's falsification line: "Sharpe after modelling < 1.0". The derivation of +15.9% turned out to rest on a wrong premise (the parent was already a nine-coin basket); the threshold was kept as frozen (`design.md` §4.1).

## Method

- Universe U9: nine crypto perpetuals, 4-hour decisions, development window (before 2024-12-11).
- Signal: mean of the last 21 settled funding rates. Enter at rank ≤ k; exit at rank > 2k after ≥ 42 bars (7 days). k = 3 matches the parent's capital in use (0.3333 vs 0.3386).
- Null: random entry, 200 draws; exits keep the real rank band, so the gap is a lower bound.
- Costs: perpetual maker 2 bps, spot 10 bps per leg; 24 bps round trip.
- Stress, yearly on the worst day: 3σ funding reversal × 3 settlements plus the worst observed 4-hour basis gap.

## Result

| | X1_3 | X0 (parent rule re-run) | random-3 null |
|---|---|---|---|
| Annualised, pre-stress | +6.34% | +12.18% | median +5.98%, p95 +6.22%, max +6.32% |
| Capital in use | 0.3530 | 0.3386 | — |
| Sharpe, pre-stress | 7.379 | 7.570 | — |
| Sharpe, post-stress | **0.9987** | 2.2328 | — |
| Annualised, post-stress | +3.34% | +8.97% | — |

Pre-stress Sharpe: `reports/wcr2_p2_verdict.md`; rest: `closure.md` (the brief rounds 2.2328 to 2.23).

Gain per unit of capital vs. null: 1.39× (k=1), 1.18× (k=2), 1.06× (k=3), 1.02× (k=5). Correlation with W1v2 +0.039; K1 break-even haircut 9.0% of capital (1.4× the 6.25%/yr reference); 2021 share 46.9%. Frozen predictions: 4 hit, 3 missed, 1 partial.

## Verdict and what it changed

`GateFail`: P-1 and P-3 missed; no kill condition fired. The stressed Sharpe 0.9987 also meets the card's falsification line (< 1.0). An early draft rounded it to "1.00", hiding that; it is now reported to four decimals. The closure records that this line was never written into `design.md` as a named gate.

The ranking signal exists (X1_3 beat the null's 200-draw maximum) but concentrates in the top coin and dilutes as k grows. At about one-third capital it adds +6.1% per unit of capital (lower bound), which does not recover the 5.84 percentage points of annual return lost by abandoning timing. Closed: ranking at this scale. Opened: timing (dynamic τ, funding regimes, negative-funding side, margin minimisation). A later bug fix in a helper outside the gates, with criteria unchanged, did not move the main readings.

![Verdict diagnostic: return per unit of capital and Sharpe before/after stress](reports/wcr2_fig_verdict.png)

## Sources

Source documents are mostly in Traditional Chinese.

- [`closure.md`](closure.md) — readings, predictions vs. outcomes, consequences
- [`design.md`](design.md) — frozen design, gate, stress model
- [`campaign.yaml`](campaign.yaml)
- [`reports/brief.md`](reports/brief.md) — one-page brief
- [`reports/wcr2_p2_verdict.md`](reports/wcr2_p2_verdict.md) — stress, independence, verdict
- [`reports/wcr2_p1_xsec.md`](reports/wcr2_p1_xsec.md) — top-k arms and random-k null
- [`reports/wcr2_k1_haircut.md`](reports/wcr2_k1_haircut.md) — credit-haircut kill check
- [`reports/wcr2_p0_baseline.md`](reports/wcr2_p0_baseline.md) — parent re-run
- [`../GLOSSARY.md`](../GLOSSARY.md) — codenames
- Figures: [`reports/wcr2_fig_cum_vs_null.png`](reports/wcr2_fig_cum_vs_null.png) · [`reports/wcr2_fig_yearly.png`](reports/wcr2_fig_yearly.png) · [`reports/wcr2_fig_verdict.png`](reports/wcr2_fig_verdict.png)
