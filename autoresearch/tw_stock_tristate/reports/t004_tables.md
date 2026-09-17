# T004 tables (auto-generated 2026-09-17 01:54)

break-even lock rate 7.1% (L-OP02). A-turn = path max inside 09:31-10:30 >= +5% over close(t-1) -> a close 2% below that peak -> no close back above the peak within 30 minutes -> trigger at the next bar (<= 12:30). `ge_7_1pct` marks each year + when its rate reaches break-even. Fold TEST faces 2022-02-18..2022-10-31; 2022-11-01..2023-07-26; 2023-07-27..2024-04-17; 2024-04-18..2024-12-31. The spent face is cut at 2026-08-06 (later days are untouched).

## 1. p(lock | population), nested populations

| face | population | cells | share | p_lock | vs_break_even | ci5 | ci95 | fold_med | fold_q1 | folds | years | ge_7_1pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | all sampled cells | 52226 | 1 | 0.069 | -0.002 | 0.062 | 0.07 | 0.071 | 0.07 | 0.047 / 0.070 / 0.071 / 0.089 | 0.025 / 0.074 / 0.092 / 0.049 / 0.069 / 0.088 | -++--+ |
| dev | peak >= +5% before 10:30 | 10737 | 0.206 | 0.319 | 0.248 | 0.285 | 0.307 | 0.334 | 0.326 | 0.265 / 0.343 / 0.326 / 0.357 | 0.192 / 0.310 / 0.350 / 0.281 / 0.331 / 0.354 | ++++++ |
| dev |   + pullback >= 2% | 6393 | 0.122 | 0.113 | 0.042 | 0.096 | 0.114 | 0.09 | 0.086 | 0.071 / 0.086 / 0.095 / 0.122 | 0.071 / 0.114 / 0.155 / 0.069 / 0.099 / 0.113 | +++-++ |
| dev |   + failed rebound = A-TURN | 6029 | 0.115 | 0.107 | 0.036 | 0.093 | 0.111 | 0.087 | 0.081 | 0.073 / 0.080 / 0.093 / 0.111 | 0.073 / 0.109 / 0.143 / 0.070 / 0.096 / 0.102 | +++-++ |
| dev | A-TURN, peak is the day high [NOT pre-registered] | 1302 | 0.025 | 0.189 | 0.118 | 0.16 | 0.204 | 0.149 | 0.146 | 0.115 / 0.153 / 0.146 / 0.172 | 0.133 / 0.204 / 0.253 / 0.110 / 0.151 / 0.172 | ++++++ |
| spent2025 | all sampled cells | 16985 | 1 | 0.106 | 0.035 | 0.091 | 0.109 |  |  |  /  /  /  | 0.076 / 0.138 | ++ |
| spent2025 | peak >= +5% before 10:30 | 4721 | 0.278 | 0.366 | 0.295 | 0.325 | 0.363 |  |  |  /  /  /  | 0.333 / 0.390 | ++ |
| spent2025 |   + pullback >= 2% | 2658 | 0.157 | 0.113 | 0.042 | 0.104 | 0.131 |  |  |  /  /  /  | 0.096 / 0.125 | ++ |
| spent2025 |   + failed rebound = A-TURN | 2491 | 0.147 | 0.111 | 0.04 | 0.101 | 0.128 |  |  |  /  /  /  | 0.094 / 0.123 | ++ |
| spent2025 | A-TURN, peak is the day high [NOT pre-registered] | 589 | 0.035 | 0.195 | 0.124 | 0.168 | 0.235 |  |  |  /  /  /  | 0.186 / 0.200 | ++ |

## 2. Trigger composition by sampling basket

| face | basket | cells | triggers | trig_rate | p_lock_all | p_lock_trig |
|---|---|---|---|---|---|---|
| dev | gap top-10 | 14307 | 3470 | 0.242 | 0.183 | 0.117 |
| dev | prev-day sealed LU | 12710 | 3128 | 0.246 | 0.136 | 0.126 |
| dev | random pool 20 | 28606 | 647 | 0.023 | 0.008 | 0.067 |
| spent2025 | gap top-10 | 3640 | 1007 | 0.277 | 0.268 | 0.119 |
| spent2025 | prev-day sealed LU | 7253 | 1629 | 0.225 | 0.149 | 0.119 |
| spent2025 | random pool 20 | 7280 | 254 | 0.035 | 0.019 | 0.095 |

## 3. N1 note

§4.5's N1 (same name, same day, random minute) is degenerate: `lock` is a whole-day flag, so every minute of a (day, sym) carries the same value and N1 equals the trigger row exactly. The nested populations in table 1 are the informative reference.
