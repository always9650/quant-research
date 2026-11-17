# RLHF_Quant

A multi-market quantitative research platform. It started as a reinforcement-learning
trading system (PPO with action masking, Transformer/LSTM state encoders, reward
shaping from expert feedback) and grew into a broader research workbench covering
supervised labelling, execution, representation learning and cross-sectional studies.

Markets studied:

- **Crypto** — BTCUSDT 1-minute bars (the original and largest line of work), plus
  15-minute / 4-hour / daily variants and a multi-asset crypto pool
- **Taiwan equities** — intraday (day-trading and swing) and daily cross-sectional studies
- **FX** — hourly and 15-minute session/hand-off studies
- **Cross-asset** — daily macro and cross-asset allocation probes

The repository is as much a research log as it is code: about 100 research campaigns,
each with a frozen design, structured per-trial results, a report and a verdict.
Most verdicts are negative (`NoGo`, `GateFail`); they are kept on purpose, because a
documented null is what closes a research axis.

## How the research is organised

All research lives under [`autoresearch/`](autoresearch/). Each campaign is a directory with:

| File | Purpose |
|---|---|
| `campaign.yaml` | Coordinates: id, universe, family, stage (`exploratory` / `confirmatory`), parent campaigns, platform version, status, verdict, lessons. Schema: [`autoresearch/schemas/campaign.schema.yaml`](autoresearch/schemas/campaign.schema.yaml) |
| `design.md` | The hypothesis card, **pre-registered** before the first result: question, method, frozen predictions and kill conditions |
| results (`*.tsv` / `*.json`) | One structured record per trial, with code hash, data hash and platform version |
| `reports/` | Short brief plus full report, with the standard figures (cumulative net vs. null band, per-fold bars, verdict diagnostic) |
| `closure.md` | Predictions checked one by one (hit / miss), the verdict, and what it changed |

Lessons that survive review are collected in [`autoresearch/lessons.yaml`](autoresearch/lessons.yaml)
(schema: [`autoresearch/schemas/lessons.schema.yaml`](autoresearch/schemas/lessons.schema.yaml)).
Entry points for reading:

- [`autoresearch/index.md`](autoresearch/index.md) — generated index of all campaigns, by universe
- [`autoresearch/GLOSSARY.md`](autoresearch/GLOSSARY.md) — campaign codes and abbreviations
- [`autoresearch/principles/`](autoresearch/principles/) — evidence rules, cost model, data contracts
- [`autoresearch/program.md`](autoresearch/program.md) and [`autoresearch/_common.md`](autoresearch/_common.md) — the research workflow
- [`Report/Report_template.md`](Report/Report_template.md) — the full-report template

Most documents are written in Traditional Chinese; code identifiers and file names are English.
Internal ticket ids appear throughout the documents; they refer to a private tracker and are
kept only as cross-references.

## Repository layout

| Path | Contents |
|---|---|
| `main.py` | Entry point for RL training / evaluation / tuning |
| `modules/` | Platform core: data loading, feature processors (V1–V5), Gymnasium trading environments, broker / account / margin engine, action masks, trading rules, PPO variants, callbacks, metrics |
| `configs/` | YAML profiles (BTCUSDT at several frequencies, Taiwan stock day-trading / swing / long-only) |
| `tools/` | Reusable research instruments: feature diagnostics (IC / regime / information loss), MCTS and DP oracles, walk-forward GBDT, cross-sectional tools, research index builder |
| `autoresearch/` | Research campaigns, lessons, principles and schemas (see above) |
| `docs/` | Platform documentation: action space, trading rules, hyperparameters, processors, data pipeline, data sources, trade-log format |
| `tests/` | Platform tests on synthetic data |
| `CHANGELOG.md`, `PLATFORM_VERSION` | Platform version history; every result records the version it ran on |

## Installation

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repository>
cd RLHF_Quant
uv sync            # creates .venv from uv.lock, including the dev group (pytest, pytest-xdist)
```

## Running the tests

Most tests use synthetic data and need neither a database nor a local data mirror:

```bash
uv run --with pyarrow pytest -n auto \
  --ignore-glob='*forward_freeze*' --ignore-glob='*data_manifest*' \
  --ignore=tools/mcts_oracle/test_hysteresis_semantics.py

# script-style test (exits at import, so it is run directly rather than collected by pytest)
uv run python tools/mcts_oracle/test_hysteresis_semantics.py
```

`pyarrow` is only needed by a few parquet-based smoke tests and is not a project dependency.
A handful of smoke tests (for example `tools/mcts_oracle/test_s6_smoke.py`) read prepared
data files and fail or skip without them. Test placement rules: [`tests/README.md`](tests/README.md).

## Running the platform

`main.py` loads a YAML profile with `--config`; any field can be overridden on the
command line as `--<section>.<field> <value>` (fields are defined as dataclasses in
`modules/params.py`, documented in [`docs/hyperparameters.md`](docs/hyperparameters.md)).

```bash
uv run python main.py --config configs/btcusdt_1day.yaml --run.mode train
uv run python main.py --config configs/btcusdt_1day.yaml --run.mode evaluate
uv run python main.py --config configs/btcusdt_1day.yaml --run.mode tune      # Optuna search
uv run python main.py --config configs/btcusdt_1day.yaml --run.mode retrain   # multi-seed check of the tuned params
```

Market data is **not** included in the repository; you need to provide it in one of two ways:

1. **NumPy cache (default for crypto profiles)** — `Datas/{SYMBOL}_{FREQ}[_suffix].npy` with a
   matching `.txt` column list. The suffix depends on the processor version; see
   [`docs/data_pipeline.md`](docs/data_pipeline.md). `tools/process2npy.py` builds these files
   from raw OHLC(V).
2. **PostgreSQL** — wide tables keyed by `(symbol, time)` in per-source schemas (crypto minute
   bars, Taiwan daily bars, Taiwan minute bars, US daily bars). Connection settings are read
   from environment variables or a local `.env`: `psql_ip`, `psql_port`, `psql_user`,
   `psql_psword`, optional `psql_db`. Table layouts are in [`docs/data_sources.md`](docs/data_sources.md).

Generated artefacts (`Datas/`, `saved_models/`, `runs/`, `logs/`, `.env`) are git-ignored.

Campaign scripts under `autoresearch/<campaign>/tools/` and the instruments under `tools/`
are run the same way (`uv run python <path> ...`); their arguments are documented in each
campaign's `design.md` or the script's docstring.

## Data sources

Only categories and how to obtain them; no data is redistributed except derived research outputs.

| Category | Source |
|---|---|
| Crypto OHLCV (BTCUSDT and other USDT pairs) | Exchange public market-data API (klines). Funding rate, open interest and long/short ratio come from public perpetual-futures endpoints: `tools/external_data/binance_collector.py` |
| Taiwan equities, daily and 1-minute | Exchange daily quotes and a retail broker's market-data API, collected by a separate private crawler into PostgreSQL |
| US equities, daily | Public end-of-day data, collected by the same crawler |
| FX, 1-hour and 15-minute | Yahoo Finance via `yfinance`: `uv run --with yfinance python autoresearch/fx_handoff_exitpoll/tools/fetch_fx.py`. Yahoo's intraday windows roll, so a fresh fetch is a new snapshot, not the exact one used in the reports |
| Social text | Public forum posts; the analyses under `autoresearch/social/` keep no post URLs or author ids |

## Not included in this repository

The research reports refer to some files that are deliberately not published. References to
them in the reports are left as they are.

- **Model predictions and step-level series** (`*.npz`) and **pickled objects** (`*.pkl`)
- **Run logs** (`*.log`)
- **Raw yfinance FX bars** — can be re-fetched with the FX tool above
- **YouTube transcripts and everything derived from them** (chunked transcripts, extracted
  claims with quotes, the per-channel handbook); only the processing scripts and the pilot
  ASR report remain under `autoresearch/social_yt/`
- **Aggregated broker minute data** (two fixture CSVs under the Taiwan day-trading campaign)
- **Internal data synchronisation and freeze tooling** (dataset manifest / mirror sync, forward-test
  snapshot freezing and its data files); the `data_manifest_hash` field in `campaign.yaml` is kept
- **Operating documents for the AI agents** that ran parts of the research

## License

- **Code** (`.py`, `.sh`, configuration) — MIT License, see [`LICENSE`](LICENSE)
- **Research reports and documentation** under `autoresearch/` and `docs/` (Markdown, figures,
  `.tsv` / `.json` / `.csv` results) — Creative Commons Attribution 4.0, see [`LICENSE-docs`](LICENSE-docs).
  Code inside those directories (for example `autoresearch/**/tools/`) remains MIT.
- **`tools/feature_diagnostics/kronos_vendor/`** — third-party code under its original license,
  see [`tools/feature_diagnostics/kronos_vendor/LICENSE`](tools/feature_diagnostics/kronos_vendor/LICENSE)

Nothing in this repository is investment advice. Backtest and research results describe
historical data under stated cost assumptions and do not predict future returns.

## 中文摘要

RLHF_Quant 是多市場量化研究平台：從強化學習（MaskablePPO、Transformer／LSTM 狀態編碼、
專家回饋的獎勵塑形）起家，之後擴展到監督式標籤、執行、表徵學習與橫斷面研究，涵蓋 BTC 1 分鐘、
台股日內與日線橫斷面、外匯與跨資產。研究以 `autoresearch/` 的 campaign 制度組織：每個 campaign 有
`campaign.yaml` 座標、事先凍結的假說卡（預測與 kill 條件）、逐 trial 結構化紀錄、報告與裁決，
通過審核的教訓收進 `lessons.yaml`。多數裁決是否定的，刻意保留——有紀錄的 null 才能關掉一條研究軸。

程式碼採 MIT 授權；`autoresearch/` 與 `docs/` 的研究報告與文件採 CC BY 4.0；
`kronos_vendor/` 依其原授權。市場資料、模型預測（`.npz`）、執行 log 與 YouTube 逐字稿不隨 repo 公開，
詳見上方 “Not included in this repository”。
