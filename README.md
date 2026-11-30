# quant-research

[![CI](https://github.com/always9650/quant-research/actions/workflows/ci.yml/badge.svg)](https://github.com/always9650/quant-research/actions/workflows/ci.yml)

> **TL;DR**
> - **What:** a multi-market quant research platform (RL, supervised, cross-sectional) and the record of a human and AI agents running it under pre-registration and pull-request review.
> - **Scale:** about 100 campaigns and about 200 reviewed lessons across crypto, Taiwan equities, FX and cross-asset; most code and reports were written by AI agents.
> - **Read first:** [`well_carry2/closure.md`](autoresearch/well_carry2/closure.md), [`autoresearch/program.md`](autoresearch/program.md), [`principles/evidence_rules.md`](autoresearch/principles/evidence_rules.md).
> - **Conclusion:** most verdicts are negative; the one `Go` (`cross_asset_alloc`) has the weakest pre-registration, and nothing here shows a live trading edge.
>
> **Agent code (in [quant-research-agents](https://github.com/always9650/quant-research-agents)):**
> [`hpo/proposal.py`](https://github.com/always9650/quant-research-agents/blob/main/hpo/proposal.py) turns the protocol's rules into checks on the model's structured reply;
> [`hpo/loop.py`](https://github.com/always9650/quant-research-agents/blob/main/hpo/loop.py) runs the loop and sends a rejected proposal back with the reason.
> [`docs/data/hpo-claude-code-run.json`](https://github.com/always9650/quant-research-agents/blob/main/docs/data/hpo-claude-code-run.json) is one run on a real model (8 trials, through a Claude Code subscription, not the API);
> [`tests/hpo/test_run_record.py`](https://github.com/always9650/quant-research-agents/blob/main/tests/hpo/test_run_record.py) replays that record and checks the numbers each diagnosis cites.

```mermaid
flowchart LR
  A["1 LLM proposes one change<br/>autoresearch/program.md Step 1"] --> B["2 Rule check<br/>written protocol: program.md Step 1,<br/>autoresearch/_common.md"]
  B --> C["3 Train<br/>main.py → modules/train.py"]
  C --> D["4 Decide<br/>tools/compare_runs.py decide()"]
  D --> E["5 Record<br/>autoresearch/&lt;config&gt;/results.tsv"]
```

Here step 2 is a written protocol the agent follows; its programmatic version is
[`hpo/proposal.py`](https://github.com/always9650/quant-research-agents/blob/main/hpo/proposal.py) in quant-research-agents.
Offline replay there (no API key): `python -m hpo.loop --replies examples/hpo_replies.json --trials 8`.

*Formerly `RLHF_Quant`. "RLHF" in that name meant reinforcement learning with rewards shaped by
expert feedback on trades; it has nothing to do with RLHF for large language models.*

A multi-market quantitative research platform, and the record of how it was run: a human
and a small team of AI agents working under written rules — pre-registered criteria,
pull-request review, and verdicts that cannot be changed after the results are in.

> **Reading for an AI-agent role?** The agent organisation's code — roles, review tiers, hooks, patrol scripts, review statistics and the tier classifier — is in [quant-research-agents](https://github.com/always9650/quant-research-agents).
> Its [`hpo/`](https://github.com/always9650/quant-research-agents/tree/main/hpo) is the LLM tuning agent as a program; this repository holds the original protocol it was built from and the records of its runs.
> Besides `hpo/proposal.py` and `hpo/loop.py` (listed at the top of this page), it has the Claude adapter, [`hpo/model.py`](https://github.com/always9650/quant-research-agents/blob/main/hpo/model.py).
>
> Here, look at three places: the LLM tuning agent's protocol [`autoresearch/program.md`](autoresearch/program.md) ([English summary](autoresearch/program.SUMMARY.en.md)), the debug loop [`autoresearch/debug_program.md`](autoresearch/debug_program.md) ([English summary](autoresearch/debug_program.SUMMARY.en.md)) with its [`bug_log.tsv`](autoresearch/btcusdt_1min/bug_log.tsv),
> and one closure file, [`well_carry2/closure.md`](autoresearch/well_carry2/closure.md).

It started as a reinforcement-learning trading system (PPO with action masking,
Transformer/LSTM state encoders, reward shaping from expert feedback) and grew into a
broader research workbench covering supervised labelling, execution, representation
learning and cross-sectional studies, across:

- **Crypto** — BTCUSDT 1-minute bars (the original and largest line of work), plus
  15-minute / 4-hour / daily variants and a multi-asset crypto pool
- **Taiwan equities** — intraday (day-trading and swing) and daily cross-sectional studies
- **FX** — hourly and 15-minute session/hand-off studies
- **Cross-asset** — daily macro and cross-asset allocation probes

The repository is as much a research log as it is code: about 100 research campaigns,
each with a frozen design, structured per-trial results, a report and a verdict.
Most verdicts are negative (`NoGo`, `GateFail`); they are kept on purpose, because a
documented null is what closes a research axis.

## Start here

Three campaigns that show the method end to end. All figures are **historical simulations**
on past data under the stated cost assumptions; none is live trading. Each campaign has a
one-page English summary (`SUMMARY.en.md`); the full reports are mostly in Traditional Chinese.

**1. A gate that was not moved — [`well_carry2`](autoresearch/well_carry2/)** (verdict `GateFail`; closed and archived).
A cross-sectional funding-carry strategy on crypto perpetuals. The design froze three gates before
any result, including "Sharpe after stress ≥ 2.0". While writing the design, the derivation behind
another threshold turned out to rest on a wrong premise; the threshold was still kept as frozen
([`design.md`](autoresearch/well_carry2/design.md), note under §4.1). The observed stressed Sharpe was
**0.9987** — and an early draft that rounded it to "1.00" was corrected to four decimals, because
the card's own falsification line was "Sharpe < 1.0". A later bug fix in a helper outside the
gates was allowed only with the criteria unchanged, and the main readings did not move.
The research review then approved the verdict in its third round, the code review approved the
instruments, and the lesson it produced is in [`lessons.yaml`](autoresearch/lessons.yaml) as `L-CR2-01`.
Figure: [`reports/wcr2_fig_verdict.png`](autoresearch/well_carry2/reports/wcr2_fig_verdict.png) ·
predictions vs. outcomes: [`closure.md`](autoresearch/well_carry2/closure.md) ·
English summary: [`SUMMARY.en.md`](autoresearch/well_carry2/SUMMARY.en.md).

**2. Two champions overturned — [`btcusdt_1min_frozen_test`](autoresearch/btcusdt_1min_frozen_test/)** (verdict `NoGo`).
The two best BTC 1-minute strategies from earlier campaigns (R-CT01, R-DC01) were run once on a
held-out period (2022-01-01 → 2025-05-02, 1.75 million bars). At maker cost (2 bps round trip)
their annualised Sharpe was **+0.049** and **−0.250**; at taker cost (10 bps) both collapsed
(Sharpe −2.93 and −4.24). Retraining on a rolling schedule did not bring the edge back.
Readings table: [`report.md`](autoresearch/btcusdt_1min_frozen_test/report.md) ·
English summary: [`SUMMARY.en.md`](autoresearch/btcusdt_1min_frozen_test/SUMMARY.en.md).

**3. The one positive result, with weaker pre-registration — [`cross_asset_alloc`](autoresearch/cross_asset_alloc/)** (verdict `Go`).
A model-driven tilt across 34 assets (25 US equities, 9 crypto; daily bars) against a fixed
equal-weight allocation. On the frozen test window (2024-01-11 → 2026-04-09, 7 folds, never used
for development) the tilt reached Sharpe **+0.645 vs +0.517** for equal weight, with costs
included (crypto 2 bps, equities 10 bps per side). The closure also records what it does *not*
show: plain buy-and-hold had Sharpe 0.83 over the same window, the window contains no bear market,
and a cost stress test was not run.
It is also the weakest of the three on pre-registration, as its own summary states: `design.md` fixed
the splits and benchmarks but **no numeric threshold**; the numeric GO rule was committed **in the same
commit as the test result**; the champion setting and that rule were fixed **after 12 development steps**
that included sweeps on validation data, with no multiple-comparison correction; and the fold win rate
(5 of 7) has a binomial **p ≈ 0.23**. The test window was later reused for one more candidate (NoGo).
Result table: [`reports/cae_alloc_012.md`](autoresearch/cross_asset_alloc/reports/cae_alloc_012.md) ·
limits: [`closure.md`](autoresearch/cross_asset_alloc/closure.md) ·
English summary: [`SUMMARY.en.md`](autoresearch/cross_asset_alloc/SUMMARY.en.md).

## How this was built

The agent system itself — prompts, hooks, patrol scripts and review statistics — is published
separately in **[quant-research-agents](https://github.com/always9650/quant-research-agents)**: role and review-tier documents, excerpts of the
role prompts, the run-budget hook and the tool-allowlist hook, the LLM-free patrol scripts with
their tests, review statistics (907 review items, first-round approval rate, findings by severity,
token use per item: [`docs/review-stats.md`](https://github.com/always9650/quant-research-agents/blob/main/docs/review-stats.md)), the
review-tier classifier with its evaluation on 588 pull requests ([`tiers/`](https://github.com/always9650/quant-research-agents/tree/main/tiers)),
and how the system was evaluated, including real errors that blind reviews caught
([`docs/evaluation.md`](https://github.com/always9650/quant-research-agents/blob/main/docs/evaluation.md)). This section summarises it.

Most of the code, experiments and reports in this repository were produced by AI coding agents.
The point of publishing it is less any single result than the system around them: who decides
what, how work is checked, and which rules hold when an agent (or a human) would rather they did not.

### Where it started: an LLM agent tuning the RL agent

`autoresearch/` began as a loop in which an LLM agent tuned the reinforcement-learning agent's
hyperparameters, and the files it worked from are still in this repository:

- **Protocol.** [`autoresearch/program.md`](autoresearch/program.md) tells the agent to read the
  training curves (structured metrics first, plots only as a check), change **one variable at a
  time** against the current baseline, write a diagnosis, and record a decision (`Keep`, `Noise`,
  `Refine`, `Saturate`, `Crash`). The shared rules are in [`autoresearch/_common.md`](autoresearch/_common.md)
  and the per-topic playbooks (PPO, network, reward feedback, curve reading) in
  [`autoresearch/playbook/`](autoresearch/playbook/). The loop does not replace Optuna: it narrows
  the ranges first, so that Optuna's joint search over several dimensions (`main.py --run.mode tune`)
  explores a more precise region.
- **Diagnoses per trial.** Each campaign's results TSV has a `decision` and a `diagnosis` column
  written by the agent, e.g. [`btcusdt_1min_PPO/results.tsv`](autoresearch/btcusdt_1min_PPO/results.tsv),
  with the longer reasoning in the campaign's `reports/`.
- **Debug loop.** [`autoresearch/debug_program.md`](autoresearch/debug_program.md) has the agent
  run short trainings, look for anomalies in the curves and trade logs, and propose a fix that a
  human confirms before it is applied. Working back from training anomalies it found three
  reward-side bugs, logged in [`btcusdt_1min/bug_log.tsv`](autoresearch/btcusdt_1min/bug_log.tsv)
  ([summary](autoresearch/btcusdt_1min/reports/bug_summary.md)): an annualisation factor that blew
  the reward up to O(100) (fixed by removing the factor from `RiskAdjustedFeedback`; the periodic Sharpe is now plain
  mean / std, `modules/feedback/risk_adjusted.py:242` — `modules/expert_feedback.py` is only a
  compatibility shim that re-exports it), a rolling-Sharpe reward whose sign flipped after heavy losses
  (fixed by switching that reward to per-step return), and an always-hold collapse in which fees
  swamped the per-step reward and `reset()` leaked state between episodes (fix applied: `reset()` now also resets the feedback module,
  `modules/env/base_trading_env.py:253`, and `configs/btcusdt_1min.yaml:52` turns on the
  close-only return reward; but the confirming training
  run was never done, so the entry is marked `fix_unverified`). The first two were each confirmed
  by a follow-up training run ([`bug_summary.md`](autoresearch/btcusdt_1min/reports/bug_summary.md)).
  Commit hashes inside research records come from the private history before publication; the
  [`history-map`](https://github.com/always9650/quant-research/tree/history-map) branch maps each
  one to its commit here.

A write-up of this loop as an LLM application is in quant-research-agents:
[`docs/llm-hyperparameter-agent.md`](https://github.com/always9650/quant-research-agents/blob/main/docs/llm-hyperparameter-agent.md).
How it compares with the Optuna study that ran before it — from the records, not a controlled
comparison — is in [`docs/optuna-comparison.md`](docs/optuna-comparison.md).

### What the author decided

Three judgements behind this setup were the author's, not the agents':

- **Why an LLM tuning loop at all.** It started from hardware limits and training times that were
  too long: each Optuna trial could train for only 1/20 of the steps, and the number of trials had
  to be cut from 100 to 50. So an LLM reads the curves and changes one variable at a time to narrow
  the ranges, and Optuna then searches inside a more precise region. The loop sits in front of
  Optuna; it does not replace it.
- **Pre-registration, and a GateFail stands.** Criteria are written down before the result; a run
  that fails its gate is not rerun under changed criteria.
- **Say the counter-example out loud.** `cross_asset_alloc` started with no numeric threshold — no
  expected Sharpe or any other number — and the decision to let it pass was made only when a
  deadline arrived. That is why every later study commits its numeric gates first.

### Division of labour

| Who | Does | Does not |
|---|---|---|
| **Human** (Hsuan) | Chooses research questions; approves hypothesis cards; sets the review rules and the evidence standard; rules on disputes and on anything that needs production keys or account access | Write most of the implementation |
| **Research agent** (AI) | Implements, runs experiments, writes the T0 records, briefs and full reports; opens pull requests | Generate its own hypotheses, judge its own results, or merge its own code |
| **Hypothesis agent** (AI) | Drafts hypothesis cards from the lessons so far | Run them; a card only runs once the human approves it |
| **Reviewers** (AI, separate agents) | A code reviewer reviews each pull request and merges it; a research reviewer checks evidence and issues the verdict | Implement the changes they review |

The agents run on a third-party, open-source agent orchestration platform with commercial
language models. **What was designed here is the organisation on top of it** — roles, review
tiers, hand-off and wake-up rules, budgets and the research protocol — not the platform itself.

### Rules that every change goes through

- **Pull request plus review, since October 2026.** Since 1 October 2026 nothing has reached `main`
  without a review by a different agent. Before that the project was a single developer's repository
  and most changes were committed directly: on the first-parent history of `main`, about four in five
  commits before that date are direct commits and every one after it is a merge
  (`git log --first-parent --no-merges --since=2026-10-01 main` lists none). One caveat on the
  record: from 1 to 7 October the merges (33 of them, PR #27 to #60) were made under the shared
  `Ai-agent` git identity, so the author field does not show who merged them; each of the 33 has a
  code-review record in the private tracker, named in its merge message (`review: …`). From
  7 October, implementation and review run under separate identities. Review is tiered by path: **tier A** (code, configuration, tests) must reach zero
  critical, high and medium findings, with each fix round reviewed as a new round; **tier B**
  (research records, documentation) gets one round, and remaining minor findings come back as
  follow-up tasks rather than blocking the merge.
- **Pre-registration.** A confirmatory campaign freezes its hypothesis card — predictions, gates
  and kill conditions — in `design.md` and commits it before the first result, so the ordering is
  checkable in git. Exploratory runs are cheap and allowed to be wrong, but their findings are not
  recorded as lessons.
- **A GateFail stands.** After a GateFail the author may not rerun. If the instrument is suspected,
  a separate engineering task has to prove the bug (a smoke test, a failed identity, or the
  offending commit); only then is the run repeated, **with the criteria unchanged**. Changing a
  criterion to make a run pass is a critical rejection
  ([`principles/evidence_rules.md`](autoresearch/principles/evidence_rules.md), §4).
- **Predictions are checked line by line.** Every report ends with a table of each frozen
  prediction and whether it hit; an unlisted miss counts as a failure, a listed miss does not.
- **Results record the instrument that produced them — fully only from platform 1.5.0.**
  Every campaign records its platform version in `campaign.yaml`
  ([`CHANGELOG.md`](CHANGELOG.md), [`PLATFORM_VERSION`](PLATFORM_VERSION)). The per-trial record
  with `code_hash` and `data_manifest_hash` ([`t0_record.schema.yaml`](autoresearch/schemas/t0_record.schema.yaml))
  was introduced with platform 1.0.0 (2026-09-21); all 13 campaigns run on 1.5.0 or later have it,
  in `t0/*.yaml` or as columns of the results file. The 90 earlier campaigns have only
  `platform_version` written as `<1.0.0 (<commit>)` — the commit the campaign ran on, with no
  per-trial code or data hash. Two exceptions: `well_frozen1` also has a `data_manifest_hash`, and
  `tw_stock_daytrading_operator` has a later confirmatory re-run (`gap_v3`, platform 1.13.0) recorded
  with `code_hash` and `data_manifest_hash`.

### Rules for running agents

- **A per-run budget.** The cost of an agent run grows roughly with the square of its number of
  turns, because every turn re-reads the whole context. Each run has a soft budget (about 40 tool
  calls); a hook warns at 70%, at which point the agent must commit, push and leave a progress
  note, and hand the rest off as a staged sub-task instead of pushing on.
- **The conversation is not the state.** Agents are interrupted by usage limits, watchdogs and
  restarts, so every step is written to be idempotent and every resumption starts from the task
  record and the files on disk, not from memory.
- **Agents are executors, not clocks.** Long jobs (training, sweeps) are started detached with a
  job card; their completion triggers a webhook that starts a new agent run. No agent sits and
  polls. (The early LLM tuning loop did: [`_common.md`](autoresearch/_common.md) §4 and Step 2 of
  `program.md` still describe checking the training every 30 minutes from inside the session. That
  was replaced by the detached job plus webhook.)

### Evidence you can check in this repository

- **Git history.** Commits are attributed to `Hsuan`, `Ai-agent` (the research agents) and
  `Ai-reviewer` (the code reviewer); since 7 October 2026 merges into `main` are made under the
  reviewer's identity, which `git log --first-parent --merges --format='%an %ad %s' --date=short main`
  lets you check for yourself. The merges from 1 to 7 October carry the shared `Ai-agent` identity
  instead (see the caveat under “Rules that every change goes through”); every one of them has a
  review record. Authorship is only a rough guide: commits from the human's own interactive sessions, often AI-assisted, carry the
  human's name.
- **Closure files** such as [`well_carry2/closure.md`](autoresearch/well_carry2/closure.md) record the
  review chain, what was challenged and what changed between rounds.
- [`autoresearch/principles/`](autoresearch/principles/) — the evidence rules, cost model and data
  contracts the reviewers apply; [`autoresearch/lessons.yaml`](autoresearch/lessons.yaml) — about
  200 lessons that survived review.
- The operating documents written for the agents themselves are excerpted in
  [quant-research-agents](https://github.com/always9650/quant-research-agents) (prompts, hooks, patrol scripts, review statistics).

## How the research is organised

All research lives under [`autoresearch/`](autoresearch/). Each campaign is a directory with:

| File | Purpose |
|---|---|
| `campaign.yaml` | Coordinates: id, universe, family, stage (`exploratory` / `confirmatory`), parent campaigns, platform version, status, verdict, lessons. Schema: [`autoresearch/schemas/campaign.schema.yaml`](autoresearch/schemas/campaign.schema.yaml) |
| `design.md` | The hypothesis card, **pre-registered** before the first result: question, method, frozen predictions and kill conditions |
| results (`*.tsv` / `*.json`, `t0/*.yaml`) | One structured record per trial; from platform 1.5.0 on, with code hash, data hash and platform version (earlier campaigns: platform version and commit in `campaign.yaml` only, apart from the two exceptions listed under [Rules that every change goes through](#rules-that-every-change-goes-through)) |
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

**About the `HH-n` and `PR #n` ids.** The documents, the claims in
[`autoresearch/lessons.yaml`](autoresearch/lessons.yaml) and the `hypothesis_issue`,
`impl_issue` and `review_issue` fields of each `campaign.yaml` contain ids such as `HH-830` or
`PR #145`. `HH-n` is an issue number in a private issue tracker and `PR #n` a pull request in the
private repository this one was exported from; neither is reachable from outside. They are kept
unchanged because they are part of the record: read them as opaque trace ids that tie a report,
lesson or verdict to the issue or review it came from, and that let the same id be matched across
documents. Nothing in this repository needs them to be resolved.

Reports name the machine a run was executed on by code: `host-mac-a` and `host-mac-b` are Apple
Silicon desktops (CPU research), `host-cuda` is a Linux machine with a CUDA GPU (sequence models
and RL), `host-pc` is a Linux laptop used mainly for code review, and `nas` is the network storage
that holds the shared data and run outputs.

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
cd quant-research
uv sync            # creates .venv from uv.lock, including the dev group (pytest, pytest-xdist, ruff)
```

The project version in `pyproject.toml` is the platform version in `PLATFORM_VERSION`; both are
bumped together (history in [`CHANGELOG.md`](CHANGELOG.md)).

Some research instruments need packages the platform does not. They are declared as optional
dependency groups, installed only on request:

| Group | Packages | Used by |
|---|---|---|
| `research` | psutil, seaborn, xgboost | device benchmarks, some plotting and model-comparison instruments under `tools/` |
| `fetch` | requests, yfinance | scripts that download public market data (exchange API, Yahoo Finance) |
| `asr` | openai-whisper, opencc | speech-to-text fallback in `autoresearch/social_yt/scripts/` (also needs `ffmpeg` and `yt-dlp` on `PATH`) |

```bash
uv sync --group research                  # add a group to the environment
uv run --group fetch python <script> ...  # or for a single command
```

On macOS, `lightgbm` and `xgboost` load the OpenMP runtime (`libomp.dylib`); if importing them
fails with `Library not loaded: @rpath/libomp.dylib`, install it with `brew install libomp`.

## Running the tests

Most tests use synthetic data and need neither a database nor a local data mirror:

```bash
uv run pytest -n auto --cov --cov-report= --cov-fail-under=0
uv run coverage report --include='modules/*'   # platform: gated by fail_under in pyproject.toml
uv run coverage report --include='tools/*' --fail-under=3.5   # instruments: floor against regression only

# lint (rule set in pyproject.toml)
uv run ruff check .
```

The same steps run in CI on every push and pull request (`.github/workflows/ci.yml`).

**What is tested, and what is not.** The repository has three kinds of code with different policies:

| Code | Tested? | Coverage |
|---|---|---|
| `modules/` — the platform (environment, broker, accounting, processors, metrics, training/tuning orchestration) | Yes: every change to `modules/` comes with tests | Measured and gated: CI fails if line coverage drops below `fail_under` in `pyproject.toml` (`[tool.coverage.report]`, currently 50 %); the current figure is printed by the `coverage report --include='modules/*'` command above (30.2 % before any core unit tests) |
| `tools/` — reusable research instruments | Tests live next to the instrument (`tools/<instrument>/test_*.py`) where one exists | Measured separately (`coverage report --include='tools/*'` above); CI fails below 3.5 %, a floor against regression, not a target. Most instruments are run end-to-end on real data and checked through the campaign's identities and smoke runs, not unit tests |
| `autoresearch/<campaign>/tools/` — one-off campaign scripts | No. They are **frozen research records**: the results were produced by that exact code (from platform 1.5.0 the per-trial code hash says so; earlier, the commit in `campaign.yaml`), so they are not edited after the run (not even for lint) | Not measured |

Per module: `account.py` 100 %, `broker.py` 90 %, `env/single_target_env.py` 81 %,
`performance_metrics.py` 84 %, processors V1 86 % / V2 78 % / V3 79 %, `tuning.py` 100 %, `db.py` 100 %.
Each unit test cites the rule it locks: accounting in [`docs/accounting.md`](docs/accounting.md),
episode lifecycle and action masks in [`docs/action_space.md`](docs/action_space.md),
processor output contract in [`docs/processors.md`](docs/processors.md),
metrics in [`docs/performance_metrics.md`](docs/performance_metrics.md).

A handful of smoke tests (for example `tools/mcts_oracle/test_s6_smoke.py`) read prepared
data files that are not distributed; without them they are skipped and the skip reason names the
missing files. The command above should finish with `0 failed`. Test placement rules: [`tests/README.md`](tests/README.md).

## Running the platform

`main.py` loads a YAML profile with `--config`; any field can be overridden on the
command line as `--<section>.<field> <value>` (fields are defined as dataclasses in
`modules/params_data.py`, `modules/params_trade.py` and `modules/params_run.py`, assembled by
`modules/params.py`). [`docs/hyperparameters.md`](docs/hyperparameters.md) describes the sections
and their key fields only; the complete list of fields, with defaults, is `main.py --help`.

```bash
uv run python main.py --config configs/btcusdt_1day.yaml --run.mode train
uv run python main.py --config configs/btcusdt_1day.yaml --run.mode evaluate
uv run python main.py --config configs/btcusdt_1day.yaml --run.mode tune --run.evaluation_interval 1   # Optuna search
uv run python main.py --config configs/btcusdt_1day.yaml --run.mode retrain   # multi-seed check of the tuned params
uv run python main.py --help                                                 # all fields; needs no training stack
```

`tune` keeps the five best completed Optuna trials; a trial that crashes or never completes an
evaluation is marked failed and gets no score. If a trial cannot reach even one evaluation (it
trains `total_timesteps / 20` steps, rounded up to whole PPO rollouts, and is evaluated every
`run.evaluation_interval` rollouts), `tune` stops with an error before loading any data and names
a `--ppo.total_timesteps` or `--run.evaluation_interval` that would work — hence
`--run.evaluation_interval 1` in the example above. `retrain` re-trains each of the five with 10 seeds and
scores every seed by its best validation metric (`--run.metric_for_best_model`); failed seeds are
recorded as `null` with their traceback and left out of the mean, and parameter sets that lost a
seed rank below those that finished all of them. Each retrain run is rebuilt from the tuned values
(bare Optuna names such as `learning_rate` are resolved to their config section; an unknown name
is an error, not a silent default) with the seed set in `run.seed`. Up to platform 1.14.6 this step
silently dropped every tuned value and the seed, so older `retrain_results.json` files compare
identical default configurations; see `CHANGELOG.md` 1.14.7. The search is set by
`run.tune_n_trials` (default 50) and `run.tune_learning_rate_min`/`max` (default 1e-4 to 1e-3, log
scale, around the 3e-4 that `autoresearch/baseline.md` records as best; 5e-5 collapsed training).
Up to platform 1.14.9 the range was fixed at 1e-6 to 1e-5.
Rules: [`docs/hyperparameters.md`](docs/hyperparameters.md).

Market data is **not** included in the repository; you need to provide it in one of two ways:

1. **NumPy cache (default for crypto profiles)** — `Datas/{SYMBOL}_{FREQ}[_suffix].npy` with a
   matching `.txt` column list. The suffix depends on the processor version; see
   [`docs/data_pipeline.md`](docs/data_pipeline.md). `tools/process2npy.py` builds these files
   from raw OHLC(V).
2. **PostgreSQL** — wide tables keyed by `(symbol, time)` in per-source schemas (crypto minute
   bars, Taiwan daily bars, Taiwan minute bars, US daily bars). Connection settings are read
   from environment variables or a local `.env`: `psql_ip`, `psql_port`, `psql_user`,
   `psql_psword`, `psql_db` (all required; there is no default database name). Table layouts are in [`docs/data_sources.md`](docs/data_sources.md).

**PostgreSQL only (no NumPy cache): add `--data.enable_data_process true`.** Profiles that read a
processed cache, such as `configs/btcusdt_1day.yaml` (`enable_data_process: false`, cache
`Datas/BTCUSDT_1day_v4.npy`), fall back to SQL when the file is missing, but SQL returns raw OHLC
only, so the first `reset()` fails with `_data_array width (0) != total_feature_dim (91)`. The flag
makes the environment compute the features at run time instead:

```bash
uv run python main.py --config configs/btcusdt_1day.yaml --run.mode train --data.enable_data_process true
```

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
| FX, 1-hour and 15-minute | Yahoo Finance via `yfinance`: `uv run --group fetch python autoresearch/fx_handoff_exitpoll/tools/fetch_fx.py`. Yahoo's intraday windows roll, so a fresh fetch is a new snapshot, not the exact one used in the reports |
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
- **The research data itself.** Paths such as `/mnt/research-datas/...` in frozen campaign scripts
  are the data mount on the author's machines; the data behind them is not published, and the
  scripts are left unchanged because the code they ran is part of the record (a code hash from
  platform 1.5.0 on, the campaign's commit before that)
- **Private packages.** `autoresearch/tw_stock_daytrading_operator/tools/fl_pool_fixture.py` imports
  `forwardledger`, an unpublished private package, so that script does not run here. The vendored
  code under `tools/feature_diagnostics/kronos_vendor/` also needs `huggingface_hub` and `einops`,
  which are not declared in `pyproject.toml`
- **The full operating documents for the AI agents** that ran parts of the research. Excerpts,
  the hooks and patrol scripts that enforce them, and the review statistics are in
  [quant-research-agents](https://github.com/always9650/quant-research-agents) — see [“How this was built”](#how-this-was-built)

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

quant-research（原名 RLHF_Quant；名稱裡的 RLHF 指「以專家回饋塑形獎勵的強化學習」，與大型語言模型的 RLHF 無關）是多市場量化研究平台：從強化學習（MaskablePPO、Transformer／LSTM 狀態編碼、
專家回饋的獎勵塑形）起家，之後擴展到監督式標籤、執行、表徵學習與橫斷面研究，涵蓋 BTC 1 分鐘、
台股日內與日線橫斷面、外匯與跨資產。研究以 `autoresearch/` 的 campaign 制度組織：每個 campaign 有
`campaign.yaml` 座標、事先凍結的假說卡（預測與 kill 條件）、逐 trial 結構化紀錄、報告與裁決，
通過審核的教訓收進 `lessons.yaml`。多數裁決是否定的，刻意保留——有紀錄的 null 才能關掉一條研究軸。
「Start here」的三個例子依序是 `well_carry2`（GateFail，判準沒動）、`btcusdt_1min_frozen_test`（兩個冠軍在保留期被推翻）、`cross_asset_alloc`（唯一的 Go，且預註冊最弱：`design.md` 沒有數值門檻、GO 規則與測試結果同一個 commit、12 步開發後才定冠軍與規則、7 折勝 5 折的 binomial p≈0.23）。AI agent 職缺的讀者：agent 組織的程式在 quant-research-agents；quant-research-agents 的 `hpo/` 是 LLM 調參 agent 的程式版（結構化輸出、規則檢查、Claude adapter），本 repo 是它的原始協定與紀錄；本 repo 看 `autoresearch/program.md`、`debug_program.md` 與 `bug_log.tsv`、`well_carry2/closure.md`。研究紀錄裡的 commit hash 是公開前的私有歷史，以 `history-map` 分支對照。文件、`lessons.yaml` 的 claim 與 `campaign.yaml` 的 `hypothesis_issue`／`impl_issue`／`review_issue` 欄位裡的 `HH-n`、`PR #n` 是私有 issue 追蹤系統與私有 repo 的編號，外部打不開；原文保留，只當作記錄裡的追溯 id。

程式、實驗與報告多半由 AI coding agent 完成；人負責研究問題、預註冊判準、審核規則與裁決，
另有獨立的 AI reviewer 審程式碼與證據。2026 年 10 月起每個變更走 PR＋審核（A／B 級分流；早期是單人直接提交；10-01～10-07 的 33 個 merge 以共用的 `Ai-agent` git 身分執行、作者欄看不出誰 merge，但每個都有審核紀錄，10-07 起實作與審查拆成不同身分），GateFail 後不得改判準重跑，
每個 agent run 有回合預算；長任務以 detached job＋webhook 收尾，agent 不輪詢（早期 LLM 調參迴圈在 session 內每 30 分鐘 monitor，後來改掉）。agent 平台是第三方開源軟體，這裡設計的是其上的組織與規則（見 “How this was built”）。
`autoresearch/` 始於一個 LLM 調參 agent：依 `program.md` 讀訓練曲線、一次只改一個變數、寫診斷並記下 Keep／Noise／Saturate 等決策（LLM 迴圈不是取代 Optuna，而是先縮小範圍，讓 Optuna 朝更精準的方向探索），
debug 迴圈（`debug_program.md`、`btcusdt_1min/bug_log.tsv`）從訓練異常反推出三個 reward 端的 bug（前兩個經後續訓練確認已修；第三個已套用修正但驗證訓練沒跑，標 `fix_unverified`）；案例文件見
[quant-research-agents 的 `docs/llm-hyperparameter-agent.md`](https://github.com/always9650/quant-research-agents/blob/main/docs/llm-hyperparameter-agent.md)。與先前 Optuna 的對照只依既有紀錄：舊 study 50 trial、每 trial 只訓練 `total_timesteps/20`、learning rate 只搜 1e-6～1e-5，而最佳設定保留的 learning rate 是 3e-4（SB3 預設值、非 agent 找到，baseline.md §A-1），為舊上限的 30 倍；agent 的 runs 顯示 3e-4 在第一版 reward 下爆倉、1e-4 不再爆倉、5e-5 已訓練癱瘓，舊 study 從沒試到同一數量級；`vf_coef` 不在 Optuna 搜尋空間；不主張省時數字，同預算重跑設計過但沒跑（模型無 edge，重跑要數週訓練）。
agent 系統本身——角色與審核分級文件、prompt 節錄、run 預算與工具白名單 hook、無 LLM 巡檢腳本（含測試）、
審核統計（907 張審核、首輪通過率、各級 finding、每張 token 用量）、審核分級分類器與 588 個 PR 的 eval、
評估方法與盲審抓到的真錯——公開在 [quant-research-agents](https://github.com/always9650/quant-research-agents)。

程式碼採 MIT 授權；`autoresearch/` 與 `docs/` 的研究報告與文件採 CC BY 4.0；
`kronos_vendor/` 依其原授權。市場資料、模型預測（`.npz`）、執行 log 與 YouTube 逐字稿不隨 repo 公開，
詳見上方 “Not included in this repository”。
