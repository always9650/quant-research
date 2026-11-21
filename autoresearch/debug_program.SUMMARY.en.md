# debug_program.md — debug loop (English summary)

Summary of [`debug_program.md`](debug_program.md) (Traditional Chinese, the version the agent follows). Where they differ, `debug_program.md` wins.

## Role

An LLM agent looks for code or logic bugs, not better hyperparameters. It trains briefly with the best known parameters (`baseline.md` §A) so the trade log reflects learned rather than random behaviour, then reads that log for anomalies, proposes a fix, and **stops until the user approves it**: a fix cannot be undone and affects every downstream result.

## Records

- `autoresearch/{CONFIG}/bug_log.tsv` — one row per bug: anomaly type and count, proposed fix, `fix_applied`, `fix_commit`, `fix_result`, `cross_seed_verified`, `status`.
- `fix_result` is the anomaly count for the same anomaly type after the fix, from the retraining run; `0` means the anomaly no longer appears, empty means no retraining run yet. The old `btcusdt_1min/bug_log.tsv` (bugs 001–003) has 11 columns, without `fix_commit` and `cross_seed_verified`.
- `bug_tree.md` — hypotheses and fixes as a decision graph; `reports/bug_{BUG_ID}.md` — one report per bug.

## Steps

1. **Plan** — next bug id, open and abandoned branches in `bug_tree.md`, expected trade-log length from `databackground.md` (a length off by > 5% is itself a suspected split bug).
2. **Train** 500,000 steps with early stopping off, so the run always produces a full trade log.
3. **Evaluate** on the test split.
4. **Analyse** — `tools/analyze_trade_log.py` counts anomalies; read the code the playbook maps to that anomaly type; for direction/slow-bleed anomalies also rerun the Layer-1 feature diagnostics (positive IC with opposite RL behaviour points to an observation or reward bug). Write the report, log the bug as `pending_fix`.

**Stop here and wait for the user.**

5. **Fix** on a `debug/{CONFIG}` branch, commit, record the hash, then retrain with seed 42 and, if the anomaly drops, seed 123. Both seeds improve → `fixed`; otherwise `failed` with the reason. `compare_runs.py` checks that the fix did not trade the anomaly for worse trading metrics.

## When to stop

Three fixes in a row leave the top anomaly counts under their thresholds; five hypotheses in a row fail; or a fix changes the reward signal structurally, which sends the work back to full retraining under `program.md`.
