# The LLM tuning agent vs. the earlier Optuna study

Moved from the README. This is a reading of the records, not a controlled comparison; the loop itself is
described in [`autoresearch/program.md`](../autoresearch/program.md)
([English summary](../autoresearch/program.SUMMARY.en.md)).

The earlier Optuna study ran 50 trials (cut from 100 in January 2026), trained each trial
for only `total_timesteps / 20` with a `MedianPruner`, and searched learning rate only over 1e-6 to
1e-5. The best configuration keeps learning rate at 3e-4 — the SB3 default, not a value the agent
found ([`autoresearch/baseline.md`](../autoresearch/baseline.md) §A-1) — 30 times the old upper bound.
The agent's runs show 3e-4 blowing up the account under the first reward version (Trial 003),
1e-4 no longer blowing up (Trial 004), and 5e-5 already stalling training (Network3 Trial 012):
the old study never reached the same order of magnitude. `vf_coef`, one of the agent's
key changes, was not in the Optuna search space at all. No time-saving figure is claimed: the two
periods differ in training speed and search space, so their costs cannot be converted into each
other. A same-budget rerun was designed but not run — the model has no edge, and the rerun would
take weeks of training.

One more reason the old study tells little: up to platform 1.14.8 the `MedianPruner` warm-up in the
code was `0.3 × total_timesteps`, longer than a trial itself (`total_timesteps / 20` = `0.05 ×`), so no
trial was ever pruned. From 1.14.9 the warm-up is 30% of the trial's own steps
([`docs/hyperparameters.md`](hyperparameters.md) rule 8; [`CHANGELOG.md`](../CHANGELOG.md) 1.14.9).
