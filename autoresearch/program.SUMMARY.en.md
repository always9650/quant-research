# program.md — LLM tuning loop for PPO / Network / Feedback (English summary)

Summary of [`program.md`](program.md) (Traditional Chinese, the version the agent follows). Where they differ, `program.md` wins.

## Role and goal

An LLM agent explores one dimension of an RL trading model — PPO hyperparameters, network architecture, or the expert-feedback reward — and tries to maximise validation Sharpe ratio within a fixed `total_timesteps` budget. Bug hunting uses [`debug_program.md`](debug_program.md); data-processor research uses `data_program.md`.

## Rules that shape every trial

- **One campaign, one playbook, one variable per trial.** The playbook is picked from the prompt (`--network.*`, `--feedback.*`, otherwise PPO). Changing parameters from two types in one campaign is refused; only coupled pairs listed in `_common.md` §1.2 may move together.
- **Inherit, do not rediscover.** Each campaign starts from the champion parameters in `baseline.md` §A and skips the saturated axes in §B; a parameter range with ≥ 3 consecutive `Refine`/`Noise` decisions is saturated.
- **Design-principle gate.** Changes of the kinds listed in `_common.md` §3 must come with a table aligning them to the ten principles in `rl_design_principles.md`.
- **The decision is computed, not written by hand.** `tools/compare_runs.py` turns baseline vs. candidate into a standardised improvement with a seed-noise floor and returns the decision string that is pasted into the report as is.

## Steps

1. **Plan** — read the results TSV, `baseline.md`, the campaign's `research_tree.md` and `databackground.md` (epochs per budget); state the reasoning for the one change.
2. **Train** — playbook command template with early-stop settings; a monitor loop may early-kill a run (`decision=Crash`).
3. **Plot** and 4. **read the curves** — structured metrics first, PNG only as a check; behavioural checks (hold-only policy, reward positive while holding, direction accuracy below random).
5. **Compare** with the last kept trial via `read_metrics.py` and `compare_runs.py`.
6. **Record** — one TSV row, a report from `report_example.md`, one line in `research_tree.md`, a commit per layer.
7. **Decide** — Keep / Noise / Refine / Saturate / Crash / Converge; a Keep needs a second seed and updates `baseline.md` in the same round; Converge needs a hold-out run on the test split.
8. **Loop** back to step 1, or write `closure.md` once Converge passes hold-out.
9. **Close** — `campaign.yaml` verdict, review by ResearchReviewer, then a PR merged by CodeReviewer.
