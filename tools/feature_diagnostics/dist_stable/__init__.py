"""Distribution-stable dataset campaign (Stage 0 + Stage 1).

Principled rebuild of a TW dataset whose Train/Valid/Test distribution drift is
minimal while behavior diversity stays intact, followed by an honest Go/NoGo.

Modules
-------
build_universe : Stage 0 — materialize per-symbol raw OHLCV npy (label-agnostic
                canonical store) + per-symbol manifest (archetype / IPO-entry /
                board / CAGR / vol).
domain_diag    : Stage 1 — pooled domain-classifier AUC + per-feature binned KL +
                label marginal H(y) + conditional sign-flip rate + behavior
                diversity coverage, all on Train-internal time sub-folds.
"""
