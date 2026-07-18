winners: v5=S36 (inner med +0.09174 vs C00 +0.08835), junk=H23 (inner med +0.10765 vs C00 +0.10315)

paired cross-carrier delta-null: n=20 p5=-0.03839 p95=+0.03845

GT-V2 (main gate, v5_tuned vs v3_C00):
  1. h60 delta med -0.00618 > null p95 +0.03845 and > 0            -> FAIL
     per-fold: ['-0.01148', '-0.00087', '+0.00209', '-0.02530']
  2. h60 delta Q1 -0.01494 > 0                                     -> FAIL
  3. h30 delta med -0.01244 >= 0                                   -> FAIL
     per-fold: ['-0.01403', '-0.02048', '+0.00292', '-0.01085']
  4. tuned-gain med h60: v5 -0.00030 > junk +0.00198          -> FAIL
  GT-V2: 0/4 -> FAIL

GT-V1 (interaction, record-only):
  I_k = ['+0.01484', '+0.00855', '-0.01219', '-0.01475']
  median -0.00182  (fold IQR 0.02295; > 0 beyond IQR = working-point mismatch exists)

GT-Q (qdiag, record-only):
  winner-on-v5 ratio_p50: f0 +0.9635 (<0.90?) f1 +0.9964 (<0.95?)  C00-on-v5 f0 +0.8613  v3 anchor 0.9528
  GT-Q: not touched

inner->test shrinkage (h60):
  v5 winner +0.09174 -> +0.11269 (+0.02095)
  junk winner +0.10765 -> +0.11316 (+0.00551)

VERDICT: NoGo (L-HP02) — v5 representation axis doubly terminal (L-3C03 hyperparameter-invariance endorsed); interaction-null family third case; ranking baseline stays v3-94 + C00; anchor unchanged.
