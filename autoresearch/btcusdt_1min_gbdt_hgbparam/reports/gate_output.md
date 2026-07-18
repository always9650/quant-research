=== gbdt_hgbparam gate (winner H22) ===

inner (h60, 4-fold median): winner +0.10741 C00 +0.10114 delta +0.00627
test h30: winner med +0.12289 C00 med +0.12626 | per-fold delta -0.00695 -0.00974 +0.00169 -0.00121
test h60: winner med +0.11360 C00 med +0.11208 | per-fold delta -0.00430 -0.00003 +0.00306 -0.00439
paired delta-null: n=20 p5=-0.02307 p95=+0.01891

GT-H1.1 h60 delta med -0.00217 > null p95 +0.01891 and > 0        : fail
GT-H1.2 h60 per-fold delta Q1 -0.00432 > 0                        : fail
GT-H1.3 h30 delta med -0.00408 >= 0                            : fail
GT-H1 => FAIL

GT-H2 qdiag ratio: fold0 0.9703 (< 0.9) fold1 0.9847 (< 0.95) => fail (conditional IQR not capacity-sensitive — L-TT03 reinforced)

VERDICT: K-OF (winner wins inner (+0.00627) but fails the test-side gate — overfit direction; shrinkage +0.00843)
=> capacity axis closed; rounds 1-6 conclusions receive the capacity-immunity endorsement (L-HP01)
