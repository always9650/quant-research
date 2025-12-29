# RL Quick Experiment Log

## 0. Experiment ID
- ID: RL-QEXP-YYYYMMDD-XX
- Date:
- Author:
- Status: Running / Finished / Rejected / Candidate

---

## 1. Goal
> 本次實驗想解決或驗證什麼？

- Objective:
- Target metric(s):

---

## 2. Version & Environment
- Git commit:
- Git tag:
- Branch:
- Framework / Version:
- Seed(s):

---

## 3. Change Summary
> 與上一輪相比「改了什麼」

| Item | Before | After |
|-----|-------|------|
| learning_rate | | |
| n_steps | | |
| batch_size | | |
| ent_coef | | |
| others | | |

---

## 4. Training Setup
- Env:
- Episode definition:
- Total timesteps:
- # Envs:
- Eval freq:

---

## 5. Key Metrics (Result)
> 填最重要的，不追求完整

| Metric | Value |
|------|------|
| Mean episode reward | |
| Reward std | |
| Explained variance | |
| Episode length | |

---

## 6. Training Behavior Notes
- Converged: yes / no / partial
- Stable training: yes / no
- Exploration sufficient: yes / no
- Abnormal behavior (if any):

---

## 7. Quick Verdict
- Better than previous: yes / no / unclear
- Candidate for next round: yes / no
- Reason (1–2 lines):

---

## 8. Notes for Future Tuning
> 為下一輪留下線索

- What seemed to help:
- What likely hurt:
- Hypothesis for next run:
  - Command: `python main.py --gamma <float> --gae_lambda <float> --learning_rate <float>`
