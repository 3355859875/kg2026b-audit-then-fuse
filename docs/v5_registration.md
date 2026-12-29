# Stage 7 registration (written before any ADNI / AIBL result of this stage was computed)

Development used only the two NACC generations (labels seen before).

**A. Case-mix-aware calibration.** Quantile calibration assumes equal case mix. `know_mix` weights source patients to the target class proportions before the quantile map and corrects the posterior. Proportions come from published recruitment numbers, not from our labels: ADNI-1 design 200 / 400 / 200, AIBL baseline 768 / 133 / 211 (NC / MCI / dementia). Primary: `know_mix` vs `know_plain` (stage 6 method), ADNI and AIBL x {macro-F1, AUC}, 4 tests, Holm. Fair controls: vs `drop_mix` and `reg_mix`, given the same proportions, 8 tests. Content: vs `guess_mix` and `shuffle_mix`, 8 tests.

**B. Reverse transfer.** Train on ADNI or AIBL, diagnose 1,918 NACC new-battery patients with the unchanged `know_plain`. Never computed before. Primary: vs `drop` and `reg`, 8 tests; content: vs `guess_plain` and `shuffle_plain`, 8 tests.

**C. Forecasting the gain.** Expected value = out-of-fold AUC on the source population with the tests minus without them. Line fitted on 28 NACC points and frozen: gain = slope x value + intercept = 0.863 x value + -0.0090. Applied to 32 external points (ADNI and its reverse, 14 field subsets each; AIBL and its reverse, 2 each). Holds if Spearman >= 0.6 and the mean absolute error is below always guessing the NACC mean gain (0.0784).

**Already known.** Stage 6 scores of `know_q`, `drop` and `reg` on ADNI and AIBL, and the true case mix of both, had been seen. Part A is therefore not a confirmation on fresh patients. Everything is computed once.
