# Stage 5 registration (written before any test-patient metric was computed)

**Question.** Does knowledge help when the training data genuinely lacks the information? NACC changed its cognitive battery (UDS v1/2 -> v3). A model trained on one generation has never seen the other generation's tests.

**Setup.** Train on source-generation patients, evaluate on target-generation patients, in both directions. Learner: mean probability of XGBoost, LightGBM and random forest, 10 seeds, hyper-parameters chosen on source-generation validation patients.

**Knowledge.** An LLM reads instrument descriptions only (no data, no labels). It scores every (new test, source field) pair for equivalence; a one-to-one assignment gives the correspondence.

**Method change on validation.** The first registered method (`know`, linear rescaling by score range) failed on validation patients. The main method was changed once, to `know_q`: the same correspondence plus quantile calibration on unlabelled target-generation training patients.

**Primary test.** `know_q` vs `drop` (shared fields only) and `reg` (regression imputation): 2 directions x {macro-F1, AUC}, 8 tests, Holm, p < 0.05 and same sign on validation.

**Knowledge-content test.** `know_q` vs `datacorr` (same unlabelled patients, correspondence guessed from correlations) and `shuffleq` (same calibration, wrong correspondence): 8 tests, same rule.

The failed method `know` is reported on test as well. Test metrics are computed once; no method change afterwards.
