# Stage 8 registration (written before any ADNI / AIBL result of this stage was computed)

Development used only the two NACC generations (`results/v6/*_NACC.csv`). Two gaps of stage 7 are addressed: how few unlabelled target patients are needed, and what to do when the target site has **no equivalent test** at all.

**Learner.** Mean probability of XGBoost, LightGBM and random forest with one fixed hyper-parameter set for every arm (no selection), 3 seeds. Main setting: three shared fields (age, sex, APOE) on all four transfers (NACC->ADNI, NACC->AIBL, ADNI->NACC, AIBL->NACC).

**A. Few unlabelled patients.** Target patients are split in two halves; n patients drawn from one half provide correspondence and calibration, the other half is scored, then swapped; 20 draws. `know`: LLM one-to-one correspondence. `guess11`: correspondence from correlation profiles of the same n patients with the same one-to-one constraint (stronger than the stage 7 `guess`). Primary: `know` vs `guess11` at n = 10, 4 transfers x {macro-F1, AUC}, 8 tests, Holm, p < 0.05 and positive. Descriptive: the n at which `guess11` reaches the AUC that `know` has with 10 patients.

**B. No equivalent test (function coordinates).** The LLM judges, from instrument descriptions only, whether two tests measure the same cognitive function. Connected components of that graph are function nodes. Each site turns its own tests into rank scores and averages them per node; the model sees only shared fields and node scores. Batteries are built so that no target test has an equivalent on the source side: one of two story-recall tests and two of four span scores on the source, the remaining ones on the target (12 combinations; AIBL has the two recall tests only, 2 combinations).
- Primary (`comm`, all unlabelled patients): vs `drop` and `reg`, 4 transfers x 2 metrics, 16 tests, Holm.
- Knowledge content (n = 10; ADNI and its reverse only, since AIBL has one test per side and no wrong match is possible): vs `guess`, `shuffle` (test names permuted in the graph) and `global` (all tests pooled into one score), 12 tests, Holm.
- Reference: vs `exact` (the target happens to have the equivalent tests, upper bound); 30 shared fields; the PrimeKG-anchored variants `node`, `bridge`, `bridge_idf` and the direct variant `pair`.

**Already known.** Stage 6 / 7 scores on these cohorts with full batteries and all unlabelled patients have been seen, and the shared-field-only level is known to be weak. The few-patient and no-equivalent settings have never been computed on ADNI or AIBL. On development data the PrimeKG-anchored variants were not better than `comm` and will be reported whatever they give. Everything is computed once.
