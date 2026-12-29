# Stage 6 registration (each part written before its results were computed)

**A. Independent confirmation.** Same method, models, correspondences, features, seeds and controls as stage 5. The roles of the target-generation patients are swapped: calibration uses unlabelled scores of the validation and test patients, evaluation uses the training-split patients (1,218 new, 919 old), never scored before. Their labels were training data only in the opposite direction. Decided after seeing the stage 5 test result (1 / 8). Primary and content tests as in stage 5: 8 tests each, Holm, p < 0.05 and same sign as the stage 5 test. Computed once; the stage 5 result stays reported.

**D. External cohorts.** Train on NACC new-battery patients (1,218, hyper-parameters on 331), diagnose all of ADNI (837) and AIBL (516), which use the old battery. No target labels for training or selection. The correspondence is the stage 5 new-to-old one, not re-run. Each patient is calibrated with the unlabelled scores of the other half of the cohort. MMSE, CDR and MRI are not used. Primary: `know_q` vs `drop` and `reg`; content: `know_q` vs `datacorr` and `shuffleq`; 2 cohorts x {macro-F1, AUC}, 8 tests each, Holm, p < 0.05 and positive difference. Computed once.

**C. Fusion with TabPFN v2.** Candidates compared on validation only. Chosen: 1/4 each for DemRKGL, soft-activation model, trees and TabPFN, same weights on all datasets. Test computed once: vs DemRKGL, vs trees, vs the base fusion, and vs the same system without knowledge, 6 tests each, Holm.

**B. MRI.** The 3D network was judged on cross-validation and validation only. It added nothing to the clinical table, so no test metric was computed.
