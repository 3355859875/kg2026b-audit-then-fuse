# Audit, then fuse: knowledge-guided dementia diagnosis

Course project (KG2026B). Three-class diagnosis (NC / MCI / dementia) on NACC, ADNI and AIBL, starting from the DemRKGL baseline (R-GCN / DistMult embeddings of a dementia knowledge graph plus rule-based entity activation).

The project asks two separate questions: can the baseline be improved reliably, and when does knowledge actually help?

**Short answer.** With complete data, fusion beats the baseline but knowledge adds nothing. When the training data lacks information (the target patients took different cognitive tests), LLM-supplied test correspondences help, confirmed on 2,137 patients never scored before and on two external cohorts. How much they help can be forecast from the source population alone. Even when the two sites share no equivalent test, or only 10 unlabelled target patients are available, knowledge still recovers most of the gain.

![Method](../docs/method.svg)

## Results

Test set, mean of 10 seeds, macro-F1 / AUC:

| | NACC | ADNI | AIBL |
| --- | --- | --- | --- |
| DemRKGL | 0.753 / 0.918 | 0.759 / 0.914 | 0.663 / 0.893 |
| Fused system, base version | 0.775 / 0.929 | 0.795 / 0.934 | 0.786 / 0.948 |
| **Fused system, final (+ TabPFN)** | **0.781 / 0.931** | **0.809 / 0.938** | **0.811 / 0.957** |
| Final, knowledge removed | 0.780 / 0.932 | 0.807 / 0.938 | 0.816 / 0.956 |
| Tree models only | 0.765 / 0.933 | 0.802 / 0.938 | 0.824 / 0.949 |

- Both fused versions beat DemRKGL on all six dataset x metric tests (patient-level permutation, Holm-corrected p <= 0.017).
- **The gain does not come from knowledge.** Removing it changes nothing significantly (0 of 6), and the system is not significantly better than plain tree models.
- For the base version on ADNI, the gain over a five-seed DemRKGL average is not significant, so plain ensembling may explain it.
- On AIBL, rule-based cleaning of patient entities lifts F1 to 0.764, but random entity vectors give 0.767 and standardising the inputs alone gives 0.774.

### When the training data lacks the information

NACC replaced seven cognitive tests between protocol versions. Models trained on one generation were tested on the other, with an LLM supplying the test correspondence from instrument descriptions only.

- Asking the LLM to pick one of 50+ fields got 4 of 14 matches right (Qwen3.5-9B). Pairwise judgements plus one-to-one assignment got 14 of 14.
- The first registered method (range rescaling) failed on validation and was replaced once by unlabelled quantile calibration, before any test metric was computed ([docs/v3_registration.md](../docs/v3_registration.md)).
- The frozen method was then scored on new patients and on external cohorts ([docs/v4_registration.md](../docs/v4_registration.md)). No diagnosis labels from the target population were used.

Tests passed after Holm correction. "Primary" compares with shared fields only and with regression imputation; "content" compares with correspondences guessed from correlations and with shuffled ones.

| Round | Target patients | Primary | Content |
| --- | --- | --- | --- |
| First test | 369 new, 289 old | 1 / 8 | 2 / 8 |
| Independent confirmation | 1,218 new, 919 old | **5 / 8** | 5 / 8 |
| External cohorts (train on NACC only) | ADNI 837, AIBL 516 | **6 / 8** | 4 / 8 |

Macro-F1 / AUC (bold marks our method, not the best value):

| | NACC old to new | NACC new to old | ADNI | AIBL |
| --- | --- | --- | --- | --- |
| Shared fields only | 0.713 / 0.898 | 0.685 / 0.862 | 0.657 / 0.866 | 0.326 / 0.593 |
| Guessed from correlations | 0.732 / 0.910 | 0.702 / 0.885 | 0.665 / 0.898 | 0.465 / 0.872 |
| **LLM correspondence + calibration** | **0.767 / 0.917** | **0.702 / 0.888** | **0.654 / 0.898** | **0.669 / 0.881** |

- The AIBL baseline is weak by construction: only age, sex and APOE are shared with NACC.
- F1 did not improve on ADNI. Quantile calibration assumes similar case mix, but MCI is 57% of ADNI and 24% of NACC. The next section fixes this.

### Case mix, reverse transfer, and forecasting the gain

Developed on NACC only; protocol committed before any external score ([docs/v5_registration.md](../docs/v5_registration.md)).

- **Case-mix-aware calibration** weights source patients to the target's published recruitment numbers. ADNI F1 rose from 0.655 to 0.749 (Holm p = 0.002). AUC and AIBL did not change: 1 of 4 primary tests passed. With the same case-mix information given to the baselines, the method was still better on 8 of 8 tests.
- **Correction to the table above.** Once case mix is known, guessing from correlations reaches F1 0.657 on AIBL, level with the LLM correspondence (0.644). Much of the earlier AIBL F1 advantage came from robustness to case mix.
- **Reverse transfer** (train on ADNI or AIBL, diagnose 1,918 NACC patients): 5 of 8. All four AIBL-to-NACC tests passed (AUC 0.587 to 0.827 vs shared fields); ADNI-to-NACC passed only one.
- **The gain can be forecast.** Expected value = out-of-fold AUC on the source population with the tests minus without them. A line fitted on 28 NACC scenarios and frozen predicted 32 external scenarios with Spearman 0.74 and mean absolute error 0.036 (0.087 when always guessing the mean). Forecasts are coarse when the expected value is small. The scenarios share patients and are not independent.

### No equivalent test, few patients

Main setting: only age, sex and APOE are shared. One fixed hyper-parameter set for every arm, developed on NACC only, protocol committed before any external score ([docs/v6_registration.md](../docs/v6_registration.md)).

- **Function coordinates.** The LLM judges which tests measure the same cognitive function. Connected components of that graph become shared coordinates, and each site maps its own tests onto them. The batteries were split so that no target test had an equivalent on the source side.
- **Few patients.** Correspondence and calibration use only n unlabelled target patients. The data-driven control uses the same patients and the same one-to-one constraint.

AUC:

| | NACC to ADNI | NACC to AIBL | ADNI to NACC | AIBL to NACC |
| --- | --- | --- | --- | --- |
| No equivalent test: regression imputation | 0.544 | 0.566 | 0.525 | 0.607 |
| **No equivalent test: function coordinates** | **0.766** | **0.855** | **0.717** | **0.807** |
| Upper bound: equivalent tests available | 0.771 | 0.855 | 0.733 | 0.813 |
| 10 patients: guessed from correlations | 0.747 | 0.797 | 0.705 | 0.805 |
| **10 patients: LLM correspondence** | **0.789** | **0.854** | **0.741** | **0.809** |

- Primary tests passed: 16 of 16 (function coordinates vs shared fields only and vs regression imputation) and 8 of 8 (LLM vs guessed correspondence with 10 patients).
- Stricter content controls with 10 patients (guessed, shuffled graph, all tests pooled into one score): 11 of 12.
- Matching the AUC of "LLM + 10 patients" took the data-driven control about 145 patients (NACC to AIBL), 75 (ADNI to NACC) and 14 (AIBL to NACC). On NACC to ADNI all 418 were not enough.
- Limits: the splits and the three-field restriction are constructed, not real site configurations. With 30 shared fields the gain is small and only in AUC. Substituting a same-function test directly works as well as the coordinates, and routing through PrimeKG phenotype nodes is no better.

### MRI check

Crops share one orientation, but image types are mixed: about 12% of NACC crops have a different contrast, 403 of 837 ADNI crops are grey-matter maps, and AIBL crops are not registered. A cross-fitted 3D ResNet raised image-only AUC on NACC from about 0.54 (the untrained features used by the baseline) to 0.757, yet added nothing to the clinical table (0.9309 to 0.9313, cross-validation), so it is not part of the system.

## Layout

| Path | Content |
| --- | --- |
| `src/` | All code; [`src/README.md`](../src/README.md) (Chinese) lists every script and command |
| `data/kb/` | LLM-built knowledge bases, instrument descriptions, test correspondences |
| `results/` | Aggregate metrics and paired statistics |
| `docs/` | Method and design diagrams, registrations of stages 5 to 8 |

| Stage | Main scripts |
| --- | --- |
| S1 PrimeKG path graph as attention bias | `build_vgraph.py`, `train_vkg.py` |
| S2 Soft activation, graph-agent knowledge base | `soft_prior.py`, `train_soft.py`, `kb_agent.py`, `build_llm_prior.py` |
| S3 Tabular baselines | `baselines.py` |
| S4 Residual fusion, AIBL diagnosis | `v2_fusion.py`, `aibl_diag.py` |
| S5 Cross-battery transfer | `align_pairs.py`, `align_xver.py`, `v3_server.sh` |
| S6 Confirmation, external cohorts, TabPFN fusion, MRI | `align_xver.py`, `xcohort.py`, `v4_fusion.py`, `v4_mri.py`, `v4_orient.py` |
| S7 Case mix, reverse transfer, gain forecast | `v5_core.py`, `v5_run.py`, `v5_final.py`, `v5_summary.py` |
| S8 Function coordinates, few patients | `v6_graph.py`, `v6_core.py`, `v6_run.py`, `v6_few.py`, `v6_stats.py` |

## Reproducing

```bash
cd src && uv sync
```

NACC, ADNI and AIBL require individual data-use applications, so **no patient-level file is included**: no inputs, predictions, case texts, knowledge activations or MRI caches. The code also reads the prepared inputs and baseline predictions of an earlier course task (paths in `src/common.py`), which are not redistributable for the same reason. Without them the statistics cannot be re-run, but every number above is in `results/`.

PrimeKG is available from its authors.

## Related work

Neither LLM-based cross-cohort alignment nor alignment by cognitive domain is new. [SATRL](https://arxiv.org/abs/2604.11835) encodes field descriptions with an LLM and reports zero-shot transfer from NACC to ADNI. [Mukherjee et al. (2022)](https://doi.org/10.1037/neu0000835) co-calibrate expert-assigned cognitive domains across cohorts. This project adds controls that isolate the knowledge content, a measure of how many unlabelled patients a correspondence is worth, and a forecast of the gain before transfer. It does not compare with SATRL directly.

## Limitations

The fusion was designed after the component models' NACC and ADNI test scores were known. ADNI and AIBL test sets are small (168 and 104 patients). ADNI and AIBL inputs include CDR, which overlaps with the diagnostic criteria. The NACC and ADNI test sets have been scored many times across stages. ADNI and AIBL labels were used in other experiments of this project, though not by the cross-battery method. MRI types were judged from the images, without provenance records. This is research code, not a medical device.

## Acknowledgements

DemRKGL / DemRKG (baseline), PrimeKG, Qwen3.5, Qwen3-Embedding and TabPFN v2. The frozen-backbone idea and the AIBL entity-cleaning rules examined here come from [KQC-GraphRAG](https://github.com/imDylan111/KQC-GraphRAG).

MIT License (code). Datasets and PrimeKG keep their own terms.
