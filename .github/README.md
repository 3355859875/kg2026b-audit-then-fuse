# Audit, then fuse: knowledge-guided dementia diagnosis

Course project (KG2026B). Three-class diagnosis (NC / MCI / dementia) on NACC, ADNI and AIBL, starting from the DemRKGL baseline (R-GCN / DistMult embeddings of a dementia knowledge graph plus rule-based entity activation).

The project asks two separate questions: can the baseline be improved reliably, and when does knowledge actually help?

**Short answer.** With complete data, fusion beats the baseline but knowledge adds nothing. When the training data lacks information (the target patients took different cognitive tests), LLM-supplied test correspondences help, confirmed on 2,137 patients never scored before and on two external cohorts.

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
- F1 did not improve on ADNI. Quantile calibration assumes similar case mix, but MCI is 57% of ADNI and 24% of NACC; range rescaling reaches F1 0.726 there.
- Given enough unlabelled target patients, guessing from correlations matches the LLM on AUC. The advantage of knowledge is in F1, and mostly where few fields are shared.

### MRI check

Crops share one orientation, but image types are mixed: about 12% of NACC crops have a different contrast, 403 of 837 ADNI crops are grey-matter maps, and AIBL crops are not registered. A cross-fitted 3D ResNet raised image-only AUC on NACC from about 0.54 (the untrained features used by the baseline) to 0.757, yet added nothing to the clinical table (0.9309 to 0.9313, cross-validation), so it is not part of the system.

## Layout

| Path | Content |
| --- | --- |
| `src/` | All code; [`src/README.md`](../src/README.md) (Chinese) lists every script and command |
| `data/kb/` | LLM-built knowledge bases, instrument descriptions, test correspondences |
| `results/` | Aggregate metrics and paired statistics |
| `docs/` | Method and design diagrams, registrations of stages 5 and 6 |

| Stage | Main scripts |
| --- | --- |
| S1 PrimeKG path graph as attention bias | `build_vgraph.py`, `train_vkg.py` |
| S2 Soft activation, graph-agent knowledge base | `soft_prior.py`, `train_soft.py`, `kb_agent.py`, `build_llm_prior.py` |
| S3 Tabular baselines | `baselines.py` |
| S4 Residual fusion, AIBL diagnosis | `v2_fusion.py`, `aibl_diag.py` |
| S5 Cross-battery transfer | `align_pairs.py`, `align_xver.py`, `v3_server.sh` |
| S6 Confirmation, external cohorts, TabPFN fusion, MRI | `align_xver.py`, `xcohort.py`, `v4_fusion.py`, `v4_mri.py`, `v4_orient.py` |

## Reproducing

```bash
cd src && uv sync
```

NACC, ADNI and AIBL require individual data-use applications, so **no patient-level file is included**: no inputs, predictions, case texts, knowledge activations or MRI caches. The code also reads the prepared inputs and baseline predictions of an earlier course task (paths in `src/common.py`), which are not redistributable for the same reason. Without them the statistics cannot be re-run, but every number above is in `results/`.

PrimeKG is available from its authors.

## Limitations

The fusion was designed after the component models' NACC and ADNI test scores were known. ADNI and AIBL test sets are small (168 and 104 patients). ADNI and AIBL inputs include CDR, which overlaps with the diagnostic criteria. The NACC and ADNI test sets have been scored many times across stages. ADNI and AIBL labels were used in other experiments of this project, though not by the cross-battery method. MRI types were judged from the images, without provenance records. This is research code, not a medical device.

## Acknowledgements

DemRKGL / DemRKG (baseline), PrimeKG, Qwen3.5, Qwen3-Embedding and TabPFN v2. The frozen-backbone idea and the AIBL entity-cleaning rules examined here come from [KQC-GraphRAG](https://github.com/imDylan111/KQC-GraphRAG).

MIT License (code). Datasets and PrimeKG keep their own terms.
