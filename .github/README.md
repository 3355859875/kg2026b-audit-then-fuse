# Audit, then fuse: knowledge-guided dementia diagnosis

Course project (KG2026B). Three-class diagnosis (NC / MCI / dementia) on NACC, ADNI and AIBL, starting from the DemRKGL baseline (R-GCN / DistMult embeddings of a dementia knowledge graph plus rule-based entity activation).

The project asks two separate questions: can the baseline be improved reliably, and does any of the improvement come from knowledge?

![Method](../docs/method.svg)

## Results

Test set, mean of 10 seeds, macro-F1 / AUC:

| | NACC | ADNI | AIBL |
| --- | --- | --- | --- |
| DemRKGL | 0.753 / 0.918 | 0.759 / 0.914 | 0.663 / 0.893 |
| **Fused system** | **0.775 / 0.929** | **0.795 / 0.934** | **0.786 / 0.948** |
| Fused, knowledge removed | 0.773 / 0.929 | 0.794 / 0.934 | 0.805 / 0.948 |
| Tree models only | 0.765 / 0.933 | 0.802 / 0.938 | 0.824 / 0.949 |

- The fused system beats DemRKGL on all six dataset x metric tests (patient-level permutation, Holm-corrected p <= 0.012, same sign on validation).
- **The gain does not come from knowledge.** Removing it changes nothing significantly (0 of 6), and the system is not significantly better than plain tree models.
- On ADNI the gain over a five-seed DemRKGL average is not significant, so plain ensembling may explain it.
- On AIBL, rule-based cleaning of patient entities lifts F1 to 0.764, but random entity vectors give 0.767 and standardising the inputs alone gives 0.774.

### When the training data lacks the information

NACC replaced seven cognitive tests between protocol versions. Models trained on one generation were tested on the other, with an LLM supplying the test correspondence from instrument descriptions only.

- Asking the LLM to pick one of 50+ fields got 4 of 14 matches right (Qwen3.5-9B). Pairwise judgements plus one-to-one assignment got 14 of 14.
- With that correspondence and unlabelled quantile calibration, all 8 differences against the no-knowledge baselines were positive, but **only 1 of 8 was significant** after correction (new to old, AUC 0.859 to 0.891, p = 0.012).
- It was not significantly better than guessing the correspondence from correlations.
- The first registered method (range rescaling) failed on validation and was replaced once, before any test metric was computed. See [docs/v3_registration.md](../docs/v3_registration.md).

## Layout

| Path | Content |
| --- | --- |
| `src/` | All code; [`src/README.md`](../src/README.md) (Chinese) lists every script and command |
| `data/kb/` | LLM-built knowledge bases, instrument descriptions, test correspondences |
| `results/` | Aggregate metrics and paired statistics |
| `docs/` | Method and design diagrams, stage-5 registration |

| Stage | Main scripts |
| --- | --- |
| S1 PrimeKG path graph as attention bias | `build_vgraph.py`, `train_vkg.py` |
| S2 Soft activation, graph-agent knowledge base | `soft_prior.py`, `train_soft.py`, `kb_agent.py`, `build_llm_prior.py` |
| S3 Tabular baselines | `baselines.py` |
| S4 Residual fusion, AIBL diagnosis | `v2_fusion.py`, `aibl_diag.py` |
| S5 Cross-battery transfer | `align_pairs.py`, `align_xver.py`, `v3_server.sh` |

## Reproducing

```bash
cd src && uv sync
```

NACC, ADNI and AIBL require individual data-use applications, so **no patient-level file is included**: no inputs, predictions, case texts, knowledge activations or MRI caches. The code also reads the prepared inputs and baseline predictions of an earlier course task (paths in `src/common.py`), which are not redistributable for the same reason. Without them the statistics cannot be re-run, but every number above is in `results/`.

PrimeKG is available from its authors.

## Limitations

The fusion was designed after the component models' NACC and ADNI test scores were known. ADNI and AIBL test sets are small (168 and 104 patients). ADNI and AIBL inputs include CDR, which overlaps with the diagnostic criteria. The cross-battery study is simulated within one cohort. This is research code, not a medical device.

## Acknowledgements

DemRKGL / DemRKG (baseline), PrimeKG, Qwen3.5 and Qwen3-Embedding. The frozen-backbone idea and the AIBL entity-cleaning rules examined here come from [KQC-GraphRAG](https://github.com/imDylan111/KQC-GraphRAG).

MIT License (code). Datasets and PrimeKG keep their own terms.
