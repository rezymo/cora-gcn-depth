# Reading the results

[Overview](../) · [Gallery](figures/) · [CSV guide](tables/) · [Study notebook](../notebooks/depth_study.ipynb)

## How much context helps?

The two-layer model scored 79.3% on validation, compared with 78.0% for three layers. The small gap is worth keeping in perspective. A different label split might change the ranking. The two-layer control without citation edges scored 56.9% on validation.

![Validation and test scores across depths](figures/validation_vs_test.png)

## What does the control tell us?

At five layers, mean pairwise cosine distance rises from the two-layer value of 0.272 to 0.390. At ten layers it falls to 0.029. This measure excludes zero vectors, so it cannot tell us how many activations vanished. The next run should log that fraction too.

![Mean cosine distances in the two training settings](figures/hidden_layer_mad_with_and_without_regularisation.png)

| Ten-layer model | Training F1 | Validation F1 | Last hidden MAD |
|---|---:|---:|---:|
| Main | 20.8 ± 2.9 | 19.3 ± 2.6 | 0.03 ± 0.06 |
| Both regularisers off | 98.7 ± 1.5 | 59.6 ± 4.1 | 0.38 ± 0.10 |

The change improves validation by 40.3 percentage points. Both regularisers changed together, so the [archived aggregates](tables/diagnostic_table.csv) cannot isolate their individual effects. The main and control models may also select different epochs.

## Which papers account for the errors?

![Error rates by local topic agreement](figures/neighbour_errors.png)

For seed 0, local agreement is the fraction of immediate neighbours sharing the paper’s true topic. A tie goes into the first group. These labels are used for retrospective analysis only.

| Matching neighbours | Test papers | Errors at depth 2 | Depth 5 | Depth 10 |
|---|---:|---:|---:|---:|
| At least half | 882 | 118 | 280 | 703 |
| Fewer than half | 118 | 75 | 84 | 103 |
| **Total** | **1,000** | **193** | **364** | **806** |

Counts are reconstructed from [rounded group rates](tables/error_by_homophily.csv) and checked against seed-0 test accuracy. The smaller group contributes 75 of 193 errors (38.9%) despite accounting for 11.8% of the test set. At ten layers both groups perform poorly.

## Limits of the archive

Individual scores are available for the main and feature-only runs. The archive contains summaries for the joint regularisation control, without its individual checkpoint files. Reconstructing the original embeddings or training curves requires retraining. The [offline checks](../tests/) validate recorded values and file integrity.
