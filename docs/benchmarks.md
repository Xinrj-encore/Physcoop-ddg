[PhysCoop-DDG](../README.md) / Benchmarks

# Benchmark results

These are the PhysCoop-DDG rows reported in the manuscript. The [usage guide](usage.md) describes the outputs of an individual run. The results below summarize multiple runs or assays.

## SKEMPI v2

**Table 2 · Complex-level cross-validation.** The study retained 6,706 records. Folds 0, 1 and 2 contained 2,543, 2,413 and 1,750 validation records, respectively. All records for a complex share a fold. SKEMPI v2 served for training, checkpoint selection and validation.

Each entry is the mean ± standard deviation over five independent training seeds. Single and multiple refer to one and at least two substitutions, respectively.

| Subset | Pearson ↑ | Spearman ↑ | RMSE ↓ | MAE ↓ | AUROC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 0.7522 ± 0.0050 | 0.6649 ± 0.0025 | 1.3554 ± 0.0057 | 0.9629 ± 0.0016 | 0.7913 ± 0.0062 |
| Single | 0.7412 ± 0.0010 | 0.6363 ± 0.0034 | 1.1713 ± 0.0081 | 0.8272 ± 0.0049 | 0.7765 ± 0.0159 |
| Multiple | 0.7551 ± 0.0018 | 0.7158 ± 0.0011 | 1.7194 ± 0.0003 | 1.2972 ± 0.0034 | 0.8447 ± 0.0123 |

The positive class for AUROC is experimental ΔΔG > 0. For the per-structure columns below, correlations are calculated within complexes containing at least ten records and then averaged across complexes.

| Subset | Per-structure Pearson ↑ | Per-structure Spearman ↑ |
| --- | ---: | ---: |
| All | 0.5604 ± 0.0083 | 0.5061 ± 0.0047 |
| Single | 0.5781 ± 0.0035 | 0.5248 ± 0.0019 |
| Multiple | 0.5156 ± 0.0052 | 0.4811 ± 0.0050 |

### Comparing an individual run with the manuscript

- [Each configuration](../configs/) covers a single fold and specifies training seed `42`. The [pinned splitter](https://github.com/sodaball/H3-DDG/blob/6c7a9093909215a571f359e2c915031418b631aa/skempi.py) groups records by complex and uses the fixed split seed `3745754758`. The configuration mirrors this value. The upstream splitter sets it internally.
- [Training](../train.py) selects the checkpoint by overall validation Pearson across all mutation counts. The [upstream metric implementation](https://github.com/sodaball/H3-DDG/blob/6c7a9093909215a571f359e2c915031418b631aa/utils.py) fits a linear regression of observed values on predicted values before computing SKEMPI RMSE and MAE. Keep this convention in mind when comparing errors computed directly from a prediction CSV.
- **Table 3 uses a different aggregation.** Its ablation study first averages the three fold metrics within each seed. The full model has all-mutation Pearson 0.7507 ± 0.0055 under that convention. Table 2 reports 0.7522 ± 0.0050 for the main comparison.
- The release omits the complete five-seed run archive and the individual ablation and factorial experiment outputs. A single `fold_metrics.csv` captures only the selected fold for the supplied configurations.

## BindingGYM

**Table 4 · Frozen external evaluation.** The three-fold SKEMPI ensemble was evaluated on 376,424 records from 25 mapped assays. BindingGYM data played no part in training, tuning or checkpoint selection.

| Substitutions | Pearson ↑ | Spearman ↑ | AUROC ↑ | RMSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| All | 0.3685 | 0.3746 | 0.6786 | 1.9315 |
| 1–2 | 0.3794 | 0.3934 | 0.6741 | 1.4642 |
| ≥3 | 0.3061 | 0.2972 | 0.6908 | 3.2939 |

The prediction score is the negative of the ensemble mean ΔΔG. The evaluator computes each metric within each assay and mutation subset, retains assays with at least 100 finite score pairs in that subset, and averages the assay metrics with equal weight. The set of qualifying assays can therefore differ by row. AUROC positives have experimental scores above the within-subset 90th percentile for that assay.

### Which evaluation file corresponds to Table 4?

| File | What it contains |
| --- | --- |
| `physcoop_table2_metrics.csv` | The three mutation-depth groups for the supplied predictions |
| `physcoop_per_dms_table2_metrics.csv` | Individual assay metrics behind those group means |
| `bindinggym_table2_comparison.csv` | The run alongside historical H3-DDG reference rows from a different protocol |
| `summary_metrics.json` | A separate correlation summary with a default minimum of three samples per assay |

The name [`evaluate_bindinggym_table2.py`](../scripts/evaluate_bindinggym_table2.py) refers to the metric convention in **H3-DDG Table 2**. The historical rows in that script come from the earlier study. Use the PhysCoop-only output for comparisons with **PhysCoop-DDG Table 4**. The [correlation summary](../scripts/evaluate_bindinggym.py) also provides a bootstrap interval for macro Spearman.
