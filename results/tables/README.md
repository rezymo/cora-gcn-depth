# Data behind the figures

[Overview](../../) · [Interpretation](../) · [Gallery](../figures/)

Start with [all_runs.csv](all_runs.csv) to analyse seed variation. Each row represents a fitted model. The pair `layers, seed` uniquely identifies a run within each experiment.

| File | Contents | Use |
|---|---|---|
| [Graph facts](data_facts.csv) | Nodes, features, edges and masks | Check the two directed entries per undirected edge |
| [Quality checks](data_quality.csv) | Seven integrity checks | Inspect missing features, duplicate edges and overlapping masks |
| [Split counts](split_counts.csv) | Class frequencies by split | Compare training balance and test prevalence |
| [Main runs](all_runs.csv) | 50 fits, depths 1–10 | Compute means and sample deviations |
| [No-link runs](no_links_runs.csv) | 10 fits, depths 1–2 | Compare matched depths without citation links |
| [Selection](selection_table.csv) | Training and validation summaries | Rank depth by mean validation macro-F1 |
| [Diagnostics](diagnostic_table.csv) | Two regularisation settings | Compare fitting and hidden-vector distances |
| [Final comparison](summary_table.csv) | Three graph depths and two controls | Inspect accuracy, precision, recall and F1 together |
| [Local agreement](error_by_homophily.csv) | Six group summaries for seed 0 | Convert each rate to a count using its own denominator |

## Units and conventions

Run-level accuracy, precision, recall and F1 are fractions. Multiply by 100 for percentages. Loss is cross-entropy. The summary tables use percentages with sample standard deviations across seeds, except for distances and epoch numbers. The best epoch column summarises the mean selected epoch rounded to an integer. A dash denotes an unavailable metric.

The selection and diagnostic exports have two header rows followed by the index label. The final comparison has two header rows. Use the plain run files for numerical work.

```python
import pandas as pd

runs = pd.read_csv("results/tables/all_runs.csv")
scores = runs.groupby("layers")["val_macro_f1"].agg(["mean", "std"])
print((100 * scores).round(1))
```
