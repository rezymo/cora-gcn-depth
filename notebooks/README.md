# Inside the experiment

[Open depth_study.ipynb](depth_study.ipynb) · [Setup](../scripts/) · [All figures](../results/figures/) · [Overview](../)

The notebook follows a single question from the graph structure to the errors of individual classifiers. For a quick review, start with sections 8–10. The figures below and in the notebook narrative are snapshots of the archived experiment. Code cells start without saved execution output.

| Sections | Question | Evidence |
|---|---|---|
| 1–3 | Which labels enter training? | [Split counts](../results/tables/split_counts.csv) |
| 4–5 | How quickly does the neighbourhood grow? | [Example paper](../results/figures/receptive_field_example.png) |
| 6–7 | What remains when citation links are removed? | [Control runs](../results/tables/no_links_runs.csv) |
| 8 | Which depth wins on validation? | [Selection table](../results/tables/selection_table.csv) |
| 9 | Does similarity explain the deterioration? | [Diagnostics](../results/tables/diagnostic_table.csv) |
| 10–11 | Which topics and neighbourhoods are hardest? | [Confusion matrices](../results/figures/confusion_matrices.png) |

![One paper's receptive field at three depths](../results/figures/receptive_field_example.png)

## Model and evaluation

Each GCN layer aggregates information over one hop. The feature-only control removes citation edges while retaining the convolution’s self-loops. The hidden width is 16. The main setting uses dropout 0.5, weight decay 0.0005 and learning rate 0.01. Training stops after 100 epochs without improvement or at 1,000 epochs. Each fit restores its best validation checkpoint.

For a fresh run, start JupyterLab in the project environment and execute cells from the top. The graph layout, training draws and low-dimensional projections can vary with software and hardware.
