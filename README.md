# How far should a GCN look on Cora?

[Study notebook](notebooks/depth_study.ipynb) · [Run-level scores](results/tables/all_runs.csv) · [Figures](results/figures) · [Reproduction guide](#run-the-study)

A two-layer graph convolutional network can reach only **1.4%** of the papers on Cora on average. At ten layers, that figure rises to **81.6%**. Does the extra context help predict a paper’s topic?

The two-layer model had the highest mean validation macro-F1 across ten depths. On the test set it scored **80.1%**, compared with **55.7%** when citation links were removed. Beyond two layers, performance fell. The training scores help explain why.

![Training, validation and test macro-F1 across GCN depths on Cora](results/figures/depth_profile.png)

## Where performance breaks down

| Layers | Papers within reach | Train F1 | Validation F1 | Test F1 | Test accuracy |
|---:|---:|---:|---:|---:|---:|
| **2** | 1.4% | 99.1 ± 0.9 | **79.3 ± 0.5** | 80.1 ± 0.6 | 81.3 ± 0.8 |
| 5 | 30.0% | 98.7 ± 0.6 | 67.0 ± 3.1 | 66.3 ± 2.9 | 66.2 ± 2.8 |
| 10 | 81.6% | 20.8 ± 2.9 | 19.3 ± 2.6 | 13.9 ± 1.7 | 16.9 ± 2.0 |

Scores are percentages, reported as mean ± sample standard deviation over five seeds on one fixed split. F1 gives each topic equal weight. Reach measures how many papers are accessible along graph paths. It does not measure how much influence each paper has.

**At five layers**, the network still fits the training labels. Validation performance drops even though the last hidden layer has greater mean pairwise cosine distance (MAD) than at two layers. A simple account in which all embeddings gradually become alike misses this part of the curve.

**At ten layers**, even training performance collapses. Last-layer MAD falls to 0.029. Removing dropout and weight decay together raises training macro-F1 from 20.8% to 98.7%, but validation reaches only 59.6%. This [diagnostic](results/tables/diagnostic_table.csv) suggests that the training setup matters. It cannot separate the effects of the two regularisers or establish a single cause.

![Hidden-layer distances with and without dropout and weight decay](results/figures/hidden_layer_mad_with_and_without_regularisation.png)

## Which papers are hardest to classify?

For the two-layer model with seed 0, the error rate was **13.4%** among 882 test papers where at least half the neighbours shared the paper’s topic. It reached **63.6%** among the other 118 papers. This [breakdown](results/tables/error_by_homophily.csv) uses true labels after evaluation. It describes where errors occurred and would not be available as a prediction rule for unlabelled papers.

## Experimental design

- **Graph** — 2,708 papers, 5,278 undirected links, 1,433 word features per paper and seven topics. Features are row-normalised.
- **Split** — Public Planetoid masks with 140 training, 500 validation and 1,000 test nodes. The full graph is visible during training. Only training labels contribute to the loss.
- **Comparison** — One to ten GCN layers, seeds 0–4, hidden width 16, dropout 0.5, learning rate 0.01 and weight decay 0.0005. The [feature-only controls](results/tables/no_links_runs.csv) use one or two layers.
- **Selection** — Compare depths by mean validation macro-F1. Test scores for other depths are descriptive. Seed variation does not capture uncertainty across different graphs or label splits.

A useful follow-up would vary dropout and weight decay independently across several splits, keeping the validation budget equal at each depth.

## Run the study

The archived [tables](results/tables) and figures come from the original experiment. New runs write to `reports/`. The overview plot is rebuilt separately from the archived CSV. The short run checks the pipeline and does not reproduce the reported scores.

From the repository root, check the archived scores and notebook syntax using only Python.

```bash
python3 -m unittest discover -s tests -v
```

For a CPU run on Linux with Python 3.12, use a fresh environment. The first run downloads Cora through PyTorch Geometric.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/run_study.py --smoke
```

| Command | Output |
|---|---|
| `python scripts/run_study.py --smoke` | Two seeds and two epochs per fit under `reports/smoke/` |
| `python scripts/run_study.py` | Full study with checkpoints, figures and tables under `reports/` |
| `python scripts/plot_depth.py` | Refreshes `results/figures/depth_profile.png` from the archived runs |

To explore interactively, install JupyterLab in the same environment and open the notebook. Run cells in order. The notebook uses CUDA when available. Hardware and library versions can affect numerical results.

## References and further reading

- Kipf & Welling (ICLR 2017), [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907).
- Yang, Cohen & Salakhutdinov (ICML 2016), [Revisiting Semi-Supervised Learning with Graph Embeddings](https://arxiv.org/abs/1603.08861).
- Shchur et al. (2018), [Pitfalls of Graph Neural Network Evaluation](https://arxiv.org/abs/1811.05868).
- Chen et al. (AAAI 2020), [Measuring and Relieving the Over-Smoothing Problem for Graph Neural Networks from the Topological View](https://ojs.aaai.org/index.php/AAAI/article/view/5747). This study uses a global mean over distinct node pairs. It does not estimate MADGap.
