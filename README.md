# How far should a GCN look on Cora?

**Reza Moradi** · Node classification · PyTorch Geometric · 10 depths × 5 seeds

[Notebook](notebooks/depth_study.ipynb) · [Results](results/) · [Figure gallery](results/figures/) · [Data tables](results/tables/) · [Reproduce](scripts/) · [Checks](tests/)

A two-layer graph convolutional network can reach about **37 of 2,708 papers** on average. A ten-layer network can reach roughly **2,209**. I wanted to know when that extra context helps a model infer the topic of a paper from its words and citations.

**Two layers won on validation in all five seeds.** The selected model averaged **80.1% test macro-F1**. Removing citation edges from the same architecture reduced that score to **55.7%**. The difference was 24.5 percentage points using unrounded means on this split.

![Train, validation and test macro-F1 by depth, with five-seed variation](results/figures/depth_profile.png)

## What changes with depth?

| GCN layers | Mean reach | Train F1 | Validation F1 | Test F1 |
|---:|---:|---:|---:|---:|
| **2** | 1.4% | 99.1 ± 0.9 | **79.3 ± 0.5** | 80.1 ± 0.6 |
| 5 | 30.0% | 98.7 ± 0.6 | 67.0 ± 3.1 | 66.3 ± 2.9 |
| 10 | 81.6% | 20.8 ± 2.9 | 19.3 ± 2.6 | 13.9 ± 1.7 |

Macro-F1 in percent, mean ± sample standard deviation over five seeds. Reach counts papers within the hop limit, including the starting paper. [Full comparison](results/tables/summary_table.csv)

At **five layers**, the network still fits the training labels. Validation performance drops even as the average cosine distance between hidden representations rises. Increasing similarity alone cannot explain this part of the curve.

At **seven layers**, the mean validation score of 47.7% hides a large spread. One run scored 16.6% and another reached 62.1%. A single run could give a very different impression of how quickly performance deteriorates.

![Validation scores for each of the 50 fits, arranged by depth](results/figures/seed_spread.png)

At **ten layers**, even the training score falls to 20.8%. Turning off dropout and weight decay together restores training F1 to 98.7%, while validation reaches 59.6%. [Inspect the regularisation comparison](results/#what-does-the-control-tell-us).

## Where does the model make mistakes?

In the two-layer run with seed 0, **118 of 193 mistakes** occurred in the larger group of papers where at least half the neighbours shared their topic. The smaller group was much harder to classify per paper. [See how the denominators change the interpretation](results/#which-papers-account-for-the-errors).

![Test error by depth and local topic agreement](results/figures/neighbour_errors.png)

## How to read the evidence

Cora has 5,278 undirected edges, 1,433 features per paper and seven topics. The model sees the full graph, with 140 labels for training, 500 for validation and 1,000 for testing. I used validation macro-F1 for checkpoint and depth selection. Test results at other depths are descriptive.

One fixed split limits the conclusion. My next experiment would vary dropout and weight decay separately across multiple splits, with the same tuning budget for each depth.

[Run the study](scripts/) · [Inspect archived scores](results/tables/all_runs.csv) · [Review the methods](notebooks/)

## References and further reading

- Kipf & Welling (ICLR 2017), [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907).
- Yang, Cohen & Salakhutdinov (ICML 2016), [Revisiting Semi-Supervised Learning with Graph Embeddings](https://arxiv.org/abs/1603.08861).
- Shchur et al. (2018), [Pitfalls of Graph Neural Network Evaluation](https://arxiv.org/abs/1811.05868).
- Chen et al. (AAAI 2020), [Measuring and Relieving the Over-Smoothing Problem for Graph Neural Networks from the Topological View](https://ojs.aaai.org/index.php/AAAI/article/view/5747). The Cora notebook uses a global mean over distinct pairs of non-zero vectors. It does not estimate MADGap.
