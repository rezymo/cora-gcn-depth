# Reproduce the study

[Overview](../) · [Notebook](../notebooks/) · [Test coverage](../tests/)

Run these commands from the **repository root**. The [runner](run_study.py) executes the notebook’s code cells in order. It uses the same model implementation as the interactive study.

## Run the study

The archived [tables](../results/tables) and figures come from the original experiment. New runs write to `reports/`. The overview plot is rebuilt separately from the archived CSV. The short run checks the pipeline and does not reproduce the reported scores.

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


## Independent checks

- [check_graph.py](check_graph.py) uses shortest paths to check the notebook’s repeated adjacency multiplication. It also recomputes edge agreement and the size of the test groups.
- [plot_diagnostics.py](plot_diagnostics.py) draws seed variation and group errors from CSV files.
- [plot_depth.py](plot_depth.py) calculates means and sample deviations without training a model.

```bash
python scripts/check_graph.py
python scripts/plot_depth.py
python scripts/plot_diagnostics.py
```

The two plotting commands replace their corresponding PNGs under `results/figures/`. Use the archived inputs for comparisons. The full experiment fits 50 graph models, 10 feature-only controls and 50 models without dropout or weight decay. The short run uses only two epochs per fit. Its scores have no scientific interpretation.
