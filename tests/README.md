# What the checks cover

[Project](../) · [Reproduction guide](../scripts/) · [Test code](test_results.py)

Run from the root with Python 3.12. The offline checks use the standard library.

```bash
python -m unittest discover -s tests -v
```

The checks cover the depth–seed grid, metric bounds, selected depth, reported scores, error counts, split totals, local links and notebook syntax. The [workflow](../.github/workflows/checks.yml) runs them on pushes and pull requests.

For an independent graph check use [check_graph.py](../scripts/check_graph.py) with the full environment. A smoke run exercises the training pipeline. Neither check reproduces the full training experiment.
