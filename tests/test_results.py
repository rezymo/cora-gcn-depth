"""Offline regression checks for the archived experiments."""

import csv
import json
import unittest
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    with (ROOT / "results/tables" / name).open() as f:
        return list(csv.DictReader(f))


def score(rows, depth, split):
    return mean(
        float(r[split + "_macro_f1"]) for r in rows if int(r["layers"]) == depth
    )


class Results(unittest.TestCase):
    def test_grid(self):
        for name, n in [("all_runs.csv", 10), ("no_links_runs.csv", 2)]:
            rows = load(name)
            self.assertEqual(len(rows), 5 * n)
            self.assertEqual(
                {(int(r["layers"]), int(r["seed"])) for r in rows},
                {(i, j) for i in range(1, n + 1) for j in range(5)},
            )
            for r in rows:
                self.assertTrue(
                    1 <= int(r["best_epoch"]) <= int(r["epochs_run"]) <= 1000
                )
                for k, v in r.items():
                    if k.endswith(
                        ("accuracy", "macro_precision", "macro_recall", "macro_f1")
                    ):
                        self.assertTrue(0 <= float(v) <= 1)

    def test_validation_selection(self):
        rows = load("all_runs.csv")
        winner = max(range(1, 11), key=lambda d: score(rows, d, "val"))
        self.assertEqual(winner, 2)
        self.assertEqual(round(100 * score(rows, winner, "val"), 1), 79.3)

    def test_reported_scores(self):
        rows = load("all_runs.csv")
        for depth, expected in [(2, 80.1), (5, 66.3), (10, 13.9)]:
            self.assertEqual(round(100 * score(rows, depth, "test"), 1), expected)
        self.assertEqual(
            round(100 * score(load("no_links_runs.csv"), 2, "test"), 1), 55.7
        )

    def test_notebook(self):
        notebook = json.loads((ROOT / "notebooks/depth_study.ipynb").read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")

    def test_seed_winners(self):
        rows = load("all_runs.csv")
        for seed in range(5):
            subset = [r for r in rows if int(r["seed"]) == seed]
            self.assertEqual(
                max(subset, key=lambda r: float(r["val_macro_f1"]))["layers"], "2"
            )

    def test_error_counts(self):
        for depth in (2, 5, 10):
            # The export has two blank headers. Read the depth by position.
            with (ROOT / "results/tables/error_by_homophily.csv").open() as f:
                group = [r for r in csv.reader(f) if r[0] == f"{depth} layers"]
            self.assertEqual(sum(int(r[2]) for r in group), 1000)
            errors = sum(round(int(r[2]) * float(r[3]) / 100) for r in group)
            run = next(
                r
                for r in load("all_runs.csv")
                if int(r["layers"]) == depth and r["seed"] == "0"
            )
            self.assertEqual(errors, round(1000 * (1 - float(run["test_accuracy"]))))

    def test_masks(self):
        rows = load("split_counts.csv")
        self.assertEqual(
            [
                sum(int(r[k]) for r in rows)
                for k in ["All papers", "Training", "Validation", "Test"]
            ],
            [2708, 140, 500, 1000],
        )

    def test_documentation(self):
        import re

        for path in [
            ROOT / "README.md",
            *[
                ROOT / d / "README.md"
                for d in (
                    "notebooks",
                    "results",
                    "results/tables",
                    "results/figures",
                    "scripts",
                    "tests",
                )
            ],
        ]:
            for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                if not target.startswith("https://"):
                    self.assertTrue(
                        (path.parent / target.split("#")[0]).exists(), target
                    )
        gallery = (ROOT / "results/figures/README.md").read_text()
        for figure in (ROOT / "results/figures").glob("*.png"):
            self.assertIn(figure.name, gallery)
