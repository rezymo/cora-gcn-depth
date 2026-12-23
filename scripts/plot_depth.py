"""Rebuild the overview from individual runs, with no ML dependencies."""

import csv
from pathlib import Path
from statistics import mean, stdev
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / "results/tables/all_runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    depths = list(range(1, 11))
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.75, bottom=0.15)
    fig.text(
        0.085,
        0.9,
        "How far does another layer take us?",
        fontsize=19,
        weight="bold",
        color="#192e43",
    )
    fig.text(
        0.085,
        0.815,
        "Cora   /   Public split     •     Lines show five-seed means. Bands show one sample standard deviation.",
        fontsize=11,
        color="#42586e",
    )
    for split, color in [("train", "#607995"), ("val", "#007468"), ("test", "#ce552b")]:
        vals = [
            [100 * float(r[split + "_macro_f1"]) for r in rows if int(r["layers"]) == d]
            for d in depths
        ]
        y = list(map(mean, vals))
        std = list(map(stdev, vals))
        ax.fill_between(
            depths,
            [max(0, m - s) for m, s in zip(y, std)],
            [min(100, m + s) for m, s in zip(y, std)],
            alpha=0.11,
            color=color,
        )
        ax.plot(
            depths,
            y,
            "o-" if split != "test" else "s--",
            lw=2,
            color=color,
            label={"train": "Training", "test": "Test", "val": "Validation"}[split],
        )
    ax.set(
        xticks=depths,
        xlabel="Graph convolution layers",
        ylabel="Macro-F1 (%)",
        ylim=(0, 105),
    )
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower left", ncol=3, frameon=False)
    fig.savefig(ROOT / "results/figures/depth_profile.png", dpi=165)


if __name__ == "__main__":
    main()
