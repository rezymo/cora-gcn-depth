"""Rebuild two figures directly from the archived CSVs. No model fitting."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
NAVY, TEAL, RUST = "#17324a", "#00736b", "#b54a27"


def canvas(title, subtitle):
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    fig.subplots_adjust(left=0.095, right=0.96, bottom=0.17, top=0.75)
    fig.text(0.055, 0.90, title, color=NAVY, size=18, weight="bold")
    fig.text(0.055, 0.815, subtitle, color="#42586e", size=11)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.21)
    ax.tick_params(length=0, pad=8, colors=NAVY)
    return fig, ax


def stability():
    scores = (
        pd.read_csv(ROOT / "tables/all_runs.csv").pivot(
            index="layers", columns="seed", values="val_macro_f1"
        )
        * 100
    )
    fig, ax = canvas(
        "At seven layers, the seed matters",
        "Validation macro-F1 (%)    /    Each circle is one run. The line connects the five-seed means.",
    )
    ax.plot(scores.index, scores.mean(axis=1), color=TEAL, lw=2.4)
    for offset, seed in zip(np.linspace(-0.15, 0.15, 5), scores.columns):
        ax.scatter(
            scores.index + offset,
            scores[seed],
            s=42,
            color=NAVY,
            edgecolor="white",
            linewidth=0.75,
            zorder=3,
        )
    ax.set(
        xticks=scores.index, ylim=(0, 90), xlabel="GCN layers", yticks=range(0, 91, 15)
    )
    for value in [scores.loc[7].min(), scores.loc[7].max()]:
        ax.text(
            7.0,
            value + (8 if value > 40 else -7),
            f"{value:.1f}%",
            ha="center",
            va="center",
            color=RUST,
            weight="bold",
        )
    fig.savefig(ROOT / "figures/seed_spread.png", dpi=180)
    plt.close(fig)


def errors():
    rows = pd.read_csv(ROOT / "tables/error_by_homophily.csv")
    fig, ax = canvas(
        "Where do topic predictions fail?",
        "Test error (%)    /    Seed 0    /    Groups use the true topics of neighbouring papers after evaluation.",
    )
    x = np.arange(3)
    for i, (label, color) in enumerate(
        [("At least half match (882)", TEAL), ("Fewer than half match (118)", RUST)]
    ):
        values = rows.iloc[i::2, -1]
        bars = ax.bar(
            x + (i - 0.5) * 0.32, values, width=0.30, label=label, color=color
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=4, color=NAVY, weight="bold")
    ax.set(xticks=x, xticklabels=["2 layers", "5 layers", "10 layers"], ylim=(0, 105))
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(ROOT / "figures/neighbour_errors.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    stability()
    errors()
