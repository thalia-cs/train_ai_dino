"""Saves the numbers of a training run and draws them.

distill.py keeps two files in runs/<name>/ up to date while it trains:

    metrics.csv     all the numbers, one row per round
    training.png    the same as charts

    python charts.py runs/distill    # draw a run again
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"

# column in metrics.csv -> chart title
TITLES = {
    "validation_mean": "Steps survived in validation, average",
    "validation_worst": "Steps survived in validation, worst game",
    "accuracy": "Moves that match the teacher",
    "corrections": "Samples where the teacher overruled the rule bot",
}


class TrainingLog:
    """Collects rows of numbers and rewrites metrics.csv and training.png."""

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.rows = []

    def add(self, samples, **values):
        self.rows.append({"samples": samples, **values})

    def save(self):
        with open(self.out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        draw(self.out_dir)


def draw(run):
    run = Path(run)
    with open(run / "metrics.csv", newline="", encoding="utf-8") as file:
        rows = [{name: float(value) for name, value in row.items()} for row in csv.DictReader(file)]
    samples = [row["samples"] for row in rows]

    figure, axes = plt.subplots(2, 2, figsize=(9.6, 6.2))
    for ax, (name, title) in zip(axes.flatten(), TITLES.items()):
        ax.plot(samples, [row[name] for row in rows], color=BLUE, linewidth=2, marker="o", markersize=6, clip_on=False)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b5b5b5")
        ax.tick_params(length=0, labelsize=9, labelcolor=MUTED)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_formatter(FuncFormatter(short))
        if name == "accuracy":  # always close to 100%, so don't start this one at 0
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
        else:
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(FuncFormatter(short))
    figure.supxlabel("training samples so far", fontsize=10, color=MUTED)
    figure.tight_layout(h_pad=1.8, w_pad=1.8)
    figure.savefig(run / "training.png", dpi=130, facecolor="white")
    plt.close(figure)


def short(value, _=None):
    if abs(value) >= 1e6:
        return f"{value / 1e6:g}M"
    if abs(value) >= 1e4:
        return f"{value / 1e3:g}k"
    return f"{value:g}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="folder with a metrics.csv")
    folder = parser.parse_args().run
    draw(folder)
    print(f"saved {Path(folder) / 'training.png'}")
