"""Draw the charts of the documentation: python scripts/figures.py (needs matplotlib).

short-samples.svg shows the first column of the table "Published tests and the defaults" in
docs/validation/many-assets.md; diagnostics.svg is what the example in docs/guide/plots.md draws.
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).parents[1] / "docs"
# The same bytes on every run.
matplotlib.rcParams["svg.hashsalt"] = "aptests"


def save(fig, name):
    fig.savefig(DOCS / "images" / name, metadata={"Date": None})
    plt.close(fig)


def short_samples():
    text = (DOCS / "validation/many-assets.md").read_text(encoding="utf-8")
    table = text.split("| Function | N = 25, T = 120 |")[1].split("\n\n")[0]
    rows = re.findall(r"^\| `(.+?)` \| ([\d.]+)% / ([\d.]+)% \|", table, re.M)
    assert len(rows) == 7, rows
    rows = sorted(((name, float(old), float(new)) for name, old, new in rows), key=lambda row: row[1])
    ink, quiet, orange, blue = "#14233b", "#5b6675", "#f47230", "#257de0"
    with plt.rc_context({"font.family": "sans-serif", "font.size": 10, "text.color": ink}):
        fig, ax = plt.subplots(figsize=(7.6, 3.9), layout="constrained")
        ax.axvline(5, color=quiet, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.annotate("5% is right", (5, len(rows) - 0.45), (4, 0), textcoords="offset points", color=quiet)
        for y, (_, old, new) in enumerate(rows):
            ax.plot([new, old], [y, y], color="#d5e6fb", lw=4, zorder=2, solid_capstyle="round")
            ax.annotate(f"{old:g}%", (old, y), (9, 0), textcoords="offset points", va="center")
        for column, color, label in ((1, orange, "textbook p-value"), (2, blue, "aptests default")):
            ax.scatter(
                [row[column] for row in rows], range(len(rows)), s=75, color=color, ec="white", lw=1.5,
                label=label, zorder=3,
            )  # fmt: skip
        ax.set_yticks(range(len(rows)), [row[0] for row in rows], family="monospace")
        ax.set(xlim=(0, 80), ylim=(-0.6, len(rows) + 0.1), xlabel="How often a true null is rejected (%)")
        ax.tick_params(length=0, colors=ink)
        ax.xaxis.label.set_color(ink)
        ax.grid(axis="x", color="#e6e9ee", lw=1)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.legend(loc="lower right", frameon=True, edgecolor="none", facecolor="white", framealpha=1)
        save(fig, "short-samples.svg")


def diagnostics():
    text = (DOCS / "guide/plots.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(.*?)plt\.close\(fig\)", text, re.S)
    names = {}
    exec(code[1], names)
    save(names["fig"], "diagnostics.svg")


if __name__ == "__main__":
    short_samples()
    diagnostics()
