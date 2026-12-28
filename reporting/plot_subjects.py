"""Plot paired participant scores from the audited summaries."""

from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_fonts import plot_fonts

root = Path(__file__).resolve().parent
s = json.loads((root.parent / "artifacts" / "checks" / "evidence.json").read_text(encoding="utf8"))[
    "sets"
]


def ci(v):
    return "[" + ", ".join(f"{x:.2f}" for x in 100 * np.asarray(v["ci"])) + "]"


plt.rcParams.update(
    {
        **plot_fonts(),
        "font.size": 8.2,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#202020",
        "axes.labelcolor": "black",
        "text.color": "black",
        "xtick.labelcolor": "black",
        "ytick.labelcolor": "black",
        "axes.titleweight": "bold",
        "axes.titlesize": 8.5,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
    }
)
gray, blue, red = "#595959", "#1E76B3", "#D45E00"


def finish(f, n):
    f.savefig(
        root.parent / "artifacts" / "figures" / (n + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"},
    )
    plt.close(f)


# The canvas height keeps the caption aligned in the two-column layout.
f, axes = plt.subplots(1, 3, figsize=(6.82, 2.29117), layout="constrained", sharey=True)
for i, (ax, (k, v), name) in enumerate(zip(axes, s.items(), ["THINGS-EEG2", "Alljoined", "ORHA"])):
    y = np.array(v["subject"]) * 100
    ax.axhline(50, color="#7F7F7F", lw=0.8, ls="--")
    ax.set_ylim(8, 98)
    ax.set_yticks([20, 40, 50, 60, 80])
    ax.set_xlim(-0.32, 2.32)
    if i == 0:
        ax.set_ylabel("Pair accuracy (%)")
    ax.plot(range(3), y.T, color="#BEBEBE", lw=0.65, alpha=0.7, zorder=1)
    for u, c in enumerate((gray, blue, red)):
        ax.scatter(np.full(len(y), u), y[:, u], s=7, color=c, alpha=0.6, lw=0)
        ax.scatter(
            u, y[:, u].mean(), marker="D", s=37, color=c, edgecolor="white", lw=0.9, zorder=4
        )
    ax.set_title(name + "  (n = " + str(v["n"]) + ")")
    ax.set_xticks(range(3), ["Original", "Positive", "Reverse"])
    ax.set_xlabel("Δ = %.2f pp  " % (v["effect"] * 100) + ci(v), fontsize=8)
finish(f, "subjects")
