from tables import data, out
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from plot_fonts import plot_fonts
import numpy as np

mpl.rcParams.update(
    {
        "font.size": 8,
        **plot_fonts(),
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "axes.labelcolor": "black",
        "text.color": "black",
        "xtick.labelcolor": "black",
        "ytick.labelcolor": "black",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "lines.linewidth": 1.55,
        "legend.fontsize": 7.35,
        "legend.frameon": False,
        "axes.axisbelow": True,
    }
)
# The canvas height keeps the caption aligned in the two-column layout.
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.20704))
fig.subplots_adjust(left=0.066, bottom=0.214, top=0.862, right=0.99, wspace=0.345)
blue = "#1E76B3"
orange = "#D45E00"
navy = "#595959"
teal = "#00896A"
for ax in [a, b, c]:
    ax.grid(axis="y", linewidth=0.55, color="#D7D7D7")
    ax.tick_params(length=0, pad=2, labelsize=7.4)
    ax.set_xlim(-0.025, 1.025)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.set_xlabel(r"Path position $\alpha$", labelpad=2)
for k, ax, cap in [("T", a, "(a)  THINGS-EEG2"), ("O", b, "(b)  ORHA")]:
    vals = data("path_" + k + ".json")
    x = np.array([v["alpha"] for v in vals])
    y = np.array([[np.mean(v[n][k], 0)[0] * 100 for v in vals] for n in ["direct", "alt"]])
    nn = data("net_" + k + ".npy")[:, :, :, 0].mean((0, 1)).reshape(2, -1).mean(0) * 100
    ax.set_ylim(15, 84)
    ax.set_yticks([20, 35, 50, 65, 80])
    ax.axvline(x[5], lw=0.85, color="#909090", linestyle=":", zorder=1)
    ax.plot(
        [0, x[5], x[5], 1],
        [y[0, 0], y[0, 0], y[0, -1], y[0, -1]],
        "--",
        color=navy,
        linewidth=1.2,
        label="Direct",
    )
    ax.scatter(x[5], 50, color=navy, s=12, zorder=4)
    ax.plot(x, y[1], "-o", ms=3, color=blue, label="Ridge")
    ax.plot(x, nn, "-^", ms=3.3, color=orange, label="MLP")
    ax.set_title(cap)
    ax.set_ylabel("Pair accuracy (%)", labelpad=3)
    z = data("probes_" + k + ".json")["items"]
    t = (
        np.array(
            [
                z[str(i) if i else "identity"]["conditions"]["noise1e3"]["pair"][3][0]
                for i in range(8)
            ]
        )
        * 100
    )
    c.plot(
        x,
        t,
        "-o" if k == "T" else "-s",
        ms=3,
        color=teal if k == "T" else "#7F54A4",
        label="T probes" if k == "T" else "O probes",
    )
c.set_title("(c)  Eight two-label probes")
c.set_ylim(-4, 106)
c.set_yticks([0, 25, 50, 75, 100])
c.set_ylabel("Detection rate (%)", labelpad=3)
fig.legend(
    *a.get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.335, -0.03),
    ncol=3,
    columnspacing=1.5,
    handletextpad=0.45,
)
fig.legend(
    *c.get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.854, -0.03),
    ncol=2,
    columnspacing=0.85,
    handletextpad=0.4,
    handlelength=1.3,
)
fig.savefig(
    out.parent / "figures" / "path.pdf",
    bbox_inches="tight",
    pad_inches=0.027,
    metadata={"Title": "Label transfer and mixture probes", "Author": None, "CreationDate": None, "ModDate": None},
)
fig.savefig(out.parent / "figures" / "path.png", bbox_inches="tight", pad_inches=0.027, dpi=175)
