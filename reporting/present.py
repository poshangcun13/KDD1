"""Generate the initial EEG table rows from the audited participant summaries."""

from pathlib import Path
import os, json
import numpy as np

os.chdir((Path(__file__).resolve().parents[1] / "artifacts"))
e = json.loads(Path("checks/evidence.json").read_text(encoding="utf8"))
s = e["sets"]


def save(name, txt):
    Path(name).write_text(txt, encoding="utf8")


def rows(name, data):
    save("tables/" + name + ".tex", "".join(" & ".join(map(str, r)) + r" \\" + "\n" for r in data))


def fm(t, d=2):
    return [f"{x:.{d}f}" for x in t]


def per(t, d=2):
    return fm(100 * np.asarray(t), d)


def ci(v):
    return "[" + ", ".join(per(v["ci"])) + "]"


rows(
    "primary",
    [
        [
            k,
            v["n"],
            v["p"],
            *per(np.array(v["mean"])[:, 0]),
            *per([v["effect"]]),
            ci(v),
            f"${v['sign'] * 1e11:.2f}" + r"\!\times\!10^{-11}$" if k == "O" else f"{v['sign']:.7f}",
            f"{v['holm']:.6f}".rstrip("0"),
        ]
        for k, v in s.items()
    ],
)
rows(
    "prompts",
    [
        [k, *per(np.diff(-np.array(v["yz"]), axis=0)[0]), *per(np.array(v["mean"])[:, 1])]
        for k, v in s.items()
    ],
)
rows("terms", [[k, *per(v["decomp"][1:], 3)] for k, v in s.items()])
rows(
    "limits",
    [
        [
            k[0] + "/" + k[-2:],
            *fm([v[0]["c"], v[0]["upper"], v[0]["cap"]], 4),
            *fm([v[0]["cond"], v[1]["cond"], v[1]["lower"]]),
            *per([v[1]["outside"]]),
        ]
        for k, v in e["fits"].items()
    ],
)
names = [
    "Ridge",
    "ViT-B/16",
    "Ridge 0.1",
    "Ridge 10",
    "RBF kernel",
    "Fold seed 8719",
    "Fold seed 61943",
    "ESZSL",
    "ConSE-style",
    "Contrastive MLP",
    "Separate runs",
    "Pre-stimulus",
    "Repeated labels",
]
rows(
    "sensitivity",
    [
        [name, *fm(v)]
        for name, v in zip(names, e["sensitivity"].values(), strict=True)
        if name != "Pre-stimulus"
    ],
)
rows("net", [[k, *fm(v["mlp"])] for k, v in s.items()])
