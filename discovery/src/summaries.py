import numpy as np, json, csv
from pathlib import Path


def read(k):
    return json.loads(Path("results/" + k + ".json").read_text())


D = read("confirm")
C = read("controls")
P = read("probe")
B = read("boundary")
names = ["THINGS-EEG2", "Alljoined", "ORHA"]
keys = list("TAO")


def mlp(k):
    q = np.load("results/mlp_" + k + ".npy")
    return ((q[:, :, :3] + q[:, :, 3:]) / 2).mean((0, 1))


def delta(k, tag):
    table = (
        mlp(k)
        if tag == "mlp"
        else C[k + ("b16" if tag == "b16" else "b32")]["main" if tag == "b16" else tag]
    )
    return (table[1][0] - table[2][0]) * 100


with open("results/by_subject.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "corpus",
            "subject",
            "raw_YZ",
            "plus_YZ",
            "minus_YZ",
            "delta",
            "orig_X",
            "minus_X",
            "mediated_X",
            "mediated_minus_X",
        ]
    )
    for k in keys:
        d = np.load("results/confirm_" + k + ".npz")
        for s, t, ef in zip(d["subjects"], d["tab"], d["ds"]):
            w.writerow(
                [
                    k,
                    s,
                    t[0, [2, 4], 0].mean(),
                    t[0, [3, 5], 0].mean(),
                    t[1, [3, 5], 0].mean(),
                    ef,
                    *t[1, [0, 1, 6, 7], 0],
                ]
            )
labs = [
    "main",
    "b16",
    "lo",
    "hi",
    "rbf",
    "fold1",
    "fold2",
    "eszsl",
    "conse",
    "mlp",
    "disjoint_run",
    "pre",
    "same",
]
rows = [[tag, *[delta(k, tag) for k in keys]] for tag in labs]
with open("results/sensitivity_pp.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", *keys])
    w.writerows(rows)
