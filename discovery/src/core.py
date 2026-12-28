"""Construct item-level inputs, fit centered ridge weights and score assignments."""

import numpy as np, json
from pathlib import Path
from scipy.optimize import linear_sum_assignment

sp = json.loads(Path("split.json").read_text())["sets"]


def enc(k, arch="b32"):
    with np.load("cache/" + arch + ".npz") as g:
        return tuple(
            g[("T" if k == "A" else k) + key].astype(float) for key in ["V", "X", "Y", "Z"]
        ) + (g["CV"].astype(float),)


def eeg(k, s, idx, stage="pilot", win=(7, 15), rep="all"):
    with np.load(f"cache/{stage}_{k}{s}.npz") as g:
        y = g["y"]
        x = g["x"][:, :, slice(*win)].astype(float)
        run = g["run"]
    x = np.clip(x, -50, 50)
    keep = np.ones(len(y), bool) if rep == "all" else (run % 2 == int(rep))
    return np.stack([x[(y == i) & keep].mean(0).ravel() for i in idx])


def ctr(x):
    return x - x.mean(0)


def ridge(X, A, B, lam=1.0, kernel="lin"):
    tr = ctr(X[A])
    te = X[B] - X[A].mean(0)
    sc = np.mean((tr**2).sum(1))
    G = tr @ tr.T / sc
    D = te @ tr.T / sc
    if kernel == "rbf":
        K = np.exp(G - 0.5 * (G.diagonal()[:, None] + G.diagonal()))
        D = np.exp(D - 0.5 * ((te**2).sum(1)[:, None] / sc + G.diagonal()))
        D = D - K.mean(0)
        G = ctr(ctr(K).T).T
    R = np.linalg.solve(G + lam * np.eye(len(A)), D.T).T
    return R - R.mean(1, keepdims=True)


def proj(x, v):
    q = np.linalg.qr(v.T, mode="reduced")[0]
    return (x @ q) @ q.T


def metrics(S):
    n = len(S)
    d = S.diagonal()
    m = (d[:, None] + d - S - S.T)[np.triu_indices(n, 1)]
    return np.array(
        [
            np.mean(m > 1e-12) + 0.5 * np.mean(abs(m) <= 1e-12),
            np.mean(S.argmax(1) == np.arange(n)),
            m.mean(),
        ]
    )


def wrong(u, rand=None):
    K = u @ u.T if rand is None else rand.random((len(u), len(u)))
    np.fill_diagonal(K, -1000)
    return linear_sum_assignment(-K)[1]
