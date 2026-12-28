"""Fit a positive definite metric with a prescribed label block and fixed gallery norms."""

import numpy as np, json, sys, time
from pathlib import Path
from scipy.linalg import solve, eigvalsh
from core import ctr, eeg, enc, metrics, ridge, sp


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def proposed(T, frac=0.5):
    G = T @ T.T
    n = len(G)
    m = (G.sum() - np.trace(G)) / (n * (n - 1))
    base = m + (1 - m) * np.eye(n)
    delta = G - base
    c = frac * (1 - m) / np.linalg.eigvalsh(delta)[-1]
    return base - c * delta, c


def residual(M, T, V):
    N = np.linalg.inv(M)
    return np.r_[((T @ M) * T).sum(1) - 1, 1 - ((V @ N) * V).sum(1)], N


def fix(L, G, T, V, steps=20, verbose=True):
    # Impose L M L' = G. All further corrections have zero compression on span(L).
    Q, R = np.linalg.qr(L.T)
    U = Q @ np.linalg.inv(R.T)
    M = np.eye(T.shape[1]) + U @ (G - L @ L.T) @ U.T
    init = np.linalg.eigvalsh(M)
    if verbose:
        print("initial eigenvalues", init[[0, -1]], flush=True)
    for j in range(steps):
        e, N = residual(M, T, V)
        worst = abs(e).max()
        if verbose:
            print("step", j, "maxerr", worst, "L2", np.linalg.norm(e), flush=True)
        if worst < 1e-10:
            break
        B = np.vstack([T, V @ N])
        P = B @ Q
        J = (B @ B.T) ** 2 - (P @ P.T) ** 2
        alpha = solve(J, -e, assume_a="pos", check_finite=True)
        D = B.T @ (alpha[:, None] * B)
        D -= Q @ (Q.T @ D @ Q) @ Q.T
        for h in range(16):
            M1 = M + D * 2.0 ** (-h)
            M1 = (M1 + M1.T) / 2
            try:
                np.linalg.cholesky(M1)
            except np.linalg.LinAlgError:
                continue
            if np.linalg.norm(residual(M1, T, V)[0]) < np.linalg.norm(e):
                M = M1
                break
        else:
            break
    return M


def build(k="T", m="b32", stage="pilot", n=600, frac=0.5, prompt="X"):
    z = sp[k][stage + "_items"]
    g = np.load("cache/" + m + ".npz")
    L = unit(g[k + prompt][z].astype(float))
    T = unit(g["CX"][:n, 0].astype(float))
    V = unit(np.vstack([g[k + "V"][z], g["CV"][:n]]).astype(float))
    return L, T, V


def check(M, L, T, V, G):
    A = np.linalg.cholesky(M)
    B = np.linalg.inv(A).T
    T = np.vstack([L, T])
    x = unit(T @ A)
    v = unit(V @ B)
    s = x @ v.T
    s0 = T @ V.T
    return dict(
        gram=float(abs(x[: len(L)] @ x[: len(L)].T - G).max()),
        logit=float(abs(s - s0).max()),
        norm=float(abs(residual(M, T, V)[0]).max()),
        cond=float(np.linalg.cond(A)),
        rankT=int(np.linalg.matrix_rank(T)),
        rankV=int(np.linalg.matrix_rank(V)),
    )


if __name__ == "__main__":
    for k in ["O", "T"]:
        L, T, V = build(k)
        G, c = proposed(L)
        M = fix(L, G, T, V)
        print(k, c, check(M, L, T, V, G), flush=True)
        np.save("cache/edit_" + k + ".npy", M)
