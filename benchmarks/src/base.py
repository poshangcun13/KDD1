"""Shared helpers for fold construction, EEG readout, metric fitting and verification."""

from prepare import Path, ca, csv, data, json, np, r, re, read, root, sys
from scipy.linalg import solve, eigvalsh
from scipy.stats import spearmanr, kendalltau, binomtest
from scipy.special import softmax
import time

res = Path("results")
sp = read(r / "split.json")["sets"]
conf = read(r / "results/confirm.json")
seeds = read(Path("../seeds.json"))


def ser(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def save(fn, o):
    p = res / (fn + ".json")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(o, default=ser, allow_nan=False, indent=1), encoding="utf8")
    tmp.replace(p)


def line(f, o):
    with (res / (f + ".jsonl")).open("a", encoding="utf8") as h:
        h.write(json.dumps(o, allow_nan=False, default=ser) + "\n")


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)


def ctr(a):
    return a - a.mean(-2, keepdims=True)


def norm(a):
    return np.linalg.norm(a)


def gram(x):
    return x @ x.swapaxes(-1, -2)


def off(a):
    return a[np.triu_indices(len(a), 1)]


def ci(x):
    x = np.asarray(x)
    rng = np.random.default_rng(67489)
    a = x[rng.integers(len(x), size=(9999, len(x)))].mean(1)
    return np.quantile(a, [0.025, 0.975], axis=0)


def folds(n):
    for b in np.array_split(np.random.default_rng(490).permutation(n), 4):
        yield np.setdiff1d(np.arange(n), b), b


def ridge(X, Y):
    U = ctr(X)
    Z = Y - X.mean(-2, keepdims=True)
    W = (Z @ U.swapaxes(-1, -2)) @ np.linalg.inv(
        gram(U) + (U * U).sum((-1, -2), keepdims=True) / U.shape[-2] * np.eye(U.shape[-2])
    )
    return W - W.mean(-1, keepdims=True)


def readout(x):
    return [(a, b, ridge(x[..., a, :], x[..., b, :])) for a, b in folds(x.shape[-2])]


def margins(S):
    i, j = np.triu_indices(S.shape[-1], 1)
    return S[..., i, i] + S[..., j, j] - S[..., i, j] - S[..., j, i]


def hit(x):
    return (x > 1e-12).astype(float) + 0.5 * (abs(x) <= 1e-12)


def scores(S):
    d = margins(S)
    return np.stack(
        [hit(d).mean(-1), (S.argmax(-1) == np.arange(S.shape[-1])).mean(-1), d.mean(-1)], -1
    )


def test(ws, K):
    return np.mean([scores(w @ K[a][:, b]) for a, b, w in ws], 0)


def orig(k):
    return [np.load(r / "cache" / (a["name"] + ".npz"))["M"] for a in conf[k]["audit"]]


def load_eeg(k):
    z = sp[k]["hold_items"]
    feats = []
    for s in conf[k]["subjects"]:
        a = np.load(r / f"cache/hold_{k}{s}.npz")
        x = np.clip(a["x"].astype(float), -50, 50)
        y = a["y"]
        feats.append(np.stack([x[y == i].mean(0) for i in z]))
    return np.stack(feats)


def signals(k):
    return {
        l: readout(load_eeg(l)[:, :, :, 7:15].reshape(len(conf[l]["subjects"]), -1, 136))
        for l in ("TA" if k == "T" else "O")
    }


def cal(k):
    with np.load(r / "cache/b32.npz") as g:
        z = sp[k]["hold_items"]
        L, Y, Z, V = [unit(g[k + t][z].astype(float)) for t in "XYZV"]
        return (
            L,
            Y,
            Z,
            unit(g["CX"][:600, 0].astype(float)),
            np.vstack((V, unit(g["CV"][:600].astype(float)))),
        )


def anchors():
    with np.load(r / "cache/b32.npz") as g:
        return unit(g["CX"][:600, 0].astype(float)), unit(g["CV"][:600].astype(float))


def sqrtM(M):
    w, u = np.linalg.eigh(M)
    assert w[0] > 0
    return (u * np.sqrt(w)) @ u.T


def kernel(M, L):
    K = L @ M @ L.T
    w = np.sqrt(K.diagonal())
    return K / np.outer(w, w)


def evalues(ws, Y, Z, M):
    K = [kernel(M, v) for v in [Y, Z]]
    return {k: np.mean([test(w, g) for g in K], 0) for k, w in ws.items()}


def spec(L):
    G = gram(L)
    mu = off(G).mean()
    F = np.eye(len(G)) * (1 - mu) + mu
    return G, F, 1 / (eigvalsh(G, F)[-1] - 1)


def residual(M, T, V):
    VN = V @ np.linalg.inv(M)
    return np.r_[((T @ M) * T).sum(1) - 1, 1 - (VN * V).sum(1)], VN


def restore(M, L, H, T, V, steps=90):
    Q, R = np.linalg.qr(L.T)
    U = Q @ np.linalg.inv(R.T)
    M = M + U @ (H - L @ M @ L.T) @ U.T
    M = (M + M.T) / 2
    np.linalg.cholesky(M)
    for it in range(steps):
        e, VN = residual(M, T, V)
        if max(abs(e)) < 1e-10:
            break
        B = np.vstack([T, VN])
        J = gram(B) ** 2 - gram(B @ Q) ** 2
        a = solve(J, -e, assume_a="pos")
        D = B.T @ (a[:, None] * B)
        D -= Q @ (Q.T @ D @ Q) @ Q.T
        for h in range(16):
            Z = M + D * (0.5**h)
            Z = (Z + Z.T) / 2
            try:
                np.linalg.cholesky(Z)
            except np.linalg.LinAlgError:
                continue
            if norm(residual(Z, T, V)[0]) < norm(e):
                M = Z
                break
        else:
            break
    return M, it


def verify(M, L, H, T, V):
    A = np.linalg.cholesky(M)
    X = np.vstack((L, T))
    Y = unit(X @ A)
    Z = unit(V @ np.linalg.inv(A).T)
    g = np.max(abs(gram(Y[: len(L)]) - H))
    c = np.max(abs(Y @ Z.T - X @ V.T))
    n = np.max(abs(residual(M, X, V)[0]))
    ev = eigvalsh(M)
    return dict(gram=g, cross=c, norm=n, kappa=np.sqrt(ev[-1] / ev[0]), worst=max(g, c, n))


def fit(name, L, H, T, V, start=None, steps=90):
    path = ca / (name + ".npz")
    if path.exists():
        a = np.load(path)
        M = a["M"]
        it = int(a["it"])
    else:
        M, it = restore(np.eye(L.shape[1]) if start is None else start, L, H, T, V, steps)
    meta = verify(M, L, H, T, V)
    if not path.exists():
        np.savez(path, M=M, it=it)
    meta.update(name=name, it=it)
    if meta["worst"] > 1e-8:
        raise ValueError("residual %.5g" % meta["worst"])
    return M, meta


def joint(name, L, T, V, ratios=(0.45, 0.30, 0.15, 0.075)):
    G, F, cap = spec(L)
    assert np.linalg.matrix_rank(L) == len(L)
    assert np.linalg.matrix_rank(np.vstack([L, T])) == np.linalg.matrix_rank(V) == 512
    for ratio in ratios:
        c = ratio * cap
        out = []
        for tag, sg in [("plus", 1), ("minus", -1)]:
            p = f"{name}_{ratio}_{tag}"
            try:
                M, m = fit(p, L, F + sg * c * (G - F), T, V)
                m.update(c=c, ratio=ratio)
                out.append((M, m))
                line("fits", m)
            except (ValueError, np.linalg.LinAlgError) as exc:
                line("fits", dict(name=p, fail=str(exc)))
                break
        if len(out) == 2:
            return [v[0] for v in out], [v[1] for v in out]
    raise ValueError(name + " unavailable")


def holm(p):
    p = np.asarray(p)
    i = p.argsort()
    z = np.empty_like(p, dtype=float)
    z[i] = np.minimum(1, np.maximum.accumulate(p[i] * np.arange(len(p), 0, -1)))
    return z
