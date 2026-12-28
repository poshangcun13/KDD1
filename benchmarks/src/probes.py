"""Measure detection, noise sensitivity and preservation of a finite set of probes."""

from base import ca, cal, ctr, eigvalsh, fit, gram, np, off, read, res, save, unit
from scipy.stats import rankdata


def measure(w, G, s):
    return (w @ s) / np.sqrt(((w @ G) * w).sum(-1))


def geometry(L, V, M):
    S = np.linalg.cholesky(M)
    A = unit(L @ S)
    B = unit(V @ np.linalg.inv(S).T)
    return gram(A), A @ B[0], A @ B.T, A, B


def report(p, q, noise, rt, rng):
    def observe(x):
        return ((x + rng.normal(0, noise, size=x.shape)).astype(rt)).astype(float)

    def peak(x):
        a = np.maximum.accumulate(x, axis=1)[:, [0, 1, 3, 7, 15, 31, 63]]
        return a

    a = peak(abs(observe(p) - observe(p)))
    b = peak(abs(observe(p) - observe(q)))
    cutoff = np.maximum(1e-10, np.quantile(a[:512], 0.95, axis=0, method="higher"))
    u = a[512:]
    v = b[512:]
    n = len(u)
    auc = (rankdata(np.vstack([u, v]), axis=0)[n:].sum(0) - n * (n + 1) / 2) / (n * n)
    return np.stack([(v > cutoff).mean(0), (u > cutoff).mean(0), auc, cutoff], 1)


def run(k):
    L, Y, Z, T, V = cal(k)
    G = gram(L)
    s = L @ V[0]
    rng = np.random.default_rng(8951)
    N = 1024 * 64
    pairs = off(G)
    i, j = np.triu_indices(len(L), 1)
    select = rng.integers(len(i), size=N)
    w = rng.exponential(1.0, size=(N, len(L)))
    w = w / w.sum(1, keepdims=True)
    W = w[:64]
    R = 2 * W[:, i] * W[:, j]
    h = rng.normal(size=len(i))
    h -= R.T @ np.linalg.solve(gram(R), R @ h)
    H = np.zeros_like(G)
    H[i, j] = h
    H += H.T.copy()
    H *= 0.45 / max(abs(eigvalsh(H, G)))
    M, log = fit("hide_" + k, L, G + H, T, V)
    assert max(abs((W @ H * W).sum(1))) < 1e-12
    items = {}
    full = geometry(L, V, np.eye(512))
    modes = [
        ("fp64", np.float64, 0.0),
        ("fp32", np.float32, 0.0),
        ("fp16", np.float16, 0.0),
        ("noise1e5", np.float64, 1e-5),
        ("noise1e4", np.float64, 1e-4),
        ("noise1e3", np.float64, 1e-3),
    ]
    paths = read(res / f"path_{k}.json")
    probes = [("identity", np.eye(512)), ("hidden", M)] + [
        (str(i), np.load(ca / (p["check"]["name"] + ".npz"))["M"])
        for i, p in enumerate(paths)
        if "check" in p and p["alpha"] > 0
    ]
    single_ids = rng.integers(len(s), size=(1024, 64))
    P = measure(w, G, s).reshape(-1, 64)
    P2 = ((s[i] + s[j]) / np.sqrt(2 + 2 * G[i, j]))[select].reshape(-1, 64)
    raw = full[2]
    V0 = unit(ctr(V))
    for name, M in probes:
        K, u, cross, x, y = geometry(L, V, M)
        U, _, VT = np.linalg.svd(V0.T @ unit(ctr(y)), full_matrices=False)
        zz = (unit(ctr(L)) @ U) @ (unit(ctr(x)) @ VT.T).T
        q = measure(w, K, u).reshape(-1, 64)
        actual = unit(w[:300] @ x) @ y[0]
        assert max(abs(actual - q.ravel()[:300])) < 1e-12
        allpairs = unit(x[i] + x[j]) @ y[0]
        Q2 = allpairs[select].reshape(-1, 64)
        rows = {}
        for lab, d, sig in modes:
            z = report(P, q, sig, d, rng)
            z2 = report(P2, Q2, sig, d, rng)
            z3 = report(s[single_ids].reshape(-1, 64), u[single_ids].reshape(-1, 64), sig, d, rng)

            def obs(a):
                return (a + rng.normal(0, sig, size=a.shape)).astype(d).astype(float)

            b = obs(u)
            den = obs(allpairs)
            err = (b[i] + b[j]) ** 2 / (2 * np.maximum(den**2, 1e-20)) - 1 - K[i, j]
            rows[lab] = dict(
                pair=z2, mix=z, single=z3, rmse=np.mean(err**2) ** 0.5, worst=max(abs(err))
            )
        items[name] = dict(
            gram_max=np.max(abs(G - K)),
            single_max=np.max(abs(cross - raw)),
            proc=np.mean(zz.argmax(1) == np.arange(len(L))),
            winner=np.mean(cross.argmax(1) == raw.argmax(1)),
            centroid=abs(unit(x.mean(0)) @ y[0] - unit(L.mean(0)) @ V[0]),
            mixed_mean=np.mean(abs(q - P)),
            pair_mean=np.mean(abs(Q2 - P2)),
            known_max=np.max(abs(q[0] - P[0])),
            new_max=np.max(abs(q[512:] - P[512:])),
            conditions=rows,
        )
        print(
            k,
            name,
            items[name]["gram_max"],
            items[name]["known_max"],
            rows["noise1e3"]["pair"][3],
            flush=True,
        )
    # signed permutation orthogonal null
    R = np.eye(512)[rng.permutation(512)] * rng.choice([-1, 1], 512)
    check = np.max(abs((L @ R) @ (V @ R).T - raw))
    np.savez_compressed(
        res / f"probes_{k}.npz",
        hide_weights=W,
        hidden_target=G + H,
        probe_indices=select,
        orthogonal=R,
    )
    save(
        "probes_" + k,
        dict(
            budget=[1, 2, 4, 8, 16, 32, 64],
            fields=["TPR", "FPR", "AUROC", "cutoff"],
            hide=log,
            rotation_null=check,
            items=items,
        ),
    )


if __name__ == "__main__":
    for k in "TO":
        run(k)
