"""Build the fixed probe designs and solve for an edit preserving the measured scores."""

from common import (
    audit,
    b,
    csvout,
    dump,
    hashlib,
    inputs,
    la,
    load,
    np,
    out,
    supp,
    sys,
    travel,
    weights,
)


def pair_matrix(w):
    i, j = np.triu_indices(w.shape[1], 1)
    return 2 * w[:, i] * w[:, j]


def measure(w, K, s):
    return (w @ s) / np.sqrt(((w @ K) * w).sum(-1))


def pick(W, G, s, seed=8951):
    p = len(G)
    i, j = np.triu_indices(p, 1)
    rng = np.random.default_rng(seed)
    n = 64

    def pairs(idx):
        a = np.zeros((len(idx), p))
        a[np.arange(len(idx)), i[idx]] = 1
        a[np.arange(len(idx)), j[idx]] = 1
        return a * 0.5

    jac = abs(s[i] + s[j]) / (2 + 2 * G[i, j]) ** 1.5
    design = {}
    design["random"] = pairs(rng.permutation(len(i))[:n])
    z = rng.exponential(1.0, size=(n, p))
    design["dense"] = z / z.sum(1, keepdims=True)
    seq = []
    counts = np.zeros(p)
    for _ in range(n):
        importance = jac / np.sqrt((1 + counts[i]) * (1 + counts[j]))
        importance[seq] = -1
        e = importance.argmax()
        seq.append(e)
        counts[i[e]] += 1
        counts[j[e]] += 1
    design["geometry"] = pairs(np.array(seq))
    for name in ["task", "margin"]:
        score = np.zeros((p, p))
        for a, q, w in W:
            v = w @ G[np.ix_(a, q)]
            flat = v.reshape(-1, len(q))
            order = flat.argsort(1)[:, -2:]
            rr = np.arange(len(flat))
            gap = flat[rr, order[:, 1]] - flat[rr, order[:, 0]]
            eps = max(1e-10, np.median(gap) * 0.1)
            weights = w.reshape(-1, len(a)) ** 2
            if name == "margin":
                weights = weights / (gap[:, None] + eps) ** 2
            for col in [0, 1]:
                np.add.at(score, (q[order[:, col], None], a[None, :]), weights)
        strength = np.sqrt(score[i, j] + score[j, i])
        design[name] = pairs(np.argsort(-strength * jac, kind="stable")[:n])
    return design


def adaptive(ds):
    k = "T" if ds == "A" else ds
    L, Y, Z, T, V, G, F, D, J, c, h = inputs(k)
    W = weights(ds)
    ref = np.load(out / f"geo2_{k}/0_smallp.npy")
    H = b.kernel(ref, L)
    R = pick(W, H, L @ V[0])
    A = np.vstack([pair_matrix(w) for w in R.values()])
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    U, s, _ = la.svd(A.T, full_matrices=False)
    U = U[:, s > s[0] * 1e-10]
    v = b.off(-0.04 * D)
    v -= U @ (U.T @ v)
    Z0 = np.zeros_like(H)
    Z0[np.triu_indices(len(H), 1)] = v
    Z0 += Z0.T.copy()
    assert abs(A @ v).max() < 1e-11
    new = H + Z0
    M, n = travel(ref, L, new, T, V, steps=4)
    check = audit(M, L, new, T, V)
    M1 = np.linalg.cholesky(ref)
    M2 = np.linalg.cholesky(M)
    s1 = b.unit(L @ M1) @ b.unit(V[0] @ np.linalg.inv(M1).T)
    s2 = b.unit(L @ M2) @ b.unit(V[0] @ np.linalg.inv(M2).T)
    tol = {m: max(abs(measure(w, H, s1) - measure(w, b.kernel(M, L), s2))) for m, w in R.items()}
    assert max(tol.values()) < 1e-8
    np.savez(out / f"adaptive_{ds}.npz", M=M, **R)
    z = dict(ds=ds, protected=len(A), rank=U.shape[1], geom_norm=b.norm(Z0), errors=tol, **check)
    dump(f"adaptive_{ds}.json", z)
    print(z)


if __name__ == "__main__":
    for ds in sys.argv[1]:
        adaptive(ds)
