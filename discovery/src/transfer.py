from edit import Path, eeg, enc, json, metrics, np, ridge, sp, unit
from scipy.stats import spearmanr


def foldset(n, f=4, seed=490):
    for B in np.array_split(np.random.default_rng(seed).permutation(n), f):
        yield np.setdiff1d(np.arange(n), B), B


def table(X, U, Y, Z, V, A, kernel="lin", lam=1.0, seed=490):
    new = unit(U @ A)
    ny = unit(Y @ A)
    nz = unit(Z @ A)
    v = unit(V @ np.linalg.inv(A).T)
    out = []
    for tr, te in foldset(len(X), seed=seed):
        R = ridge(X, tr, te, lam, kernel)

        def f(u, w):
            return metrics(R @ u[tr] @ w[te].T)

        out.append(
            [
                f(U, U),
                f(new, new),
                f(Y, Y),
                f(ny, ny),
                f(Z, Z),
                f(nz, nz),
                f(V, U),
                f(v, new),
                f(U, Z),
                f(new, nz),
                f(U, Y),
                f(new, ny),
            ]
        )
    return np.mean(out, 0)


def audit(k, stage="pilot", m="b32"):
    z = sp[k][stage + "_items"]
    V, U, Y, Z, C = enc(k, m)
    V, U, Y, Z = [unit(a[z]) for a in (V, U, Y, Z)]
    M = np.load("cache/edit_" + ("T" if k == "A" else k) + ".npy")
    A = np.linalg.cholesky(M)
    B = np.linalg.inv(A).T
    g = np.load("cache/" + m + ".npz")
    CV = unit(g["CV"][600:].astype(float))
    CX = unit(g["CX"][600:, 0].astype(float))

    def cmp(u, v):
        a = u @ v.T
        b = unit(u @ A) @ unit(v @ B).T
        return (
            float(abs(a - b).max()),
            float((a.argmax(1) == b.argmax(1)).mean()),
            float((a.argmax(1) == np.arange(len(a))).mean()),
            float((b.argmax(1) == np.arange(len(a))).mean()),
        )

    result = {
        "novel": cmp(CX, CV),
        "novelq": cmp(Y, V),
        "first_caption_check": cmp(
            unit(g["CX"][:600, 0].astype(float)), unit(g["CV"][:600].astype(float))
        ),
    }
    print(k, result)
    for s in sp[k][stage]:
        X = eeg(k, s, z, stage)
        res = table(X, U, Y, Z, V, A)
        result[str(s)] = res.tolist()
        print(k, s, res[:, 0].round(3))
    return result


if __name__ == "__main__":
    Path("results/transfers.json").write_text(json.dumps({k: audit(k) for k in sp}, indent=1))
