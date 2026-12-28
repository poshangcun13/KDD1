"""Post-hoc positive solutions matched to the original reverse map.
Hold H+ exact. Match condition number, Frobenius norm, mean/max angle
and largest singular value. These do not match distance to the original Gram."""

from base import (
    Path,
    ca,
    cal,
    ci,
    conf,
    ctr,
    eigvalsh,
    evalues,
    folds,
    gram,
    holm,
    kernel,
    load_eeg,
    norm,
    np,
    off,
    orig,
    read,
    res,
    residual,
    restore,
    save,
    signals,
    solve,
    spec,
    sqrtM,
    sys,
    test,
    unit,
    verify,
)

keys = ["kappa", "normF", "mean_angle", "max_angle", "sigma"]


def measures(M, L):
    w, U = np.linalg.eigh(M)
    s = np.sqrt(w)
    X = L @ U
    co = np.clip(((X * s) * X).sum(1), -1 + 1e-14, 1 - 1e-14)
    th = np.arccos(co)
    # d(theta) on unit length manifold. Gradients use the Frechet derivative of sqrt.
    r = 1 / np.sqrt(1 - co**2)

    def ds(z):
        return -U @ ((X.T @ (X * z[:, None])) / (s[:, None] + s)) @ U.T

    e = np.zeros(len(r))
    e[np.argmax(th)] = 1
    grad0 = np.outer(U[:, 0], U[:, 0])
    grad1 = np.outer(U[:, -1], U[:, -1])
    diff = M - np.eye(len(M))
    val = np.array([s[-1] / s[0], norm(diff), th.mean(), th.max(), s[-1]])
    d = np.stack(
        [
            0.5 * val[0] * (grad1 / w[-1] - grad0 / w[0]),
            diff / norm(diff),
            ds(r) / len(r),
            ds(e * r),
            grad1 / (2 * s[-1]),
        ]
    )
    return val, d


def run(k):
    L, Y, Z, T, V = cal(k)
    pos, neg = orig(k)
    M = pos.copy()
    Q = np.linalg.qr(L.T)[0]
    target = measures(neg, L)[0]
    hist = []
    for it in range(36):
        val, g = measures(M, L)
        r0 = val / target - 1
        e, VN = residual(M, T, V)
        er = max(abs(r0))
        print(k, it, np.round(r0, 4), max(abs(e)), flush=True)
        hist.append(dict(rel=r0, err=max(abs(e))))
        if er < 0.01 and max(abs(e)) < 1e-9:
            break
        B = np.vstack([T, VN])
        J = gram(B) ** 2 - gram(B @ Q) ** 2
        g -= Q @ ((Q.T @ g) @ Q) @ Q.T
        g /= target[:, None, None]
        g2 = g.reshape(5, -1)
        R = ((B @ g) * B).sum(-1)
        mat = np.block([[J, R.T], [R, g2 @ g2.T]])
        alpha = solve(mat, -np.r_[e, r0], assume_a="pos")
        D = B.T @ (alpha[:-5, None] * B)
        D = D - Q @ (Q.T @ D @ Q) @ Q.T + (alpha[-5:] @ g2).reshape(M.shape)
        for lev in range(12):
            new = M + (0.5**lev) * D
            new = (new + new.T) / 2
            try:
                np.linalg.cholesky(new)
            except np.linalg.LinAlgError:
                continue
            new, step = restore(new, L, L @ pos @ L.T, T, V, 10)
            if max(abs(residual(new, T, V)[0])) > 1e-8:
                continue
            if norm(measures(new, L)[0] / target - 1) < norm(r0):
                M = new
                break
        else:
            break
    g, f, c = spec(L)
    audit = verify(M, L, f + conf[k]["audit"][0]["c"] * (g - f), T, V)
    v = measures(M, L)[0]
    ws = signals(k)
    vals = evalues(ws, Y, Z, M)
    save(
        "signmatch_" + k,
        dict(
            keys=keys,
            hist=hist,
            original=measures(pos, L)[0],
            new=v,
            negative=target,
            passed=(max(abs(v / target - 1)) <= 0.05 and audit["worst"] <= 1e-8),
            check=audit,
            output=vals,
        ),
    )
    np.save(ca / f"signmatch_{k}.npy", M)
    print(k, v, target, audit)


if __name__ == "__main__":
    run(sys.argv[1])
