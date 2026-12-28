from edit import Path, check, json, np, proposed, residual, unit


# Synthetic perturbation check for the finite realization construction.
def basis(n, d, vals, rng):
    w, U = np.linalg.eigh(vals)
    r = rng.normal(size=(n, d))
    l = w < -1e-9
    h = w > 1e-9
    assert l.any() and h.any()
    r[:, h] *= np.sqrt(-((r[:, l] ** 2) @ w[l]) / ((r[:, h] ** 2) @ w[h]))[:, None]
    return unit(r @ U.T)


def demo(d, p, n, rng, typ):
    L0 = unit(rng.normal(size=(p, p)))
    # avoid a poorly conditioned L by making rows nearly orthogonal
    L0 = unit(2 * np.eye(p) + L0)
    L = np.pad(L0, ((0, 0), (0, d - p)))
    G = (
        proposed(L, 0.4)[0]
        if typ == "reverse"
        else (lambda a: a @ a.T)(unit(2 * np.eye(p) + unit(rng.normal(size=(p, p)))))
    )
    R = np.linalg.inv(L0)
    M = np.eye(d)
    M[:p, :p] = R @ G @ R.T
    M[p, p] = 2
    M[p + 1, p + 1] = 0.5
    T = basis(n - p, d, M - np.eye(d), rng)
    V = basis(n, d, np.linalg.inv(M) - np.eye(d), rng)
    assert np.linalg.matrix_rank(np.vstack([T, L])) == np.linalg.matrix_rank(V) == d

    def jac(M, L, T, V):
        B = np.vstack([T, V @ np.linalg.inv(M)])
        Q = np.linalg.qr(L.T)[0]
        P = B @ Q
        J = (B @ B.T) ** 2 - (P @ P.T) ** 2
        return B, Q, J

    _, _, J = jac(M, L, T, V)
    sv = np.sqrt(np.linalg.eigvalsh(J)[0])
    init = check(M, L, T, V, G)
    L, T, V = [unit(X + 0.0001 * rng.normal(size=X.shape)) for X in (L, T, V)]
    U = np.linalg.pinv(L)
    M += U @ (G - L @ M @ L.T) @ U.T
    for it in range(12):
        e, _ = residual(M, T, V)
        if np.linalg.norm(e) < 1e-11:
            break
        B, Q, J = jac(M, L, T, V)
        h = B.T @ (np.linalg.solve(J, -e)[:, None] * B)
        M += h - Q @ (Q.T @ h @ Q) @ Q.T
        M = (M + M.T) / 2
    end = check(M, L, T, V, G)
    assert max(max(z["gram"], z["logit"], z["norm"]) for z in [init, end]) < 1e-8
    return dict(d=d, p=p, n=n, typ=typ, sv=float(sv), init=init, end=end, it=it)


rng = np.random.default_rng(39827)
results = [
    demo(d, p, n, rng, t)
    for d, p, n in [(10, 5, 18), (16, 8, 40), (24, 14, 80)]
    for t in ["reverse", "independent"]
    for i in range(8)
]
print(
    len(results),
    min(a["sv"] for a in results),
    max(a["end"]["logit"] for a in results),
    max(a["it"] for a in results),
)
Path("results/cone.json").write_text(json.dumps(results, indent=1))
