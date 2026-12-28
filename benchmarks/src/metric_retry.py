from base import gram, norm, np, solve


def scaled(L, H, T, V, K=60):
    d = L.shape[1]
    p = len(L)
    Q, R = np.linalg.qr(L.T, mode="complete")
    A = Q.copy()
    A[:, :p] = Q[:, :p] @ np.linalg.solve(R[:p, :].T, np.linalg.cholesky(H))
    X = T @ A
    Y = V @ np.linalg.inv(A).T

    def err(x, y):
        return np.r_[np.sum(x * x, 1) - 1, 1 - np.sum(y * y, 1)]

    for i in range(K):
        e = err(X, Y)
        print(i, norm(e), abs(e).max(), flush=True)
        if max(abs(e)) < 1e-10:
            break
        B = np.vstack([X, Y])
        J = gram(B) ** 2 - gram(B[:, :p]) ** 2
        coef = solve(J, -e, assume_a="pos")
        h = B.T @ (B * coef[:, None])
        h[:p, :p] = 0
        for j in range(20):
            try:
                C = np.linalg.cholesky(np.eye(d) + h * 2.0 ** (-j))
            except np.linalg.LinAlgError:
                continue
            x = X @ C
            y = Y @ np.linalg.inv(C).T
            if norm(err(x, y)) < norm(e):
                X, Y = x, y
                A = A @ C
                break
        else:
            break
    return gram(A), i
