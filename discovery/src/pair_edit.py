"""Fit sparse sentence-pair constraints and compare two prompt aggregation rules."""

from language import data
from confirm import Path, json, metrics, np, solve, sp, sys, unit


def enforce(U, W, dest, T, V, name, maxsteps=50):
    path = Path("cache/" + name + ".npz")
    if path.exists():
        g = np.load(path)
        return g["M"], json.loads(str(g["report"]))
    # norm constraints for the sum and difference axes, plus the vanishing site cross term
    cosine = (U * W).sum(1)
    P = unit(U + W)
    N = unit(U - W)
    # basis of three well conditioned constraints per pair: P, N and average (P+N)/sqrt(2)
    txt = np.vstack([T, P, N, (P + N) / np.sqrt(2.0)])
    q = (1 + dest) / (1 + cosine)
    r = (1 - dest) / (1 - cosine)
    D = np.r_[np.ones(len(T)), q, r, (q + r) / 2]
    # Divide large equations by their target, to improve conditioning
    txt = txt / np.sqrt(D[:, None])

    def err(M):
        B = V @ np.linalg.inv(M)
        return np.r_[((txt @ M) * txt).sum(1) - 1, 1 - (B * V).sum(1)], B

    M = np.eye(U.shape[1])
    for step in range(maxsteps):
        e, B = err(M)
        if abs(e).max() < 1e-11:
            break
        C = np.vstack([txt, B])
        J = (C @ C.T) ** 2
        scale = np.sqrt(J.diagonal())
        J /= scale[:, None]
        J /= scale[None, :]
        coef = solve(J, -e / scale, assume_a="pos") / scale
        H = C.T @ (coef[:, None] * C)
        for j in range(14):
            Z = M + 2.0 ** (-j) * H
            Z = 0.5 * (Z + Z.T)
            try:
                np.linalg.cholesky(Z)
            except np.linalg.LinAlgError:
                continue
            if np.linalg.norm(err(Z)[0]) < np.linalg.norm(e):
                M = Z
                break
        else:
            break
    A = np.linalg.cholesky(M)
    B = np.linalg.inv(A).T
    L = np.vstack([T, U, W])
    after = (unit(U @ A) * unit(W @ A)).sum(1)
    score = abs(unit(L @ A) @ unit(V @ B).T - L @ V.T).max()
    worst = max(abs(after - dest).max(), abs(err(M)[0]).max(), score)
    report = dict(
        name=name,
        cond=float(np.linalg.cond(A)),
        logit=float(score),
        error=float(worst),
        step=int(step),
    )
    print(report, flush=True)
    if worst < 1e-8:
        np.savez(path, M=M, report=json.dumps(report))
        return M, report
    return None, report


def run(k, stage):
    g = np.load("cache/b32.npz")
    T = unit(g["CX"][:600, 0].astype(float))
    V = unit(g["CV"][:600].astype(float))
    ids = sp[k][stage + "_items"]
    U, W, X = [unit(g[k + i][ids].astype(float)) for i in "XYV"]
    base = (U * W).sum(1)
    mask = np.zeros(len(ids))
    mask[np.random.default_rng(76183).permutation(len(ids))[: len(ids) // 2]] = 1
    tries = []
    for size in [0.15, 0.075]:
        M, a = enforce(U, W, base - size * mask, T, np.vstack([V, X]), f"prompt_{k}_{stage}_{size}")
        tries.append(a)
        if M is not None:
            break
    if M is None:
        return dict(tries=tries)
    A = np.linalg.cholesky(M)
    B = np.linalg.inv(A).T
    X1 = unit(X @ B)
    U1 = unit(U @ A)
    W1 = unit(W @ A)
    S = X @ unit(U + W).T
    R = X1 @ unit(U1 + W1).T
    raw = (U + W) @ X.T
    raw1 = (U1 + W1) @ X1.T

    def report(V):
        a = V @ unit(U + W).T
        b = unit(V @ B) @ unit(U1 + W1).T
        return [
            float((a.argmax(1) != b.argmax(1)).mean()),
            float(mask[a.argmax(1)].mean()),
            float(mask[b.argmax(1)].mean()),
        ]

    # recover pair cosine using only normalized aggregate and individual scores
    cross = X1 @ (U1 + W1).T
    rec = (np.sum(cross * R, 0) / np.sum(R**2, 0)) ** 2 / 2 - 1
    return dict(
        tries=tries,
        same_query=report(X),
        external=report(unit(g["CV"][600:].astype(float))),
        R1=[float(metrics(u)[1]) for u in [S, R]],
        rawerr=float(abs(raw - raw1).max()),
        recovery=float(abs(rec - (base - size * mask)).max()),
        mask=mask.tolist(),
    )


def sts():
    from scipy.stats import spearmanr

    g = np.load("cache/b32.npz")
    T = unit(g["CX"][:600, 0].astype(float))
    V = unit(g["CV"][:600].astype(float))
    X, idx, rows = data()
    U = X[idx, 0]
    W = X[idx, 1]
    base = (U * W).sum(1)
    sims = np.array([float(r["score"]) for r in rows])
    out = []
    for c in [0.1, -0.1]:
        M, a = enforce(U, W, base.mean() + c * (base - base.mean()), T, V, f"sts_pairs_{c}")
        if M is not None:
            A = np.linalg.cholesky(M)
            pred = (unit(X[:, 0] @ A) * unit(X[:, 1] @ A)).sum(1)
            a["selected"] = float(spearmanr(pred[idx], sims[idx]).statistic)
            a["all"] = float(spearmanr(pred, sims).statistic)
        out.append(a)
    return out


if __name__ == "__main__":
    phase = sys.argv[1]
    results = {k: run(k, phase) for k in "TO"}
    if phase == "pilot":
        results["sts"] = sts()
    print([(k, str(v)[:350]) for k, v in results.items()])
    Path("results/prompts_" + phase + ".json").write_text(json.dumps(results, indent=1))
