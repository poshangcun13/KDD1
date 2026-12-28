from confirm import Path, foldset, json, np, pair, prep, ridge, sp
from verified import apply_qc

apply_qc()


def calc(k):
    x, v, L, Y, Z = prep(k)
    a, _ = pair(k)
    H = [u @ u.T for u in a]
    Q = np.linalg.qr(L.T)[0]
    mats = []
    sizes = []
    for T in (Y, Z):
        N = [T @ h @ T.T for h in H]
        D = [np.sqrt(np.outer(n.diagonal(), n.diagonal())) for n in N]
        projected = T @ Q
        core = projected @ (Q.T @ (H[0] - H[1]) @ Q) @ projected.T
        rest = N[0] - N[1] - core

        def standard(n):
            if n.diagonal().min() <= 0:
                raise ValueError("invalid diagonal")
            return n / np.sqrt(np.outer(n.diagonal(), n.diagonal()))

        mats.append(
            [
                N[0] / D[0],
                N[1] / D[1],
                N[0] / D[1],
                N[1] / D[0],
                standard(N[1] + core),
                standard(N[1] + rest),
            ]
        )
        sizes.append([np.linalg.norm(N[0] - N[1]), np.linalg.norm(core), np.linalg.norm(rest)])
    mats = np.stack(mats)
    results = []
    for tr, te in foldset(len(L)):
        W = np.stack([ridge(r, tr, te) for r in x])
        scores = W[:, None, None] @ mats[None, :, :, tr, :][..., te]
        d = np.diagonal(scores, axis1=-2, axis2=-1)
        gap = d[..., None, :] + d[..., :, None] - scores - scores.swapaxes(-2, -1)
        i, j = np.triu_indices(len(te), 1)
        results.append((gap[..., i, j] > 0).mean(axis=(-1, 1)))
    table = np.mean(results, 0)
    plus, minus, pn, np_, pos, neg = table.T
    total = plus - minus
    num = ((pn - minus) + (plus - np_)) / 2
    block = ((pos - minus) + (plus - neg)) / 2
    tabs = np.stack([total, num, total - num, block, total - block], 1)
    assert np.allclose(total, np.load("results/confirm_" + k + ".npz")["ds"])
    print(k, tabs.mean(0).round(5), sizes)
    return dict(
        terms=["total", "numerator", "norm", "block", "rest"],
        means=tabs.mean(0).tolist(),
        by_subject=tabs.tolist(),
        frobenius=sizes,
    )


Path("results/decomp.json").write_text(json.dumps({k: calc(k) for k in sp}, indent=1))
