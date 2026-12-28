"""Construct invisible directions and their orthogonal controls for the fixed readout."""

from common import (
    audit,
    b,
    compare,
    csvout,
    data,
    dump,
    inputs,
    la,
    load,
    np,
    out,
    sha,
    sys,
    travel,
    weights,
)


def invisible(H, blocks):
    # Orthogonal projection, including all within-fold entries.
    u = np.zeros(len(H))
    D = H.copy()
    for a, p in blocks:
        v = H[np.ix_(p, a)].mean(1)
        u[p] = v - v.mean()
    for _, p in blocks:
        for _, q in blocks:
            if p[0] != q[0]:
                D[np.ix_(p, q)] = H[np.ix_(p, q)].mean() + u[p, None] + u[q]
    return (D + D.T) * 0.5


def gram_operator(w):
    # Quotient coordinates, pairwise margins vanish iff sym(B X)=0 for every subject.
    m, n = w.shape[-2:]
    U = la.helmert(m).T
    V = la.helmert(n).T
    B = U.T @ w @ V
    A = B.reshape(-1, n - 1)
    gram = np.kron(A.T @ A, np.eye(m - 1))
    gram += np.einsum("sli,sjk->ijkl", B, B, optimize=True).reshape(gram.shape)
    spec = la.eigvalsh(gram, check_finite=False, driver="evd")
    if m < 10:
        R = B[:, :, None, :, None] * np.eye(m - 1)[None, None, :, None, :]
        K = (R + R.swapaxes(1, 2)).reshape(-1, len(spec))
        np.testing.assert_allclose(K.T @ K * 0.5, gram, rtol=1e-8, atol=5e-13)
    return dict(
        pair_input_dim=len(spec),
        pair_rank=int(sum(spec > spec[-1] * 1e-10)),
        pair_min_eig=spec[0],
        pair_max_eig=spec[-1],
        ratio=spec[0] / spec[-1],
    )


def basis_check():
    checks = []
    for sizes in ([2, 2, 2, 2], [2, 3, 4, 5], [5, 3, 2], [4, 3, 3, 2, 2], [8, 8, 8, 8]):
        p = sum(sizes)
        ix = np.arange(p)
        blocks = [(np.setdiff1d(ix, z), z) for z in np.split(ix, np.cumsum(sizes)[:-1])]

        def r(what):
            def col(i, j):
                D = np.zeros((p, p))
                D[i, j] = D[j, i] = 1
                return np.concatenate(
                    [
                        (la.helmert(len(a)) @ D[np.ix_(a, bx)] @ la.helmert(len(bx)).T).ravel()
                        for a, bx in what
                    ]
                )

            return int(
                np.linalg.matrix_rank(
                    np.stack([col(i, j) for i, j in zip(*np.triu_indices(p, 1))]), tol=1e-9
                )
            )

        rank = r(blocks)
        expect = dimensions([len(t) for a, t in blocks])["obs"]
        assert rank == expect
        checks.append(dict(sizes=sizes, explicit=rank, formula=expect))
    return checks


def dimensions(sizes):
    p = sum(sizes)
    K = len(sizes)
    allp = p * (p - 1) // 2
    within = sum(m * (m - 1) // 2 for m in sizes)
    add = p - K + K * (K - 1) // 2
    return dict(edges=allp, same=within, add=add, obs=allp - within - add)


def compute(k, pilot=False):
    L, Y, Z, T, V, G, F, D, J, c, h = inputs(k)
    blocks = list(b.folds(len(G)))
    Q = la.qr(L.T, mode="economic")[0]
    B = np.vstack([T, V])
    schur = b.gram(B) ** 2 - b.gram(B @ Q) ** 2
    spec = la.eigvalsh(schur)
    meta = dict(
        **dimensions([len(q) for a, q in blocks]),
        schur_dim=len(spec),
        schur_min=spec[0],
        schur_max=spec[-1],
        L_rank=int(np.linalg.matrix_rank(L)),
        schur_rank=int(sum(spec > spec[-1] * 1e-10)),
    )
    print(k, meta, flush=True)
    dump("local_" + k + ".json", meta)
    rng = np.random.default_rng(39827)
    logs = []
    dest = out / f"geo1_{k}"
    dest.mkdir(exist_ok=True)
    for rep in range(1 if pilot else 6):
        H = rng.normal(size=G.shape)
        H = (H + H.T) * 0.5
        np.fill_diagonal(H, 0.0)
        N = invisible(H, blocks)
        R = H - N
        assert b.norm(invisible(R, blocks)) < 1e-10 and abs((N * R).sum()) < 1e-10
        P = [A / b.norm(A) for A in [N, R]]
        scale = 0.45 / max(max(abs(la.eigvalsh(A, G))) for A in P)
        for tag, pert in zip(["null", "visible"], P):
            target = G + scale * pert
            path = dest / f"{rep}_{tag}.npy"
            row = dict(rep=rep, tag=tag, frob=scale)
            try:
                if path.exists():
                    M = np.load(path)
                else:
                    M, steps = travel(np.eye(512), L, target, T, V, steps=1)
                row.update(audit(M, L, target, T, V))
                if not path.exists():
                    np.save(path, M)
                row.update(sha=sha(path), realized_frob=b.norm(b.kernel(M, L) - G))
            except (np.linalg.LinAlgError, ValueError, AssertionError) as e:
                row["fail"] = str(e)
            logs.append(row)
            dump(f"geo1_{k}.json", logs)
        print("R1", k, rep, len(logs), sum("fail" in z for z in logs), flush=True)


def scoring():
    rows = []
    ranks = []
    splits = {}
    dump("basis.json", basis_check())
    for k in "TO":
        L, Y, Z, T, V, G, *_ = inputs(k)
        log = load("geo1_" + k + ".json")
        for ds in "TA" if k == "T" else "O":
            for name, seed, raw in [
                ("main", 490, False),
                ("fold2", 8719, False),
                ("fold3", 61943, False),
                ("uncentered", 490, True),
            ]:
                W = weights(ds, seed, raw)
                splits[ds + name] = [q for a, q, w in W]
                if name == "main":
                    for f, (a, q, w) in enumerate(W):
                        sv = la.svdvals(w.reshape(-1, len(a)))
                        s = gram_operator(w)
                        ranks.append(
                            dict(
                                ds=ds,
                                fold=f,
                                rows=len(a),
                                rank=sum(sv > sv[0] * 1e-8),
                                max_sum=abs(w.sum(-1)).max(),
                                **s,
                            )
                        )
                        print(ds, f, s, flush=True)
                        csvout("r1_ranks.csv", ranks)
                for z in log:
                    if "fail" in z:
                        continue
                    path = out / f"geo1_{k}" / f"{z['rep']}_{z['tag']}.npy"
                    assert sha(path) == z["sha"]
                    M = np.load(path)
                    for text, X in [("X", L), ("Y", Y), ("Z", Z)]:
                        ev = compare(W, b.gram(X), b.kernel(M, X))
                        rows.append(
                            dict(ds=ds, mode=name, text=text, rep=z["rep"], tag=z["tag"], **ev)
                        )
    csvout("r1_scores.csv", rows)
    dump(
        "splits.json",
        dict(
            items={ds: b.sp[ds]["hold_items"] for ds in "TAO"},
            subjects={ds: b.conf[ds]["subjects"] for ds in "TAO"},
            folds=splits,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "score":
        scoring()
    else:
        compute(sys.argv[1], "pilot" in sys.argv)
