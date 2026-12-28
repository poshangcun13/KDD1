"""Evaluate the quadratic certificate under repeated, random and independent anchors."""

from common import b, csvout, inputs, la, load, np, out
from certify import margin_set, certify


def compute(A, B, indices, mode, seed, changes, W):
    n, d = A.shape
    C = A @ B.T
    s0 = la.svdvals(C)[d - 1]
    dim = d * (d + 1) // 2
    if n < dim or mode == "repeat":
        t = 0.0
    else:
        i, j = np.triu_indices(d, 1)
        Q = np.hstack([A * A, np.sqrt(2) * A[:, i] * A[:, j]])
        t = la.svdvals(Q)[-1]
    G = b.gram(A[indices])
    for label, X, Y in changes:
        C1 = X @ Y.T
        E = C1 - C
        K = b.gram(X[indices])
        s = (s0 - b.norm(E)) / np.sqrt(n)
        why = "pass" if s > 0 and t > 1e-10 else "quadratic" if t <= 1e-10 else "singular"
        if why == "pass":
            eta = la.norm(E, axis=1) / s
            h = b.norm(2 * eta + eta**2) / t
            u = eta[indices]
            rad = h + u[:, None] + u[None, :] + np.outer(u, u) + 1e-11
            assert np.all(abs(K - G) <= rad + 1e-10)
        else:
            h = None
            rad = np.full_like(G, 2.0)
        for ds, ws in W.items():
            mg, mid = margin_set(ws, G, K)
            z = certify(mg, mid, np.maximum(-1, G - rad), np.minimum(1, G + rad))
            assert not z["wrong"]
            yield dict(
                ds=ds,
                mode=mode,
                seed=seed,
                change=label,
                n_text=n,
                d=d,
                symdim=dim,
                s=s,
                t=t,
                h=h,
                condition=why,
                frob=b.norm(E),
                max_score=abs(E).max(),
                rank1=(C.argmax(1) != C1.argmax(1)).mean(),
                kernel_change=abs(G - K).max(),
                **z,
            )


def run():
    rows = []
    for d in [16, 32, 64]:
        n = d * (d + 1) // 2
        i, j = np.triu_indices(d, 1)
        I = np.eye(d)
        for seed in [331, 863, 1193]:
            rng = np.random.default_rng([seed, d])
            B = b.unit(rng.normal(size=(2 * d, d)))
            W = {"syn": b.readout(rng.normal(size=(3, d, 2 * d)))}
            E = b.unit(rng.normal(size=(n, d)))
            F = b.unit(rng.normal(size=B.shape))
            P = b.unit(I + 0.4 * b.unit(rng.normal(size=(d, d))))
            for mode, A in [
                ("repeat", P[np.arange(n) % d]),
                ("random", np.vstack([P, b.unit(rng.normal(size=(n - d, d)))])),
                ("independent", np.vstack([P, b.unit(P[i] + P[j])])),
            ]:
                delta = (
                    (a, b.unit(A + E * a) if a else A, b.unit(B + F * a) if a else B)
                    for a in [0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2]
                )
                rows.extend(compute(A, B, np.arange(d), mode, seed, delta, W))
        print(d, len(rows), flush=True)
    for k in "TO":
        L, Y, Z, T, V, G, *_ = inputs(k)
        A = np.vstack([L, T])

        def real():
            for z in load(f"geo1_{k}.json"):
                tag = z["tag"]
                n = z["rep"]
                U = la.cholesky(np.load(out / f"geo1_{k}/{n}_{tag}.npy"), lower=True)
                yield tag + str(n), b.unit(A @ U), b.unit(V @ np.linalg.inv(U).T)

        rows.extend(compute(A, V, np.arange(len(L)), "clip", None, real(), b.signals(k)))
    csvout("r3_direct.csv", rows)
    print("rows", len(rows), "wrong", sum(v["wrong"] for v in rows))


if __name__ == "__main__":
    run()
