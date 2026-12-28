"""Evaluate the calibration and test pairs under the fixed measurement designs."""

from design_probes import (
    b,
    csvout,
    hashlib,
    inputs,
    load,
    measure,
    np,
    out,
    pick,
    supp,
    sys,
    weights,
)


def scenarios(k, ds):
    eye = np.eye(512)

    def old(name):
        return np.load(supp / f"cache/{name}.npz")["M"]

    def Z(n, name):
        return np.load(out / f"geo2_{k}/{n}_{name}.npy")

    for i in (0, 1, 2, 3, 4, 6, 7):
        yield "cal", "path", i, eye, old(f"alpha_{k}_{i}")
    for name in ("shuffle", "equal"):
        for i in range(10):
            yield "cal", name, i, eye, old(f"br{k}_{name}{i}")
    yield "test", "identity", 0, eye, eye
    for y in load(f"geo1_{k}.json"):
        tag = y["tag"]
        n = y["rep"]
        yield "test", tag, n, eye, np.load(out / f"geo1_{k}/{n}_{tag}.npy")
    for n in range(6):
        yield "test", "slope", n, Z(n, "pos"), Z(n, "neg")
        yield "test", "intercept", n, Z(n, "phigh"), Z(n, "plow")
    for n in range(0, 6, 2):
        for tag in ("zero", "pos", "neg"):
            yield "test", "same_" + tag, n, Z(n, tag), Z(n + 1, tag)
    yield "test", "hidden", 0, eye, old(f"hide_{k}")
    yield "test", "adaptive", 0, Z(0, "smallp"), np.load(out / f"adaptive_{ds}.npz")["M"]


def solve(ds):
    W = weights(ds)
    k = "T" if ds == "A" else ds
    L, Y, Z, T, V, G, F, D, J, c, h = inputs(k)
    S = L @ V.T
    probes = []
    rows = []
    oper = []
    cache = {}
    for part, tag, index, M, N in scenarios(k, ds):

        def fetch(m):
            key = hashlib.sha256(m.tobytes()).digest()
            if key not in cache:
                A = np.linalg.cholesky(m)
                X = b.unit(L @ A)
                v = b.unit(V @ np.linalg.inv(A).T)
                cross = X @ v.T
                err = abs(S - cross).max()
                assert err < 1e-8, err
                cache[key] = (
                    b.gram(X),
                    cross[:, 0],
                    b.kernel(m, Y),
                    b.kernel(m, Z),
                    err,
                    int(
                        (S.argmax(1) != cross.argmax(1)).sum()
                        + (S.argmax(0) != cross.argmax(0)).sum()
                    ),
                )
            return cache[key]

        P, u, Y0, Z0, e, r0 = fetch(M)
        Q, v, Y1, Z1, f, r1 = fetch(N)
        info = dict(
            id=len(rows),
            ds=ds,
            part=part,
            tag=tag,
            index=index,
            score_err=max(e, f),
            rank_top_changes=r0 + r1,
        )

        def changed(A, B):
            return np.mean(
                [
                    (w @ A[np.ix_(a, q)]).argmax(-1) != (w @ B[np.ix_(a, q)]).argmax(-1)
                    for a, q, w in W
                ]
            )

        delta0 = None if tag == "same_zero" else changed(P, Q)
        delta1 = (changed(Y0, Y1) + changed(Z0, Z1)) / 2
        rows.append(dict(**info, direct=delta0, alternate=delta1))
        per = []
        for seed in (8951, 39827, 76183):
            D0 = pick(W, P, S[:, 0], seed)
            rec = []
            for lab, wt in D0.items():
                diff = measure(wt, Q, v) - measure(wt, P, u)
                if tag == "adaptive" and seed == 8951:
                    np.testing.assert_array_equal(wt, np.load(out / f"adaptive_{ds}.npz")[lab])
                    assert max(abs(diff)) < 1e-8
                rec.append(diff)
            per.append(rec)
        probes.append(per)
        if part == "test" and tag != "same_zero":
            # Honest subroutine uses only the scalar from each signed query.
            # Compute all potential responses to integrate random sampling exactly.
            A = np.linalg.cholesky(N)
            X = b.unit(L @ A)
            vref = b.unit(V[0] @ np.linalg.inv(A).T)
            errs = []
            modes = []
            for a, q, w in W:
                U = w.reshape(-1, len(a))
                ix = (U @ P[np.ix_(a, q)]).argmax(1)
                true = U @ Q[np.ix_(a, q)]
                U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-15)
                y = U @ X[a]
                sq = (y * y).sum(1, keepdims=True) + 1 + 2 * y @ X[q].T
                numer = (U @ v[a])[:, None] + v[q][None, :]
                z = (y @ vref)[:, None] + X[q] @ vref
                response = z / np.sqrt(sq)
                assert np.max(abs(z - numer)) < 1e-12
                if index == 0:
                    brute = b.unit(y[:3, None, :] + X[None, q, :]) @ vref
                    np.testing.assert_allclose(brute, response[:3], atol=1e-12)
                ref = ix[:, None]
                fail = true.argmax(1) != ix
                arr = [fail]
                for eps in (0.0, 1e-5, 1e-3):
                    # Certification for all bounded readings within eps of truth:
                    # adverse observations at either endpoint -> inversion width 2*eps.
                    err = 2 * eps + 1e-13
                    den = abs(response)
                    lb = (abs(numer) / (den + err)) ** 2
                    ub = (abs(numer) / np.maximum(den - err, 1e-15)) ** 2
                    ub[den <= err] = np.inf
                    best = np.take_along_axis(lb, ref, 1)[:, 0]
                    np.put_along_axis(ub, ref, -np.inf, axis=1)
                    uncertain = best <= ub.max(1) + 1e-10
                    assert not (fail & ~uncertain).any()
                    arr.append(uncertain)
                modes.append(np.array(arr))
            tall = np.hstack(modes)
            assert abs(tall[0].mean() - delta0) < 1e-12
            for j, eps in enumerate((0.0, 1e-5, 1e-3)):
                oper.append(
                    dict(
                        **info,
                        N=tall.shape[1],
                        errors=int(tall[0].sum()),
                        possible=int(tall[j + 1].sum()),
                        eps=eps,
                        candidates=len(W[0][1]),
                        p=len(L),
                    )
                )
    csvout(f"r4_cases_{ds}.csv", rows)
    csvout(f"r4_signed_{ds}.csv", oper)
    np.savez(
        out / f"r4_probes_{ds}.npz",
        values=np.array(probes),
        methods=list(D0),
        seeds=[8951, 39827, 76183],
    )
    print(
        ds,
        len(rows),
        max(x["score_err"] for x in rows),
        sum(x["rank_top_changes"] for x in rows),
        rows[-1],
        flush=True,
    )


if __name__ == "__main__":
    for ds in sys.argv[1]:
        solve(ds)
