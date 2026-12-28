"""Measure spectral bounds and fixed-gallery behavior and test reversal on signed synthetic mixtures."""

from confirm import Path, build, check, ctr, fix, json, np, pair, sp, target, unit
import scipy.optimize as opt


def maxproj(K, L, V):
    S = V @ L.T
    return ((S @ np.linalg.inv(K)) * S).sum(1).max()


def bands(L, V):
    def f(a):
        return maxproj(target(L, a, "minus")[0], L, V) - 1

    assert f(0) < 0
    return float(opt.brentq(f, 0, 1 - 1e-7))


def trial(k, m):
    As, ad = pair(k, m)
    L, T, V = build(k, m, "hold")
    D = np.load(f"cache/{m}.npz")
    bound = bands(L, V)
    z = sp[k]["hold_items"]
    U = unit(D[k + "Y"][z].astype(float))
    C = unit(D["CX"][600:, 0].astype(float))
    P = unit(D["CV"][600:].astype(float))
    outer = {}
    for which, A, a in zip(["pos", "neg"], As, ad):
        B = np.linalg.inv(A).T

        def audit(q, g, X, Y):
            s = q @ g.T
            d = unit(q @ X) @ unit(g @ Y).T
            order = np.argsort(-s, axis=1)
            new = np.argsort(-d, axis=1)
            m = np.arange(len(q))
            return dict(
                top1=float((order[:, 0] == new[:, 0]).mean()),
                R1=float((m == order[:, 0]).mean()) if len(q) == len(g) else None,
                new_R1=float((m == new[:, 0]).mean()) if len(q) == len(g) else None,
                err=float(abs(s - d).max()),
                row_relative=float(abs(d * np.linalg.norm(q @ X, axis=1, keepdims=True) - s).max()),
            )

        control = np.vstack([L, T])
        base = control.astype("f") @ V.astype("f").T
        fp = unit(control.astype("f") @ A.astype("f")) @ unit(V.astype("f") @ B.astype("f")).T
        outer[which] = dict(
            fp32max=float(abs(base - fp).max()),
            fp32winners=float((fp.argmax(1) == base.argmax(1)).mean()),
            new_text=audit(C, V, A, B),
            new_img=audit(P, control, B, A),
            novel_both=audit(C, P, A, B),
            new_template=audit(U, V, A, B),
            audit=a,
        )
    print(k, m, round(bound, 4), round(ad[0]["c"], 4), outer["neg"]["novel_both"], flush=True)
    return dict(bound=bound, models=outer)


def simulate():
    rng = np.random.default_rng(39827)
    sim = []
    # One-coordinate KKT test and rank changes, no fitting to observed EEG.
    for d in (6, 9, 14):
        h = d * (d + 1) // 2
        for n in [h - 2, h - 1, h, h + 1, h + 2]:
            A = unit(rng.normal(size=(n, d)))
            H = (A[:, :, None] * A[:, None, :]).reshape(n, -1)
            R = np.vstack([H[1 : n // 2] - H[0], H[n // 2 + 1 :] - H[n // 2]])
            assert np.linalg.matrix_rank(H) == min(n, h)
            assert np.linalg.matrix_rank(R) == min(n - 2, h - 1)
            sim.append([d, n, h - np.linalg.matrix_rank(H), h - 1 - np.linalg.matrix_rank(R)])
    # Non-asymptotic inversion verified for arbitrary signed weights, including split reuse test
    d = 32
    L = unit(rng.normal(size=(10, d)))
    T = unit(rng.normal(size=(40, d)))
    V = unit(rng.normal(size=(50, d)))
    G, c, cap = target(L, 0.25, "minus")
    M = fix(L, G, T, V, steps=150, verbose=False)
    audit = check(M, L, T, V, G)
    print(audit)
    assert audit["norm"] < 1e-8
    new = unit(L @ np.linalg.cholesky(M))
    K = L @ L.T
    F = new @ new.T
    e = []
    r = []
    for j in range(1000):
        B = rng.choice(10, 4, replace=False)
        t = np.setdiff1d(np.arange(10), B)
        x = rng.standard_normal(len(t))
        e.append(
            float(abs(ctr((x @ F[t][:, B])[:, None]) + c * ctr((x @ K[t][:, B])[:, None])).max())
        )
        r.append((x @ F[t]).argmax() == (x @ K[t]).argmax())
    return dict(
        ranks=np.array(sim).tolist(), audit=audit, max_error=max(e), overlap_top1_agree=np.mean(r)
    )


if __name__ == "__main__":
    results = {k + m: trial(k, m) for m in ["b32", "b16"] for k in ["T", "O"]}
    results["sim"] = simulate()
    Path("results/boundary.json").write_text(json.dumps(results, indent=1))
