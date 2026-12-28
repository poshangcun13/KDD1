from confirm import Path, build, ctr, json, metrics, np, pair, unit
import itertools


def probe(k, m):
    As, a = pair(k, m)
    L, T, V = build(k, m, "hold")
    X = unit(np.load("cache/" + m + ".npz")["CV"].astype(float))
    n = len(L)
    x, y = np.triu_indices(n, 1)
    K = L @ L.T
    out = {}
    for typ, A in zip(["plus", "minus"], As):
        G = unit(L @ A)
        B = np.linalg.inv(A).T
        proc = []
        for mode, images in zip(["all", "coco", "outside"], [V, X[:600], X[600:]]):
            P = unit(ctr(images))
            Q = unit(ctr(unit(images @ B)))
            u, s, v = np.linalg.svd(P.T @ Q, full_matrices=False)
            Z = unit(ctr(L)) @ (u @ v) @ unit(ctr(G)).T
            S = unit(ctr(P @ (u @ v))) @ unit(ctr(Q)).T
            proc.append(
                [mode, float(metrics(Z)[1]), float(Z.diagonal().mean()), float(metrics(S)[1])]
            )

        # Compound audit with an actual normalized average and fixed image
        def sums(F, t, z):
            return unit(F[t] + F[z])

        newimg = unit(V @ B)[0]
        err = np.abs(sums(G, x, y) @ newimg - sums(L, x, y) @ V[0])
        meanerr = abs(
            (G.mean(0) @ newimg / np.linalg.norm(G.mean(0)))
            - (L.mean(0) @ V[0] / np.linalg.norm(L.mean(0)))
        )
        # Check every possible omitted triple nondegeneracy via 2x2 Grams after deletion
        small = np.inf
        for j in range(1, n - 1):
            i, h = np.meshgrid(np.arange(j), np.arange(j + 1, n), indexing="ij")
            i = i.ravel()
            h = h.ravel()
            U = K[:, i] - K[:, j, None]
            W = K[:, h] - K[:, j, None]
            for z in [i, h, j]:
                U[z, np.arange(len(i))] = 0
                W[z, np.arange(len(i))] = 0
            det = (U**2).sum(0) * (W**2).sum(0) - (U * W).sum(0) ** 2
            small = min(small, det.min())
        out[typ] = dict(
            proc=proc,
            median=float(np.median(err)),
            max=float(err.max()),
            exceed=float((err > 1e-4).mean()),
            meanerr=float(meanerr),
            min_gram_det=float(small),
        )
        print(k, m, typ, proc, round(out[typ]["exceed"], 4), small, flush=True)
    return out


if __name__ == "__main__":
    Path("results/probe.json").write_text(
        json.dumps({k + m: probe(k, m) for k in "TO" for m in ["b32", "b16"]}, indent=1)
    )
