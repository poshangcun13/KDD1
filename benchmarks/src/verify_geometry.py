"""Verify caption overlaps, primal ridge, spectral factors and the fitted probe targets."""

from base import anchors, ca, cal, conf, ctr, folds, gram, np, r, read, res, save, spec, unit
from solutions import solution
from scipy.linalg import cho_factor, cho_solve


def captions(n):
    g = np.load(ca / f"{n}_b32.npz")
    T, V = anchors()
    x = unit(g["t"].astype(float))
    x0 = x[:, 0]
    x1 = x[:, 1:].reshape(-1, 512)

    def identical(a, b):
        return int(((a @ b.T).max(axis=1) > 1 - 1e-13).sum())

    xs = []
    refs = []
    same = []
    refs0 = []
    for i in range(10):
        t = x[i * 96 : i * 96 + 96]
        for a, b in folds(96):
            s = np.vstack([t[a, 0], T])
            xs.append(identical(t[b, 0], s))
            refs.append(identical(t[b, 1:].reshape(-1, 512), s))
            same.append(identical(t[b, 1:].reshape(-1, 512), t[a, 1:].reshape(-1, 512)))
            refs0.append(identical(t[b, 1:].reshape(-1, 512), np.vstack([t[:, 0], T])))
    return dict(
        anchor_first=identical(x0, T),
        anchor_ref=identical(x1, T),
        l3_first_overlap=sum(xs),
        l3_ref_overlap=sum(refs),
        ref_train_overlap=sum(same),
        l2_ref_overlap=sum(refs0),
    )


def verify_all():
    out = {"overlap": {n: captions(n) for n in ("coco", "flickr")}}
    T, V = anchors()
    checks = []

    def chk(M, L, H, T, V):
        # reverse multiplication order and independently check the metric with a spectral square root
        w, u = np.linalg.eigh(M)
        assert w[0] > 0
        X = np.vstack([L, T])
        U = (X @ u) * np.sqrt(w)
        W = (V @ u) / np.sqrt(w)
        e = max(
            np.max(abs(gram(U[: len(L)]) - H)),
            np.max(abs(np.linalg.norm(U, axis=1) ** 2 - 1)),
            np.max(abs(np.linalg.norm(W, axis=1) ** 2 - 1)),
            np.max(abs(unit(U) @ unit(W).T - X @ V.T)),
        )
        assert e <= 1e-8, e
        checks.append(e)

    def verify_pair(name, L, T, V):
        G, F, _ = spec(L)
        m, a = solution(name)
        assert len(m) == 2
        for i, M in enumerate(m):
            chk(M, L, F + (-1) ** i * a[i]["c"] * (G - F), T, V)
        return m

    for n in ["coco", "flickr"]:
        a = np.load(ca / f"{n}_b32.npz")
        b = np.load(ca / f"{n}_b16.npz")
        assert len(set(a["h"])) == len(a["h"])
        assert not set(a["h"]) & set(
            np.load(ca / ("coco_b32.npz" if n == "flickr" else "flickr_b32.npz"))["h"]
        )
        h = np.load(res / f"{n}_raw.npz")["levels"]
        trace = []
        for i in range(10):
            sl = slice(i * 96, (i + 1) * 96)
            X = unit(b["t"][sl, 0].astype(float))
            target = unit(a["t"][sl].astype(float)).transpose(1, 0, 2)
            L = target[0]
            imgs = unit(a["v"][sl].astype(float))
            main = verify_pair(n + str(i), L, T, np.vstack([imgs, V]))
            Z = []
            for j, (tr, te) in enumerate(folds(96)):
                sub = verify_pair(
                    "sub" + n + str(i) + "_" + str(j), L[tr], T, np.vstack([imgs[tr], V])
                )
                assert not set(te) & set(tr)
                # primal multi-output ridge, with centered target vectors
                A = ctr(X[tr])
                B = X[te] - X[tr].mean(0)
                C = cho_factor(A.T @ A + np.eye(512) * (A * A).sum() / len(A))
                z = []
                for M in main + sub:
                    w, u = np.linalg.eigh(M)
                    y = unit((target[1:] @ u) * np.sqrt(w))
                    Y = ctr(y[:, tr]).transpose(1, 0, 2).reshape(len(tr), -1)
                    F = (B @ cho_solve(C, A.T @ Y)).reshape(len(te), 4, -1).transpose(1, 0, 2)
                    score = F @ y[:, te].transpose(0, 2, 1)
                    z.append(np.mean(np.argmax(score, axis=2) == np.arange(len(te))))
                Z.append(z)
            trace.append(np.max(abs(np.mean(Z, 0) - h[i, 2:4, 1:, 1].ravel())))
        out[n + "_max_primal_top1_error"] = max(trace)
        assert max(trace) < 1e-11

        mask = [not row["overlap"] for row in read(res / f"caption_{n}.json")["meta"]]
        out[n + "_nonduplicate_gaps_pp"] = [
            100 * np.mean(h[mask, level, 1, 1] - h[mask, level, 2, 1]) for level in (2, 3)
        ]
    for k in "TO":
        L, Y, Z, T, V = cal(k)
        G, F, _ = spec(L)
        c = conf[k]["audit"][0]["c"]
        ms = np.load(ca / f"damped_{k}.npy")
        for sign, l in enumerate("pm"):
            a = F + (-1) ** sign * c * (G - F)
            chk(ms[sign], L, a, T, V)
            for i in range(10):
                chk(np.load(ca / f"br{k}_{l}{i}.npz")["M"], L, a, T, V)
        for j, p in enumerate(read(res / f"path_{k}.json")):
            chk(np.load(ca / f"alpha_{k}_{j}.npz")["M"], L, F + p["slope"] * (G - F), T, V)
            assert p["margin_error"] < 1e-9

        for l in "TA" if k == "T" else "O":
            np.testing.assert_allclose(
                np.load(res / f"net_{l}.npy")[:, :, [0, 7, 8, 15], 0],
                np.load(r / f"results/mlp_{l}.npy")[:, :, [0, 2, 3, 5], 0],
            )
        p = read(res / f"probes_{k}.json")
        assert p["items"]["hidden"]["known_max"] < 1e-10 and p["items"]["hidden"]["gram_max"] > 1e-4
        chk(
            np.load(ca / f"hide_{k}.npz")["M"],
            L,
            np.load(res / f"probes_{k}.npz")["hidden_target"],
            T,
            V,
        )
    out.update(verified_matrices=len(checks), spectral_worst=max(checks))
    print(out, flush=True)
    save("verification", out)


if __name__ == "__main__":
    verify_all()
