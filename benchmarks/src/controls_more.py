"""Match spectral fractions between full-block and training-only caption calibration."""

from base import anchors, ca, kernel, line, np, readout, save, scores, spec, sys, unit, verify
from metric_retry import scaled
from solutions import solution


def matched(n):
    g = np.load(ca / f"{n}_b32.npz")
    b = np.load(ca / f"{n}_b16.npz")
    T, V = anchors()
    out = []
    for i in range(10):
        name = n + str(i)
        ix = slice(i * 96, (i + 1) * 96)
        y = unit(g["t"][ix].astype(float)).transpose(1, 0, 2)
        L = y[0]
        imgs = unit(g["v"][ix].astype(float))
        inp = unit(b["t"][ix, 0].astype(float))
        _, old = solution(name)
        q = old[0]["ratio"]
        stages = [solution("sub" + name + "_" + str(j)) for j in range(4)]
        ratio = min([q] + [z[1][0]["ratio"] for z in stages])

        def pair(U, vs, sub):
            G, F, cap = spec(U)
            t = T[(T @ U.T).max(1) < 1 - 1e-14]
            v = np.vstack([vs, V])
            ms = []
            for sign in [1, -1]:
                tgt = F + sign * ratio * cap * (G - F)
                f = ca / f"match_{name}_{sub}_{sign}.npz"
                if not f.exists():
                    M, it = scaled(U, tgt, t, v)
                    np.savez(f, M=M, it=it)
                M = np.load(f)["M"]
                a = verify(M, U, tgt, T, v)
                line("matched_audit", dict(name=f.stem, **a))
                if a["worst"] > 1e-8:
                    raise ValueError(str(a["worst"]))
                ms.append(M)
            return ms

        try:
            full = pair(L, imgs, "all")
            rows = []
            for j, (a, h, W) in enumerate(readout(inp)):
                oldM, m = stages[j]
                if m[0]["ratio"] != ratio:
                    oldM = pair(L[a], imgs[a], j)
                Z = np.array(
                    [[scores(W @ kernel(M, u)[a][:, h]) for u in y[1:]] for M in full + oldM]
                ).mean(1)
                rows.append(Z)
            out.append(dict(id=i, ratio=ratio, mean=np.mean(rows, 0), folds=rows))
        except Exception as ex:
            out.append(dict(id=i, fail=repr(ex)))
        save("matched_" + n, out)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        matched(n)
