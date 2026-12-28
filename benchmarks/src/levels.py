"""Fit training-only calibration targets and encode the prefix controls."""

from base import anchors, ca, data, folds, line, np, read, res, save, spec, sys, unit, verify
from solutions import solution
from metric_retry import scaled


def stage(k):
    T, V = anchors()
    g = np.load(ca / f"{k}_b32.npz")
    for i in range(10):
        ix = slice(i * 96, (i + 1) * 96)
        L = unit(g["t"][ix, 0].astype(float))
        imgs = unit(g["v"][ix].astype(float))
        for j, (a, b) in enumerate(folds(96)):
            key = f"sub{k}{i}_{j}"
            dst = res / ("fit_" + key + ".json")
            if dst.exists():
                continue
            X = L[a]
            G, F, cap = spec(X)
            v = np.vstack([imgs[a], V])
            redundant = np.max(X @ T.T, 0) > 1 - 1e-14
            assert np.linalg.matrix_rank(np.vstack([X, T])) == np.linalg.matrix_rank(v) == 512
            for ratio in [0.45, 0.3, 0.15, 0.075]:
                au = []
                for tag, sg in [("plus", 1), ("minus", -1)]:
                    H = F + sg * cap * ratio * (G - F)
                    M, step = scaled(X, H, T[~redundant], v)
                    audit = verify(M, X, H, T, v)
                    name = key + "_" + str(ratio) + "_" + tag
                    audit.update(name=name, it=step, c=ratio * cap, ratio=ratio)
                    if audit["worst"] > 1e-8:
                        line("sub_fail", audit)
                        break
                    np.savez(ca / (name + ".npz"), M=M)
                    au.append(audit)
                if len(au) == 2:
                    break
            save("fit_" + key, au)
            print(key, len(au), ratio, flush=True)


def prefixes():
    from features import setup

    enc = setup("b32")
    for k in ["coco", "flickr"]:
        x = enc(["a photo of " + row["cap"][0] for row in read(data / (k + ".json"))[:960]])
        np.save(ca / f"prefix_{k}.npy", x)


if __name__ == "__main__":
    if sys.argv[1] == "prefix":
        prefixes()
    else:
        stage(sys.argv[1])
