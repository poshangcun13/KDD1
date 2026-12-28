from base import anchors, ca, joint, np, res, save, sys, time, unit


def inputs():
    T, V = anchors()
    for k in ["coco", "flickr"]:
        b = np.load(ca / f"{k}_b32.npz")
        for i in range(10):
            q = slice(i * 96, (i + 1) * 96)
            L = unit(b["t"][q, 0].astype(float))
            imgs = unit(b["v"][q].astype(float))
            yield k + str(i), L, T, np.vstack([imgs, V])


if __name__ == "__main__":
    for key, L, T, V in inputs():
        if len(sys.argv) > 1 and not any(key.startswith(i) for i in sys.argv[1:]):
            continue
        if (res / ("fit_" + key + ".json")).exists():
            continue
        t = time.time()
        try:
            ms, m = joint(key, L, T, V)
            print(key, m[0]["ratio"], [a["it"] for a in m], time.time() - t, flush=True)
            save("fit_" + key, m)
        except ValueError as x:
            print(key, str(x), time.time() - t, flush=True)
            save("fit_" + key, dict(fail=str(x)))
