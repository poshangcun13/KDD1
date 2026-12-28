"""Drop redundant norm equations in COCO blocks 7 and 10 and check the full gallery."""

from base import anchors, ca, joint, np, save, spec, unit, verify


def caption(i):
    k = "coco" + str(i)
    t, v = anchors()
    b = np.load(ca / "coco_b32.npz")
    ix = slice(i * 96, (i + 1) * 96)
    l = unit(b["t"][ix, 0].astype(float))
    v = np.vstack([unit(b["v"][ix].astype(float)), v])
    q = np.max(l @ t.T, 0) > 1 - 1e-14
    assert sum(q) == 1
    mm, au = joint(k + "_redundant", l, t[~q], v)
    G, F, _ = spec(l)
    for z, (M, m) in enumerate(zip(mm, au)):
        m["excluded_equation"] = np.where(q)[0]
        m["full"] = verify(M, l, F + (-1) ** z * m["c"] * (G - F), t, v)
        assert m["full"]["worst"] < 1e-8
    save("retry_" + k, au)
    print(k, au[0]["ratio"])


if __name__ == "__main__":
    for i in (6, 9):
        caption(i)
