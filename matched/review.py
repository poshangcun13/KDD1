from fit import (
    cal,
    ci,
    evalues,
    gram,
    holm,
    kernel,
    norm,
    np,
    off,
    read,
    res,
    save,
    sha,
    signals,
    spec,
    sys,
    targets,
    test,
    unit,
)
from scipy.stats import binomtest


def audit():
    fits = read(res / "geometry.json")
    assert fits["protocol"] == sha("PROTOCOL.md") and fits["code"] == sha("fit.py")
    assert len(fits["pairs"]) == 12
    out = {}
    for label, row in fits["pairs"].items():
        if "fail" in row:
            out[label] = {"ok": False, "fail": row["fail"]}
            continue
        assert sha(row["path"]) == row["sha"]
        k, u, seed = label.split("_")
        L, Y, Z, T, V = cal(k)
        p = len(L)
        G = L @ L.T
        target = targets(k, -1 if u == "down" else 1)[3]
        F = spec(L)[1]
        pair = np.load(row["path"])
        meas = []
        errs = []
        other = []
        for M, H in zip(pair, target):
            w, U = np.linalg.eigh(M)
            assert w[0] > 0
            B = (U * np.sqrt(w)) @ U.T
            T0 = np.vstack([L, T])
            X = T0 @ B
            Q = (V @ U / np.sqrt(w)) @ U.T
            K = unit(X[:p]) @ unit(X[:p]).T
            errs.append(
                [
                    abs(K - H).max(),
                    max(abs(np.sum(z * z, 1) - 1).max() for z in [X, Q]),
                    abs(unit(X) @ unit(Q).T - T0 @ V.T).max(),
                ]
            )
            angles = np.degrees(np.arccos(np.clip((unit(X[:p]) * L).sum(1), -1, 1)))
            sv = np.linalg.svd(B, compute_uv=False)
            meas.append(
                [
                    sv[0] / sv[-1],
                    np.sqrt(np.sum((M - np.eye(512)) ** 2)),
                    angles.mean(),
                    angles.max(),
                    sv[0],
                    np.linalg.norm(K - G, "fro"),
                ]
            )
            d = off(K - G)
            other.append(
                [
                    off(K).mean(),
                    np.sqrt(2) * norm(d - d.mean()),
                    norm(K - F),
                    *[norm(gram(unit(y @ B)) - gram(y)) for y in [Y, Z]],
                ]
            )
        ratio = abs(np.array(meas[0]) / meas[1] - 1)
        assert all(np.isfinite(ratio))
        ok = np.max(errs) <= 1e-8 and max(ratio) <= 0.05 and ratio[-1] <= 1e-8
        out[label] = dict(ok=bool(ok), values=meas, errors=errs, relative=ratio, other=other)
        print(label, ok, round(max(ratio) * 100, 5), np.max(errs))
    save("audit", out)


def test_alternates():
    a = read(res / "audit.json")
    fits = read(res / "geometry.json")["pairs"]
    scores0 = {}
    prim = {}

    def cluster(x):
        d = x[:, 0] - x[:, 1]
        return dict(acc=x.mean(0), gap=d.mean(), ci=ci(d), positive=sum(d > 1e-12), items=x)

    for k in "TO":
        ws = signals(k)
        L, Y, Z, T, V = cal(k)
        for tag, row in a.items():
            if tag[0] != k or not row["ok"]:
                continue
            p = fits[tag]["path"]
            assert sha(p) == fits[tag]["sha"]
            ms = np.load(p)
            vals = [evalues(ws, Y, Z, m) for m in ms]
            scores0[tag] = {}
            for l, w in ws.items():
                perf = np.stack([v[l][:, 0] for v in vals], 1) * 100
                raw = np.stack([[test(w, kernel(m, t))[:, 0] for m in ms] for t in [Y, Z]]) * 100
                np.testing.assert_allclose(perf, raw.mean(0).T)
                di = np.array([test(w, kernel(m, L))[:, 0] for m in ms])
                np.testing.assert_allclose(di.sum(0), 1, atol=1e-12)
                scores0[tag][l] = dict(**cluster(perf), direct=di.mean(1) * 100, prompt=raw.mean(2))
                print(
                    tag,
                    l,
                    "pp",
                    round(cluster(perf)["gap"], 4),
                    cluster(perf)["ci"],
                    cluster(perf)["positive"],
                )
        for l in ws:
            ids = [k + "_" + u + "_base" for u in ["down", "up"]]
            if not all(z in scores0 for z in ids):
                continue
            both = np.mean([scores0[z][l]["items"] for z in ids], 0)
            stats = cluster(both)
            dd = both[:, 0] - both[:, 1]
            nonzero = sum(abs(dd) > 1e-12)
            stats["p"] = binomtest(sum(dd > 1e-12), nonzero).pvalue if nonzero else 1.0
            prim[l] = stats
    if len(prim) == 3:
        ps = holm([prim[l]["p"] for l in "TAO"])
        for l, v in zip("TAO", ps):
            prim[l]["holm"] = v
    save(
        "evaluation",
        dict(
            matched=scores0,
            primary=prim,
            geom=sha(res / "geometry.json"),
            audit=sha(res / "audit.json"),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        audit()
    elif sys.argv[1] == "evaluate":
        test_alternates()
