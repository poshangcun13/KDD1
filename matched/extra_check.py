from sensitivity import (
    cal,
    ci,
    eigvalsh,
    evalues,
    fitpair,
    gram,
    name,
    norm,
    np,
    res,
    save,
    sha,
    signals,
    sqrtM,
    targets,
    unit,
)
from check_primal import compute


def compare(k, sg):
    L, T, V, H, c, b = targets(k, sg)
    row = fitpair(k, sg, None)
    pair = np.load(row["path"])
    G = gram(L)
    out = []
    for M, t in zip(pair, H):
        S = sqrtM(M)
        ang = np.degrees(np.arccos((unit(L @ S) * L).sum(1)))
        K = gram(unit(L @ S))
        A = unit(np.vstack([L, T]) @ S)
        B = unit(V @ np.linalg.inv(S))
        assert abs(A @ B.T - np.vstack([L, T]) @ V.T).max() < 1e-8 and abs(K - t).max() < 1e-8
        out.append(
            [
                np.linalg.cond(S),
                norm(M - np.eye(512)),
                ang.mean(),
                ang.max(),
                eigvalsh(S)[-1],
                norm(K - G),
            ]
        )
    rel = np.max(abs(np.array(out[0]) / out[1] - 1))
    row.update(
        relative=rel,
        values=out,
        ok=bool(rel <= 0.05 and max(i["worst"] for i in row["audit"]) <= 1e-8),
    )
    return row


if __name__ == "__main__":
    assert not (res / "small_geometry.json").exists()
    x = {"plan": sha("SENSITIVITY.md"), "pairs": {}}
    for k in "TO":
        for sg in [-1, 1]:
            label = name(k, sg, None)
            try:
                x["pairs"][label] = compare(k, sg)
            except Exception as exc:
                x["pairs"][label] = dict(fail=str(exc), ok=False)
            save("small_progress", x)
    save("small_geometry", x)
    results = {}
    for label, v in x["pairs"].items():
        if not v["ok"]:
            print(label, "failed", v.get("fail"))
            continue
        k = label[0]
        ms = np.load(v["path"])
        L, Y, Z, T, V = cal(k)
        ws = signals(k)
        dual = [evalues(ws, Y, Z, m) for m in ms]
        rows = {}
        for l, d in compute(k, Y, Z, ms).items():
            np.testing.assert_allclose(d, np.stack([a[l][:, 0] for a in dual], 1) * 100, atol=1e-10)
            gap = d[:, 0] - d[:, 1]
            rows[l] = dict(values=d, gap=gap.mean(), ci=ci(gap), positive=sum(gap > 1e-12))
            print(label, l, gap.mean(), ci(gap))
        results[label] = rows
    save("small_evaluation", results)
