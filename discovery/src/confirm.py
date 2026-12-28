"""Fit the held-out gallery edits, evaluate paired transfer and compute joint stimulus permutations."""

from gauge import (
    Path,
    build,
    check,
    ctr,
    eeg,
    enc,
    fix,
    foldset,
    json,
    make,
    metrics,
    np,
    ridge,
    solve,
    sp,
    sys,
    table,
    target,
    unit,
)
from scipy.stats import binomtest
from scipy.linalg import eigvalsh


def freezecheck():
    import hashlib

    for p, h in json.loads(Path("checkpoints/freeze.json").read_text())["sha256"].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, p


def pair(k, m="b32", stage="hold"):
    p = "O" if k == "O" else "T"
    for ratio in [0.45, 0.30, 0.15, 0.075]:
        try:
            models = [make(p, m, stage, ratio, mode) for mode in ["plus", "minus"]]
            assert all(a["rankV"] == a["rankT"] == 512 for _, a in models)
            return [np.linalg.cholesky(M) for M, _ in models], [a for M, a in models]
        except (ValueError, np.linalg.LinAlgError) as e:
            print("failed", p, m, ratio, e, flush=True)
    raise ValueError("No acceptable pair")


def prep(k, stage="hold", m="b32", win=(7, 15)):
    z = sp[k][stage + "_items"]
    V, U, Y, Z = [unit(f[z]) for f in enc(k, m)[:4]]
    X = np.stack([eeg(k, s, z, stage, win) for s in sp[k][stage]])
    assert np.isfinite(X).all()
    return X, V, U, Y, Z


def permutation(X, Y, Z, As, seed=490, reps=1999):
    rng = np.random.default_rng(314159)
    out = []
    # Simultaneously permute BOTH axes within folds. Ridge weights depend on EEG only.
    n = X.shape[1]
    folds = list(foldset(n, seed=seed))
    P = np.tile(np.arange(n), (reps + 1, 1))
    for _, b in folds:
        P[1:, b] = b[rng.random((reps, len(b))).argsort(1)]
    K = np.stack([unit(L @ A) @ unit(L @ A).T for A in As for L in [Y, Z]])
    for a, b in folds:
        W = np.stack([ridge(x, a, b) for x in X])
        i, j = np.triu_indices(len(b), 1)
        val = []
        for p in np.array_split(P, 50):
            gram = K[:, p[:, a, None], p[:, None, b]]
            S = W[:, None, None, :, :] @ gram[None, :, :, :, :]
            gap = S[..., i, i] + S[..., j, j] - S[..., i, j] - S[..., j, i]
            val.append(((gap > 1e-12) + 0.5 * (abs(gap) <= 1e-12)).mean(-1))
        out.append(np.concatenate(val, axis=2))
    score = np.mean(out, 0)
    ds = score[:, :2].mean(1) - score[:, 2:].mean(1)
    return ds[:, 0], ds.mean(0)


def stats(ds, perm):
    rng = np.random.default_rng(67489)
    boot = ds[rng.integers(len(ds), size=(9999, len(ds)))].mean(1)
    n = int((abs(ds) > 1e-12).sum())
    pos = int((ds > 1e-12).sum())
    ps = binomtest(pos, n, 0.5).pvalue if n else 1.0
    pp = (1 + (perm[1:] >= perm[0] - 1e-12).sum()) / len(perm)
    return dict(
        effect=float(ds.mean()),
        median=float(np.median(ds)),
        positive=pos,
        nonties=n,
        ci=np.quantile(boot, [0.025, 0.975]).tolist(),
        sign_p=float(ps),
        perm_p=float(pp),
        p=float(max(ps, pp)),
    )


def single(k):
    X, V, U, Y, Z = prep(k)
    As, audit = pair(k)
    tab = np.array([[table(x, U, Y, Z, V, A) for A in As] for x in X])
    ds, perm = permutation(X, Y, Z, As)
    diff = tab[:, 0] - tab[:, 1]
    assert np.allclose(ds, (diff[:, 3, 0] + diff[:, 5, 0]) / 2)
    assert abs(tab[:, :, 6] - tab[:, :, 7]).max() < 1e-8
    assert abs(tab[:, 1, 0, 0] + tab[:, 1, 1, 0] - 1).max() < 1e-7
    abs0 = tab[:, 0, [2, 4], 0].mean()
    d = stats(ds, perm)
    print(k, d, "raw", abs0, flush=True)
    np.savez("results/confirm_" + k + ".npz", tab=tab, perm=perm, ds=ds, subjects=sp[k]["hold"])
    d.update(
        raw=float(abs0),
        plus=float(tab[:, 0, [3, 5], 0].mean()),
        minus=float(tab[:, 1, [3, 5], 0].mean()),
        audit=audit,
        subjects=sp[k]["hold"],
        by_subject=ds.tolist(),
    )
    return d


if __name__ == "__main__":
    freezecheck()
    if len(sys.argv) > 1 and sys.argv[1] == "models":
        for k in "TO":
            pair(k)
    else:
        out = {k: single(k) for k in sp}
        level = 0.0
        for i, k in enumerate(sorted(out, key=lambda k: out[k]["p"])):
            level = max(level, (3 - i) * out[k]["p"])
            out[k]["holm"] = min(1.0, level)
        Path("results/confirm.json").write_text(json.dumps(out, indent=1))
