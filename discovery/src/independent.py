from verified import apply_qc
from confirm import Path, freezecheck, json, np, sp

# Independent primal-coordinate fit without the dual K and without permutation helper.
apply_qc()
freezecheck()


def audit(k):
    z = sp[k]["hold_items"]
    refs = np.load("results/confirm_" + k + ".npz")
    idx = np.random.default_rng(490).permutation(len(z)).reshape(4, -1)
    names = ["T" if k == "A" else k]
    data = np.load("cache/b32.npz")
    dif = []
    for s in sp[k]["hold"]:
        d = np.load(f"cache/hold_{k}{s}.npz")
        x = np.array(
            [
                np.minimum(50, np.maximum(-50, d["x"][d["y"] == j, :, 7:15].astype(float)))
                .mean(axis=0)
                .ravel()
                for j in z
            ]
        )
        r = []
        for sign in ["plus", "minus"]:
            H = np.load("cache/hold_" + names[0] + "_b32_0.45_" + sign + "_600.npz")["M"]
            w, V = np.linalg.eigh(H)
            for key in ["Y", "Z"]:
                U = data[names[0] + key][z].astype(float) @ V * np.sqrt(w)
                U = U / np.sqrt((U * U).sum(1))[:, None]
                hit = []
                for b in idx:
                    a = np.setdiff1d(np.arange(len(x)), b)
                    h = x[a] - x[a].mean(0)
                    beta = np.linalg.solve(
                        h.T @ h + np.eye(h.shape[1]) * np.sum(h * h) / len(h),
                        h.T @ (U[a] - U[a].mean(0)),
                    )
                    pr = (x[b] - x[a].mean(0)) @ beta + U[a].mean(0)
                    i, j = np.triu_indices(len(b), 1)
                    dot = ((pr[i] - pr[j]) * (U[b[i]] - U[b[j]])).sum(1)
                    hit.append(np.mean(dot > 0))
                r.append(np.mean(hit))
        dif.append(np.mean(r[:2]) - np.mean(r[2:]))
    E = max(abs(np.array(dif) - refs["ds"]))
    print(k, "max paired-effect deviation", E)
    assert E < 1e-12
    return float(E)


Path("results/reproduction.json").write_text(json.dumps({k: audit(k) for k in sp}, indent=1))
