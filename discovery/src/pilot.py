from core import Path, eeg, enc, json, linear_sum_assignment, metrics, np, proj, ridge, sp, wrong


def pilot():
    rng = np.random.default_rng(1304)
    out = {}
    for k in sp:
        f = sp[k]
        z = np.array(f["pilot_items"])
        V, U, W, _, C = enc(k)
        V = V[z]
        U = U[z]
        W = W[z]
        U0 = proj(U, V)
        W0 = proj(W, V)
        W1 = 2 * W0 - W
        chk = max(abs(V @ (W1 - W).T).max(), abs(W1 @ W1.T - W @ W.T).max())
        assert chk < 1e-10
        for s in f["pilot"]:
            X = eeg(k, s, z)
            row = []
            for B in np.array_split(np.random.default_rng(490).permutation(len(z)), 4):
                A = np.setdiff1d(np.arange(len(z)), B)
                R = ridge(X, A, B)

                def pred(a, b=W):
                    return metrics((R @ a) @ b[B].T)

                a = U[A]
                y = pred(a)
                rand = np.mean([pred(a[wrong(a, rng)]) for _ in range(50)], axis=0)
                anchor = pred(a, W0)
                ref = pred(a, W1)
                vis = pred(V[A])
                diff = max(abs((R @ V[A]) @ (W1 - W)[B].T).ravel())
                assert diff < 1e-10 and abs(y[2] + ref[2] - 2 * anchor[2]) < 1e-9
                row.append([y, ref, anchor, vis, pred(a[wrong(a)]), rand])
            avg = np.mean(row, axis=0)
            out[k + str(s)] = {"max_gram_err": float(chk), "scores": avg.tolist()}
            print(k, s, avg[:, 0].round(4), avg[:, 2].round(5), flush=True)
    a, b = [np.load("cache/" + m + ".npz") for m in ["b32", "b16"]]
    assert np.array_equal(a["ids"], b["ids"])

    def m(g, i, j):
        v = g["CV"][i] - g["CV"][j]
        w = g["CX"][i] @ v
        u = g["CX"][j] @ v
        return ((w[:, None] - u) > 0).astype(float)

    dif = []
    for i in range(0, 200, 2):
        d = m(a, i, i + 1) - m(b, i, i + 1)
        dif.append(
            [d[linear_sum_assignment(d)].mean(), d.mean(), d[linear_sum_assignment(-d)].mean()]
        )
    print("H3", np.mean(dif, 0), "nonconstant pairs", np.sum(np.ptp(dif, axis=1) > 0))
    out["coco"] = dif
    Path("results/pilot.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    pilot()
