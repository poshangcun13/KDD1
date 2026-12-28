"""Cross-checks using independently formed primal weights, spectral features and simulation."""

from common import b, data, dump, inputs, la, load, np, out, weights
from detection import accept
from scipy.special import ndtri
from scipy.stats import hypergeom


def primal(ds):
    eeg = b.load_eeg(ds)
    x = eeg[:, :, :, 7:15].reshape(len(eeg), eeg.shape[1], 136)
    for q in load("splits.json")["folds"][ds + "main"]:
        a = np.setdiff1d(np.arange(eeg.shape[1]), q)
        x0 = x[:, a]
        X = x0 - x0.mean(1, keepdims=True)
        Z = x[:, q] - x0.mean(1, keepdims=True)
        W = np.stack(
            [
                la.solve(
                    u.T @ u + np.eye(u.shape[-1]) * np.sum(u * u) / len(a), v.T, assume_a="pos"
                ).T
                @ u.T
                for u, v in zip(X, Z)
            ]
        )
        yield a, np.array(q), W


def audit2():
    rows = data("r2_people.csv")
    values = {
        (r["ds"], int(r["start"]), r["target"], r["prompt"], int(r["subject"])): float(r["pair"])
        for r in rows
    }
    err = []
    maxw = []
    err1 = []
    for k in "TO":
        L, Y, Z, T, V, G, *_ = inputs(k)
        X1, X2 = np.load(out / f"fresh_{k}.npy")
        Ws = {ds: list(primal(ds)) for ds in ("TA" if k == "T" else "O")}
        for ds, ws in Ws.items():
            for (a, q, w), (i, j, u) in zip(ws, weights(ds)):
                assert np.all(i == a) and np.all(j == q)
                maxw.append(abs(w - u).max())
        for z in load("geo2_" + k + ".json"):
            n, name = z["start"], z["target"]
            M = np.load(out / f"geo2_{k}/{n}_{name}.npy")
            d, U = la.eigh(M)
            for prompt, x in [("Y", Y), ("Z", Z), ("fresh1", X1), ("fresh2", X2), ("X", L)]:
                phi = (x @ U) * np.sqrt(d)
                phi /= np.linalg.norm(phi, axis=1, keepdims=True)
                H = phi @ phi.T
                for ds, ws in Ws.items():
                    acc = []
                    for a, q, w in ws:
                        # Independently subtract column scores, then form assignment differences.
                        s = w @ H[np.ix_(a, q)]
                        u, v = np.triu_indices(len(q), 1)
                        delta = (s[:, u, u] - s[:, u, v]) - (s[:, v, u] - s[:, v, v])
                        acc.append(((delta > 1e-12) + 0.5 * (abs(delta) <= 1e-12)).mean(1))
                    expected = [values[ds, n, name, prompt, int(s)] for s in b.conf[ds]["subjects"]]
                    err.extend(abs(np.mean(acc, 0) - expected))
        for z in load("geo1_" + k + ".json"):
            n, kind = z["rep"], z["tag"]
            M = np.load(out / f"geo1_{k}/{n}_{kind}.npy")
            d, U = la.eigh(M)
            E = b.unit((L @ U) * np.sqrt(d))
            for ds, ws in Ws.items():
                for a, q, w in ws:
                    orig = (w @ L[a]) @ L[q].T
                    new = (w @ E[a]) @ E[q].T
                    if kind == "null":
                        err1.append(np.ptp(new - orig, axis=-1).max())
                        assert (orig.argmax(-1) == new.argmax(-1)).all()
    assert len(err) == len(rows) == 14310 and max(err) < 1e-10 and max(err1) < 1e-10
    return dict(
        dual_weight_max=max(maxw),
        r2_records=len(err),
        r2_pair_pp_max=max(err) * 100,
        r1_null_max=max(err1),
    )


def rank_check():
    z = []
    for r in data("r1_ranks.csv"):
        ds = r["ds"]
        f = int(r["fold"])
        a, j, w = weights(ds)[f]
        m, n = w.shape[1:]
        U = la.helmert(m).T
        V = la.helmert(n).T
        rng = np.random.default_rng(61943)
        Y = rng.normal(size=(n - 1, m - 1))
        B = U.T @ w @ V
        R = B @ Y
        sym = R + R.swapaxes(1, 2)
        grad = (B.swapaxes(1, 2) @ sym).sum(0)
        mat = np.kron(B.reshape(-1, n - 1).T @ B.reshape(-1, n - 1), np.eye(m - 1))
        mat += np.einsum("sli,sjk->ijkl", B, B, optimize=True).reshape(mat.shape)
        z.append(abs(mat @ Y.ravel() - grad.ravel()).max())
        assert int(r["pair_rank"]) == int(r["pair_input_dim"]) and float(r["ratio"]) > 1e-5
    assert max(z) < 1e-10
    return max(z)


def checks34():
    cert = data("r3_cert.csv")
    assert len(cert) == 6132 and not any(int(z["wrong"]) for z in cert)
    exact = [
        r
        for r in cert
        if r["design"] == "task"
        and r["budget"] == "cross"
        and r["kind"] == "observed"
        and float(r["eps"]) == 0
    ]
    assert all(abs(float(z["flip"]) + float(z["coverage"]) - 1) < 1e-10 for z in exact)
    rng = np.random.default_rng(76183)
    test = []
    maxrank = []
    order = []
    cases = 0
    for ds in "TAO":
        for sub in ["", "stress/"]:
            table = data(sub + f"r4_cases_{ds}.csv")
            cases += len(table)
            maxrank.extend(int(x["rank_top_changes"]) for x in table)
            prob = data(sub + "r4_finite.csv")
            assert all(float(z["pass_prob"]) <= 0.05 + 1e-12 for z in prob if z["high"] == "True")
            for x in data(sub + "r4_finite_summary.csv"):
                if x["ds"] != ds:
                    continue
                N = len(b.conf[ds]["subjects"]) * len(b.sp[ds]["hold_items"])
                K = int(np.floor(float(x["risk"]) * N)) + 1
                c = int(x["cutoff"])
                m = int(x["rows"])
                assert hypergeom.cdf(c, N, K, m) <= 0.05 and hypergeom.cdf(c + 1, N, K, m) > 0.05
        z = np.load(out / f"r4_probes_{ds}.npz")
        assert abs(z["values"][-1, 0]).max() < 1e-10
        # Direct verification of mixture order under both adaptive models (all 320 selected probes).
        k = "T" if ds == "A" else ds
        L, Y, Z, T, V, G, *_ = inputs(k)
        pack = np.load(out / f"adaptive_{ds}.npz")
        R = np.vstack([pack[m] for m in z["methods"]])
        ranks = []
        for M in [np.load(out / f"geo2_{k}/0_smallp.npy"), pack["M"]]:
            A = np.linalg.cholesky(M)
            q = b.unit(R @ b.unit(L @ A)) @ b.unit(V @ np.linalg.inv(A).T).T
            ranks.append(q.argsort(axis=1))
        order.append(int(np.sum(np.any(ranks[0] != ranks[1], axis=1))))
        # Compare exact Gaussian-noise formula against a Monte Carlo replay.
        for tag in ["identity", "slope", "adaptive"]:
            i = next(int(r["id"]) for r in data(f"r4_cases_{ds}.csv") if r["tag"] == tag)
            signal = z["values"][i, 0, 3]
            t = ndtri((1 + 0.95 ** (1 / 64)) / 2) * 0.001
            actual = float(accept(signal, t, 0.001))
            obs = np.mean(np.max(abs(signal + rng.normal(scale=0.001, size=(32768, 64))), 1) <= t)
            test.append(abs(actual - obs))
    assert max(test) < 0.012 and not any(maxrank)
    return dict(
        analytic_noise_max_gap=max(test),
        r4_scenario_rows=cases,
        r4_single_top_changes=sum(maxrank),
        r4_adaptive_mixture_full_order_changes=order,
        r3_records=len(cert),
        r3_exact_tested=len(exact),
        r3_wrong=0,
    )


if __name__ == "__main__":
    report = dict(**audit2(), r1_operator_max=rank_check(), **checks34())
    print(report, flush=True)
    dump("qa.json", report)
