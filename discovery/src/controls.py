"""Fit the ridge variants, ESZSL and ConSE-style baselines using the same item folds."""

from confirm import Path, ctr, eeg, foldset, json, make, metrics, np, pair, prep, ridge, sp, unit
from scipy.special import softmax


def scores(X, embeds, seed=490, lam=1.0, kernel="lin", sub=None, method="ridge"):
    out = []
    for a, b in foldset(len(X), seed=seed):
        W = ridge(X, a, b, lam, kernel)
        if method == "conse":
            logit = 10 * unit(X[b] - X[a].mean(0)) @ unit(ctr(X[a])).T
            keep = logit.argsort(1)[:, -10:]
            W = np.full(logit.shape, -np.inf)
            np.put_along_axis(W, keep, np.take_along_axis(logit, keep, axis=1), axis=1)
            W = softmax(W, axis=1)
        t = []
        for U in embeds:
            D = U[a] @ U[b].T
            if method == "eszsl":
                # X and label prototypes, no centering of target; semantic factor in dual
                D = np.linalg.solve(U[a] @ U[a].T + np.eye(len(a)), D)
                K = ctr(X[a])
                C = X[b] - X[a].mean(0)
                sc = (K**2).sum() / len(a)
                W = (C @ K.T / sc) @ np.linalg.inv(K @ K.T / sc + np.eye(len(a)))
            S = W @ D
            if sub is None:
                t.append(metrics(S))
            else:
                i, j = np.triu_indices(len(b), 1)
                d = S.diagonal()
                margins = d[i] + d[j] - S[i, j] - S[j, i]
                ok = sub[b[i]] == sub[b[j]]
                t.append([(margins[ok] > 0).sum(), (margins[~ok] > 0).sum(), ok.sum(), (~ok).sum()])
        out.append(t)
    if sub is None:
        return np.mean(out, 0)
    w = np.sum(out, axis=0)
    return w[:, :2] / w[:, 2:]


def controls(k, m):
    X, V, U, Y, Z = prep(k, m=m)
    As, au = pair(k, m)
    p = "O" if k == "O" else "T"
    z = sp[k]["hold_items"]
    mats = [np.eye(512)] + As
    if m == "b32":
        placebo, _ = make(p, m, "hold", 0.45, "placebo")
        mats.append(np.linalg.cholesky(placebo))
    L = [unit(Y @ A) for A in mats] + [unit(Z @ A) for A in mats]

    def collect(x, **kw):
        t = scores(x, L, **kw)
        return (t[: len(mats)] + t[len(mats) :]) / 2

    dic = {"main": np.stack([collect(x) for x in X])}
    if m == "b32":
        for label, params in [
            ("lo", dict(lam=0.1)),
            ("hi", dict(lam=10)),
            ("rbf", dict(kernel="rbf")),
            ("fold1", dict(seed=8719)),
            ("fold2", dict(seed=61943)),
            ("eszsl", dict(method="eszsl")),
            ("conse", dict(method="conse")),
        ]:
            dic[label] = np.stack([collect(x, **params) for x in X])
        pre = prep(k, win=(0, 5))[0]
        dic["pre"] = np.stack([collect(x) for x in pre])
        # Within held stimuli, fit odd blocks and test even blocks on identical labels.
        same = []
        for s in sp[k]["hold"]:
            a, b = [eeg(k, s, z, "hold", rep=i) for i in [1, 0]]
            W = ridge(np.vstack([a, b]), np.arange(len(a)), len(a) + np.arange(len(a)))
            t = np.stack([metrics((W @ l) @ l.T) for l in L])
            same.append((t[: len(mats)] + t[len(mats) :]) / 2)
        dic["same"] = np.stack(same)
        if k == "O":
            dic["category"] = np.stack([collect(x, sub=np.array(z) // 16) for x in X])
        # apply unseen words but split by run group to reduce adjacency; EEG train and test runs disjoint
        dis = []
        for s in sp[k]["hold"]:
            a, b = [eeg(k, s, z, "hold", rep=i) for i in [1, 0]]
            t = []
            for tr, te in foldset(len(a)):
                x = a.copy()
                x[te] = b[te]
                W = ridge(x, tr, te)
                t.append([metrics(W @ l[tr] @ l[te].T) for l in L])
            t = np.mean(t, 0)
            dis.append((t[: len(mats)] + t[len(mats) :]) / 2)
        dic["disjoint_run"] = np.stack(dis)
    for label, arr in dic.items():
        print(k, m, label, arr.mean(0)[:, 0].round(4), flush=True)
    np.savez("results/controls_" + k + m + ".npz", **dic)
    return {label: arr.mean(0).tolist() for label, arr in dic.items()}


if __name__ == "__main__":
    out = {k + m: controls(k, m) for k in sp for m in ["b32", "b16"]}
    Path("results/controls.json").write_text(json.dumps(out, indent=1))
