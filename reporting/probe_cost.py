from tables import data, rows, fmt, ci, s, out, here
from scipy.stats import spearmanr, rankdata
import json, numpy as np

up = here.parent / "discovery"


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def unit(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def calc(k):
    i = load(up / "split.json")["sets"][k]["hold_items"]
    X = np.load(up / "cache/b32.npz")
    L, V = [unit(X[k + c][i].astype(float)) for c in "XV"]
    a, b = np.triu_indices(len(i), 1)

    def observe(M):
        S = np.linalg.cholesky(M)
        x = unit(L @ S)
        v = unit(V @ np.linalg.inv(S).T)
        return unit(x[a] + x[b]) @ v[0]

    path = data("path_" + k + ".json")
    signals = np.stack(
        [observe(np.load(s / "cache" / (v["check"]["name"] + ".npz"))["M"]) for v in path]
    )
    loss = {
        l: np.array([np.array(v["alt"][l])[:, 0].mean() for v in path])
        for l in ("TA" if k == "T" else "O")
    }
    rng = np.random.default_rng(8951)
    ids = rng.integers(0, len(a), size=(512, 64))
    obs = signals[:, ids]
    e1 = rng.normal(0, 0.001, obs.shape)
    e2 = rng.normal(0, 0.001, obs.shape)
    stats = []
    for n in [1, 2, 4, 8, 16, 32, 64]:
        for label, u in [
            ("exact", np.abs(obs - obs[0])),
            ("noisy", np.abs(obs + e1 - (obs[0] + e2))),
        ]:
            strength = u[:, :, :n].mean(-1)
            for l, y in loss.items():
                d = y[0] - y
                ranks = rankdata(strength, axis=0)
                rho = unit((ranks - ranks.mean(0)).T) @ unit(rankdata(d) - rankdata(d).mean())
                for j in [0, 1, 100, 511]:
                    assert abs(rho[j] - spearmanr(strength[:, j], d).statistic) < 1e-12
                q = np.quantile(rho, [0.025, 0.50, 0.975])
                stats.append(dict(k=k, l=l, n=n, noise=label, q=q.tolist()))
    mx = []
    for p in "pm":
        obs2 = np.stack(
            [observe(np.load(s / "cache" / f"br{k}_{p}{i}.npz")["M"]) for i in range(10)]
        )
        mx.append(np.ptp(obs2, axis=0).max())
    return stats, max(mx)


a, t = calc("T")
b, o = calc("O")
z = a + b
print(t, o)
(here / "probe_cost.json").write_text(
    json.dumps(dict(records=z, max_spread_T=t, max_spread_O=o), indent=1), encoding="utf8"
)


def getrow(k, n, noise):
    return next(d["q"] for d in z if d["l"] == k and d["n"] == n and d["noise"] == noise)


for x in z:
    assert x["q"] == getrow("T", x["n"], x["noise"]) or x["l"] == "O"
for x in z:
    if x["noise"] == "exact":
        np.testing.assert_allclose(x["q"], 1)
result = []
for n in [1, 2, 4, 8, 16, 32, 64]:
    r = [str(n)]
    for k in "TO":
        x, y, z0 = getrow(k, n, "noisy")
        r.extend([fmt(y, 3), ci([x, z0])])
    result.append(r)
rows("query_cost", result)
print(result)
