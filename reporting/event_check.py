"""Post hoc diagnostic for events before the first run marker. No refit of projections."""

from pathlib import Path
import numpy as np, json, os

base = Path(__file__).resolve().parents[1] / "artifacts"
r = base.parent / "discovery"
read = lambda fn: json.loads((r / fn).read_text(encoding="utf8"))
s = read("results/confirm.json")
f = read("split.json")["sets"]
seed = read("../seeds.json")["folds"][0]
out = {
    "fold_seed": seed,
    "config": "B32 fixed ridge, original folds and transforms, retain only run > 0 in sensitivity",
    "cohorts": {},
}
for k in "TAO":
    counts = []
    idx = f[k]["hold_items"]
    exceptions = []
    for pid in s[k]["subjects"]:
        z = np.load(r / f"cache/hold_{k}{pid}.npz")
        y = z["y"]
        run = z["run"]
        counts.extend([int(sum(y == i)) for i in idx])
        if (run <= 0).any():
            exceptions.append(pid)
    out["cohorts"][k] = [min(counts), max(counts), len(exceptions)]
    assert exceptions == ([112] if k == "O" else [])
z = np.load(r / "cache/hold_O112.npz")
x = np.clip(z["x"][:, :, 7:15].astype(float), -50, 50)
y = z["y"]
run = z["run"]
assert np.sum(run == 0) == 1
items = f["O"]["hold_items"]
g = np.load(r / "cache/b32.npz")


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


grams = []
for sign in ["plus", "minus"]:
    M = np.load(r / f"cache/hold_O_b32_0.45_{sign}_600.npz")["M"]
    for prompt in ["OY", "OZ"]:
        U = unit(g[prompt][items].astype(float) @ np.linalg.cholesky(M))
        grams.append(U @ U.T)


def evaluate(drop, separate):
    def aggregate(part):
        mask = ((run > 0) if drop else (run >= 0)) & ((run % 2 == part) if separate else True)
        return np.stack([x[(y == i) & mask].mean(0).ravel() for i in items])

    a, b = aggregate(1), aggregate(0)
    score = []
    for test in np.array_split(np.random.default_rng(seed).permutation(len(items)), 4):
        tr = np.setdiff1d(np.arange(len(items)), test)
        h = a[tr] - a[tr].mean(0)
        q = b[test] - a[tr].mean(0)
        W = np.linalg.solve(h @ h.T + np.eye(len(tr)) * np.sum(h * h) / len(tr), h @ q.T).T
        W -= W.mean(1, keepdims=True)
        val = []
        for K in grams:
            S = W @ K[tr][:, test]
            i, j = np.triu_indices(len(test), 1)
            d = S[i, i] + S[j, j] - S[i, j] - S[j, i]
            val.append(np.mean((d > 1e-12) + 0.5 * (abs(d) <= 1e-12)))
        score.append(val)
    return np.mean(score, 0).reshape(2, 2).mean(1)


for separate, key in [(False, "main"), (True, "disjoint_run")]:
    raw = np.load(r / "results/controls_Ob32.npz")[key][:, 1:3, 0]
    i = s["O"]["subjects"].index(112)
    new = np.array([evaluate(drop, separate) for drop in (False, True)])
    np.testing.assert_allclose(raw[i], new[0], atol=1e-12, rtol=0)
    means = raw.mean(0) + (new - new[0]) / len(raw)
    out[key] = dict(
        individual=new.tolist(),
        cohort=means.tolist(),
        gap_pp=(100 * (means[:, 0] - means[:, 1])).tolist(),
    )
print(out)
(base / "checks/event_check.json").write_text(json.dumps(out, indent=1), encoding="utf8")
