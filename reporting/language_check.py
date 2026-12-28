"""Recompute language metrics using the primal ridge solution and symmetric metric factors."""

from pathlib import Path
import numpy as np, json, hashlib, csv, gzip
from scipy.stats import spearmanr

base = Path(__file__).resolve().parents[1] / "artifacts"
root = base.parent / "discovery"
cache = root / "cache"
read = lambda n: json.loads((root / "results" / (n + ".json")).read_text())


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def metric(name):
    H = np.load(cache / (name + ".npz"))["M"]
    lam, Q = np.linalg.eigh(H)
    assert lam.min() > 0
    return Q * np.sqrt(lam)


def score(U, Y):
    d = U @ Y.T
    a, b = np.triu_indices(len(d), k=1)
    m = np.sum((U[a] - U[b]) * (Y[a] - Y[b]), axis=1)
    return np.array(
        [
            (np.sum(m > 1e-12) + 0.5 * np.sum(abs(m) <= 1e-12)) / len(m),
            np.mean(d.argmax(1) == np.arange(len(d))),
            m.mean(),
        ]
    )


b32, b16 = [np.load(cache / (k + ".npz")) for k in ["b32", "b16"]]
assert np.array_equal(b32["ids"], b16["ids"])
c = read("coco")
F = [np.eye(512)] + [metric(v["name"]) for v in c["audit"]]
ix = slice(800, 896)
Y = np.stack([unit(b32["CX"][ix].astype(float) @ a) for a in F])
folds = np.random.default_rng(490).permutation(96).reshape(4, 24)
report = {
    "configuration": "Primal multi-output ridge, eigenvalue factors and assignment by difference vectors",
    "seed": 490,
}
for key, X in [("visual", b16["CV"][ix]), ("language", b16["CX"][ix, 0])]:
    x = X.astype(float)
    summ = []
    for test in folds:
        tr = np.setdiff1d(np.arange(96), test)
        Z = x[tr] - x[tr].mean(0)
        scale = np.sum(Z**2) / len(tr)
        R = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]) * scale, Z.T)
        rows = []
        for u in Y:
            U = u[tr].reshape(len(tr), -1)
            vec = ((x[test] - x[tr].mean(0)) @ (R @ (U - U.mean(0)))).reshape(len(test), 5, -1)
            rows.append([score(vec[:, i], u[test, i]) for i in range(5)])
        summ.append(rows)
    result = np.mean(summ, 0).transpose(1, 0, 2)
    report[key] = float(np.abs(result - c[key]).max())
within = np.array([[score(y[:, i], y[:, 0]) for y in Y] for i in range(1, 5)])
report["within"] = float(abs(within - c["within"]).max())
from inventory import D

file = D / "CrossModalAudit/stsbenchmark.tsv.gz"
assert (
    hashlib.sha256(file.read_bytes()).hexdigest()
    == "aa3ae9b0060fdab8a7239df4bed7668086b4181e7cf6e921d086a70f9e42c17e"
)
with gzip.open(file, "rt", encoding="utf-8") as f:
    rows = [
        x for x in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if x["split"] == "test"
    ]
gold = np.array([float(x["score"]) for x in rows])
sts = read("sts")
sel = sts["selected"]
assert (
    len(rows) == 1379
    and len({rows[i][j].strip().lower() for i in sel for j in ["sentence1", "sentence2"]}) == 96
)
pairs = np.load(cache / "sts_emb.npy")


def rho(F, ix):
    z = unit(pairs[ix] @ F)
    return spearmanr(np.einsum("ij,ij->i", z[:, 0], z[:, 1]), gold[ix]).statistic


for k in "TO":
    q = np.array(
        [
            rho(M, slice(None))
            for M in [np.eye(512)] + [metric(a["name"]) for a in read("confirm")[k]["audit"]]
        ]
    )
    report["sts_" + k] = float(abs(q - sts["natural"][k]).max())
for a in read("prompts_pilot")["sts"]:
    M = metric(a["name"])
    report[a["name"]] = float(
        max(abs(rho(M, sel) - a["selected"]), abs(rho(M, slice(None)) - a["all"]))
    )
print(report)
assert max(list(report.values())[2:]) < 1e-10
(base / "checks/language_check.json").write_text(json.dumps(report, indent=1), encoding="utf8")
