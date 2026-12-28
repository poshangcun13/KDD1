"""Shared decision experiments. Read benchmark features and write local outputs to run/."""

from pathlib import Path
import os, sys, hashlib, json, csv, time

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
out = here / "run"
out.mkdir(exist_ok=True, parents=True)
project = here.parent
supp = project / "benchmarks"
dis = project / "discovery"
e5 = project / "matched"
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path[:0] = list(map(str, [here, supp / "src", dis / "src"]))
os.chdir(supp)
import base as b
import numpy as np
import scipy.linalg as la
from scipy.stats import binomtest, rankdata


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(name, content):
    p = out / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(content, default=b.ser, allow_nan=False, ensure_ascii=False, indent=1),
        encoding="utf8",
    )
    tmp.replace(p)


def csvout(name, rows):
    rows = list(rows)
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def data(name):
    with (out / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((out / name).read_text(encoding="utf8"))


def inputs(k):
    L, Y, Z, T, V = b.cal(k)
    G, F, _ = b.spec(L)
    D = G - F
    J = np.ones_like(G) - np.eye(len(G))
    c = b.conf[k]["audit"][0]["c"]
    h = 2 * np.sqrt(c) * b.norm(D) / b.norm(J)
    return L, Y, Z, T, V, G, F, D, J, c, h


def weights(ds, seed=490, raw=False):
    a = b.load_eeg(ds)
    x = a[:, :, :, 7:15].reshape(len(a), a.shape[1], 136)
    W = []
    for j in np.array_split(np.random.default_rng(seed).permutation(x.shape[1]), 4):
        i = np.setdiff1d(np.arange(x.shape[1]), j)
        X = x[:, i]
        Y = x[:, j]
        if not raw:
            w = b.ridge(X, Y)
        else:
            lam = (X**2).sum((-1, -2), keepdims=True) / len(i)
            w = Y @ X.swapaxes(-1, -2) @ np.linalg.inv(b.gram(X) + lam * np.eye(len(i)))
        W.append((i, j, w))
    return W


def compare(ws, G, K):
    diffs = []
    pairs = []
    flips = []
    pairfl = []
    gaps = []
    for i, j, w in ws:
        A = w @ G[np.ix_(i, j)]
        B = w @ K[np.ix_(i, j)]
        diffs.append(np.ptp(B - A, axis=-1).max())
        p = b.margins(A)
        q = b.margins(B)
        pairs.append(abs(p - q).max())
        pairfl.append(np.mean(b.hit(p) != b.hit(q)))
        flips.append((A.argmax(-1) != B.argmax(-1)).mean(-1))
        gaps.append((b.hit(q) - b.hit(p)).mean(-1))
    return dict(
        score_max=max(diffs),
        margin_max=max(pairs),
        pairflip=np.mean(pairfl),
        flip=np.mean(flips),
        acc_diff_pp=np.mean(gaps) * 100,
    )


def corrected(M, L, H, T, V):
    M, it = b.restore(M, L, H, T, V, steps=18)
    if max(abs(b.residual(M, T, V)[0])) > 1e-9:
        raise ValueError("norm recovery")
    return M


def travel(M, L, H, T, V, steps=4):
    H0 = L @ M @ L.T
    u = 0.0
    step = 1 / steps
    retries = 0
    while u < 1:
        v = min(1, u + step)
        try:
            M = corrected(M, L, H0 * (1 - v) + H * v, T, V)
            u = v
            step = min(step * 2, 1 / steps)
        except (ValueError, np.linalg.LinAlgError):
            retries += 1
            step /= 2
            if step < 1 / 1024:
                raise
    return M, retries


def audit(M, L, H, T, V):
    check = b.verify(M, L, H, T, V)
    assert check["worst"] < 1e-8, check
    return check


def stats(x):
    x = np.asarray(x)
    v = x[abs(x) > 1e-10]
    lo, hi = b.ci(x)
    return dict(
        mean=x.mean(),
        lo=lo,
        hi=hi,
        n=len(x),
        positive=(x > 1e-10).sum(),
        ties=len(x) - len(v),
        sign_p=binomtest(int((v > 0).sum()), len(v)).pvalue if len(v) else 1.0,
    )
