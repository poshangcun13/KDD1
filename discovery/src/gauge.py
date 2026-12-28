"""Construct the positive and reverse targets and verify the resulting gallery scores."""

from edit import (
    Path,
    build,
    check,
    ctr,
    eeg,
    enc,
    fix,
    json,
    metrics,
    np,
    residual,
    ridge,
    solve,
    sp,
    sys,
    unit,
)
from scipy.linalg import eigvalsh
from transfer import foldset, table


def target(L, ratio, kind):
    K = L @ L.T
    m = (K.sum() - np.trace(K)) / (len(K) * (len(K) - 1))
    F = m + (1 - m) * np.eye(len(L))
    cap = 1 / (eigvalsh(K, F)[-1] - 1)
    c = ratio * cap
    if kind == "plus":
        G = F + c * (K - F)
    else:
        G = F - c * (K - F)
    if kind == "placebo":
        h = np.random.default_rng(76183).permutation(len(L))
        G = G[h][:, h]
    return G, float(c), float(cap)


def make(k, m, stage, ratio=0.45, kind="minus", n=600):
    L, T, V = build(k, m, stage, n)
    return solve_model(L, T, V, k, m, stage, ratio, kind, n)


def solve_model(L, T, V, k, m, stage, ratio, kind, n):
    G, c, cap = target(L, ratio, kind)
    name = f"{stage}_{k}_{m}_{ratio}_{kind}_{n}"
    f = Path("cache/" + name + ".npz")
    if f.exists():
        q = np.load(f)
        return q["M"], json.loads(str(q["audit"]))
    M = fix(L, G, T, V, steps=15, verbose=False)
    audit = check(M, L, T, V, G)
    # bound on right-inverse norm for correction restricted to ker(H -> L H L^T)
    Q = np.linalg.qr(L.T)[0]
    B = np.vstack([T, V @ np.linalg.inv(M)])
    P = B @ Q
    J = (B @ B.T) ** 2 - (P @ P.T) ** 2
    sigma = np.sqrt(eigvalsh(J, subset_by_index=[0, 0])[0])
    rho = eigvalsh(M, subset_by_index=[0, 0])[0]
    eps = np.linalg.norm(residual(M, T, V)[0])
    att = 4 * eps / sigma / rho + 32 * np.sqrt(len(V)) * eps / sigma**2 / rho**3
    audit.update(
        name=name,
        cap=cap,
        c=c,
        sigma=float(sigma),
        rho=float(rho),
        err2=float(eps),
        contraction_check=float(att),
    )
    print(name, audit, flush=True)
    if max(audit["logit"], audit["norm"], audit["gram"]) > 1e-8:
        raise ValueError("no feasible witness")
    np.savez(f, M=M, audit=json.dumps(audit))
    return M, audit


if __name__ == "__main__":
    out = {}
    for k in "TO":
        L, T, V = build(k)
        for ratio, kind in [(0.45, "minus"), (0.45, "plus"), (0.45, "placebo"), (0.8, "minus")]:
            try:
                M, a = make(k, "b32", "pilot", ratio, kind)
                out[a["name"]] = a
            except (ValueError, np.linalg.LinAlgError) as e:
                print("failed", k, ratio, kind, e)
    Path("results/calibration.json").write_text(json.dumps(out, indent=1))
