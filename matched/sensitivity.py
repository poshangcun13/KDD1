"""Follow the fixed-mean paths to slope 0.02 and to zero."""

from signmatch import (
    Path,
    cal,
    ci,
    eigvalsh,
    evalues,
    gram,
    measures,
    norm,
    np,
    res,
    residual,
    restore,
    save,
    signals,
    solve,
    spec,
    sqrtM,
    unit,
    verify,
)
from branches import perturb
import hashlib

old = Path("../benchmarks/cache")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def targets(k, sg):
    L, Y, Z, T, V = cal(k)
    G, F, _ = spec(L)
    D = G - F
    J = np.ones_like(G) - np.eye(len(G))
    c = 0.02 if sg == -1 else 0.0
    b = 0.0
    H = [F + c * D + b * J, F - c * D]
    return L, T, V, H, c, b


def fitpair(k, sg, seed):
    L, T, V, H, c, b = targets(k, sg)
    ms = list(np.load(old / f"damped_{k}.npy"))
    Q = np.linalg.qr(L.T)[0]

    def proj(z):
        return z - Q @ ((Q.T @ z) @ Q) @ Q.T

    def accept(m, h):
        A, t = restore(m, L, h, T, V, 20)
        if max(abs(residual(A, T, V)[0])) > 2e-10:
            raise ValueError("norm correction")
        return A

    def tangent(M):
        val, g = measures(M, L)
        g = proj(g / val[:, None, None])
        B = np.vstack([T, V @ np.linalg.inv(M)])
        J = gram(B) ** 2 - gram(B @ Q) ** 2
        R = ((B @ g) * B).sum(-1)
        sol = solve(J, R.T, assume_a="pos")
        corr = B.T @ (sol.T[:, :, None] * B)
        return val, (g - proj(corr)).reshape(len(g), -1)

    def dist(ms):
        a, b = [measures(m, L)[0] for m in ms]
        return np.log(a / b)

    for j in [0, 1]:
        start = L @ ms[j] @ L.T
        for step in range(1, 9):
            ms[j] = accept(ms[j], start * (1 - step / 8) + H[j] * (step / 8))
    hist = []
    for i in range(45):
        u, g = tangent(ms[0])
        v, h = tangent(ms[1])
        y = np.log(u / v)
        err = max(abs(np.exp(y) - 1))
        hist.append(err)
        print(k, sg, seed, i, round(err, 7), flush=True)
        if err < 0.00015:
            break
        success = False
        for lam in [1e-5, 0.0002, 0.005]:
            s = solve(gram(g) + gram(h) + lam * np.eye(5), -y, assume_a="pos")
            steps = [(s @ x).reshape(ms[0].shape) for x in (g, -h)]
            for j in range(11):
                try:
                    trial = [accept(m + d * 0.5**j, z) for m, d, z in zip(ms, steps, H)]
                    if norm(dist(trial)) < norm(y):
                        ms = trial
                        success = True
                        break
                except (np.linalg.LinAlgError, ValueError):
                    pass
            if success:
                break
        if not success:
            break
    f = Path("cache") / (name(k, sg, seed) + ".npy")
    np.save(f, np.stack(ms))
    return dict(
        path=f.as_posix(),
        sha=sha(f),
        b=b,
        c=c,
        history=hist,
        audit=[verify(m, L, z, T, V) for m, z in zip(ms, H)],
    )


def name(k, sg, seed):
    return k + ("_small" if sg == -1 else "_flat") + ("_base" if seed is None else "_" + str(seed))
