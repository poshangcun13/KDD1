"""Fit equal-distance positive and reverse targets from the damped starting metrics."""

from signmatch import (
    Path,
    ca,
    cal,
    ci,
    conf,
    ctr,
    evalues,
    folds,
    gram,
    holm,
    kernel,
    load_eeg,
    measures,
    norm,
    np,
    off,
    read,
    res,
    residual,
    restore,
    save,
    signals,
    solve,
    spec,
    sys,
    test,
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
    c = conf[k]["audit"][0]["c"]
    b = sg * 2 * np.sqrt(c) * norm(D) / norm(J)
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

    if seed is not None:
        primary = np.load("cache/" + name(k, sg, None) + ".npy")
        rng = np.random.default_rng(seed)
        ms = [accept(perturb(m, L, rng, 0.25), h) for m, h in zip(primary, H)]
    else:
        start = L @ ms[0] @ L.T
        a = 0.0
        step = 0.25
        while a < 1.0:
            nxt = min(a + step, 1.0)
            try:
                ms[0] = accept(ms[0], start * (1 - nxt) + H[0] * nxt)
                a = nxt
                step = min(0.5, step * 2)
            except (ValueError, np.linalg.LinAlgError):
                step /= 2
                if step < 1 / 2048:
                    raise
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
    return k + ("_down" if sg == -1 else "_up") + ("_base" if seed is None else "_" + str(seed))


if __name__ == "__main__":
    for dr in [res, ca]:
        dr.mkdir(exist_ok=True)
    assert not Path("results/geometry.json").exists()
    a = {"protocol": sha("PROTOCOL.md"), "code": sha("fit.py"), "pairs": {}}
    print(a, flush=True)
    for seed in [None, 39827, 76183]:
        for k in "TO":
            for sg in [-1, 1]:
                label = name(k, sg, seed)
                try:
                    o = fitpair(k, sg, seed)
                except Exception as e:
                    import traceback

                    traceback.print_exc()
                    o = {"fail": str(e)}
                a["pairs"][label] = o
                save("progress", a)
    save("geometry", a)
