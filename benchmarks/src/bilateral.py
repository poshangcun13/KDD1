from signmatch import (
    ca,
    cal,
    conf,
    evalues,
    gram,
    keys,
    measures,
    norm,
    np,
    orig,
    residual,
    restore,
    save,
    signals,
    solve,
    spec,
    sys,
    verify,
)


def both(k):
    L, Y, Z, T, V = cal(k)
    pos, neg = orig(k)
    damp = "undamped" not in sys.argv
    ms = [np.load(ca / f"signmatch_{k}.npy") if damp else pos, neg]
    prefix = "damped_" if damp else "bilateral_"
    G, F, _ = spec(L)
    c = conf[k]["audit"][0]["c"]
    H = [F + c * (G - F), F - c * (G - F)]
    Q = np.linalg.qr(L.T)[0]

    def proj(z):
        return z - Q @ (Q.T @ z @ Q) @ Q.T

    def tangent(M):
        value, g = measures(M, L)
        g = proj(g / value[:, None, None])
        B = np.vstack([T, V @ np.linalg.inv(M)])
        J = gram(B) ** 2 - gram(B @ Q) ** 2
        R = ((B @ g) * B).sum(-1)
        coef = solve(J, R.T, assume_a="pos")
        corr = B.T @ (coef.T[:, :, None] * B)
        return value, (g - proj(corr)).reshape(len(g), -1)

    def dist(ms):
        a, b = [measures(m, L)[0] for m in ms]
        return np.log(a / b)

    hist = []
    for i in range(30):
        u, g = tangent(ms[0])
        v, h = tangent(ms[1])
        y = np.log(u / v)
        err = max(abs(np.exp(y) - 1))
        hist.append(dict(u=u, v=v, err=err))
        print(k, i, err, y, flush=True)
        if err < 0.01:
            break
        s = solve(gram(g) + gram(h) + (0.0002 if damp else 0.0) * np.eye(5), -y, assume_a="pos")
        a, b = [(s @ x).reshape(ms[0].shape) for x in (g, -h)]
        for j in range(12):
            try:
                trial = [
                    restore(m + D * 0.5**j, L, Tgt, T, V, 10)[0] for m, D, Tgt in zip(ms, (a, b), H)
                ]
                if any(max(abs(residual(m, T, V)[0])) > 1e-8 for m in trial):
                    continue
                if norm(dist(trial)) < norm(y):
                    ms = trial
                    break
            except (np.linalg.LinAlgError, ValueError):
                pass
        else:
            break
    checks = [verify(m, L, h, T, V) for m, h in zip(ms, H)]
    passed = max(abs(np.exp(dist(ms)) - 1)) <= 0.05 and max(mm["worst"] for mm in checks) <= 1e-8
    vals = [evalues(signals(k), Y, Z, m) for m in ms]
    save(
        prefix + k,
        dict(
            hist=hist,
            fields=keys,
            values=[measures(m, L)[0] for m in ms],
            passed=passed,
            checks=checks,
            results=vals,
        ),
    )
    np.save(ca / (prefix + k + ".npy"), np.stack(ms))


if __name__ == "__main__":
    both(sys.argv[1])
