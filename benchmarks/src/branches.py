"""Generate multiple feasible metrics for each target and randomized controls."""

from base import (
    ca,
    cal,
    conf,
    eigvalsh,
    evalues,
    fit,
    gram,
    kernel,
    norm,
    np,
    orig,
    r,
    readout,
    save,
    signals,
    spec,
    sqrtM,
    sys,
    test,
    unit,
    verify,
)


def measures(M, L, T, V, ws, Y, Z):
    S = sqrtM(M)
    Inv = np.linalg.inv(S)
    ang = np.degrees(np.arccos(np.clip((unit(L @ S) * L).sum(1), -1, 1)))
    distances = np.array(
        [
            np.linalg.cond(S),
            norm(M - np.eye(len(M))),
            ang.mean(),
            ang.max(),
            np.linalg.eigvalsh(S)[-1],
            norm(kernel(M, L) - gram(L)),
        ]
    )
    e = evalues(ws, Y, Z, M)
    return dict(
        dist=distances,
        individual=e,
        mean={k: v.mean(0) for k, v in e.items()},
        image_agree=(unit(C @ S) @ unit(I @ Inv).T).argmax(1) == top,
        outside=extra(M),
    )


def extra(M):
    return [test(extw, kernel(M, X)) for X in ext]


def perturb(M, L, rng, amp):
    S = sqrtM(M)
    U = np.linalg.qr(S @ L.T)[0]
    H = rng.normal(size=M.shape)
    H = H + H.T
    R = H - U @ (U.T @ H @ U) @ U.T
    return M + amp * S @ (R / max(abs(eigvalsh(R)))) @ S


def run(k):
    L, Y, Z, T, V = cal(k)
    ws = signals(k)
    G, F, cap = spec(L)
    ms = orig(k)
    c = conf[k]["audit"][0]["c"]
    rng = np.random.default_rng(39827)
    pg = np.random.default_rng(76183)
    rows = []

    def add(tag, H, start=None, ref=None):
        lab = f"br{k}_{tag}"
        try:
            if ref is None:
                M, check = fit(lab, L, H, T, V, start, steps=24)
            else:
                M = ref
                check = verify(M, L, H, T, V)
            out = measures(M, L, T, V, ws, Y, Z)
            out["image_agree"] = out["image_agree"].mean()
            meta = dict(tag=tag, audit=check, **out)
            print(
                k,
                tag,
                round(check["worst"], 11),
                np.round(out["dist"], 2),
                [round(100 * a[0], 3) for a in out["mean"].values()],
                flush=True,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            meta = dict(tag=tag, fail=str(exc))
            print(k, tag, str(exc), flush=True)
        rows.append(meta)
        save("branches_" + k, rows)

    for i, sign in enumerate(["p", "m"]):
        add(sign, F + (-1) ** i * c * (G - F), ref=ms[i])
    for j in range(10):
        for i, sign in enumerate(["p", "m"]):
            X = ms[i]
            amp = [0.25, 0.50, 0.75, 0.90, 0.95][j % 5]
            add(sign + str(j), F + (-1) ** i * c * (G - F), perturb(X, L, rng, amp))
    for j in range(10):
        pr = pg.permutation(len(G))
        B = (G - F)[pr][:, pr]
        add("shuffle" + str(j), F - c * B)
        dot = ((G - F) * B).sum() / norm(G - F) ** 2
        t = dot + np.sqrt(dot * dot + (1 + c) ** 2 - 1)
        add("equal" + str(j), F + t * B)
    if all("fail" in z for z in rows if z["tag"].startswith("equal")):
        print("No equal solution")


if __name__ == "__main__":
    g = np.load(r / "cache/b32.npz")
    C = unit(g["CX"][600:, 0].astype(float))
    I = unit(g["CV"][600:].astype(float))
    top = (C @ I.T).argmax(1)
    ext = unit(np.load(ca / "flickr_b32.npz")["t"][:96, 1:].astype(float)).transpose(1, 0, 2)
    extw = readout(np.load(ca / "flickr_b16.npz")["t"][:96, 0].astype(float))
    run(sys.argv[1])
