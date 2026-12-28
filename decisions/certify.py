"""Propagate score uncertainty to candidate intervals and certify reference winners."""

from common import b, csvout, inputs, la, load, np, out, sys


def spectral():
    rows = []
    gen = np.random.default_rng(314159)
    for d in (16, 32, 64, 512):
        full = d * (d + 1) // 2
        U = np.eye(d)
        i, j = np.triu_indices(d, 1)
        if d < 512:
            targets = [d, 2 * d, full // 2, full]
        else:
            targets = [512, 1024, 1320]
        t, v = b.anchors()
        for n in targets:
            for mode in ["repeat", "random", "independent"] + (
                ["clip"] if d == 512 and n <= 1200 else []
            ):
                if mode == "random":
                    A = b.unit(gen.normal(size=(n, d)))
                elif mode == "repeat":
                    A = U[np.arange(n) % d]
                elif mode == "clip":
                    A = np.concatenate([t[: n // 2], v[: n - n // 2]])
                else:
                    A = np.vstack([U, (U[i[: n - d]] + U[j[: n - d]]) / np.sqrt(2)])
                vals = la.eigvalsh(b.gram(A) ** 2)
                keep = vals > vals[-1] * 1e-10
                rows.append(
                    dict(
                        d=d,
                        mode=mode,
                        n=n,
                        symmetric_dim=full,
                        rank=keep.sum(),
                        nullity=full - keep.sum(),
                        sigma_min=np.sqrt(vals[keep][0]),
                        sigma_max=np.sqrt(vals[-1]),
                    )
                )
    csvout("r3_spectrum.csv", rows)


def designs(p, rng):
    f = np.zeros(p, int)
    for num, (tr, te) in enumerate(b.folds(p)):
        f[te] = num
    i, j = np.triu_indices(p, 1)
    m = len(i)
    iscross = f[i] != f[j]
    mc = int(iscross.sum())
    order = rng.permutation(m)
    methods = {
        "repeat": np.repeat(order, 8)[:m],
        "uniform": order,
        "task": np.r_[order[iscross[order]], order[~iscross[order]]],
    }
    yield "none", "zero", np.zeros(m, int), mc
    for lab, n in [("quarter", mc // 4), ("threeq", mc * 3 // 4), ("cross", mc), ("full", m)]:
        for name, vec in methods.items():
            yield name, lab, np.bincount(vec[:n], minlength=m), mc


def interval(a, obs, eps):
    sign = np.sign(a)
    x = obs * sign
    qhi = x + eps + 1e-13
    qlo = x - eps - 1e-13
    lo = np.full_like(x, -1.0)
    hi = np.full_like(x, 1.0)
    idx = (abs(a) > 1e-12) & (qhi > 0)
    lo[idx] = 0.5 * (a[idx] / qhi[idx]) ** 2 - 1
    idx &= qlo > 0
    hi[idx] = 0.5 * (a[idx] / qlo[idx]) ** 2 - 1
    return np.clip(lo, -1, 1), np.clip(hi, -1, 1)


def margin_set(ws, G, K):
    out = []
    gaps = []
    for tr, te, w in ws:
        A = w @ G[np.ix_(tr, te)]
        B = w @ K[np.ix_(tr, te)]
        ix = np.argmax(A, -1)[..., None]
        gap = np.sort(A, -1)[..., -1] - np.sort(A, -1)[..., -2]
        changed = ix[..., 0] != B.argmax(-1)
        out.append((tr, te, w, ix, gap, changed))
        gaps.extend(gap.flatten())
    return out, np.median(gaps)


def certify(margins, mid, L, H):
    total = passed = bad = changed = small = large = ns = 0
    slack = []
    for tr, te, w, ix, gap, diff in margins:
        lo = L[np.ix_(tr, te)]
        hi = H[np.ix_(tr, te)]
        center = w @ ((lo + hi) * 0.5)
        radius = abs(w) @ ((hi - lo) * 0.5)
        minimum = np.take_along_axis(center - radius, ix, axis=-1)
        other = center + radius
        np.put_along_axis(other, ix, -np.inf, axis=-1)
        boundary = minimum[..., 0] - other.max(-1)
        ok = boundary > 1e-10
        total += ok.size
        passed += ok.sum()
        bad += (ok & diff).sum()
        changed += diff.sum()
        small += (ok & (gap <= mid)).sum()
        large += (ok & (gap > mid)).sum()
        ns += (gap <= mid).sum()
        slack.append(boundary.ravel())
    return dict(
        n=total,
        certified=passed,
        wrong=bad,
        coverage=passed / total,
        flip=changed / total,
        cover_small=small / ns if ns else None,
        cover_large=large / (total - ns) if total > ns else None,
        lower_med=np.median(np.concatenate(slack)),
    )


def cases(pilot):
    for d in [16] if pilot else [16, 32, 64]:
        for rep in range(1 if pilot else 3):
            rng = np.random.default_rng([39827, d, rep])
            X = b.unit(rng.normal(size=(d, d)))
            V = b.unit(rng.normal(size=(2 * d, d)))
            U = rng.normal(size=(d, d))
            A = U + U.T
            A /= max(abs(la.eigvalsh(A)))
            W = {"syn": b.readout(rng.normal(size=(3, d, 2 * d)))}
            for amp in (0.01, 0.1, 0.5, 0.9):
                yield "sim" + str(d), rep, "spd", amp, X, V, np.eye(d) + A * amp, W
    if pilot:
        return
    for k in "TO":
        L, Y, Z, T, V, G, *_ = inputs(k)
        W = b.signals(k)
        M = b.orig(k)[1]
        for amp in (0.01, 0.1, 0.5, 1.0):
            yield k, 0, "reverse", amp, L, V, np.eye(512) * (1 - amp) + amp * M, W
        for item in load(f"geo1_{k}.json"):
            name = item["tag"]
            pos = item["rep"]
            M = np.load(out / f"geo1_{k}/{pos}_{name}.npy")
            yield k, pos, name, item["frob"], L, V, M, W


def run(pilot):
    rows = []
    retr = []
    idxs = []
    for t, (key, rep, family, amp, L, V, M, W) in enumerate(cases(pilot)):
        p, d = L.shape
        rng = np.random.default_rng([8951, p, rep])
        budgets = list(designs(p, rng))
        G = b.gram(L)
        A = np.linalg.cholesky(M)
        X = b.unit(L @ A)
        V2 = b.unit(V @ np.linalg.inv(A).T)
        K = b.gram(X)
        S = L @ V.T
        C = X @ V2.T
        i, j = np.triu_indices(p, 1)
        a = C[i, 0] + C[j, 0]
        q = b.unit(X[i] + X[j]) @ V2[0]
        np.testing.assert_allclose(q, a / np.sqrt(2 + 2 * K[i, j]), atol=2e-12, rtol=0)
        nominal = a / np.sqrt(2 + 2 * G[i, j])
        jac = abs(nominal) / (2 + 2 * G[i, j])
        id0 = dict(vocab=key, rep=rep, family=family, amp=amp, d=d, p=p)
        retr.append(
            dict(
                **id0,
                max_score=abs(S - C).max(),
                single_rms=np.sqrt(np.mean((S - C) ** 2)),
                rank_changed=(S.argmax(1) != C.argmax(1)).mean(),
                col_changed=(S.argmax(0) != C.argmax(0)).mean(),
                rank_rho=1
                - 6
                * np.mean((S.argsort(1).argsort(1) - C.argsort(1).argsort(1)) ** 2)
                / (S.shape[1] ** 2 - 1),
                mixed_max=abs(q - nominal).max(),
                kernel_max=abs(K - G).max(),
            )
        )
        W0 = {ds: margin_set(ws, G, K) for ds, ws in W.items()}
        noise = rng.uniform(-1, 1, len(i))
        for eps in [0.0, 1e-5, 1e-3]:
            obs = q + eps * noise
            intervals = {
                "observed": interval(a, obs, eps),
                "error_only": interval(a, nominal, abs(obs - nominal) + eps),
            }
            for method, budget, cnt, mc in budgets:
                use = cnt > 0
                if eps > 0 and not use.any():
                    continue
                if eps == 0:
                    s = jac * np.sqrt(cnt)
                    nonzero = s[s > 1e-12]
                    idxs.append(
                        dict(
                            **id0,
                            design=method,
                            budget=budget,
                            calls=cnt.sum(),
                            cross=mc,
                            unique=use.sum(),
                            rank=len(nonzero),
                            sigma_min=nonzero.min(initial=1e99) if len(nonzero) else 0,
                            sigma_max=s.max(),
                        )
                    )
                for kind, (low, high) in intervals.items():
                    if kind == "error_only" and not use.any():
                        continue
                    A0 = np.full_like(G, -1.0)
                    B0 = np.ones_like(G)
                    A0[i[use], j[use]] = A0[j[use], i[use]] = low[use]
                    B0[i[use], j[use]] = B0[j[use], i[use]] = high[use]
                    assert (A0 <= K + 1e-10).all() and (B0 >= K - 1e-10).all()
                    for ds, (marg, mid) in W0.items():
                        result = certify(marg, mid, A0, B0)
                        assert result["wrong"] == 0
                        rows.append(
                            dict(
                                **id0,
                                ds=ds,
                                design=method,
                                budget=budget,
                                eps=eps,
                                kind=kind,
                                anchor_queries=cnt.sum(),
                                singles=p,
                                median_gap=mid,
                                **result,
                            )
                        )
        if t % 8 == 0:
            print("R3", t, key, len(rows), flush=True)
    prefix = "pilot3_" if pilot else "r3_"
    csvout(prefix + "cert.csv", rows)
    csvout(prefix + "retrieval.csv", retr)
    csvout(prefix + "jac.csv", idxs)
    print("total", len(rows), "wrong", sum(r["wrong"] for r in rows))


if __name__ == "__main__":
    pilot = "pilot" in sys.argv
    if not pilot:
        spectral()
    run(pilot)
