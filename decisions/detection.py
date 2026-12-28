"""Compute detection errors under Gaussian noise and finite-sample acceptance probabilities."""

from common import csvout, data, np, out
from scipy.special import ndtr, ndtri
from scipy.stats import hypergeom
from functools import lru_cache


def accept(delta, t, sigma):
    if not sigma:
        return (np.max(abs(delta), -1) <= t).astype(float)
    return np.prod(ndtr((t - delta) / sigma) - ndtr((-t - delta) / sigma), -1)


def threshold(cases, sigma):
    if sigma == 0:
        return np.quantile(np.max(abs(cases), -1), 0.95, method="higher") + 1e-10
    lo, hi = 0.0, abs(cases).max() + 10 * sigma
    for i in range(42):
        mid = (lo + hi) * 0.5
        if accept(cases, mid, sigma).mean() < 0.95:
            lo = mid
        else:
            hi = mid
    return hi


def summarize(p, y):
    # Equal weight for each transformation. Random designs averaged within it.
    a = p.mean(axis=1)
    m = a.mean()
    return dict(
        n=len(y),
        high=int(y.sum()),
        fpr=(1 - a[~y]).mean() if (~y).any() else None,
        miss=a[y].mean() if y.any() else None,
        pass_fraction=m,
        unsafe_given_pass=(a * y).mean() / m if m > 1e-15 else None,
        unsafe_pass=(a * y).mean(),
    )


def cases(ds):
    a = data(f"r4_cases_{ds}.csv")
    m = np.load(out / f"r4_probes_{ds}.npz")
    return a, m["values"], m["methods"]


def detection():
    rows = []
    spec = []
    stability = []
    tasks = {ds: cases(ds) for ds in "TAO"}
    D = {}
    for ds in "TAO":
        source = "O" if ds in "TA" else "T"
        rt, vt, methods = tasks[ds]
        rc, vc, _ = tasks[source]
        for scope in ["direct", "alternate"]:
            test = np.array([u["part"] == "test" and bool(u[scope]) for u in rt])
            tags = np.array([u["tag"] for u in rt])[test]
            for r in [0.1, 0.05, 0.2]:
                risky = np.array(
                    [float(u[scope]) > r for u in rt if u["part"] == "test" and u[scope]]
                )
                cal = np.array(
                    [u["part"] == "cal" and bool(u[scope]) and float(u[scope]) <= r for u in rc]
                )
                assert cal.any()
                for m, method in enumerate(methods):
                    for n in [8, 32, 64]:
                        h = vt[test, :, m, :n]
                        for s in [0.0, 0.0001, 0.001] if r == 0.1 else [0.001]:
                            crit = dict(
                                no_change=ndtri((1 + 0.95 ** (1 / n)) / 2) * s if s else 1e-10,
                                heldout=threshold(vc[cal, :, m, :n], s),
                            )
                            # Test ROC operating point is diagnostic only; no deployment use.
                            if (~risky).any():
                                crit["testROC"] = threshold(h[~risky], s)
                            for mode, t in crit.items():
                                meta = dict(
                                    ds=ds,
                                    source=source,
                                    scope=scope,
                                    risk=r,
                                    budget=n,
                                    total=n + (32 if ds == "O" else 120),
                                    method=method,
                                    noise=s,
                                    cal=mode,
                                    threshold=t,
                                    low_cal=int(cal.sum()) if mode == "heldout" else "",
                                )
                                prob = accept(h, t, s)
                                rows.append(dict(**meta, **summarize(prob, risky)))
                                if r == 0.1 and s == 0.001 and mode != "testROC":
                                    for seed in range(3):
                                        stability.append(
                                            dict(
                                                **meta,
                                                seed=[8951, 39827, 76183][seed],
                                                **summarize(prob[:, [seed]], risky),
                                            )
                                        )
                                    for tag in sorted(set(tags)):
                                        mask = tags == tag
                                        spec.append(
                                            dict(
                                                **meta,
                                                tag=tag,
                                                **summarize(prob[mask], risky[mask]),
                                                fixed_pass=prob[mask, 0].mean(),
                                            )
                                        )
    csvout("r4_detection.csv", rows)
    csvout("r4_families.csv", spec)
    csvout("r4_seeds.csv", stability)


@lru_cache(None)
def critical(N, n, r):
    first = int(np.floor(N * r)) + 1
    cdf = hypergeom.cdf(np.arange(n + 1), N, first, n)
    ok = np.flatnonzero(cdf <= 0.05)
    return int(ok[-1]) if len(ok) else -1


def signed():
    out1 = []
    a = []
    for ds in "TAO":
        for u in data("r4_signed_" + ds + ".csv"):
            N = int(u["N"])
            truth = int(u["errors"])
            possible = int(u["possible"])
            for n in [8, 16, 32, 64, 128]:
                for risk in [0.1, 0.05, 0.2]:
                    c = critical(N, n, risk)
                    rate = float(hypergeom.cdf(c, N, possible, n)) if c >= 0 else 0.0
                    danger = truth / N > risk
                    assert not danger or rate <= 0.0500001
                    out1.append(
                        dict(
                            **u,
                            rows=n,
                            risk=risk,
                            high=danger,
                            cutoff=c,
                            calls=int(u["p"]) + int(u["candidates"]) * n,
                            pass_prob=rate,
                        )
                    )
    csvout("r4_finite.csv", out1)
    for ds in "TAO":
        for eps in [0, 1e-5, 1e-3]:
            for r in [0.1, 0.05, 0.2]:
                for n in [8, 16, 32, 64, 128]:
                    x = [
                        w
                        for w in out1
                        if w["ds"] == ds
                        and w["rows"] == n
                        and w["risk"] == r
                        and float(w["eps"]) == eps
                    ]
                    v = x[0]
                    risk = np.array([w["high"] for w in x])
                    rate = np.array([w["pass_prob"] for w in x])
                    a.append(
                        dict(
                            ds=ds,
                            eps=eps,
                            risk=r,
                            rows=n,
                            cutoff=v["cutoff"],
                            total=v["calls"],
                            max_unsafe=rate[risk].max() if risk.any() else None,
                            **summarize(rate[:, None], risk),
                        )
                    )
    csvout("r4_finite_summary.csv", a)


if __name__ == "__main__":
    detection()
    signed()
