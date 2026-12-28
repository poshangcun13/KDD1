"""Fit slopes and offsets from the same six starting metrics."""

from common import audit, b, corrected, dump, e5, inputs, np, out, sha, sys, time, travel
from branches import perturb


def run(k, pilot=False):
    L, Y, Z, T, V, G, F, D, J, c, h = inputs(k)
    targets = dict(
        zero=F,
        pos=F + c * D,
        neg=F - c * D,
        smallp=F + 0.02 * D,
        smallm=F - 0.02 * D,
        high=F + h * J,
        low=F - h * J,
        phigh=F + c * D + h * J,
        plow=F + c * D - h * J,
    )
    base = np.load(e5 / f"cache/{k}_flat_base.npy")
    dest = out / f"geo2_{k}"
    dest.mkdir(exist_ok=True)
    log = []
    for group, seed in enumerate([None, 39827, 76183]):
        rng = np.random.default_rng(seed) if seed else None
        for side, X in enumerate(base):
            n = 2 * group + side
            if pilot and n:
                continue
            t = time.time()
            try:
                M0 = corrected(perturb(X, L, rng, 0.35), L, F, T, V) if seed else X
            except (ValueError, np.linalg.LinAlgError) as e:
                log.append(dict(start=n, target="zero", fail=str(e)))
                dump(f"geo2_{k}.json", log)
                continue
            for name, H in targets.items():
                path = dest / f"{n}_{name}.npy"
                meta = dict(start=n, group=group, side=side, seed=seed, target=name)
                try:
                    if path.exists():
                        M = np.load(path)
                        steps = None
                    elif name == "zero":
                        M, steps = M0, 0
                    else:
                        M, steps = travel(M0, L, H, T, V)
                    meta.update(
                        **audit(M, L, H, T, V),
                        halvings=steps,
                        metric_distance=b.norm(M - M0),
                        gram_dist=b.norm(H - G),
                    )
                    if not path.exists():
                        np.save(path, M)
                    meta["sha"] = sha(path)
                except (np.linalg.LinAlgError, ValueError, AssertionError) as e:
                    meta["fail"] = str(e)
                    print(k, n, name, e, flush=True)
                log.append(meta)
                dump(f"geo2_{k}.json", log)
            print(
                "R2",
                k,
                n,
                round(time.time() - t, 2),
                len(log),
                sum("fail" in r for r in log),
                flush=True,
            )
    dump(f"geo2_{k}_done.json", dict(hash=sha(out / f"geo2_{k}.json"), pilot=pilot, count=len(log)))


if __name__ == "__main__":
    run(sys.argv[1], "pilot" in sys.argv)
