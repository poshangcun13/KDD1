"""Repeat detection and finite-sample tests on additional feasible directions."""

from fixed_folds import (
    audit,
    b,
    csvout,
    data,
    dump,
    inputs,
    invisible,
    la,
    load,
    np,
    out,
    sha,
    sys,
    travel,
)
from design_probes import pick, measure
import probe_cases as rc, detection as r4


def geo(k):
    L, Y, Z, T, V, G, F, D, J, c, h = inputs(k)
    rng = np.random.default_rng(8719)
    logs = []
    blocks = list(b.folds(len(G)))
    for n in range(4):
        R = rng.normal(size=G.shape)
        R = (R + R.T) / 2
        np.fill_diagonal(R, 0)
        R -= invisible(R, blocks)
        R /= max(abs(la.eigvalsh(R, G)))
        for level in [0.25, 0.50, 0.75, 0.90]:
            H = G + level * R
            nm = f"stress_{k}_{n}_{level}.npy"
            row = dict(k=k, rep=n, amp=level, path=nm)
            try:
                if (out / nm).exists():
                    M = np.load(out / nm)
                else:
                    M, _ = travel(np.eye(512), L, H, T, V, steps=1)
                row.update(audit(M, L, H, T, V))
                if not (out / nm).exists():
                    np.save(out / nm, M)
                row.update(sha=sha(out / nm))
            except (np.linalg.LinAlgError, ValueError, AssertionError) as e:
                row["fail"] = str(e)
            logs.append(row)
            dump(f"stress_geo_{k}.json", logs)
            print(k, n, level, row.get("fail", "ok"), flush=True)


def run():
    # Same scoring code as main. Only test scenarios change; calibration set reused.
    alt = out / "stress"
    alt.mkdir(exist_ok=True)

    def changed(k, ds):
        for z in load(f"stress_geo_{k}.json"):
            if "fail" in z:
                continue
            assert sha(out / z["path"]) == z["sha"]
            yield "test", str(z["amp"]), z["rep"], np.eye(512), np.load(out / z["path"])

    def write(name, rows):
        csvout("stress/" + name, rows)

    rc.scenarios = changed
    rc.csvout = write
    rc.out = alt
    for ds in "TAO":
        rc.solve(ds)

    def combine(ds):
        a = data(f"r4_cases_{ds}.csv")
        mask = np.array([row["part"] == "cal" for row in a])
        h = data(f"stress/r4_cases_{ds}.csv")
        m = np.load(out / f"r4_probes_{ds}.npz")
        n = np.load(alt / f"r4_probes_{ds}.npz")
        return (
            [r for i, r in enumerate(a) if mask[i]] + h,
            np.concatenate([m["values"][mask], n["values"]]),
            m["methods"],
        )

    r4.cases = combine
    r4.csvout = write
    r4.data = lambda name: data("stress/" + name)
    r4.detection()
    r4.signed()


if __name__ == "__main__":
    if sys.argv[1] == "score":
        run()
    else:
        geo(sys.argv[1])
