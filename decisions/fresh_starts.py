"""Vary the initial metric and evaluate the resulting fits with new text templates."""

from common import (
    audit,
    b,
    corrected,
    csvout,
    dump,
    inputs,
    la,
    load,
    np,
    out,
    sha,
    stats,
    sys,
    travel,
)


def geom(k, pilot=False):
    L, Y, Z, T, V, G, F, D, J, c, h = inputs(k)
    history = []
    for n, rng in enumerate(np.random.SeedSequence(314159).spawn(6)):
        if pilot and n:
            break
        R = np.random.default_rng(rng).normal(size=(512, 512))
        R += R.T.copy()
        X = np.eye(512) + 0.5 * R / max(abs(la.eigvalsh(R)))
        # The raw fit initializes zero. Both signed edits then start at zero.
        anchor = None
        for name, H in [("raw", G), ("zero", F), ("pos", F + c * D), ("neg", F - c * D)]:
            path = out / f"extra_{k}_{n}_{name}.npy"
            row = dict(k=k, n=n, name=name, path=path.name)
            try:
                if path.exists():
                    M = np.load(path)
                elif name == "raw":
                    M = corrected(X, L, H, T, V)
                else:
                    M, _ = travel(anchor, L, H, T, V, steps=4)
                row.update(audit(M, L, H, T, V))
                if name in ("zero", "raw"):
                    anchor = M
                if not path.exists():
                    np.save(path, M)
                row["sha"] = sha(path)
            except (np.linalg.LinAlgError, ValueError, AssertionError) as e:
                row["failure"] = str(e)
            history.append(row)
            dump("extra_geo_" + k + ".json", history)
            if "failure" in row:
                print("fail", row, flush=True)
                break
        print("restart", k, n, len(history), flush=True)


def score():
    from signmatch import measures

    rows = []
    geomrows = []
    ppl = []
    for k in "TO":
        L, Y, Z, T, V, G, *_ = inputs(k)
        W = b.signals(k)
        for n in range(6):
            geom = []
            for name in ["pos", "neg"]:
                M = np.load(out / f"geo2_{k}/{n}_{name}.npy")
                g = measures(M, L)[0]
                geom.append(np.r_[g, b.norm(b.kernel(M, L) - G)])
            geomrows.append(
                dict(
                    vocab=k,
                    start=n,
                    **dict(
                        zip(
                            ["kappa", "normF", "mean_angle", "max_angle", "sigma", "gram_distance"],
                            abs(geom[0] / geom[1] - 1),
                        )
                    ),
                )
            )
        success = {}
        hist = load("extra_geo_" + k + ".json")
        for x in hist:
            n = x["n"]
            tag = x["name"]
            if "failure" in x or tag == "raw":
                continue
            assert sha(out / x["path"]) == x["sha"]
            M = np.load(out / x["path"])
            ev = b.evalues(W, Y, Z, M)
            success[n, tag] = ev
            for ds, vs in ev.items():
                for sub, acc in zip(b.conf[ds]["subjects"], vs[:, 0]):
                    ppl.append(dict(ds=ds, subject=sub, start=n, name=tag, acc=acc))
        ids = [
            n
            for n in range(0, 6, 2)
            if all((a, m) in success for a in [n, n + 1] for m in ["zero", "pos", "neg"])
        ]
        if not ids:
            continue
        for ds in W:
            vals = {
                name: np.stack([success[n, name][ds][:, 0] for i in ids for n in (i, i + 1)]) * 100
                for name in ["zero", "pos", "neg"]
            }
            slope = vals["pos"] - vals["neg"]
            pp = lambda v: abs(v[::2] - v[1::2])
            placer = pp(vals["zero"])
            for key, x in [
                ("slope", slope),
                ("placebo", placer),
                ("excess", (slope[::2] + slope[1::2]) * 0.5 - placer),
                (
                    "endpoint_excess",
                    (slope[::2] + slope[1::2] - pp(vals["pos"]) - pp(vals["neg"])) * 0.5,
                ),
            ]:
                row = dict(
                    ds=ds,
                    contrast=key,
                    pairs=len(ids),
                    **stats(x.mean(0)),
                    start_min=x.mean(1).min(),
                    start_max=x.mean(1).max(),
                )
                rows.append(row)
    group = [r for r in rows if r["contrast"] == "excess"]
    for z, p in zip(group, b.holm([r["sign_p"] for r in group])):
        z["holm"] = p
    csvout("extra_people.csv", ppl)
    csvout("extra_summary.csv", rows)
    csvout("r2_geom_comparison.csv", geomrows)
    for z in group:
        print(z)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        geom(sys.argv[1], "pilot" in sys.argv)
