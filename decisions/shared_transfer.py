"""Compare transfer on held-out phrasings and external COCO images across shared starts."""

from common import b, csvout, inputs, load, np, out, sha, stats


def score():
    ext = np.load(out / "external.npz")
    txt = b.unit(ext["texts"].astype(float))
    img = b.unit(ext["images"].astype(float))
    X = b.unit(ext["inputs"].astype(float))
    blocks = np.split(np.arange(384), 4)
    Wimg = [b.readout(X[u]) for u in blocks]
    people = []
    external = []
    by_start = []
    table = []
    ext_all = []
    for k in "TO":
        z = load(f"geo2_{k}_done.json")
        assert z["hash"] == sha(out / f"geo2_{k}.json") and z["count"] == 54
        L, Y, Z, T, V, G, F, D, J, c, h = inputs(k)
        F1, F2 = np.load(out / f"fresh_{k}.npy")
        Ws = b.signals(k)
        maps = {}
        scores = {ds: {} for ds in Ws}
        outside = {}
        for g in load(f"geo2_{k}.json"):
            n = g["start"]
            name = g["target"]
            assert "fail" not in g
            dest = out / f"geo2_{k}/{n}_{name}.npy"
            assert sha(dest) == g["sha"]
            M = np.load(dest)
            A = np.linalg.cholesky(M)
            K = b.gram(b.unit(np.stack([Y, Z, F1, F2, L]) @ A))
            for ds, ws in Ws.items():
                values = np.stack([b.test(ws, R) for R in K])
                scores[ds][n, name] = values
                for m, t in enumerate(["Y", "Z", "fresh1", "fresh2", "X"]):
                    for s, (pair, top, margin) in zip(b.conf[ds]["subjects"], values[m]):
                        people.append(
                            dict(
                                ds=ds,
                                subject=s,
                                start=n,
                                target=name,
                                prompt=t,
                                pair=pair,
                                top1=top,
                                margin=margin,
                            )
                        )
            # Independent encoder used for fixed hand-off from images, no EEG.
            feat = b.unit(txt @ A)
            vis = b.unit(img @ np.linalg.inv(A).T)
            allb = []
            for f, u in enumerate(blocks):
                ys = feat[u].transpose(1, 0, 2)
                ks = b.gram(ys)
                pair, top, margin = np.mean([b.test(Wimg[f], H) for H in ks], 0)
                cross = ys @ vis[u].T
                winners = cross.argmax(-1)
                recall = (winners == np.arange(len(u))).mean()
                allb.append([pair, top, recall])
                external.append(
                    dict(
                        vocab=k, start=n, target=name, block=f, pair=pair, top1=top, image_r1=recall
                    )
                )
            outside[n, name] = np.array(allb)
        for ds, values in scores.items():
            for attr, ix in [
                ("old", [0, 1]),
                ("fresh", [2, 3]),
                ("X", [4]),
                ("Y", [0]),
                ("Z", [1]),
                ("fresh1", [2]),
                ("fresh2", [3]),
            ]:
                for metric, axis in [("pair", 0), ("top1", 1)]:
                    if attr == "X" and metric == "top1":
                        continue
                    vs = {
                        name: np.stack(
                            [values[n, name][ix, :, axis].mean(0) * 100 for n in range(6)]
                        )
                        for name in (
                            "zero",
                            "pos",
                            "neg",
                            "smallp",
                            "smallm",
                            "high",
                            "low",
                            "phigh",
                            "plow",
                        )
                    }
                    d = dict(
                        slope=vs["pos"] - vs["neg"],
                        small=vs["smallp"] - vs["smallm"],
                        intercept0=vs["high"] - vs["low"],
                        intercept_plus=vs["phigh"] - vs["plow"],
                    )
                    for name in ("zero", "pos", "neg"):
                        pla = vs[name][::2] - vs[name][1::2]
                        d["same_" + name] = pla
                        d["abs_" + name] = abs(pla)
                    d["excess"] = d["slope"].reshape(3, 2, -1).mean(1) - d["abs_zero"]
                    d["excess_endpoints"] = (
                        d["slope"].reshape(3, 2, -1).mean(1) - (d["abs_pos"] + d["abs_neg"]) / 2
                    )
                    for lab, vals in d.items():
                        meta = dict(ds=ds, prompt=attr, metric=metric, contrast=lab)
                        table.append(
                            dict(
                                **meta,
                                **stats(vals.mean(0)),
                                min_start=vals.mean(1).min(),
                                max_start=vals.mean(1).max(),
                            )
                        )
                        for n, row in enumerate(vals):
                            by_start.append(
                                dict(
                                    **meta,
                                    unit="start" if len(vals) == 6 else "pair",
                                    index=n,
                                    mean=row.mean(),
                                )
                            )
        for lab, a, bb in [
            ("slope", "pos", "neg"),
            ("small", "smallp", "smallm"),
            ("intercept0", "high", "low"),
            ("intercept_plus", "phigh", "plow"),
            ("same_zero", "zero", "zero"),
        ]:
            dd = [
                outside[n, a] - outside[n + (a == bb), bb] for n in range(0, 6, 2 if a == bb else 1)
            ]
            diff = 100 * np.array(dd)
            for m, name in enumerate(["pair", "top1", "image_r1"]):
                x = diff[:, :, m]
                ext_all.append(
                    dict(
                        vocab=k,
                        contrast=lab,
                        metric=name,
                        mean=x.mean(),
                        min_block=x.mean(0).min(),
                        max_block=x.mean(0).max(),
                        min_start=x.mean(1).min(),
                        max_start=x.mean(1).max(),
                    )
                )
    family = [
        z
        for z in table
        if z["prompt"] == "old" and z["metric"] == "pair" and z["contrast"] == "excess"
    ]
    for row, p in zip(family, b.holm([u["sign_p"] for u in family])):
        row["holm_primary"] = p
    for row in table:
        if row["metric"] == "pair" and (
            (
                row["prompt"] == "old"
                and row["contrast"]
                in (
                    "slope",
                    "small",
                    "intercept0",
                    "intercept_plus",
                    "excess",
                    "abs_zero",
                    "excess_endpoints",
                )
            )
            or (row["prompt"] == "fresh" and row["contrast"] == "slope")
        ):
            print(
                row["ds"],
                row["prompt"],
                row["contrast"],
                *(round(row[u], 3) for u in ["mean", "lo", "hi", "min_start", "max_start"]),
                row.get("holm_primary", ""),
            )
    for name, rows in [
        ("people", people),
        ("external", external),
        ("external_summary", ext_all),
        ("start", by_start),
        ("summary", table),
    ]:
        csvout("r2_" + name + ".csv", rows)


if __name__ == "__main__":
    score()
