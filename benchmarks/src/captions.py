"""Evaluate the ten caption blocks, four alternative positions and lexical-overlap strata."""

from base import (
    ca,
    cal,
    ci,
    data,
    gram,
    kernel,
    np,
    orig,
    re,
    read,
    readout,
    res,
    save,
    scores,
    spearmanr,
    unit,
)
from solutions import solution


def clean(s):
    return set(re.findall("[a-z]+", s.lower()))


def overlap(a, b):
    a, b = clean(a), clean(b)
    return len(a & b) / max(1, len(a | b))


def tests(n):
    g = np.load(ca / f"{n}_b32.npz")
    b = np.load(ca / f"{n}_b16.npz")
    assert np.array_equal(g["h"][:960], b["h"])
    pref = unit(np.load(ca / f"prefix_{n}.npy").astype(float))
    texts = read(data / f"{n}.json")
    lev = []
    meta = []
    inst = []
    projections = []
    controls = []
    for i in range(10):
        tag = n + str(i)
        ix = slice(96 * i, 96 * (i + 1))
        edits, ad = solution(tag)
        c = ad[0]["c"]
        meta.append(dict(name=tag, c=c, overlap=i in [6, 9] and n == "coco", ratio=ad[0]["ratio"]))
        Y = unit(g["t"][ix].astype(float)).transpose(1, 0, 2)
        X = Y[0]
        L = unit(b["t"][ix, 0].astype(float))
        v = unit(b["v"][ix].astype(float))
        W = readout(L)
        I = readout(v)
        probs = []
        rows = []
        checks = []
        geom = []
        for j, (a, q, w) in enumerate(W):
            tr, atr = solution("sub" + tag + "_" + str(j))
            assert len(tr) == 2
            im = I[j][2]
            assert np.all(I[j][1] == q)
            hard = gram(v[q])
            np.fill_diagonal(hard, -np.inf)
            h = hard.argmax(1)
            # same group, independent points: one row per reference position, test item and condition
            jc = np.array(
                [
                    [overlap(texts[96 * i + k]["cap"][0], texts[96 * i + k]["cap"][z]) for k in q]
                    for z in range(1, 5)
                ]
            )
            aa = []
            for M in [np.eye(512)] + edits:
                aa1 = []
                for y in Y[1:]:
                    K = kernel(M, y)
                    ss = w @ K[a][:, q]
                    ii = im @ K[a][:, q]
                    direct = kernel(M, np.vstack([X[q], y[q]]))[: len(q), len(q) :]
                    a1 = np.stack(
                        [
                            np.diag(ss) > ss[np.arange(len(q)), h],
                            ss.argmax(1) == np.arange(len(q)),
                            ii.argmax(1) == np.arange(len(q)),
                            direct.argmax(1) == np.arange(len(q)),
                        ],
                        1,
                    )
                    aa1.append(a1.astype(float))
                aa.append(aa1)
            probs.append(
                np.concatenate([np.stack(aa, -1).reshape(4, len(q), -1), jc[..., None]], 2)
            )
            fold = []
            gf = []
            for lv, y, sol, span in [
                ("L0", [X], edits, X),
                ("L1", [pref[ix]], edits, X),
                ("L2", Y[1:], edits, X),
                ("L3", Y[1:], tr, X[a]),
                ("L4", Y[1:], orig("T"), cal("T")[0]),
            ]:
                Q = np.linalg.qr(span.T)[0]
                sg = []
                gs = []
                for u in y:
                    kk = [kernel(m, u) for m in [np.eye(512)] + sol]
                    ss = np.stack([w @ K[a][:, q] for K in kk])
                    sg.append(scores(ss))
                    gs.append(
                        np.column_stack(
                            [
                                ((u[q] @ Q) ** 2).sum(1),
                                np.abs(kk[1][q][:, a] - kk[2][q][:, a]).mean(1),
                                (ss[1].argmax(1) != ss[2].argmax(1)).astype(float),
                            ]
                        )
                    )
                fold.append(np.mean(sg, 0))
                gf.append(np.mean(gs, 0))
            rows.append(fold)
            geom.append(gf)
            checks.append(
                np.stack(
                    [
                        [scores(im @ kernel(M, y)[a][:, q]) for y in Y[1:]]
                        for M in [np.eye(512)] + edits
                    ]
                )
            )
        lev.append(np.mean(rows, 0))
        projections.append(np.concatenate(geom, axis=1))
        inst.append(np.concatenate(probs, axis=1))
        controls.append(np.mean(checks, axis=(0, 2)))
    lev = np.array(lev)
    inst = np.array(inst)
    projections = np.array(projections)
    np.savez_compressed(
        res / (n + "_raw.npz"), levels=lev, items=inst, projections=projections, image=controls
    )
    summary = {}
    for l in range(5):
        z = lev[:, l]
        gap = (z[:, 1, :2] - z[:, 2, :2]) * 100
        gp = projections[:, l]
        uv = gp.reshape(-1, 3)
        summary[f"L{l}"] = dict(
            mean=z.mean(0),
            delta=gap.mean(0),
            ci=ci(gap),
            blocks=gap,
            geo=uv.mean(0),
            corr=spearmanr(uv[:, 0], uv[:, 1]).statistic,
        )
    obj = inst[..., :12].reshape(10, 4, 96, 4, 3)
    jac = inst[..., 12]
    groups = np.zeros(jac.shape, dtype=bool)
    np.put_along_axis(groups, jac.argsort(2)[:, :, 48:], True, 2)
    m = obj.mean((1, 2))
    np.testing.assert_allclose(m[:, 1], lev[:, 2, :, 1])
    np.testing.assert_allclose(m[:, 2], np.array(controls)[:, :, 1])
    delta = (m[:, :, 1] - m[:, :, 2]) * 100
    idx = [i for i, v in enumerate(meta) if not v["overlap"]]
    summ = dict(
        meta=meta,
        levels=summary,
        metric_order=["hard", "text", "image", "direct"],
        accuracy=m.mean(0),
        delta=delta.mean(0),
        ci=ci(delta),
        nonoverlap=delta[idx].mean(0),
        image_pairs=np.mean(controls, 0),
        lex_low=obj[~groups].mean(0),
        lex_high=obj[groups].mean(0),
        overlap=jac.mean(),
    )
    save("caption_" + n, summ)
    print(n, summary["L2"]["mean"], summary["L2"]["ci"], summ["delta"])


if __name__ == "__main__":
    for n in ("coco", "flickr"):
        tests(n)
