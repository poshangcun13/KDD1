"""Recompute cohort estimates and inference from participant-level predictions."""

from pathlib import Path
import os, json, csv, hashlib
import numpy as np
from scipy.stats import binomtest
from scipy.linalg import eigvalsh

base = Path(__file__).resolve().parents[1] / "artifacts"
os.chdir(base)
r = base.parent / "discovery"
d = r / "results"


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def j(n):
    return read(d / (n + ".json"))


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)


split = read(r / "split.json")["sets"]
seed = read(r.parent / "seeds.json")
out = dict(sets={}, seed=seed)
stats = j("confirm")
ctrl = j("controls")
qc = j("orha_qc")
assert [k for k, v in qc.items() if not v["ok"]] == ["106", "205"]
assert all((v["min_count"] >= 2) == v["ok"] for v in qc.values())
sens = {
    s["setting"]: [float(s[k]) for k in "TAO"]
    for s in csv.DictReader((d / "sensitivity_pp.csv").open())
}
out["sensitivity"] = sens
ps = {}
for ix, k in enumerate("TAO"):
    z = np.load(d / f"confirm_{k}.npz")
    t = z["tab"]
    sub = z["subjects"].tolist()
    a = stats[k]
    assert sub == [i for i in split[k]["hold"] if k != "O" or qc[str(i)]["ok"]] == a["subjects"]
    assert len(sub) == [8, 8, 37][ix]
    assert not set(sub) & set(split[k]["pilot"])
    assert not set(split[k]["hold_items"]) & set(split[k]["pilot_items"])
    assert t.shape == (len(sub), 2, 12, 3)
    values = np.stack(
        [t[:, 0, [2, 4]].mean(1), t[:, 0, [3, 5]].mean(1), t[:, 1, [3, 5]].mean(1)], 1
    )
    dif = values[:, 1, 0] - values[:, 2, 0]
    check(dif, z["ds"])
    check(dif, a["by_subject"])
    check(values.mean(0)[:, 0], [a[f] for f in ("raw", "plus", "minus")])
    check(t[:, 1, 0, 0] + t[:, 1, 1, 0], 1)
    check(t[:, :, 6], t[:, :, 7])
    rng = np.random.default_rng(seed["bootstrap"])
    ci = np.quantile(dif[rng.integers(len(sub), size=(9999, len(sub)))].mean(1), [0.025, 0.975])
    check(ci, a["ci"])
    pm = z["perm"]
    assert len(pm) == 2000
    check(pm[0], dif.mean())
    pp = (1 + np.sum(pm[1:] >= pm[0] - 1e-12)) / len(pm)
    sp = binomtest(sum(dif > 1e-12), sum(abs(dif) > 1e-12), 0.5).pvalue
    assert sp == a["sign_p"] and pp == a["perm_p"]
    ps[k] = max(sp, pp)
    for m in ["b32", "b16"]:
        c = np.load(d / ("controls_" + k + m + ".npz"))
        for label in c.files:
            v = c[label].mean(0)
            check(v, ctrl[k + m][label])
            if label != "category":
                check(100 * (v[1, 0] - v[2, 0]), sens[label if m == "b32" else "b16"][ix])
    arr = np.load(d / ("mlp_" + k + ".npy"))
    net = 100 * (arr[:, :, [1, 4], 0] - arr[:, :, [2, 5], 0]).mean((1, 2))
    check(net.mean(), sens["mlp"][ix])
    dc = j("decomp")[k]
    check(np.mean(dc["by_subject"], 0), dc["means"])
    u, v, w, h, i = dc["means"]
    check([u, v + w, h + i], dif.mean())
    assert j("reproduction")[k] == 0.0
    out["sets"][k] = dict(
        n=len(sub),
        p=len(split[k]["hold_items"]),
        mean=values.mean(0).tolist(),
        subject=values[:, :, 0].tolist(),
        effect=dif.mean(),
        ci=ci.tolist(),
        sign=sp,
        perm=pp,
        holm=a["holm"],
        smallest=dif.min(),
        largest=dif.max(),
        mlp=net.tolist(),
        placebo=ctrl[k + "b32"]["main"][3][0],
        x=t[:, 1, :2, 0].mean(0).tolist(),
        via=t[:, 1, 7, 0].mean(),
        decomp=dc["means"],
        yz=t[:, :, [3, 5], 0].mean(0).tolist(),
    )
level = 0.0
for i, k in enumerate(sorted(ps, key=ps.get)):
    level = max(level, (3 - i) * ps[k])
    assert min(1.0, level) == stats[k]["holm"]
out["category"] = ctrl["Ob32"]["category"]
out["fits"] = {}
for tag, probe in j("probe").items():
    k, m = tag[0], tag[1:]
    g = np.load(r / "cache" / (m + ".npz"))
    ids = split[k]["hold_items"]
    L = unit(g[k + "X"][ids].astype(float))
    V = unit(np.vstack([g[k + "V"][ids], g["CV"][:600]]).astype(float))
    T = np.vstack([L, unit(g["CX"][:600, 0].astype(float))])
    G = L @ L.T
    mu = G[np.triu_indices(len(G), 1)].mean()
    F = (1 - mu) * np.eye(len(G)) + mu
    b = j("boundary")[tag]
    fits = []
    for sign, direction in enumerate(["pos", "neg"]):
        m0 = b["models"][direction]
        a = m0["audit"]
        c = a["c"]
        cap = 1 / (eigvalsh(G, F)[-1] - 1)
        check(cap, a["cap"])
        H = F + (-1) ** sign * c * (G - F)
        A = np.linalg.cholesky(np.load(r / "cache" / (a["name"] + ".npz"))["M"])
        T1 = T @ A
        V1 = V @ np.linalg.inv(A).T
        assert np.linalg.matrix_rank(T) == np.linalg.matrix_rank(V) == 512
        errs = [
            np.max(np.abs(unit(T1) @ unit(V1).T - T @ V.T)),
            np.max(abs(unit(T1[: len(L)]) @ unit(T1[: len(L)]).T - H)),
            np.max(abs((np.vstack([T1, V1]) ** 2).sum(1) - 1)),
        ]
        assert max(errs) < 1e-8
        check(errs, [a["logit"], a["gram"], a["norm"]])
        ev = eigvalsh(H, G)
        low = np.sqrt(ev[-1] / ev[0])
        assert low <= a["cond"] + 1e-9
        pr = probe[["plus", "minus"][sign]]
        assert all(z[1] == 1 for z in pr["proc"])
        assert m0["new_text"]["top1"] == m0["new_img"]["top1"] == 1
        fits.append(
            dict(
                c=c,
                cap=cap,
                upper=b["bound"] * cap,
                lower=low,
                cond=a["cond"],
                cross=a["logit"],
                norm=a["norm"],
                gram=a["gram"],
                diagnostic=a["contraction_check"],
                outside=m0["novel_both"]["top1"],
                proc=pr["proc"],
                pairs=pr["exceed"],
                centroid=pr["meanerr"],
                det=pr["min_gram_det"],
            )
        )
        if tag == "Tb32" and sign:
            p = len(L)
            ij = np.triu_indices(p, 1)
            G1 = unit(T1[:p]) @ unit(T1[:p]).T
            out["scatter"] = [
                np.stack([x.ravel()[::37], y.ravel()[::37]]).tolist()
                for x, y in [(L @ V[:p].T, unit(T1[:p]) @ unit(V1[:p]).T), (G[ij], G1[ij])]
            ]
    out["fits"][tag] = fits
out["fp"] = j("implementation")
out["sts"] = j("sts")["natural"]
out["sts_n"] = j("sts")["n"]
out["sparse"] = j("prompts_pilot")["sts"]
out["prompts"] = {k: {i: v for i, v in j("prompts_pilot")[k].items() if i != "mask"} for k in "TO"}
out["coco"] = {}
for lab in ("visual", "language", "within"):
    a = np.array(j("coco")[lab])
    if lab != "within":
        out["coco"][lab + "1"] = a[0].tolist()
        a = a[1:]
    out["coco"][lab] = a.mean(0).tolist()
out["coco_fit"] = j("coco")["audit"]
cone = j("cone")
out["cone"] = [
    len(cone),
    min(a["sv"] for a in cone),
    max(a["it"] for a in cone),
    max(a["end"]["logit"] for a in cone),
]
out["sim"] = j("boundary")["sim"]
Path("checks/evidence.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
)
print("PASS", out["cone"])
for k, v in out["sets"].items():
    print(k, v["mlp"], v["yz"])
for k, v in out["coco"].items():
    print(k, np.round(np.array(v)[:, :2].T * 100, 3))
for k, v in out["fits"].items():
    print(
        k,
        [[round(a[l], 6) for l in ["c", "upper", "cond", "lower", "outside", "pairs"]] for a in v],
    )
