"""Expand appendix tables with per-condition values and verify the original summary cells."""

from pathlib import Path
import hashlib, csv, json, statistics
from collections import Counter
from functools import lru_cache
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

here = Path(__file__).resolve().parent
base = here.parent.parent
paper = base / "artifacts"
prev = paper


def read(f):
    return f.read_text(encoding="utf-8-sig")


def js(f):
    return json.loads(read(f))


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


a = base / "discovery"
s = base / "benchmarks"
e = base / "matched"
run = base / "decisions/run"
inputs = {}


def get(root, n):
    name = ("" if root == run else "results/") + n
    file = root / name
    h = sha(file)
    inputs[file.relative_to(base).as_posix()] = h
    return file


@lru_cache(None)
def csvrows(n):
    return list(csv.DictReader(read(get(run, n + ".csv")).splitlines()))


def match(n, **kw):
    hits = [row for row in csvrows(n) if all(row[k] == str(v) for k, v in kw.items())]
    assert hits, (n, kw)
    return hits


def one(n, **kw):
    (x,) = match(n, **kw)
    return x


def fmt(x, k=2):
    return str(
        Decimal(str(round(float(x), 11))).quantize(Decimal("1").scaleb(-k), rounding=ROUND_HALF_UP)
    )


def fs(t, k=2):
    return [fmt(x, k) for x in t]


def interval(t, k=2):
    return "[" + ", ".join(fs(t, k)) + "]"


def ci(x):
    x = np.asarray(x)
    ids = np.random.default_rng(67489).integers(len(x), size=(9999, len(x)))
    return np.quantile(x[ids].mean(axis=1), [0.025, 0.975], axis=0)


def old(n):
    return [
        [v.strip() for v in l.strip()[:-2].split("&")]
        for l in read(prev / "tables" / (n + ".tex")).splitlines()
        if l.strip()
    ]


def count(rows):
    return Counter(q for r in rows for q in r)


tab = {}


def save(name, rows):
    before = old(name)
    assert (
        len(rows) == len(before) * (3 if name == "prompts" else 1) and len(set(map(len, rows))) == 1
    )
    for idx, p in enumerate(before):
        if name == "prompts":
            segment = rows[idx * 3 : idx * 3 + 3]
            q = [segment[0][0], segment[0][5], segment[1][5]] + segment[2][7:10]
        else:
            q = rows[idx]
        p = [item for item in p if item != "--"]
        assert not Counter(p) - Counter(q), (name, p, q, Counter(p) - Counter(q))
    tab[name] = rows


def score(t):
    orig, p, m = t
    return fs([orig, p, m, p - m])


def pct(n, key, **kw):
    return "%.2f" % (100 * statistics.mean(float(v[key]) for v in match(n, **kw)))


def trip(n, key, **kw):
    return [pct(n, key, ds=k, **kw) for k in "TAO"]


# Fold-wise conditioning, participant averages and archived paired decompositions
rank = []
prompts = []
terms = []
net = []
sens = [[line[0]] for line in old("sensitivity")]
dec = js(get(a, "decomp.json"))
for k in "TAO":
    row = old("task_rank")["TAO".index(k)]
    vals = [float(one("r1_ranks", ds=k, fold=i)["ratio"]) for i in range(4)]
    assert fmt(min(vals), 6) == row[4]
    rank.append(row[:4] + fs(vals, 6) + row[5:])
    t = np.load(get(a, "confirm_" + k + ".npz"))
    u = t["tab"] * 100
    assert np.allclose(u[:, 0, [2, 4]], u[:, 1, [2, 4]])

    def raw(i, col):
        return np.column_stack([u[:, 0, i, col], u[:, 0, i + 1, col], u[:, 1, i + 1, col]])

    pair = (raw(2, 0) + raw(4, 0)) / 2
    top = (raw(2, 1) + raw(4, 1)) / 2
    for label, x, y in [
        ("Bare", raw(2, 0), raw(2, 1)),
        ("Prefix", raw(4, 0), raw(4, 1)),
        ("Mean", pair, top),
    ]:
        row = [k, label]
        for metric in [x, y]:
            row += score(metric.mean(0)) + [interval(ci(metric[:, 1] - metric[:, 2]))]
        prompts.append(row)
    ctrl = np.load(get(a, "controls_" + k + "b32.npz"))
    vit = np.load(get(a, "controls_" + k + "b16.npz"))
    mlp = np.load(get(a, "mlp_" + k + ".npy"))[:, :, :, 0] * 100
    assert mlp.shape == (3, len(pair), 6)
    byseed = (mlp[:, :, :3] + mlp[:, :, 3:]) / 2
    net.append([k] + sum([score(t.mean(0)) for t in byseed], []))
    assert np.allclose(ctrl["main"][:, :3, 0] * 100, pair)
    for i, method in enumerate(
        [
            "main",
            "b16",
            "lo",
            "hi",
            "rbf",
            "fold1",
            "fold2",
            "eszsl",
            "conse",
            "mlp",
            "disjoint_run",
            "same",
        ]
    ):
        v = (
            byseed.mean(0)
            if method == "mlp"
            else (vit["main"] if method == "b16" else ctrl[method])[:, :3, 0] * 100
        )
        sens[i] += score(v.mean(0))
    parts = np.array(dec[k]["by_subject"]) * 100
    assert np.allclose(parts.mean(0), np.array(dec[k]["means"]) * 100)
    assert np.allclose(parts[:, 0], t["ds"] * 100) and np.allclose(
        parts[:, 0], pair[:, 1] - pair[:, 2]
    )
    for i in (1, 3):
        assert np.allclose(parts[:, 0], parts[:, i] + parts[:, i + 1])
    terms.append(
        [k]
        + fs(pair.mean(0)[1:], 3)
        + [fmt(parts.mean(0)[0], 3), interval(ci(parts[:, 0]), 3)]
        + fs(parts.mean(0)[1:], 3)
    )
for name, rr in [
    ("task_rank", rank),
    ("prompts", prompts),
    ("terms", terms),
    ("net", net),
    ("sensitivity", sens),
]:
    save(name, rr)
# Paired block intervals for the same lexical subdivisions as the original analysis.
rows = []
for i, n in enumerate(["coco", "flickr"]):
    data = np.load(get(s, n + "_raw.npz"))["items"]
    obj = data[..., :12].reshape(10, 4, 96, 4, 3) * 100
    jac = data[..., 12]
    mask = np.zeros(jac.shape, dtype=bool)
    np.put_along_axis(mask, jac.argsort(2)[:, :, 48:], True, 2)
    assert (mask.sum(2) == 48).all()
    m = obj.mean((1, 2))
    metrics = [m[:, t, :] for t in range(4)] + [
        obj[cond].reshape(10, 4, 48, 4, 3).mean((1, 2))[:, 1] for cond in [~mask, mask]
    ]
    assert np.allclose((metrics[4] + metrics[5]) / 2, metrics[1])
    for ix, x in enumerate(metrics):
        g = x[:, 1] - x[:, 2]
        row = (
            old("captions")[6 * i + ix][:2]
            + score(x.mean(0))
            + [interval(ci(g)), fmt(g.min()), fmt(g.max()), str((g > 1e-10).sum()) + "/10"]
        )
        rows.append(row)
save("captions", rows)
# Matched fraction. Preserve all ten blocks and their pairing across fits.
rows = []
for n, line in zip(["coco", "flickr"], old("proportion")):
    b = js(get(s, "matched_" + n + ".json"))
    assert [q["id"] for q in b] == list(range(10))
    x = np.array([q["mean"] for q in b])[:, :, 1] * 100
    g = x[:, 0] - x[:, 1]
    h = x[:, 2] - x[:, 3]
    rows.append(
        [line[0]]
        + fs([x[:, 0].mean(), x[:, 1].mean(), g.mean()])
        + [interval(ci(g))]
        + fs([x[:, 2].mean(), x[:, 3].mean(), h.mean()])
        + [interval(ci(h)), fmt((g - h).mean()), interval(ci(g - h))]
    )
save("proportion", rows)
# Ten fits per fixed target. Report means as well as ranges.
rows = []
for line in old("variation"):
    k, target = line[:2]
    keys = {("p" if target == "Positive" else "m") + str(i) for i in range(10)}
    data = [v for v in js(get(s, "branches_" + k + ".json")) if v["tag"] in keys]
    assert {v["tag"] for v in data} == keys and len(data) == 10
    row = line[:5]
    for i, x in enumerate(
        [
            [v["image_agree"] * 100 for v in data],
            [np.mean(v["outside"], axis=0)[1] * 100 for v in data],
        ]
    ):
        row += [fmt(np.mean(x)), fmt(min(x)) + "--" + fmt(max(x))]
    rows.append(row)
save("variation", rows)
# Paired offsets and the two independent sets of starting points
offset = list(csv.reader(read(get(e, "contrasts.csv")).splitlines()))[1:]
rows = []
for k, direction, *_ in old("paired_offsets"):
    row = [k, direction]
    for seed in ["base", "39827", "76183"]:
        index = "_".join(["O" if k == "O" else "T", "down" if "-" in direction else "up", seed])
        (q,) = [x for x in offset if x[:2] == [index, k]]
        assert abs(float(q[2]) - float(q[3]) - float(q[4])) < 1e-9
        row += fs(q[2:5])
        if seed == "base":
            row.append(interval(q[5:7]))
    rows.append(row)
save("paired_offsets", rows)
rows = []
for i, (contrast, oldrow) in enumerate(
    zip(
        ["slope", "small", "intercept0", "intercept_plus", "abs_zero", "slope"],
        old("start_effects"),
    )
):
    row = [oldrow[0]]
    for k in "TAO":
        v = one(
            "r2_summary",
            ds=k,
            prompt="fresh" if i == 5 else "old",
            metric="pair",
            contrast=contrast,
        )
        row += [fmt(v["mean"]), interval([v["lo"], v["hi"]])]
    rows.append(row)
save("start_effects", rows)
rows = []
for k in "TAO":
    row = [k]
    for v, key in [
        (one("r2_summary", ds=k, prompt="old", metric="pair", contrast="excess"), "holm_primary"),
        (one("extra_summary", ds=k, contrast="excess"), "holm"),
    ]:
        p = float(v[key])
        if p < 0.0001:
            assert 4.365e-11 <= p < 4.375e-11
        row += [
            fmt(v["mean"]),
            interval([v["lo"], v["hi"]]),
            v["positive"] + "/" + v["n"],
            f"{p:.4f}" if p >= 0.0001 else r"$4.37\times10^{-11}$",
        ]
    rows.append(row)
save("start_inference", rows)

# Fresh probes, readout formats and path positions
blind = []
precision = []
path = []
for i, k in enumerate("TO"):
    p = js(get(s, "probes_" + k + ".json"))
    assert p["budget"][3] == 8
    items = p["items"]
    z = items["hidden"]["conditions"]["noise1e3"]
    row = old("blind")[i][:4]
    for query in ["pair", "mix", "single"]:
        t, f, auc, _ = z[query][3]
        row += fs([100 * t, 100 * f]) + [fmt(auc, 3)]
    blind.append(row)
    for j, mode in enumerate(["fp64", "fp32", "fp16", "noise1e5", "noise1e4", "noise1e3"]):
        z = items["7"]["conditions"][mode]
        row = old("precision")[i * 6 + j]
        precision.append(
            row[:6] + [fmt(z[query][3][2], 3) for query in ["mix", "single"]] + row[6:]
        )
    for j in range(8):
        z = items[str(j) if j else "identity"]["conditions"]["noise1e3"]
        row = old("probe_path")[i * 8 + j]
        assert row[-1] == fmt(z["pair"][3][2], 3)
        path.append(row + [fmt(z[query][3][2], 3) for query in ["mix", "single"]])
save("blind", blind)
save("precision", precision)
save("probe_path", path)
# Coverage, direct scores and interval tests
rows = []
for row, change in zip(old("direct_bound"), ["0.0", "1e-10", "1e-08", "1e-06", "0.0001", "0.01"]):
    t = [row[0]]
    for mode in ["repeat", "random", "independent"]:
        kw = dict(mode=mode, change=change)
        for dim in [16, 32, 64]:
            group = match("r3_direct", d=dim, **kw)
            assert len(group) == 3 and {int(v["seed"]) for v in group} == {331, 863, 1193}
            if mode == "repeat":
                assert all(float(v["coverage"]) == 0 for v in group)
            else:
                t.append(pct("r3_direct", "coverage", d=dim, **kw))
        t.append(pct("r3_direct", "coverage", **kw))
    rows.append(t)
save("direct_bound", rows)
rows = []
for row, (field, design, kind, budget) in zip(
    old("interval_control"),
    [
        ("coverage", "task", "observed", "cross"),
        ("cover_small", "task", "observed", "cross"),
        ("cover_large", "task", "observed", "cross"),
        ("coverage", "task", "error_only", "cross"),
        ("coverage", "uniform", "observed", "cross"),
        ("coverage", "repeat", "observed", "cross"),
        ("coverage", "uniform", "observed", "full"),
    ],
):
    t = [row[0]]
    for eps in ["0.0", "1e-05", "0.001"]:
        for k in ["T", "A", "O", "syn"]:
            kw = dict(ds=k, eps=eps, design=design, kind=kind, budget=budget)
            assert len(match("r3_cert", **kw)) == (36 if k == "syn" else 16)
            t.append(pct("r3_cert", field, **kw))
    rows.append(t)
save("interval_control", rows)
# Apply identical risk thresholds and weights to both comparison sets
rows = []
for row, method in zip(old("probe_risk"), ["random", "dense", "geometry", "task", "margin"]):
    t = [row[0]]
    for metric in ["miss", "fpr"]:
        for prefix in ["", "stress/"]:
            t += trip(
                prefix + "r4_detection",
                metric,
                scope="direct",
                method=method,
                budget=64,
                risk=0.1,
                noise=0.001,
                cal="no_change",
            )
    rows.append(t)
save("probe_risk", rows)
rows = []
for i, row in enumerate(old("sample_risk")):
    eps = ["0", "1e-05", "0.001"][i % 3]
    path = ("" if i < 3 else "stress/") + "r4_finite_summary"
    t = row[:2]
    for n in [32, 64]:
        for k in "TAO":
            rec = one(path, ds=k, rows=n, risk=0.1, eps=eps)
            assert int(rec["cutoff"]) == {32: 0, 64: 2}[n]
            assert int(rec["total"]) == (32 + 8 * n if k == "O" else 120 + 30 * n)
        for field in ["pass_fraction", "max_unsafe"]:
            t += trip(path, field, rows=n, risk=0.1, eps=eps)
    rows.append(t)
save("sample_risk", rows)
spacing = {
    "prompts": [3, 6],
    "captions": [6],
    "byblock": [10],
    "positions": [8, 16],
    "budget": [7],
    "precision": [6],
    "probe_path": [8],
}


def render_rows(name, lines):
    return "".join(
        (r"\addlinespace[2.5pt]" + "\n" if i in spacing.get(name, []) else "") + line + "\n"
        for i, line in enumerate(lines)
    )


for name in sorted(set(spacing) - set(tab)):
    p = prev / "tables" / (name + ".tex")
    (paper / "tables" / p.name).write_text(render_rows(name, read(p).splitlines()), encoding="utf8")
report = {}
for n, rows in tab.items():
    table = paper / "tables" / (n + ".tex")
    report[n] = {
        "rows": len(rows),
        "old_rows": len(old(n)),
        "old_columns": len(old(n)[0]),
        "columns": len(rows[0]),
        "additional_cells": sum(map(len, rows)) - sum(map(len, old(n))),
        "sha256": sha(table),
    }
    table.write_text(render_rows(n, [" & ".join(row) + r" \\" for row in rows]), encoding="utf8")
(here / "evidence.json").write_text(json.dumps(inputs, indent=2), encoding="utf8")
(here / "changed.json").write_text(json.dumps(report, indent=2), encoding="utf8")
print(
    "Sources hashed:",
    len(inputs),
    "tables expanded:",
    len(tab),
    "incremental cells:",
    sum(v["additional_cells"] for v in report.values()),
)
