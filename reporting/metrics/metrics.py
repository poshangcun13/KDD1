"""Tabulate fixed-fold effects, shared starts, certificate coverage and probe risk."""

import csv, json, hashlib, statistics, math
from pathlib import Path
from functools import lru_cache

here = Path(__file__).resolve().parent
paper = here.parent.parent / "artifacts"
run = here.parent.parent / "decisions" / "run"
used = {}


def load(p):
    b = (run / p).read_bytes()
    h = hashlib.sha256(b).hexdigest()
    used[p] = h
    return b.decode("utf-8-sig")


@lru_cache(None)
def table(p):
    return list(csv.DictReader(load(p + ".csv").splitlines()))


def sel(p, **kw):
    rows = [x for x in table(p) if all(x[k] == str(v) for k, v in kw.items())]
    assert rows, (p, kw)
    return rows


def col(p, key, **kw):
    return [float(x[key]) for x in sel(p, **kw)]


def val(p, key, **kw):
    return statistics.mean(col(p, key, **kw))


def fmt(n):
    return f"{n:.2f}"


def trip(p, key, scale=100, **kw):
    return [fmt(scale * val(p, key, ds=k, **kw)) for k in "TAO"]


def write(name, rows):
    (paper / "tables" / (name + ".tex")).write_text(
        "\n".join(" & ".join(row) + r" \\" for row in rows) + "\n", encoding="utf8"
    )


def report():
    (here / "evidence.json").write_text(json.dumps(used, indent=2), encoding="utf8")


write(
    "fixed_task",
    [
        [label] + trip("r1_scores", "flip", text="X", mode=mode, tag=kind)
        for label, mode, kind in [
            ("Null, original folds", "main", "null"),
            ("Orthogonal, original folds", "main", "visible"),
            ("Null, new folds", "fold2", "null"),
            ("Null, uncentered ridge", "uncentered", "null"),
        ]
    ],
)
write(
    "coverage",
    [
        [label] + trip("r3_cert", "coverage", budget="cross", design="task", kind="observed", eps=e)
        for label, e in [("$0$", "0.0"), ("$10^{-5}$", "1e-05"), ("$10^{-3}$", "0.001")]
    ],
)
report()

rank = []
public = []
paired = []
for k in "TAO":
    p = 32 if k == "O" else 120
    y = json.loads(load("local_" + ("O" if k == "O" else "T") + ".json"))
    z = sel("r1_ranks", ds=k)
    assert len(z) == 4 and all(
        int(q["rank"]) == int(q["rows"]) - 1 and q["pair_input_dim"] == q["pair_rank"] for q in z
    )
    assert y["schur_dim"] == y["schur_rank"]
    rank.append(
        [
            k,
            str(p),
            z[0]["rank"],
            z[0]["pair_rank"],
            f"{min(float(q['ratio']) for q in z):.6f}",
            str(y["same"]),
            str(y["add"]),
            str(y["obs"]),
        ]
    )
    assert max(col("r1_scores", "margin_max", ds=k, mode="main", text="X", tag="null")) < 1.62e-15
    meta = json.loads(load("adaptive_" + k + ".json"))
    n = int(val("r4_signed_" + k, "N", tag="adaptive", eps="0.0"))
    cnt = int(val("r4_signed_" + k, "errors", tag="adaptive", eps="0.0"))
    v = val("r4_cases_" + k, "direct", tag="adaptive")
    assert abs(cnt / n - v) < 1e-10 and len(meta["errors"]) == 5
    assert max(meta["errors"].values()) < 3.1e-14
    public.append([k, str(meta["rank"]), str(y["obs"]), f"{cnt}/{n:,}", fmt(100 * v)])
    t = sel("r2_summary", ds=k, metric="pair", prompt="old", contrast="excess")[0]
    z = float(t["holm_primary"])
    holm = f"{z:.4f}" if z > 0.0001 else r"$4.37\times10^{-11}$"
    assert abs(z - float(sel("extra_summary", ds=k, contrast="excess")[0]["holm"])) < 1e-16
    paired.append(
        [
            k,
            fmt(float(t["mean"])),
            f"[{float(t['lo']):.2f}, {float(t['hi']):.2f}]",
            t["positive"] + "/" + t["n"],
            holm,
            fmt(val("extra_summary", "mean", ds=k, contrast="excess")),
        ]
    )
write("task_rank", rank)
write("preserved", public)
write("start_inference", paired)
write(
    "start_effects",
    [
        [label] + trip("r2_summary", "mean", 1, prompt=p, metric="pair", contrast=c)
        for label, p, c in [
            (r"Slope $+c$ versus $-c$", "old", "slope"),
            (r"Slope $+.02$ versus $-.02$", "old", "small"),
            (r"Offset $+\delta$ versus $-\delta$ at slope zero", "old", "intercept0"),
            (r"Offset $+\delta$ versus $-\delta$ at slope $+c$", "old", "intercept_plus"),
            (r"Absolute difference at the same zero target", "old", "abs_zero"),
            (r"Slope $+c$ versus $-c$ on two new prompts", "fresh", "slope"),
        ]
    ],
)
write(
    "direct_bound",
    [
        [mode]
        + [
            fmt(100 * val("r3_direct", "coverage", mode=k, change=e))
            for k in ("repeat", "random", "independent")
        ]
        for mode, e in [
            ("$0$", "0.0"),
            ("$10^{-10}$", "1e-10"),
            ("$10^{-8}$", "1e-08"),
            ("$10^{-6}$", "1e-06"),
            ("$10^{-4}$", "0.0001"),
            ("$10^{-2}$", "0.01"),
        ]
    ],
)
assert not any(float(u["wrong"]) for k in ["r3_direct", "r3_cert"] for u in table(k))
write(
    "interval_control",
    [
        [title]
        + [
            fmt(
                100
                * val("r3_cert", field, ds=k, design=design, kind=kind, budget=budget, eps="1e-05")
            )
            for k in ["T", "A", "O", "syn"]
        ]
        for title, field, design, kind, budget in [
            ("Cross-fold pairs", "coverage", "task", "observed", "cross"),
            ("Smaller original margins", "cover_small", "task", "observed", "cross"),
            ("Larger original margins", "cover_large", "task", "observed", "cross"),
            ("Symmetric error bound", "coverage", "task", "error_only", "cross"),
            ("Uniform pairs", "coverage", "uniform", "observed", "cross"),
            ("Repeated pairs", "coverage", "repeat", "observed", "cross"),
            ("All pairs", "coverage", "uniform", "observed", "full"),
        ]
    ],
)


def rates(prefix, method, key="miss", cal="no_change", scope="direct", n=64):
    return trip(
        prefix + "r4_detection",
        key,
        scope=scope,
        method=method,
        budget=n,
        risk=0.1,
        noise=0.001,
        cal=cal,
    )


write(
    "probe_risk",
    [
        [title] + rates("", m) + rates("stress/", m) + rates("", m, "fpr")
        for title, m in [
            ("Random pairs", "random"),
            ("Dense mixtures", "dense"),
            ("Pair sensitivity", "geometry"),
            ("Readout weights", "task"),
            ("Small margins", "margin"),
        ]
    ],
)
write(
    "sample_risk",
    [
        [title, e]
        + sum(
            [
                trip(prefix + "r4_finite_summary", field, rows=32, risk=0.1, eps=eps)
                for field in ["pass_fraction", "max_unsafe"]
            ],
            [],
        )
        for title, prefix in [("Initial", ""), ("Additional", "stress/")]
        for e, eps in [("$0$", "0"), ("$10^{-5}$", "1e-05"), ("$10^{-3}$", "0.001")]
    ],
)
for k in "TO":
    assert max(x["worst"] for x in json.loads(load("geo1_" + k + ".json"))) < 5.28e-12
    assert max(x["worst"] for x in json.loads(load("geo2_" + k + ".json"))) < 9.84e-11
    assert len(json.loads(load("extra_geo_" + k + ".json"))) == 24
for k in "TAO":
    print(
        k,
        "primary and stress case counts",
        [
            (z["high"], z["n"])
            for i in ("", "stress/")
            for z in sel(i + "r4_finite_summary", ds=k, rows=32, risk=0.1, eps="0")
        ],
    )
    print(
        "heldout",
        min(
            col(
                "r4_detection",
                "miss",
                ds=k,
                scope="direct",
                budget=64,
                risk=0.1,
                noise=0.001,
                cal="heldout",
            )
        ),
    )
    print("signed alternate", fmt(100 * val("r4_cases_" + k, "alternate", tag="adaptive")))
for n in [8, 32, 64]:
    print("stress", n, rates("stress/", "task", n=n))
print(
    "external",
    *[
        fmt(val("r2_external_summary", "mean", vocab=k, contrast="slope", metric=metric))
        for metric in ["pair", "top1", "image_r1"]
        for k in "TO"
    ],
)
print(
    "abs.endpoints",
    trip("r2_summary", "mean", 1, prompt="old", metric="pair", contrast="excess_endpoints"),
)
print("largest distance", max(col("r2_geom_comparison", "gram_distance")))
print(json.loads(load("qa.json")))
report()
