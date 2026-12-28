"""Render the two predetermined offsets of the matched projection comparison."""

from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import json, hashlib
import numpy as np
from scipy.stats import binomtest

here = Path(__file__).resolve().parent
q = here.parent / "matched"
out = here.parent / "artifacts" / "tables"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get(n):
    p = q / "results" / n
    return read(p)


def fmt(x, k=2):
    return str(
        Decimal(str(round(float(x), 11))).quantize(Decimal("1").scaleb(-k), rounding=ROUND_HALF_UP)
    )


def interval(x):
    return "[" + ", ".join(map(fmt, x)) + "]"


def lines(key, rs):
    (out / (key + ".tex")).write_text(
        "".join(" & ".join(x) + r" \\" + "\n" for x in rs), encoding="utf8"
    )


def eq(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)


def contrast(v):
    x = np.array(v["items"])
    d = x[:, 0] - x[:, 1]
    eq(x.mean(0), v["acc"])
    eq(d.mean(), v["gap"])
    assert v["positive"] == (d > 1e-12).sum()
    boot = np.random.default_rng(67489).integers(0, len(x), size=(9999, len(x)))
    eq(np.quantile(d[boot].mean(1), [0.025, 0.975]), v["ci"])
    return x


if __name__ == "__main__":
    a = get("audit.json")
    g = get("geometry.json")
    v = get("evaluation.json")
    verify = get("validation.json")
    assert v["geom"] == sha(q / "results/geometry.json") and v["audit"] == sha(
        q / "results/audit.json"
    )
    assert g["protocol"] == sha(q / "PROTOCOL.md")
    dirs = [("down", r"$-1$"), ("up", r"$+1$")]
    seeds = ["base", "39827", "76183"]
    take = {f"{k}_{u}_{seed}" for k in "TO" for u, _ in dirs for seed in seeds}
    assert take == set(a) == set(g["pairs"]) == set(v["matched"])
    geometry = []
    primary = []
    slopes = []
    diffs = []
    errs = []
    N = 0
    for k in "TO":
        for u, sign in dirs:
            for seed in seeds:
                key = f"{k}_{u}_{seed}"
                m = a[key]
                assert m["ok"]
                raw = np.array(m["values"])
                rel = abs(raw[0] / raw[1] - 1)
                eq(rel, m["relative"])
                assert max(rel) < 0.05 and rel[-1] < 1e-8
                diffs.append(rel)
                errs.extend(m["errors"])
                assert sha(q / g["pairs"][key]["path"]) == g["pairs"][key]["sha"]
                if seed == "base":
                    for i, h in enumerate(["Positive", "Reverse"]):
                        geometry.append([k, sign, h, *[fmt(y, 4) for y in raw[i]]])
    for l in "TAO":
        k = "O" if l == "O" else "T"
        x = []
        n = len(v["primary"][l]["items"])
        assert n == (37 if l == "O" else 8)
        for u, sign in dirs:
            z = [v["matched"][f"{k}_{u}_{seed}"][l] for seed in seeds]
            for y in z:
                contrast(y)
                N += n
                eq(np.mean(y["prompt"], axis=0), y["acc"])
            x.append(np.array(z[0]["items"]))
            slopes.append(
                [
                    l,
                    sign,
                    *map(fmt, z[0]["acc"]),
                    fmt(z[0]["gap"]),
                    interval(z[0]["ci"]),
                    fmt(z[1]["gap"]),
                    fmt(z[2]["gap"]),
                ]
            )
        z = v["primary"][l]
        xx = contrast(z)
        eq(np.mean(x, axis=0), xx)
        eq(binomtest(z["positive"], n).pvalue, z["p"])
        primary.append([l, *map(fmt, z["acc"]), fmt(z["gap"]), interval(z["ci"])])
    eq(np.max(diffs), verify["worst_rel"])
    eq(np.max(errs), verify["worst_calibration"])
    assert N == verify["person_condition_records"] == 318 and np.max(errs) < 1e-8
    lines("paired_metrics", geometry)
    lines("paired_transfer", primary)
    lines("paired_offsets", slopes)
    print(
        "Verified",
        N,
        "records",
        len(a),
        "pairs. Largest relative difference",
        np.max(diffs),
        "Residual",
        np.max(errs),
    )
    print(primary)
    print(slopes)
