from pathlib import Path
import numpy as np, json, hashlib
from decimal import Decimal, ROUND_HALF_UP

here = Path(__file__).resolve().parent
base = here.parent
out = base / "artifacts" / "tables"
s = base / "benchmarks"
files = {}


def data(n):
    f = s / "results" / n
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    files[n] = h
    if n.endswith("npy"):
        return np.load(f)
    return json.loads(f.read_text(encoding="utf8"))


def fmt(x, p=2):
    return str(
        Decimal(str(round(float(x), 11))).quantize(Decimal("1").scaleb(-p), rounding=ROUND_HALF_UP)
    )


def triple(xs, p=2):
    return [fmt(x, p) for x in xs]


def ci(r):
    return "[" + ", ".join(triple(r)) + "]"


def rows(name, lines):
    x = "\n".join(" & ".join(z) + r" \\" for z in lines) + "\n"
    (out / (name + ".tex")).write_text(x, encoding="utf8")


def rng(a):
    return fmt(min(a)) + "--" + fmt(max(a))


def gaps(u):
    a = np.array(u["mean"])[:, 1] * 100
    assert abs((a[1] - a[2]) - u["delta"][1]) < 1e-9
    return [*triple(a), fmt(u["delta"][1]), ci(np.array(u["ci"])[:, 1])]


def main():
    corpus = ["coco", "flickr"]
    caps = [data("caption_" + n + ".json") for n in corpus]
    levels = [
        "First caption",
        "New prefix",
        "Other captions",
        "Training only",
        "Separate vocabulary",
    ]
    rows(
        "access",
        [
            [title, *gaps(caps[0]["levels"]["L" + str(i)]), *gaps(caps[1]["levels"]["L" + str(i)])]
            for i, title in enumerate(levels)
        ],
    )
    vis = json.loads((here / "visibility.json").read_text(encoding="utf8"))
    obs = []
    direct = []
    matched = []
    blocks = []
    dsets = ["COCO", "Flickr30k"]
    for k, z in enumerate(caps):
        n = corpus[k]
        name = dsets[k]
        X = vis[n]["mean"]
        for i, t in enumerate(["Train", "Test"]):
            obs.append(
                [name, t, *[f for j in [i, i + 2] for f in [fmt(100 * X[j][0]), fmt(X[j][1], 4)]]]
            )
        for j, label in enumerate(
            ["Image neighbor", "Caption input", "Image input", "Direct text"]
        ):
            assert z["metric_order"][j] == ["hard", "text", "image", "direct"][j]
            direct.append(
                [
                    name,
                    label,
                    *triple(np.array(z["accuracy"][j]) * 100),
                    fmt(z["delta"][j]),
                    ci(np.array(z["ci"])[:, j]),
                ]
            )
        for j, label in enumerate(["Low overlap", "High overlap"]):
            u = np.array(z[["lex_low", "lex_high"][j]][1]) * 100
            direct.append([name, label, *triple(u), fmt(u[1] - u[2]), "--"])
        q = data("matched_" + n + ".json")
        assert len(q) == 10
        vals = np.array([row["mean"] for row in q])[:, :, 1] * 100
        m = vals.mean(0)
        matched.append([name, *triple([m[0], m[1], m[0] - m[1], m[2], m[3], m[2] - m[3]])])
        for i, t in enumerate(z["meta"]):
            b = [z["levels"]["L" + str(u)]["blocks"][i][1] for u in range(5)]
            blocks.append(
                [
                    name,
                    str(i + 1) + (r"$^\dagger$" if t["overlap"] else ""),
                    fmt(t["c"], 4),
                    fmt(t["ratio"]),
                    *triple(b),
                    fmt(q[i]["ratio"]),
                    *triple([vals[i, 0] - vals[i, 1], vals[i, 2] - vals[i, 3]]),
                ]
            )
    rows(
        "wording",
        [
            [lab, direct[i][5], direct[i + 6][5]]
            for i, lab in [
                (2, "Image input"),
                (3, "Direct text match"),
                (4, "Lower lexical overlap"),
                (5, "Higher lexical overlap"),
                (0, "Nearest image distractor"),
            ]
        ],
    )
    rows("captions", direct)
    rows("visibility", obs)
    rows("proportion", matched)
    rows("byblock", blocks)
    br = []
    details = []
    path = []
    paths = []
    audit = []
    bud = []
    prec = []
    hidden = []
    more = []
    for k in "TO":
        # Limit the mixed archive strictly to the fixed-target branches.
        kept = {
            v["tag"]: v
            for v in data("branches_" + k + ".json")
            if v["tag"] in {p + str(i) for p in "pm" for i in range(10)}
        }
        assert len(kept) == 20
        for t in "pm":
            a = [kept[t + str(i)] for i in range(10)]
            assert all(z["audit"]["worst"] < 1e-8 for z in a)
            Q = np.array(
                [
                    np.load(s / "cache" / ("br" + k + "_" + t + str(i) + ".npz"))["M"]
                    for i in range(10)
                ]
            )
            conf = json.loads((base / "discovery/results/confirm.json").read_text(encoding="utf8"))[
                k
            ]
            root = np.load(
                base / "discovery/cache" / (conf["audit"]["pm".index(t)]["name"] + ".npz")
            )["M"]
            from scipy.spatial.distance import pdist

            dm = pdist(Q.reshape(10, -1)) / np.linalg.norm(root)
            details.append(
                [
                    k,
                    "Positive" if t == "p" else "Reverse",
                    *triple(np.quantile(dm, [0, 0.5, 1]), 3),
                    rng([v["image_agree"] * 100 for v in a]),
                    rng([100 * np.mean(v["outside"], axis=0)[1] for v in a]),
                ]
            )
        curve = data("path_" + k + ".json")
        for l in "TA" if k == "T" else "O":
            br.append(
                [l, *[rng([100 * kept[t + str(i)]["mean"][l][0] for i in range(10)]) for t in "pm"]]
            )
            mlp = data("net_" + l + ".npy")[:, :, :, 0].mean(1).reshape(3, 2, 8).mean(1) * 100
            raw = []
            for i, v in enumerate(curve):
                assert v["margin_error"] < 1e-9
                di, alt = [np.mean(v[u][l], 0)[0] * 100 for u in ["direct", "alt"]]
                raw.append([di, alt, mlp[:, i].mean()])
                paths.append(
                    [
                        l,
                        fmt(v["alpha"], 4),
                        fmt(v["slope"], 4),
                        fmt(di),
                        fmt(alt),
                        *triple(mlp[:, i]),
                        fmt(mlp[:, i].mean()),
                        fmt(v["sts"], 4),
                        fmt(100 * v["outside"][1]),
                    ]
                )
            for i, tag in [(0, "Start"), (5, "Tie"), (7, "End")]:
                path.append([l, tag, *triple(raw[i])])
        p = data("probes_" + k + ".json")
        for idx, title in [("1", "0.25"), ("7", "1.00"), ("hidden", "Hidden")]:
            z = p["items"][idx]["conditions"]["noise1e3"]
            t, f, auc, _ = z["pair"][3]
            audit.append(
                [
                    k,
                    title,
                    fmt(100 * t),
                    fmt(100 * f),
                    fmt(auc, 3),
                    fmt(100 * z["mix"][3][0]),
                    fmt(100 * z["single"][3][0]),
                ]
            )
        u = p["items"]["7"]["conditions"]
        for i, n in enumerate(p["budget"]):
            bud.append(
                [
                    k,
                    str(n),
                    *[
                        x
                        for query in ["pair", "mix", "single"]
                        for x in [
                            *triple(np.array(u["noise1e3"][query][i][:2]) * 100),
                            fmt(u["noise1e3"][query][i][2], 3),
                        ]
                    ],
                ]
            )
        for condition, label in [
            ("fp64", "FP64"),
            ("fp32", "FP32"),
            ("fp16", "FP16"),
            ("noise1e5", r"$10^{-5}$"),
            ("noise1e4", r"$10^{-4}$"),
            ("noise1e3", r"$10^{-3}$"),
        ]:
            a = u[condition]
            t, f, auc, threshold = a["pair"][3]

            def sci(x):
                a, b = ("%.2e" % x).split("e")
                return "$" + a + r"\times 10^{" + str(int(b)) + "}$"

            prec.append(
                [
                    k,
                    label,
                    *triple([100 * t, 100 * f]),
                    fmt(auc, 3),
                    sci(threshold),
                    sci(a["rmse"]),
                    sci(a["worst"]),
                ]
            )
        h = p["items"]["hidden"]
        hidden.append(
            [
                k,
                *[sci(h[key]) for key in ["gram_max", "known_max", "new_max"]],
                fmt(h["conditions"]["noise1e3"]["pair"][3][2], 3),
            ]
        )
        for i, v in enumerate(curve):
            vals = p["items"][str(i) if i else "identity"]["conditions"]["noise1e3"]["pair"][3]
            more.append(
                [k, fmt(v["alpha"], 4), fmt(100 * vals[0]), fmt(100 * vals[1]), fmt(vals[2], 3)]
            )
    for n, x in [
        ("solutions", br),
        ("variation", details),
        ("trajectory", path),
        ("positions", paths),
        ("detection", audit),
        ("budget", bud),
        ("precision", prec),
        ("blind", hidden),
        ("probe_path", more),
    ]:
        rows(n, x)
    (here / "table_inputs.json").write_text(json.dumps(files, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
