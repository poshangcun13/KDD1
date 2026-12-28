"""Within the same item folds, distinguish new queries from new candidates."""

from pathlib import Path
import numpy as np, json, hashlib
from scipy.stats import kendalltau

q = Path("../benchmarks")


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def get(f):
    return read(q / "results" / f)


def compare(k):
    g = np.load(q / "cache" / f"{k}_b32.npz")
    stats = []
    gaps = []
    raw = get("caption_" + k + ".json")
    for i in range(10):
        s = slice(i * 96, (i + 1) * 96)
        X = unit(g["t"][s, 0].astype(float))
        Y = unit(g["v"][s].astype(float))
        zz = []
        for j, b in enumerate(np.array_split(np.random.default_rng(490).permutation(96), 4)):
            a = np.setdiff1d(np.arange(96), b)
            mats = get(f"fit_sub{k}{i}_{j}.json")
            assert len(mats) == 2
            full = [X @ Y.T]
            for metadata in mats:
                M = np.load(q / "cache" / (metadata["name"] + ".npz"))["M"]
                S = np.linalg.cholesky(M)
                full.append(unit(X @ S) @ unit(Y @ np.linalg.inv(S).T).T)

            def diag(A, B):
                return [
                    np.mean(A.argmax(1) == B.argmax(1)),
                    np.mean([kendalltau(x, y).statistic for x, y in zip(A, B)]),
                ]

            out = []
            for h in [False, True]:
                A, B, C = [z.T if h else z for z in full]
                for idx in [a, b]:
                    aa, bb, cc = [x[b][:, idx] for x in [A, B, C]]
                    out.append([*diag(bb, cc), *diag(aa, bb), *diag(aa, cc)])
            zz.append(out)
        stats.append(np.mean(zz, 0))
        gaps.append(raw["levels"]["L3"]["blocks"][i][1])
    x = np.array(stats)
    assert np.allclose(x[:, [0, 2]], 1.0)
    return dict(
        direction=[
            "text_to_train_images",
            "text_to_test_images",
            "image_to_train_texts",
            "image_to_test_texts",
        ],
        fields=[
            "agreement_plus_minus",
            "tau_plus_minus",
            "agreement_orig_plus",
            "tau_orig_plus",
            "agreement_orig_minus",
            "tau_orig_minus",
        ],
        mean=x.mean(0).tolist(),
        blocks=stats_to_list(x),
        gaps_pp=gaps,
    )


def stats_to_list(x):
    return x.tolist()


a = {k: compare(k) for k in ["coco", "flickr"]}
for k, z in a.items():
    print(k, np.array(z["mean"])[:, 0:2])
Path("visibility.json").write_text(json.dumps(a, indent=1), encoding="utf8")
