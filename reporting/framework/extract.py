"""Read-only extraction for Figure 1. Only plot coordinates / summaries leave the caches."""

from pathlib import Path
import json, re, os
import numpy as np
import mne

here = Path(__file__).resolve().parent
root = here.parents[1]
project = root / "discovery"
papers = root / "artifacts"
rawdir = Path(os.environ["DATA_ROOT"]) / "THINGS-EEG2_NEMAR_v1.1.1"
read = lambda x: json.loads((project / x).read_text("utf-8"))
sp = read("split.json")["sets"]["T"]
ix = np.array(sp["hold_items"])
n = len(ix)
unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
names = [re.sub("[0-9]+$", "", read("things_names.json")[i]) for i in ix]
z = np.load(project / "cache/b32.npz")
L = unit(z["TX"][ix].astype(float))
T = np.vstack((L, unit(z["CX"][:600, 0].astype(float))))
V = unit(np.vstack((z["TV"][ix], z["CV"][:600])).astype(float))
S = T @ V.T
G = L @ L.T
tri = np.triu_indices(n, 1)
mu = G[tri].mean()
q = names.index("cat")
ids = S[q, :n].argsort()[::-1][:4]
assert [names[i] for i in ids] == ["cat", "panther", "possum", "cheetah"]
item = ["cat", "spoon", "panther", "ladle"]
a, b = np.split(np.array(list(map(names.index, item))), 2)
w = [0.8, 0.2]
score = lambda M: w @ M[np.ix_(a, b)]
d = dict(
    labels=item,
    mixture=w,
    orig=score(G).tolist(),
    query_labels=[names[i] for i in ids],
    query_scores=S[q, ids].tolist(),
    mu=mu,
)
d["cosines"] = S[:n, :n].ravel()[::37].round(7).tolist()
d["gram"] = G[tri][::37].round(7).tolist()
d["histogram"] = np.histogram(G[tri], bins=20, range=(0.54, 0.96))[0].tolist()


# Verify the actual ordering of 7,140 strict upper triangle entries, before rounding.
def order(K):
    ids = K[tri].argsort()[::-1]
    ordered = K[tri][ids]
    assert np.all(np.diff(ordered) < 0), "Ties require an explicit rank convention"
    ranks = np.zeros_like(K, dtype=np.int32)
    ranks[tri[0][ids], tri[1][ids]] = np.arange(1, len(ids) + 1)
    return ranks + ranks.T


rank = order(G)
N = len(tri[0])
assert N == 7140 and n == 120
d["rank_count"] = N
original = G[np.ix_(a, b)]
d["original_link"] = original.tolist()
d["original_rank"] = rank[np.ix_(a, b)].tolist()
for sign, mode in ((1, "plus"), (-1, "minus")):
    file = np.load(project / ("cache/hold_T_b32_0.45_" + mode + "_600.npz"))
    A = np.linalg.cholesky(file["M"])
    c = json.loads(str(file["audit"]))["c"]
    T1 = unit(T @ A)
    V1 = unit(V @ np.linalg.inv(A).T)
    S1 = T1 @ V1.T
    H = T1[:n] @ T1[:n].T
    err = float(np.max(abs(S1 - S)))
    assert err < 1.12e-11
    assert np.array_equal(S1[q, :n].argsort()[::-1][:4], ids)
    assert np.max(abs(H[tri] - mu - sign * c * (G[tri] - mu))) < 1e-12
    assert abs(np.diff(score(H))[0] - sign * c * np.diff(score(G))[0]) < 1e-13
    d[mode] = dict(
        c=c,
        errors=err,
        link=H[np.ix_(a, b)].tolist(),
        scores=score(H).tolist(),
        gram=H[tri][::37].round(7).tolist(),
        cosines=S1[:n, :n].ravel()[::37].round(7).tolist(),
    )
    edited_rank = order(H)
    desired = rank[tri] if sign == 1 else N + 1 - rank[tri]
    errors = int(np.sum(edited_rank[tri] != desired))
    assert errors == 0
    d[mode]["rank"] = edited_rank[np.ix_(a, b)].tolist()
    d[mode]["rank_mismatch"] = errors
    print(mode, "pairs", N, "rank mismatches", errors, "example ranks", d[mode]["rank"])
print(
    "example",
    d["query_scores"],
    d["orig"],
    d["plus"]["scores"],
    d["minus"]["scores"],
    d["mu"],
    flush=True,
)


def table(t):
    return [
        [s.strip() for s in row.split("&")]
        for row in (papers / "tables" / (t + ".tex"))
        .read_text("utf-8")
        .replace("\\\\", "")
        .strip()
        .splitlines()
    ]


d["cohort"] = []
for row, row2, val in zip(table("primary"), table("preserved"), table("coverage")[1][1:]):
    k, m, p, orig, pos, neg, gap, bounds = row[:8]
    assert k == row2[0]
    cov = read("results/confirm.json")[k]
    assert abs(100 * cov["effect"] - float(gap)) < 0.0051
    # Only for plotting. No subject identifiers. Aggregate the two phrasings per person.
    tab = np.load(project / f"results/confirm_{k}.npz")["tab"]
    performances = tab[:, :, [3, 5], 0].mean(-1) * 100
    assert performances.shape == (int(m), 2)
    assert np.allclose(performances[:, 0] - performances[:, 1], 100 * np.asarray(cov["by_subject"]))
    assert np.max(abs(performances.mean(0) - [float(pos), float(neg)])) < 0.0051
    performances = performances[np.argsort(performances[:, 0])]
    d["cohort"].append(
        dict(
            key=k,
            n=int(m),
            p=int(p),
            positive=float(pos),
            reverse=float(neg),
            gap=float(gap),
            pairs=performances.round(6).tolist(),
            bounds=json.loads(bounds),
            changed=float(row2[-1]),
            certified=float(val),
        )
    )
# Read only the 17 posterior electrodes at the event samples in the frozen T cache.
ch = "P1 P3 P5 P7 PO7 PO3 O1 Pz POz Oz O2 PO4 PO8 P8 P6 P4 P2".split()
epochs = []
ww = []
B = next(b for b in np.array_split(np.random.default_rng(490).permutation(n), 4) if q in b)
tr = np.setdiff1d(np.arange(n), B)
for s in sp["hold"]:
    f = next((rawdir / f"sub-{s:02d}" / "ses-01").rglob("*test_eeg.bdf"))
    h = np.load(project / f"cache/hold_T{s}.npz")
    raw = mne.io.read_raw_bdf(f, preload=False, verbose="ERROR")
    assert raw.info["sfreq"] == 1000
    xx = []
    for t in h["sample"][h["y"] == ix[q]]:
        rawx = raw.get_data(picks=ch, start=t - 200, stop=t + 400) * 1e6
        rawx -= rawx.mean(0, keepdims=True)
        rawx -= rawx[:, :200].mean(1, keepdims=True)
        xx.append(rawx[:, 280:])
    raw.close()
    avg = np.mean(xx, 0)
    e = float(
        np.max(np.abs(avg.reshape(17, 8, 40).mean(-1) - h["x"][h["y"] == ix[q], :, 7:15].mean(0)))
    )
    print("40 ms bin audit", s, round(e, 5), flush=True)
    assert e < 0.4
    epochs.append(avg)
    X = np.stack(
        [np.clip(h["x"][h["y"] == i, :, 7:15].astype(float), -50, 50).mean(0).ravel() for i in ix]
    )
    train = X[tr] - X[tr].mean(0)
    test = X[q] - X[tr].mean(0)
    sc = (train**2).sum(1).mean()
    R = np.linalg.solve(train @ train.T / sc + np.eye(len(tr)), train @ test / sc)
    ww.append(R - R.mean())
d["signals"] = np.mean(epochs, 0)[[7, 8, 9]].round(5).tolist()
d["weights"] = np.mean(ww, 0).round(7).tolist()
d["sensors"] = ch
d["note"] = (
    "T, 120 labels. Every 37th score, upper triangle for label pairs. Cat trial waveforms averaged over repeats then over 8 participants. Weight chart shows the mean centered ridge row over those participants for the cat item. The panel (a) example uses separate, illustrative weights and a disjoint four-label subset of the calibrated vocabulary. Cohort summaries from the manuscript tables."
)
(here / "coordinates.json").write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", "utf-8")
