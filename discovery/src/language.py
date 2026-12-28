"""Fit the STS constraints and the separate COCO pilot using the external solver."""

from controls import Path, json, metrics, np, pair, scores, unit
from inventory import D
from external_solver import solve_model
import csv, gzip, hashlib
from scipy.stats import spearmanr


def data():
    f = D / "CrossModalAudit/stsbenchmark.tsv.gz"
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == "aa3ae9b0060fdab8a7239df4bed7668086b4181e7cf6e921d086a70f9e42c17e"
    )
    with gzip.open(f, "rt", encoding="utf-8") as h:
        rows = [
            r
            for r in csv.DictReader(h, delimiter="\t", quoting=csv.QUOTE_NONE)
            if r["split"] == "test"
        ]
    ids = np.arange(len(rows))
    f = Path("cache/sts_emb.npy")
    if not f.exists():
        from transformers import CLIPModel, CLIPTokenizerFast
        import torch

        torch.manual_seed(351)
        p = D / "CrossModalAudit/models/clip_b32"
        model = CLIPModel.from_pretrained(p, local_files_only=True).eval().cuda()
        tok = CLIPTokenizerFast.from_pretrained(p, local_files_only=True)
        texts = [r[k] for r in rows for k in ["sentence1", "sentence2"]]
        with torch.no_grad():
            x = np.vstack(
                [
                    model.get_text_features(
                        **tok(
                            texts[i : i + 64],
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=77,
                        ).to("cuda")
                    )
                    .cpu()
                    .numpy()
                    for i in range(0, len(texts), 64)
                ]
            )
        np.save(f, unit(x.astype(float)).reshape(len(rows), 2, -1))
    X = np.load(f)
    selected = []
    seen = set()
    phrases = set()
    for i in np.random.default_rng(8951).permutation(ids):
        if len(selected) == 48:
            break
        pair = {s.tobytes() for s in X[i]}
        words = {rows[i][q].lower().strip() for q in ["sentence1", "sentence2"]}
        if len(words) == 2 and not words & phrases and len(pair) == 2 and not pair & seen:
            phrases.update(words)
            selected.append(int(i))
            seen.update(pair)
    return X, selected, rows


def get_pair(L, k):
    g = np.load("cache/b32.npz")
    T = unit(g["CX"][:600, 0].astype(float))
    V = unit(g["CV"][:600].astype(float))
    if k == "coco":
        V = np.vstack([V, unit(g["CV"][800:896].astype(float))])
    for ratio in [0.45, 0.30, 0.15, 0.075]:
        try:
            sol = [
                solve_model(L, T, V, k, "b32", "language90", ratio, name, 600)
                for name in ["plus", "minus"]
            ]
            return [np.eye(512)] + [np.linalg.cholesky(M) for M, a in sol], [a for M, a in sol]
        except (ValueError, np.linalg.LinAlgError) as e:
            print("failed", k, ratio, e, flush=True)
    return [np.eye(512)], []


def sts():
    X, sel, rows = data()
    L = X[sel].reshape(-1, 512)
    mats, audit = get_pair(L, "sts")
    scores = np.array([float(r["score"]) for r in rows])

    def test(A, ix):
        a = unit(X[ix, 0] @ A)
        b = unit(X[ix, 1] @ A)
        return float(spearmanr((a * b).sum(1), scores[ix]).statistic)

    ids = np.arange(len(rows))
    others = np.setdiff1d(ids, sel)
    natural = {k: [test(A, ids) for A in [np.eye(512)] + pair(k)[0]] for k in "TO"}
    targeted = {
        lab: [test(A, idx) for A in mats]
        for lab, idx in [("selected", sel), ("other", others), ("all", ids)]
    }
    print("STS", len(ids), natural, targeted, flush=True)
    return dict(n=len(ids), selected=sel, audit=audit, natural=natural, targeted=targeted)


def coco():
    v, w = [np.load(f"cache/{m}.npz") for m in ["b32", "b16"]]
    assert np.array_equal(v["ids"], w["ids"])
    q = slice(800, 896)
    caption = [unit(v["CX"][q, i].astype(float)) for i in range(5)]
    A, audit = get_pair(caption[0], "coco")
    out = dict(audit=audit)
    for key, x in [("visual", w["CV"][q]), ("language", w["CX"][q, 0])]:
        s = np.array([scores(x.astype(float), [unit(u @ a) for a in A]) for u in caption])
        out[key] = s.tolist()
        print(key, "targeted", s[0, :, 0], "other", s[1:, :, 0].mean(0), flush=True)
    t = np.array([[metrics(unit(u @ a) @ unit(caption[0] @ a).T) for a in A] for u in caption[1:]])
    out["within"] = t.tolist()
    print("new to original within-item", t.mean(0), flush=True)
    return out


if __name__ == "__main__":
    for task in (sts, coco):
        Path("results/" + task.__name__ + ".json").write_text(json.dumps(task(), indent=1))
