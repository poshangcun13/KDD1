"""Evaluate the fixed reversal path with ridge and contrastive readouts."""

from base import (
    ca,
    cal,
    conf,
    csv,
    evalues,
    fit,
    folds,
    kernel,
    load_eeg,
    margins,
    np,
    orig,
    r,
    read,
    readout,
    res,
    root,
    save,
    scores,
    seeds,
    signals,
    spearmanr,
    spec,
    sys,
    test,
    unit,
)
import gzip, os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def sts():
    with gzip.open(root / "stsbenchmark.tsv.gz", "rt", encoding="utf8") as h:
        y = [
            float(z["score"])
            for z in csv.DictReader(h, delimiter="\t", quoting=csv.QUOTE_NONE)
            if z["split"] == "test"
        ]
    return np.load(r / "cache/sts_emb.npy"), y


def path(k):
    L, Y, Z, T, V = cal(k)
    ws = signals(k)
    G, F, _ = spec(L)
    c = conf[k]["audit"][0]["c"]
    a = 1 / (1 + c)
    xt, yt = sts()
    ext = unit(np.load(ca / "coco_b32.npz")["t"][:96, 1:].astype(float)).transpose(1, 0, 2)
    extw = readout(np.load(ca / "coco_b16.npz")["t"][:96, 0].astype(float))
    out = []
    for i, p in enumerate([0, 0.25, 0.50, 0.75, a - 0.01, a, a + 0.01, 1.0]):
        t = 1 - p * (1 + c)
        H = F + t * (G - F)
        key = f"alpha_{k}_{i}"
        try:
            M, m = fit(key, L, H, T, V, orig(k)[1] if i == 7 else None)
        except (ValueError, np.linalg.LinAlgError) as exc:
            out.append(dict(alpha=p, fail=str(exc)))
            continue
        D = kernel(M, L)
        x = unit(xt @ np.linalg.cholesky(M))
        rho = spearmanr((x[:, 0] * x[:, 1]).sum(1), yt).statistic
        anyerr = max(
            abs(margins(W @ D[h][:, b]) - t * margins(W @ G[h][:, b])).max()
            for w in ws.values()
            for h, b, W in w
        )
        di = {l: test(w, D) for l, w in ws.items()}
        alt = evalues(ws, Y, Z, M)
        out.append(
            dict(
                alpha=p,
                slope=t,
                check=m,
                direct=di,
                alt=alt,
                sts=rho,
                outside=np.mean([test(extw, kernel(M, X)) for X in ext], 0),
                margin_error=anyerr,
            )
        )
        print(k, i, t, anyerr, [round(v.mean(0)[0], 3) for v in alt.values()], flush=True)
    save("path_" + k, out)


def nn(k):
    import torch as t
    from torch.nn.functional import normalize, cross_entropy, gelu

    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32 = False
    L, Y, Z, T, V = cal(k)
    path = read(res / f"path_{k}.json")
    A = [
        np.linalg.cholesky(np.load(ca / (p["check"]["name"] + ".npz"))["M"])
        for p in path
        if "check" in p
    ]
    K = np.stack([unit(X @ a) for X in (Y, Z) for a in A])

    def train(x, a, b, seed):
        t.manual_seed(seed)
        z = t.as_tensor(x, dtype=t.float32, device="cuda")
        y = t.as_tensor(K, dtype=t.float32, device="cuda")
        z = (z - z[:, a].mean(1, keepdim=True)) / z[:, a].std(1, keepdim=True).clamp(min=0.05)
        S, N, D = z.shape
        C = len(K)

        def param(d, e):
            return t.nn.Parameter(
                t.randn(S, 1, d, e, device="cuda").expand(-1, C, -1, -1).clone() / np.sqrt(d)
            )

        U = param(D, 64)
        W = param(64, 512)

        def pred(ix):
            return normalize(gelu(z[:, None, ix, :] @ U) @ W, dim=-1) @ y[None, :, ix, :].mT

        opt = t.optim.AdamW([U, W], lr=0.004, weight_decay=0.01)
        lab = t.arange(len(a), device="cuda").repeat(S * C)
        for _ in range(48):
            p = pred(a) * 25
            loss = (
                (cross_entropy(p.flatten(0, 2), lab) + cross_entropy(p.mT.flatten(0, 2), lab))
                * S
                * C
                / 2
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return scores(pred(b).detach().cpu().numpy())

    for l in "TA" if k == "T" else "O":
        X = load_eeg(l)[:, :, :, 7:15].reshape(len(conf[l]["subjects"]), -1, 136)
        vals = np.array(
            [np.mean([train(X, a, b, s) for a, b in folds(len(L))], 0) for s in seeds["network"]]
        )
        np.save(res / f"net_{l}.npy", vals)
        print(l, vals.mean((0, 1))[:, 0].reshape(2, -1).mean(0))


if __name__ == "__main__":
    for k in "TO":
        if "path" in sys.argv:
            path(k)
        if "nn" in sys.argv:
            nn(k)
