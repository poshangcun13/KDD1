"""Train paired contrastive networks with shared initialization and separate parameters."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch as t
from torch.nn.functional import normalize, cross_entropy, gelu
from confirm import foldset, metrics, np, pair, prep, sp, unit

t.use_deterministic_algorithms(True)
t.backends.cuda.matmul.allow_tf32 = False


def train(x, labels, a, b, seed):
    t.manual_seed(seed)
    z = t.as_tensor(x, dtype=t.float32, device="cuda")
    y = t.as_tensor(labels, dtype=t.float32, device="cuda")
    z = (z - z[:, a].mean(1, keepdim=True)) / z[:, a].std(1, keepdim=True).clamp(min=0.05)
    # Batch over participants and conditions. Separate parameters, paired initialization.
    S, N, D = z.shape
    C = len(labels)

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
    with t.no_grad():
        r = pred(b).cpu().numpy()
        return np.array([[metrics(s) for s in row] for row in r])


if __name__ == "__main__":
    for k in sp:
        X, V, U, Y, Z = prep(k)
        pairA, _ = pair(k)
        labels = np.stack([unit(l @ a) for l in [Y, Z] for a in [np.eye(512)] + pairA])
        results = []
        for seed in [331, 863, 1193]:
            scores = np.mean([train(X, labels, a, b, seed) for a, b in foldset(len(Y))], 0)
            results.append(scores)
            print(k, seed, ((scores[:, :3] + scores[:, 3:]) / 2).mean(0)[:, 0].round(4), flush=True)
        np.save("results/mlp_" + k + ".npy", results)
