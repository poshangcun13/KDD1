"""Apply both transformations to the actual CLIP projection layers in single precision."""

from confirm import Path, build, ctr, eigvalsh, json, metrics, np, pair, sp, unit
from inventory import D, T
import torch, csv, io, zipfile, hashlib
from PIL import Image
from transformers import CLIPModel, CLIPTokenizerFast, CLIPImageProcessor
from scipy.stats import kendalltau

torch.manual_seed(351)
torch.backends.cuda.matmul.allow_tf32 = False


@torch.inference_mode()
def audit():
    z = zipfile.ZipFile(T / "stimuli/test_images.zip")
    fn = sorted([s for s in z.namelist() if s.endswith(".jpg")])
    ref = json.loads((Path(__file__).resolve().parents[2] / "checksums.json").read_text())[
        "alljoined_stimuli_md5"
    ]
    assert len(fn) == 200 and all(
        hashlib.md5(z.read(f)).hexdigest() == ref[f"stimuli/{16540 + i}.jpg"]
        for i, f in enumerate(fn)
    )
    path = D / "CrossModalAudit/models/clip_b32"
    model = CLIPModel.from_pretrained(path, local_files_only=True).eval().cuda()
    tok = CLIPTokenizerFast.from_pretrained(path, local_files_only=True)
    proc = CLIPImageProcessor.from_pretrained(path, local_files_only=True)
    text = model.text_projection.weight.detach().clone()
    vision = model.visual_projection.weight.detach().clone()

    def forward(labels, images, mat):
        AA = torch.tensor(mat.T, dtype=torch.float32, device="cuda")
        BB = torch.tensor(np.linalg.inv(mat), dtype=torch.float32, device="cuda")
        model.text_projection.weight.copy_(AA @ text)
        model.visual_projection.weight.copy_(BB @ vision)
        result = model(
            **tok(labels, return_tensors="pt", padding=True).to("cuda"),
            **proc(images=images, return_tensors="pt").to("cuda"),
        )
        return tuple(
            a.cpu().numpy().astype(float)
            for a in [result.text_embeds, result.image_embeds, result.logits_per_text]
        )

    out = {}
    for k in "TO":
        xx = np.array(sp[k]["hold_items"])
        if k == "T":
            import re

            names = [
                re.sub(r"[0-9]+$", "", a) for a in json.loads(Path("things_names.json").read_text())
            ]
            images = [Image.open(io.BytesIO(z.read(fn[i]))).convert("RGB") for i in xx]
        else:
            oz = zipfile.ZipFile(D / "ORHA_Stimuli_OSF/stimuli.zip")
            names = json.loads(Path("orha_names.json").read_text())
            images = [
                Image.open(io.BytesIO(oz.read("stimuli/%d.jpg" % (i + 1)))).convert("RGB")
                for i in xx
            ]
        labels = ["a photo of " + names[i] for i in xx]
        mats, meta = pair(k)
        U, V, S = forward(labels, images, np.eye(512))
        L, T0, V0 = build(k, "b32", "hold")
        n = len(xx)
        i, j = np.triu_indices(n, 1)
        K = L @ L.T
        result = []
        for A, a in zip(mats, meta):
            W, Q, R = forward(labels, images, A)
            G = W @ W.T
            S0 = U @ V.T
            R0 = W @ Q.T
            # Recover unseen text-text scores using ONE fixed image and each compound prototype.
            sums = unit(W[i] + W[j]) @ Q[0]
            measured = ((R0[i, 0] + R0[j, 0]) / sums) ** 2 / 2 - 1
            # Oracle uses full precision intended target Gram (in addition to independent forward)
            target_K = L @ A @ A.T @ L.T
            ex = eigvalsh(target_K, K)
            # Image-anchored orthogonal procrustes test as in Gupta et al, compare text R@1.
            Vis = unit(V0 @ np.linalg.inv(A).T)
            X = unit(ctr(V0))
            Y = unit(ctr(Vis))
            u, _, v = np.linalg.svd(X.T @ Y, full_matrices=False)
            pro = unit(ctr(U)) @ u @ v @ unit(ctr(W)).T
            # invariant score change from composite, only a single approximate query
            result.append(
                dict(
                    max_cos_err=float(abs(S0 - R0).max()),
                    max_actual_logit=float(abs(R - S).max()),
                    top1_t2i=float((R.argmax(1) == S.argmax(1)).mean()),
                    top1_i2t=float((R.argmax(0) == S.argmax(0)).mean()),
                    gram_error=float(abs(G - target_K).max()),
                    min_norm_score=float(abs(sums).min()),
                    recovered_max_error=float(abs(measured - target_K[i, j]).max()),
                    kendall=float(kendalltau((U @ U.T)[i, j], G[i, j]).statistic),
                    kappa_bound=float(np.sqrt(ex[-1] / ex[0])),
                    kappa_actual=a["cond"],
                    proc_R1=float(metrics(pro)[1]),
                    proc_mean=float(pro.diagonal().mean()),
                    cache_replication=float(abs(U - L).max()),
                )
            )
        out[k] = result
        print(k, result, flush=True)
    Path("results/implementation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    audit()
