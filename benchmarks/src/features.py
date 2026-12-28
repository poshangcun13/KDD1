from prepare import Image, ca, data, hashlib, io, np, photos, read, root, sys
import torch, gc, os

os.environ["HF_HUB_OFFLINE"] = "1"
import transformers as tr

torch.manual_seed(351)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(3)


def rgb(b):
    return Image.open(io.BytesIO(b)).convert("RGB")


@torch.inference_mode()
def setup(m):
    if m not in ("b32", "b16"):
        raise ValueError(m)
    p = root / "models" / ("clip_" + m)
    model = tr.CLIPModel.from_pretrained(p).cuda()
    pr = tr.AutoImageProcessor.from_pretrained(p, use_fast=False)
    tok = tr.CLIPTokenizerFast.from_pretrained(p)
    model.eval()

    @torch.inference_mode()
    def enc(rows, vis=False):
        vecs = []
        for a in range(0, len(rows), 64):
            b = rows[a : a + 64]
            if vis:
                b = [rgb(v) for v in b]
            if vis:
                x = pr(images=b, return_tensors="pt").to("cuda")
                f = model.get_image_features(**x)
            else:
                x = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=77).to(
                    "cuda"
                )
                f = model.get_text_features(**x)
            vecs.append(torch.nn.functional.normalize(f.float()).cpu().numpy())
        a = np.vstack(vecs)
        assert np.isfinite(a).all()
        return a

    return enc


def extract(m):
    print("starting", m, flush=True)
    enc = setup(m)
    for name in ["coco", "flickr"]:
        file = ca / f"{name}_{m}.npz"
        if file.exists():
            continue
        rows = read(data / (name + ".json"))[: 2496 if m == "b32" else 960]
        bs = photos(name, rows)
        h = [hashlib.sha256(b).hexdigest() for b in bs]
        v = enc(bs, True)
        t = enc([s for it in rows[:960] for s in it["cap"]]).reshape(960, 5, -1)
        x = (
            enc([it["cap"][0] for it in rows[960:]])
            if len(rows) > 960
            else np.empty((0, v.shape[1]))
        )
        np.savez(file, v=v, t=t, extra=x, h=h)
        print(name, m, v.shape, t.shape, len(set(h)), flush=True)
        del bs


if __name__ == "__main__":
    for m in sys.argv[1:]:
        extract(m)
        gc.collect()
        torch.cuda.empty_cache()
