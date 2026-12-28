from inventory import D, Image, Path, T, io, json, np, re, zipfile
import torch, sys, os
from transformers import CLIPModel, CLIPTokenizerFast, CLIPImageProcessor

torch.manual_seed(351)
torch.backends.cuda.matmul.allow_tf32 = False


@torch.inference_mode()
def build(arch):
    path = D / "CrossModalAudit/models" / ("clip_" + arch)
    model = CLIPModel.from_pretrained(path, local_files_only=True).eval().cuda()
    tok = CLIPTokenizerFast.from_pretrained(path, local_files_only=True)
    proc = CLIPImageProcessor.from_pretrained(path, local_files_only=True)

    def enc(rows, visual=False):
        out = []
        for i in range(0, len(rows), 64):
            batch = rows[i : i + 64]
            if visual:
                f = model.get_image_features(
                    **proc(images=[x.convert("RGB") for x in batch], return_tensors="pt").to("cuda")
                )
            else:
                f = model.get_text_features(
                    **tok(
                        batch, return_tensors="pt", padding=True, truncation=True, max_length=77
                    ).to("cuda")
                )
            out.append(torch.nn.functional.normalize(f).cpu().numpy())
        return np.concatenate(out)

    clip = {}
    for ds in ["T", "O"]:
        labels = json.loads(Path(("things" if ds == "T" else "orha") + "_names.json").read_text())
        if ds == "T":
            labels = [re.sub(r"[0-9]+$", "", l) for l in labels]
            z = zipfile.ZipFile(T / "stimuli/test_images.zip")
            fn = sorted([s for s in z.namelist() if s.endswith(".jpg")])
        else:
            z = zipfile.ZipFile(D / "ORHA_Stimuli_OSF/stimuli.zip")
            fn = ["stimuli/%d.jpg" % i for i in range(1, 65)]
        clip[ds + "V"] = enc([Image.open(io.BytesIO(z.read(s))) for s in fn], True)
        for name, fmt in [("X", "a photo of {}"), ("Y", "{}"), ("Z", "a picture showing {}")]:
            clip[ds + name] = enc([fmt.format(l) for l in labels])
        sims = clip[ds + "V"] @ clip[ds + "X"].T
        print(arch, ds, "item R1", np.mean(sims.argmax(1) == np.arange(len(fn))), flush=True)
    coco = D / "CrossModalAudit/COCO2017"
    z = zipfile.ZipFile(coco / "val2017.zip")
    obj = json.loads((coco / "captions_val2017.json").read_text(encoding="utf8"))
    from collections import defaultdict

    cap = defaultdict(list)
    for a in obj["annotations"]:
        cap[a["image_id"]].append(a["caption"])
    ids = np.random.default_rng(847).permutation(sorted(i for i in cap if len(cap[i]) >= 5))[:1200]
    clip["ids"] = ids
    clip["CV"] = enc([Image.open(io.BytesIO(z.read("val2017/%012d.jpg" % i))) for i in ids], True)
    clip["CX"] = enc([s for i in ids for s in cap[i][:5]]).reshape(len(ids), 5, -1)
    np.savez("cache/" + arch + ".npz", **clip)


for arch in sys.argv[1:]:
    build(arch)
