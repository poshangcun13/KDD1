from common import b, dis, dump, np, out
import torch
from transformers import CLIPModel, CLIPTokenizerFast

torch.manual_seed(351)
torch.set_num_threads(3)
p = b.root / "models" / "clip_b32"
model = CLIPModel.from_pretrained(p, local_files_only=True).eval()
tok = CLIPTokenizerFast.from_pretrained(p, local_files_only=True)


@torch.inference_mode()
def enc(texts):
    vals = []
    for i in range(0, len(texts), 48):
        x = tok(
            texts[i : i + 48], return_tensors="pt", padding=True, truncation=True, max_length=77
        )
        v = model.get_text_features(**x)
        if not torch.is_tensor(v):
            v = v.pooler_output
        vals.append(v.cpu().numpy().astype(float))
    return b.unit(np.vstack(vals))


templates = ["a photo of {}", "an image depicting {}", "the main subject in the photograph is {}"]
log = {}
for k in "TO":
    names = b.read(dis / ("things_names.json" if k == "T" else "orha_names.json"))
    names = [b.re.sub(r"[0-9]+$", "", n) for n in names] if k == "T" else names
    texts = [names[i] for i in b.sp[k]["hold_items"]]
    v = [enc([t.format(n) for n in texts]) for t in templates]
    acc = (v[0] * b.cal(k)[0]).sum(1).min()
    print(k, "minimum cosine", acc)
    assert acc > 0.9999
    np.save(out / f"fresh_{k}.npy", np.stack(v[1:]))
    log[k] = dict(templates=templates, minimum_control_cos=acc, torch=torch.__version__)
dump("fresh.json", log)
