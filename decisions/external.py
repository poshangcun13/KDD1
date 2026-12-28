from common import b, dis, dump, hashlib, np, out, supp
from features import setup, photos, torch
from collections import defaultdict


def encode():
    caps = defaultdict(list)
    for z in b.read(b.root / "COCO2017/captions_val2017.json")["annotations"]:
        caps[z["image_id"]].append(z["caption"])
    ids = np.random.default_rng(847).permutation(sorted(i for i in caps if len(caps[i]) >= 5))
    assert np.array_equal(ids[:1200], np.load(dis / "cache/b32.npz")["ids"])
    assert np.array_equal(ids[1200:3696], [i["id"] for i in b.read(supp / "data/coco.json")])
    take = ids[3696:4080]
    assert len(take) == 384 and not set(take) & set(ids[:3696])
    blobs = photos("coco", [dict(id=int(i)) for i in take])
    hashes = [hashlib.sha256(v).hexdigest() for v in blobs]
    assert len(set(hashes)) == len(take)
    dump(
        "external_ids.json",
        dict(
            ids=take,
            sha=hashes,
            blocks=4,
            templates=["COCO human 0", "COCO human 1", "COCO human 2"],
        ),
    )
    enc = setup("b32")
    v = enc(blobs, True)
    texts = enc([t for i in take for t in caps[i][:3]]).reshape(len(take), 3, -1)
    del enc
    enc = setup("b16")
    x = enc(blobs, True)
    np.savez(out / "external.npz", images=v, texts=texts, inputs=x)
    print("external", x.shape, v.shape, texts.shape, torch.__version__)


if __name__ == "__main__":
    encode()
