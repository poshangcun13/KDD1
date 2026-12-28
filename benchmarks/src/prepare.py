"""Keep the original file, annotation and sampling order for the two caption corpora."""

from pathlib import Path
import numpy as np, json, re, zipfile, io, hashlib, sys, csv
from inventory import D
from PIL import Image
from collections import defaultdict

r = Path("../discovery")
data = Path("data")
ca = Path("cache")
root = D / "CrossModalAudit"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def put(p, obj):
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf8")


def sets():
    obj = read(root / "COCO2017/captions_val2017.json")
    caps = defaultdict(list)
    for c in obj["annotations"]:
        caps[c["image_id"]].append(c["caption"])
    ids = np.random.default_rng(847).permutation(sorted(i for i in caps if len(caps[i]) >= 5))
    assert np.array_equal(ids[:1200], np.load(r / "cache/b32.npz")["ids"])
    put(
        data / "coco.json",
        [dict(id=int(i), cap=caps[i][:5]) for i in ids[1200 : 1200 + 960 + 1536]],
    )
    import pyarrow.parquet as pq

    a = []
    for i, f in enumerate(sorted((root / "Flickr30k").glob("*.parquet"))):
        rows = pq.read_table(f, columns=["caption", "filename"]).to_pylist()
        a.extend(
            [
                dict(id=z["filename"], cap=z["caption"][:5], part=i, row=u)
                for u, z in enumerate(rows)
                if len(z["caption"]) >= 5
            ]
        )
    assert len({v["id"] for v in a}) == len(a)
    ix = np.random.default_rng(847).permutation(len(a))[:960]
    put(data / "flickr.json", [a[i] for i in ix])
    print("eligible Flickr", len(a), "COCO", len(ids), flush=True)


def photos(name, rows):
    if name == "coco":
        with zipfile.ZipFile(root / "COCO2017/val2017.zip") as f:
            return [f.read("val2017/%012d.jpg" % v["id"]) for v in rows]
    import pyarrow.parquet as pq

    out = {}
    for i, f in enumerate(sorted((root / "Flickr30k").glob("*.parquet"))):
        arr = pq.read_table(f, columns=["image", "filename"])
        for a in rows:
            if a["part"] == i:
                assert arr.column("filename")[a["row"]].as_py() == a["id"]
                out[a["id"]] = arr.column("image")[a["row"]].as_py()["bytes"]
        del arr
    return [out[a["id"]] for a in rows]


if __name__ == "__main__":
    sets()
