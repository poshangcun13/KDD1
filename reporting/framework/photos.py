"""Copy exact THINGS-EEG2 stimulus bytes to a local figure bundle. No image transformations."""

from pathlib import Path
import json, zipfile, hashlib, re, os
import numpy as np

here = Path(__file__).resolve().parent
dst = here / "photos"
project = here.parents[1] / "discovery"
dataset = Path(os.environ["DATA_ROOT"])
archive = dataset / "THINGS-EEG2_NEMAR_v1.1.1/stimuli/test_images.zip"
read = lambda path: json.loads(path.read_text("utf-8"))
src = read(here / "coordinates.json")
idx = read(project / "split.json")["sets"]["T"]["hold_items"]
assert len(idx) == 120
labels = [re.sub(r"[0-9]+$", "", v) for v in read(project / "things_names.json")]
with np.load(project / "cache/b32.npz") as feat:
    T, V = [feat[k][idx].astype(float) for k in ("TX", "TV")]
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
q = idx.index(labels.index("cat"))
scores = (unit(T) @ unit(V).T)[q]
rank = scores.argsort()[::-1][:4].tolist()
assert [labels[idx[i]] for i in rank] == src["query_labels"]
np.testing.assert_allclose(scores[rank], src["query_scores"], atol=2e-12, rtol=0)
dst.mkdir(exist_ok=True)
manifest = {}
with zipfile.ZipFile(archive) as z:
    ordered = sorted(item for item in z.namelist() if item.endswith(".jpg"))
    assert len(ordered) == len(labels) == 200
    for name in dict.fromkeys(src["query_labels"] + src["labels"]):
        i = labels.index(name)
        u = idx.index(i)
        member = ordered[i]
        assert member.startswith(f"test_images/{i + 1:05d}_{name}/{name}_")
        raw = z.read(member)
        assert raw[:2] == b"\xff\xd8"
        p = dst / Path(member).name
        if p.exists():
            assert p.read_bytes() == raw, "Nonmatching file, refusing to overwrite " + str(p)
        else:
            p.write_bytes(raw)
        assert p.read_bytes() == raw
        manifest[name] = dict(
            file=p.name,
            source="THINGS-EEG2_NEMAR_v1.1.1/stimuli/test_images.zip",
            member=member,
            embedding_row_zero_based=i,
            heldout_row_zero_based=u,
            cat_top4_rank=rank.index(u) + 1 if u in rank else None,
            sha256=hashlib.sha256(raw).hexdigest(),
            bytes=len(raw),
        )
        print(name, p.name, i, u, len(raw))
(dst / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
