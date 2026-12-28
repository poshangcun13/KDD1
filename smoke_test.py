"""Exercise the paper code on synthetic inputs, with no data or model downloads."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from run import ROOT, STAGES, environment


def dependencies():
    from packaging.requirements import Requirement

    mismatches = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        req = Requirement(line)
        version = importlib.metadata.version(req.name)
        if version not in req.specifier:
            mismatches.append(f"{req.name} {version} (expected {req.specifier})")
        else:
            print(req.name, version, "OK")
    if mismatches:
        raise SystemExit("Reference version mismatch:\n" + "\n".join(mismatches))
    import mne, pyarrow.parquet, matplotlib, pymupdf, requests, torch, torchvision
    from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizerFast

    print("CUDA available", torch.cuda.is_available())


def smoke(cuda):
    import numpy as np
    from boundary import simulate
    from controls import foldset, ridge, scores, unit, metrics

    sp = json.loads(Path("split.json").read_text())["sets"]
    for key, n, n_hold, h in [("T", 200, 120, 8), ("A", 200, 120, 8), ("O", 64, 32, 39)]:
        a = sp[key]
        assert len(a["hold"]) == h and not set(a["hold"]) & set(a["pilot"])
        assert sorted(a["pilot_items"] + a["hold_items"]) == list(range(n))
        assert len(a["hold_items"]) == n_hold
    assert sp["T"]["hold_items"] == sp["A"]["hold_items"]
    for name in ["split.json", "orha_names.json"]:
        normalized = json.loads(Path(name).read_text())
        ref = json.loads((ROOT / "split_hashes.json").read_text())[name]
        assert hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest() == ref
    rng = np.random.default_rng(39827)
    x = rng.normal(size=(32, 17))
    y = unit(rng.normal(size=(32, 512)))
    tr, te = next(foldset(len(x)))
    w = ridge(x, tr, te)
    np.testing.assert_allclose(w.sum(1), 0, atol=1e-12)
    for params in [
        {},
        {"kernel": "rbf"},
        {"method": "eszsl"},
        {"method": "conse"},
        {"lam": 0.1},
        {"lam": 10.0},
    ]:
        result = scores(x, [y], **params)
        assert result.shape == (1, 3) and np.isfinite(result).all()
    assert metrics(np.eye(4))[0] == 1.0 and metrics(np.zeros((4, 4)))[0] == 0.5
    sim = simulate()
    assert sim["max_error"] < 1e-8 and len(sim["ranks"]) == 15
    print("Split, baselines, ties, synthetic ranks and reversal passed.", sim["max_error"])
    if cuda:
        from neural import train

        a = train(x[None], y[None], tr, te, 331)
        assert a.shape == (1, 1, 3) and np.isfinite(a).all()
        print("CUDA MLP passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deps",
        action="store_true",
        help="Check pinned distributions and import the training and rendering stacks.",
    )
    parser.add_argument("--cuda", action="store_true", help="Also fit one tiny contrastive MLP.")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    if args.deps:
        dependencies()
    for folder, cmds in STAGES.values():
        for cmd in cmds:
            for part in cmd.split():
                if part.endswith(".py"):
                    assert (ROOT / folder / part).is_file(), part
    from download_data import HASHES, GROUPS, inputs, url_for

    keys = [k for group in GROUPS for k in inputs(group)]
    assert len(keys) == len(set(keys)) == len(HASHES) and set(keys) == set(HASHES)
    assert all(url_for(k).startswith("https://") for k in keys)
    with tempfile.TemporaryDirectory() as d:
        env = environment(Path(d))
        src = ROOT / "discovery" / "src"
        subprocess.run([sys.executable, "-B", str(src / "split.py")], env=env, cwd=d, check=True)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env["PYTHONPATH"]
        code = f"from smoke_test import smoke; smoke({args.cuda!r})"
        subprocess.run([sys.executable, "-B", "-c", code], env=env, cwd=d, check=True)


if __name__ == "__main__":
    main()
