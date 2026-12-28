"""Fetch just the raw files and CLIP snapshots used by the experiments."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import requests

HOME = Path(__file__).resolve().parent
HASHES = json.loads((HOME / "checksums.json").read_text(encoding="utf8"))["sha256"]
GROUPS = ("things", "alljoined", "orha", "models", "coco", "flickr", "sts")
HUB = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
MODELS = {
    "clip_b32": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
    "clip_b16": ("openai/clip-vit-base-patch16", "57c216476eefef5ab752ec549e440a49ae4ae5f3"),
}
FLICKR = "datasets/lmms-lab-encoder/flickr30k/resolve/765d117f3eec816f2bfdc2d73ebb50a6f77b86a4/data"
T = "THINGS-EEG2_NEMAR_v1.1.1"
A = "Alljoined_NEMAR_v1.0.2"
O = "ORHA_ds005363"
VIS = "CrossModalAudit"


def inputs(group):
    if group == "things":
        yield f"{T}/stimuli/test_images.zip"
        for i in range(1, 11):
            for suffix in ("eeg.bdf", "events.tsv"):
                yield f"{T}/sub-{i:02d}/ses-01/eeg/sub-{i:02d}_ses-01_task-test_{suffix}"
    if group == "alljoined":
        for i in range(1, 11):
            for j in (1, 2):
                s = f"sub-{i:02d}"
                t = f"ses-{j:02d}"
                for run in range(1, 5):
                    for suffix in ("eeg.edf", "events.tsv"):
                        yield f"{A}/{s}/{t}/eeg/{s}_{t}_task-images_run-{run:02d}_{suffix}"
    if group == "orha":
        yield "ORHA_Stimuli_OSF/stimuli.zip"
        for i in [*range(101, 122), *range(201, 223)]:
            for suffix in ("eeg.vhdr", "eeg.vmrk", "eeg.eeg", "events.tsv"):
                yield f"{O}/sub-{i}/ses-01/eeg/sub-{i}_ses-01_task-objrecog_{suffix}"
    if group == "models":
        for model in ("clip_b32", "clip_b16"):
            for name in (
                "config.json",
                "merges.txt",
                "preprocessor_config.json",
                "pytorch_model.bin",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
            ):
                yield f"{VIS}/models/{model}/{name}"
    if group == "coco":
        for name in ("val2017.zip", "captions_val2017.json"):
            yield f"{VIS}/COCO2017/{name}"
    if group == "flickr":
        for part in range(9):
            yield f"{VIS}/Flickr30k/test-{part:05d}-of-00009.parquet"
    if group == "sts":
        yield f"{VIS}/stsbenchmark.tsv.gz"


def url_for(key):
    folder, path = key.split("/", 1)
    if folder == T:
        return "https://data.nemar.org/nm000232/v1.1.1/" + path
    if folder == A:
        return "https://data.nemar.org/nm000134/v1.0.2/" + path
    if folder == O:
        return "https://openneuro.org/crn/datasets/ds005363/snapshots/1.0.0/files/" + path.replace(
            "/", ":"
        )
    if folder == "ORHA_Stimuli_OSF":
        return "https://osf.io/download/3mwje/"
    if path == "stsbenchmark.tsv.gz":
        return "https://sbert.net/datasets/stsbenchmark.tsv.gz"
    if path == "COCO2017/val2017.zip":
        return COCO + "/zips/val2017.zip"
    if path == "COCO2017/captions_val2017.json":
        return COCO + "/annotations/annotations_trainval2017.zip"
    if path.startswith("Flickr30k/"):
        return f"{HUB}/{FLICKR}/{Path(path).name}"
    if path.startswith("models/"):
        _, model, file = path.split("/")
        repo, rev = MODELS[model]
        return f"{HUB}/{repo}/resolve/{rev}/{file}"
    raise KeyError(key)


def validate(file, key):
    with file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != HASHES[key]:
        raise ValueError(
            f"SHA-256 mismatch for {key}. Check the dataset version and the downloaded bytes."
        )


def download(root, key, session):
    dest = root / key
    if dest.exists():
        validate(dest, key)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as name:
        payload = Path(name) / "download"
        with session.get(url_for(key), stream=True, timeout=(30, 180)) as reply:
            reply.raise_for_status()
            if reply.status_code != 200:
                raise OSError(f"Incomplete response ({reply.status_code}) for {key}")
            with payload.open("wb") as f:
                for chunk in reply.iter_content(1024 * 1024):
                    f.write(chunk)
        if key.endswith("captions_val2017.json"):
            with zipfile.ZipFile(payload) as archive:
                raw = archive.read("annotations/captions_val2017.json")
            payload.write_bytes(raw)
        validate(payload, key)
        if dest.exists():
            raise FileExistsError(dest)
        payload.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=[*GROUPS, "all"])
    parser.add_argument(
        "--data-root", type=Path, default=Path(os.environ.get("DATA_ROOT", HOME / "data"))
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Read and hash local inputs only.")
    mode.add_argument(
        "--list", action="store_true", help="Print expected relative paths and sources."
    )
    args = parser.parse_args()
    root = args.data_root.expanduser().resolve()
    groups = GROUPS if "all" in args.groups else args.groups
    keys = [name for group in groups for name in inputs(group)]
    if len(keys) != len(set(keys)) or not set(keys) <= set(HASHES):
        raise ValueError("Duplicate group or missing reference digests.")
    with requests.Session() as session:
        for i, key in enumerate(keys, 1):
            if args.list:
                print(key, url_for(key))
                continue
            print(f"[{i}/{len(keys)}] {key}", flush=True)
            if args.verify:
                validate(root / key, key)
            else:
                download(root, key, session)
    if not args.list:
        print(f"Verified {len(keys)} inputs.")


if __name__ == "__main__":
    main()
