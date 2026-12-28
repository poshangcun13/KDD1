from pathlib import Path
import hashlib, json

# Check the partition and the order of both label lists before committing a run.
reference = json.loads(Path("../split_hashes.json").read_text(encoding="utf8"))
for name, expected in reference.items():
    values = json.loads(Path(name).read_text(encoding="utf8"))
    normalized = json.dumps(values, sort_keys=True).encode()
    if hashlib.sha256(normalized).hexdigest() != expected:
        raise SystemExit(f"{name} differs from the paper. Check input versions and item order.")

paths = [
    "../seeds.json",
    "split.json",
    "orha_names.json",
    "things_names.json",
    "src/core.py",
    "src/gauge.py",
    "src/edit.py",
    "src/eeg.py",
    "src/transfer.py",
    "src/encode.py",
    "src/confirm.py",
]
with open("checkpoints/freeze.json", "x") as out:
    json.dump(
        dict(sha256={s: hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in paths}),
        out,
        indent=1,
    )
