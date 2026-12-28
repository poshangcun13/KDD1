"""Validate EEG headers and category order and build the local stimulus inventory."""

from pathlib import Path
import csv, json, zipfile, io, re, hashlib
from PIL import Image, ImageDraw
import numpy as np
import os

D = (
    Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[2] / "data"))
    .expanduser()
    .resolve()
)
T = D / "THINGS-EEG2_NEMAR_v1.1.1"
A = D / "Alljoined_NEMAR_v1.0.2"
O = D / "ORHA_ds005363"


def read(f):
    with open(f, encoding="utf-8-sig") as h:
        return list(csv.DictReader(h, delimiter="\t"))


if __name__ == "__main__":
    z = zipfile.ZipFile(D / "ORHA_Stimuli_OSF/stimuli.zip")
    sheet = Image.new("RGB", (8 * 108, 8 * 126), "white")
    for i in range(64):
        x = i % 8 * 108
        y = i // 8 * 126
        sheet.paste(
            Image.open(io.BytesIO(z.read("stimuli/%d.jpg" % (i + 1)))).resize((108, 108)), (x, y)
        )
        ImageDraw.Draw(sheet).text((x + 3, y + 108), str(i + 1), fill="black")
    sheet.save("cache/orha_inventory.png")
    z = zipfile.ZipFile(T / "stimuli/test_images.zip")
    labels = [
        s.split("/")[1].split("_", 1)[1].replace("_", " ")
        for s in sorted(z.namelist())
        if s.endswith(".jpg")
    ]
    print(len(labels), labels)
    for r in read(next((T / "sub-01").rglob("*test_events.tsv"))):
        if r["trial_type"] == "image" and 1 <= int(r["value"]) <= 200:
            assert labels[int(r["value"]) - 1] == r["category_name"].split("_", 1)[1].replace(
                "_", " "
            )
    assert len(labels) == 200
    Path("things_names.json").write_text(json.dumps(labels, indent=1))
    import mne

    for p in [
        next((A / "sub-01").rglob("*.edf")),
        next((T / "sub-01").rglob("*test_eeg.bdf")),
        next((O / "sub-101").rglob("*.vhdr")),
    ]:
        r = mne.io.read_raw(p, verbose="ERROR")
        print(p.name, r.info["sfreq"], r.ch_names)
    for f in sorted((A / "sub-01").rglob("*events.tsv")):
        rows = read(f)
        if rows[0]["trial_type"] == "stim_test":
            print(f.name, len(rows), sum(r["trial_type"] == "stim_test" for r in rows))
