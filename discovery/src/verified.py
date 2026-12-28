"""Apply the event-count inclusion rule before evaluating held-out data."""

import sys, runpy, json
from pathlib import Path
import core


def apply_qc():
    qc = json.loads(Path("results/orha_qc.json").read_text())
    for k in core.sp:
        if k == "O":
            core.sp[k]["hold"][:] = [s for s in core.sp[k]["hold"] if qc[str(s)]["ok"]]
        for s in core.sp[k]["hold"]:
            a = core.np.load(f"cache/hold_{k}{s}.npz")["y"]
            assert min((a == j).sum() for j in core.sp[k]["hold_items"]) >= 2


if __name__ == "__main__":
    apply_qc()
    runpy.run_path(sys.argv[1], run_name="__main__")
