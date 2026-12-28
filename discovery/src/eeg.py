"""Read event-aligned posterior channels, reference, baseline and bin each retained epoch."""

from inventory import A, O, Path, T, hashlib, json, np, read
import sys, mne
from collections import Counter

split = json.loads(Path("split.json").read_text())["sets"]
channels = "P1 P3 P5 P7 PO7 PO3 O1 Pz POz Oz O2 PO4 PO8 P8 P6 P4 P2".split()


def get(k, s, stage):
    path = Path(f"cache/{stage}_{k}{s}.npz")
    if path.exists():
        return
    fold = split[k]
    inds = np.sort(fold[stage + "_items"])
    if k == "T":
        files = sorted((T / f"sub-{s:02d}" / "ses-01").rglob("*test_eeg.bdf"))
    if k == "A":
        files = sorted(
            f for f in (A / f"sub-{s:02d}").rglob("*.edf") if int(f.name.split("run-")[1][:2]) <= 4
        )
    if k == "O":
        files = sorted((O / f"sub-{s}").rglob("*.vhdr"))
    assert len(files) == dict(A=8, T=1, O=1)[k]
    yy = []
    xx = []
    rr = []
    ss = []
    audit = []
    for j, f in enumerate(files):
        r = mne.io.read_raw(f, verbose="ERROR")
        sf = r.info["sfreq"]
        assert sf == dict(A=256, T=1000, O=1000)[k]
        csvfile = f.with_name(f.stem.removesuffix("_eeg") + "_events.tsv")
        ev = read(csvfile)
        on = []
        lab = []
        run = []
        ru = 0
        for e in ev:
            tr = e["trial_type"]
            if k == "T":
                if tr != "image":
                    continue
                y = int(e["value"]) - 1
                ru = int(e["block"])
                assert 0 <= y < 200
            if k == "A":
                if tr != "stim_test":
                    continue
                y = int(e["value"]) - 16540
                assert 0 <= y < 200
                ru = j + 1
            if k == "O":
                if not tr.startswith("Stimulus/S"):
                    continue
                no = int(tr[10:])
                if 101 <= no <= 108:
                    ru = no - 100
                y = no - 1
                if not 0 <= y < 64:
                    continue
            t = int(e["sample"])
            assert abs(float(e["onset"]) * sf - t) < 1.1
            if y in inds and t > 0.25 * sf and t + 0.5 * sf < r.n_times:
                lab.append(y)
                on.append(t)
                run.append(ru)
        assert len(set(on)) == len(on)
        # 40-ms windows (-200 through +480); onset-relative time only, no zero-phase filtering
        edges = np.rint(np.arange(-200, 481, 40) * sf / 1000).astype(int)
        data = r.get_data(picks=channels).astype(np.float32) * 1e6
        block = []
        for a, b in zip(edges[:-1], edges[1:]):
            block.append(data[:, np.array(on)[:, None] + np.arange(a, b)].mean(2).T)
        x = np.stack(block, axis=2)
        x -= x.mean(1, keepdims=True)
        x -= x[:, :, :5].mean(2, keepdims=True)
        assert np.isfinite(x).all()
        xx.append(x)
        yy.extend(lab)
        rr.extend(run)
        ss.extend(on)
        audit.append([f.name, len(on), int(r.n_times), len(set(lab)), int(sf)])
        del data
    assert set(yy) == set(inds), set(inds) - set(yy)
    x = np.concatenate(xx)
    counts = list(Counter(yy).values())
    print(
        stage,
        k,
        s,
        x.shape,
        min(counts),
        max(counts),
        np.percentile(abs(x), [50, 95, 99, 100]),
        flush=True,
    )
    np.savez(path, x=x, y=yy, run=rr, sample=ss, audit=json.dumps(audit))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "hold":
        assert Path("checkpoints/freeze.json").exists()
    for k in sys.argv[2:]:
        for s in split[k][stage]:
            get(k, s, stage)
