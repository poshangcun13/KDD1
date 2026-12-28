from eeg import Counter, O, Path, get, hashlib, json, read, split


def check():
    report = {}
    for s in split["O"]["hold"]:
        f = next((O / f"sub-{s}").rglob("*.eeg"))
        r = read(f.with_name(f.stem.removesuffix("_eeg") + "_events.tsv"))
        n = f.stat().st_size // 128
        c = Counter(
            int(i["trial_type"][10:]) - 1
            for i in r
            if i["trial_type"].startswith("Stimulus/S") and 250 < int(i["sample"]) < n - 500
        )
        ct = [c[j] for j in split["O"]["hold_items"]]
        ok = min(ct) >= 2
        report[s] = dict(
            n=n,
            final_event=int(r[-1]["sample"]),
            partial_bytes=f.stat().st_size % 128,
            min_count=min(ct),
            max_count=max(ct),
            counts=ct,
            ok=ok,
        )
        if not ok:
            report[s]["md5"] = hashlib.md5(f.read_bytes()).hexdigest()
    assert [s for s in report if not report[s]["ok"]] == [106, 205]
    Path("results/orha_qc.json").write_text(json.dumps(report, indent=1))
    split["O"]["hold"][:] = [s for s, row in report.items() if row["ok"]]


if __name__ == "__main__":
    check()
    for s in split["O"]["hold"]:
        get("O", s, "hold")
