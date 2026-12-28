"""Compare displayed table cells to the reference and optionally validate the figure files."""

from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def figure_labels(number, tables):
    """Read displayed values from the same rows that were checked against the paper."""
    if number == 3:
        return [
            "Path position",
            "Pair accuracy (%)",
            "Detection rate (%)",
            "THINGS-EEG2",
            "ORHA",
            "Eight two-label probes",
            "Direct",
            "Ridge",
            "MLP",
            "T probes",
            "O probes",
        ]

    primary = tables["primary"]
    if number == 2:
        names = {"T": "THINGS-EEG2", "A": "Alljoined", "O": "ORHA"}
        return ["Original", "Positive", "Reverse", "Pair accuracy (%)"] + [
            label
            for row in primary
            for label in (f"{names[row[0]]} (n={row[1]})", f"{row[6]} pp {row[7]}")
        ]

    labels = ["Preserving 320 mixture scores", "Certifying the original winner"]
    labels.extend(f"{row[0]} +{row[6]}" for row in primary)
    labels.extend(f"{row[0]} {row[-1]}" for row in tables["preserved"])
    coverage = next(row for row in tables["coverage"] if row[0] == "$10^{-5}$")
    labels.extend(f"{row[0]} {coverage[i]}" for i, row in enumerate(primary, 1))
    return labels


def check_figure(path, number, width, height, tables):
    import pymupdf

    if not path.is_file():
        return "missing"
    try:
        with pymupdf.open(path) as doc:
            if len(doc) != 1 or not doc.is_pdf or doc.needs_pass:
                return "expected a single readable PDF page"
            page = doc[0]
            if abs(page.rect.width - width) >= 1 or abs(page.rect.height - height) >= 1:
                return "unexpected page size"
            if number == 1 and len(page.get_images()) < 6:
                return "missing image assets"
            text = "".join(page.get_text().split())
    except (OSError, RuntimeError, ValueError, pymupdf.FileDataError) as exc:
        return f"unreadable PDF ({exc})"
    try:
        labels = figure_labels(number, tables)
    except (KeyError, IndexError, StopIteration):
        return "check the required table rows first"
    missing = [label for label in labels if "".join(label.split()) not in text]
    return "missing labels: " + ", ".join(missing) if missing else "match"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Also check PDF structure, labels and displayed cohort values.",
    )
    args = parser.parse_args()
    reference = json.loads((ROOT / "table_hashes.json").read_text(encoding="utf8"))
    out = ROOT / "artifacts"
    errors = []
    tables = {}
    for number, (name, expected) in enumerate(reference.items(), 1):
        p = out / "tables" / (name + ".tex")
        status = "missing"
        if p.is_file():
            raw = p.read_text(encoding="utf-8-sig")
            cells = " ".join(raw.split())
            if name in ("primary", "preserved", "coverage"):
                tables[name] = [
                    [cell.strip() for cell in row.split("&")]
                    for row in raw.split(r"\\")
                    if row.strip()
                ]
            status = (
                "match" if hashlib.sha256(cells.encode()).hexdigest() == expected else "different"
            )
        label = f"Table {number} ({name})"
        print(label, status)
        if status != "match":
            errors.append(label)
    if args.figures:
        for number, (name, width, height) in enumerate(
            [("framework", 486, 288), ("subjects", 490.8, 164.72), ("path", 495.94, 153.72)], 1
        ):
            label = f"Figure {number} ({name})"
            status = check_figure(out / "figures" / (name + ".pdf"), number, width, height, tables)
            print(label, status)
            if status != "match":
                errors.append(label)
    if errors:
        raise SystemExit(
            "Inspect the following outputs against the paper and unrounded results\n"
            + "\n".join(errors)
        )


if __name__ == "__main__":
    main()
