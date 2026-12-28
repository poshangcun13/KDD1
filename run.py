"""Run the paper pipeline from any working directory."""

from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
# Commands retain the working directories and ordering of the original experiments.
STAGES = {
    "prepare": ("discovery", ["src/inventory.py", "src/split.py", "src/freeze.py"]),
    "pilot": (
        "discovery",
        [
            "src/encode.py b32 b16",
            "src/eeg.py pilot T A O",
            "src/pilot.py",
            "src/edit.py",
            "src/transfer.py",
            "src/gauge.py",
        ],
    ),
    "eeg": (
        "discovery",
        [
            "src/confirm.py models",
            "src/eeg.py hold T A",
            "src/check_hold.py",
            *["src/verified.py src/" + s + ".py" for s in ("confirm", "controls", "neural")],
        ],
    ),
    "checks": (
        "discovery",
        [
            "src/boundary.py",
            "src/language.py",
            "src/pair_edit.py pilot",
            "src/independent.py",
            "src/replicate.py",
            "src/probe.py",
            "src/cone.py",
            "src/decompose.py",
            "src/summaries.py",
        ],
    ),
    "captions": (
        "benchmarks",
        [
            "src/prepare.py",
            "src/features.py b32 b16",
            "src/fit_external.py",
            "src/repair.py",
            "src/levels.py prefix",
            "src/levels.py coco",
            "src/levels.py flickr",
            "src/captions.py",
        ],
    ),
    "probes": (
        "benchmarks",
        [
            "src/branches.py T",
            "src/branches.py O",
            "src/controls_more.py coco flickr",
            "src/curve.py path nn",
            "src/probes.py",
        ],
    ),
    "starts": (
        "benchmarks",
        [
            cmd
            for k in "TO"
            for cmd in [
                f"src/signmatch.py {k}",
                f"src/bilateral.py {k} undamped",
                f"src/bilateral.py {k}",
            ]
        ]
        + ["src/verify_geometry.py"],
    ),
    "matched": (
        "matched",
        ["fit.py", "review.py audit", "review.py evaluate", "check_primal.py", "extra_check.py"],
    ),
    "decisions": (
        "decisions",
        [
            "fresh.py",
            "external.py",
            "fixed_folds.py T",
            "fixed_folds.py O",
            "fixed_folds.py score",
            "shared_geometry.py T",
            "shared_geometry.py O",
            "shared_transfer.py",
            "certify.py",
            "direct.py",
            "design_probes.py TAO",
            "probe_cases.py TAO",
            "detection.py",
            "stress.py T",
            "stress.py O",
            "stress.py score",
            "fresh_starts.py T",
            "fresh_starts.py O",
            "fresh_starts.py score",
            "audit.py",
        ],
    ),
    "tables": (
        "reporting",
        [
            "evidence.py",
            "event_check.py",
            "language_check.py",
            "present.py",
            "check_visibility.py",
            "tables.py",
            "matched_tables.py",
            "probe_cost.py",
            "metrics/metrics.py",
            "width/expand.py",
        ],
    ),
    "figures": (
        "reporting",
        [
            "plot_subjects.py",
            "plot_path.py",
            "framework/extract.py",
            "framework/photos.py",
            "framework/render.py",
        ],
    ),
}
OUTPUTS = [
    "discovery/cache",
    "discovery/results",
    "discovery/checkpoints",
    "benchmarks/data",
    "benchmarks/cache",
    "benchmarks/results",
    "matched/cache",
    "matched/results",
    "decisions/run",
    "artifacts/checks",
    "artifacts/tables",
    "artifacts/figures",
]


def environment(data_root):
    env = os.environ.copy()
    imports = [str(ROOT / part / "src") for part in ("benchmarks", "discovery")]
    if env.get("PYTHONPATH"):
        imports.append(env["PYTHONPATH"])
    env.update(
        DATA_ROOT=str(data_root),
        PYTHONPATH=os.pathsep.join(imports),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        NUMEXPR_NUM_THREADS="2",
        MPLBACKEND="Agg",
    )
    # Subprocesses change directory. Resolve user-supplied paths at the entry point.
    for key in ("FIGURE_FONT_DIR", "FIGURE_BROWSER"):
        if env.get(key):
            path = Path(env[key]).expanduser()
            if key == "FIGURE_FONT_DIR" or path.is_file():
                env[key] = str(path.resolve())
    env.pop("PYTHONOPTIMIZE", None)
    return env


def check_inputs(data_root):
    from download_data import GROUPS, inputs

    missing = {
        group: [k for k in inputs(group) if not (data_root / k).is_file()] for group in GROUPS
    }
    groups = [group for group, paths in missing.items() if paths]
    if groups:
        details = "\n".join(
            f"  {g}: {len(missing[g])} missing, e.g. {missing[g][0]}" for g in groups
        )
        raise SystemExit(
            f"Missing inputs under {data_root}\n{details}\n"
            f"Check --data-root or run python -B download_data.py {' '.join(groups)} "
            f'--data-root "{data_root}"'
        )


def check_rendering(env):
    browser = env.get("FIGURE_BROWSER")
    names = [browser] if browser else ["chrome", "chromium", "google-chrome", "msedge"]
    if not any(shutil.which(name) for name in names):
        raise SystemExit("Set FIGURE_BROWSER to a Chrome, Edge or Chromium executable.")
    if env.get("FIGURE_FONT_DIR"):
        font_dir = Path(env["FIGURE_FONT_DIR"])
        for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
            if not (font_dir / name).is_file():
                raise SystemExit(f"Missing {name} in FIGURE_FONT_DIR ({font_dir}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=[*STAGES, "all"])
    parser.add_argument(
        "--data-root", type=Path, default=Path(os.environ.get("DATA_ROOT", ROOT / "data"))
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Check the command list without running experiments."
    )
    args = parser.parse_args()
    if "all" in args.stages and len(args.stages) > 1:
        parser.error("Pass all alone or specify an ordered list of stages.")
    stages = list(STAGES) if args.stages == ["all"] else args.stages
    env = environment(args.data_root.expanduser().resolve())
    if not args.dry_run:
        if "prepare" in stages and (ROOT / "discovery/checkpoints/freeze.json").exists():
            parser.error(
                "This copy already has a split lock. Continue with the next stage or start in a fresh copy."
            )
        if "matched" in stages and (ROOT / "matched/results/geometry.json").exists():
            parser.error("Matched geometry is already present. Use a fresh copy for a new fit.")
        if args.stages == ["all"]:
            check_inputs(Path(env["DATA_ROOT"]))
        if "figures" in stages:
            check_rendering(env)
        for d in OUTPUTS:
            (ROOT / d).mkdir(parents=True, exist_ok=True)
    for stage in stages:
        folder, commands = STAGES[stage]
        cwd = ROOT / folder
        for line in commands:
            argv = line.split()
            for token in argv:
                if token.endswith(".py") and not (cwd / token).is_file():
                    raise FileNotFoundError(token)
            print(f"[{stage}] {folder} / {line}", flush=True)
            if not args.dry_run:
                subprocess.run([sys.executable, "-B", "-u", *argv], cwd=cwd, env=env, check=True)


if __name__ == "__main__":
    main()
