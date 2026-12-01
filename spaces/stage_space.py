"""Stage this repository as a Hugging Face Space.

Copies the files the Space needs into a clean directory, swapping in the
Space's own ``README.md`` (the YAML front matter Hugging Face reads) and
``requirements.txt``.  Weights, outputs and local config never travel.

    python spaces/stage_space.py --out /tmp/convart-space

Then push that directory to the Space; see spaces/DEPLOY.md.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Copied verbatim into the Space.
INCLUDE = [
    "app.py",
    "convart",
    "configs",
    "assets/examples",
    "LICENSE",
    "NOTICE.md",
    "licenses",
]

#: Taken from spaces/ instead of the repository root.
OVERRIDE = {
    "README.md": "spaces/README.md",
    "requirements.txt": "spaces/requirements.txt",
}

#: Never copied, wherever they appear.
EXCLUDE_NAMES = {"__pycache__", "local.yaml", ".DS_Store"}
EXCLUDE_SUFFIXES = {".ckpt", ".safetensors", ".pt", ".pth", ".pyc", ".log"}


def _ignore(directory, names):
    skipped = []
    for name in names:
        if name in EXCLUDE_NAMES or Path(name).suffix in EXCLUDE_SUFFIXES:
            skipped.append(name)
    return skipped


def stage(destination: Path, force: bool) -> Path:
    if destination.exists():
        if not force and any(destination.iterdir()):
            raise SystemExit(f"{destination} is not empty; pass --force to overwrite")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)

    for relative in INCLUDE:
        source = ROOT / relative
        target = destination / relative
        if not source.exists():
            print(f"  skip   {relative} (missing)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=_ignore)
        else:
            shutil.copy2(source, target)
        print(f"  copy   {relative}")

    for target_name, source_relative in OVERRIDE.items():
        shutil.copy2(ROOT / source_relative, destination / target_name)
        print(f"  write  {target_name}  (from {source_relative})")

    leaked = [
        p for p in destination.rglob("*")
        if p.is_file() and (p.suffix in EXCLUDE_SUFFIXES or p.name in EXCLUDE_NAMES)
    ]
    if leaked:
        raise SystemExit("refusing to stage, excluded files present:\n  " + "\n  ".join(map(str, leaked)))

    total = sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())
    print(f"\nstaged {destination}  ({total / 1e6:.1f} MB)")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    stage(args.out, args.force)


if __name__ == "__main__":
    main()
