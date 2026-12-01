"""Run ConvArt over a directory of input pairs.

Each subdirectory must contain two images named ``01.*`` and ``02.*``::

    pairs/
      globe_8ball/{01.png, 02.png}
      house_castle/{01.png, 02.png}

    python scripts/batch_pairs.py --pairs-dir assets/examples --out outputs/batch

The backbone is loaded once and reused; each pair gets its own adapter, which
is discarded before the next one.  Finished pairs are skipped on a re-run.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from convart.config import load_config, output_dir  # noqa: E402
from convart.imageio import save_image  # noqa: E402
from convart.pipeline import ConvArtPipeline  # noqa: E402

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def find_pairs(root: Path):
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        first = _one(directory, "01")
        second = _one(directory, "02")
        if first and second:
            yield directory.name, first, second


def _one(directory: Path, stem: str):
    for suffix in IMAGE_SUFFIXES:
        candidate = directory / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs-dir", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--only", nargs="*", default=None, help="limit to these pair names")
    parser.add_argument("--overwrite", action="store_true")
    args, overrides = parser.parse_known_args()

    config = load_config(args.config, cli_args=overrides)
    if args.seed is not None:
        config.seed = args.seed

    pairs_dir = Path(args.pairs_dir)
    destination_root = Path(args.out) if args.out else output_dir(config) / "batch"
    destination_root.mkdir(parents=True, exist_ok=True)

    pairs = list(find_pairs(pairs_dir))
    if args.only:
        wanted = set(args.only)
        pairs = [p for p in pairs if p[0] in wanted]
    if not pairs:
        raise SystemExit(f"no 01/02 image pairs found under {pairs_dir}")

    print(f"[ConvArt] {len(pairs)} pair(s); loading backbone ...")
    pipeline = ConvArtPipeline.from_config(config)

    failures = []
    for index, (name, first, second) in enumerate(pairs, start=1):
        destination = destination_root / name
        if (destination / "candidates.png").exists() and not args.overwrite:
            print(f"[{index}/{len(pairs)}] {name}: already done, skipping")
            continue
        print(f"[{index}/{len(pairs)}] {name} ...", flush=True)
        try:
            result = pipeline.run(first, second, seed=config.seed)
        except Exception:
            failures.append(name)
            traceback.print_exc()
            continue

        result.save(
            destination,
            grid_columns=int(config.output.grid_columns),
            save_grid=bool(config.output.save_grid),
        )
        save_image((result.inputs[0] + 1) / 2, destination / "input_01.png")
        save_image((result.inputs[1] + 1) / 2, destination / "input_02.png")
        (destination / "run.json").write_text(
            json.dumps(
                {
                    "inputs": [str(first), str(second)],
                    "seed": result.seed,
                    "weights": result.weights,
                    "tune_seconds": round(result.tune_seconds, 2),
                    "sample_seconds": round(result.sample_seconds, 2),
                    **result.metadata,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"[ConvArt] wrote {destination_root}")
    if failures:
        print(f"[ConvArt] {len(failures)} pair(s) failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
