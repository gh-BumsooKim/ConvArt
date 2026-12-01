"""Synthesize candidates from one input pair.

    python scripts/run_pair.py assets/examples/globe_8ball/01.png \
                               assets/examples/globe_8ball/02.png

Any config key can be overridden inline::

    python scripts/run_pair.py a.png b.png sampling.num_candidates=8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from convart.config import load_config, output_dir  # noqa: E402
from convart.imageio import save_image  # noqa: E402
from convart.pipeline import ConvArtPipeline  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image1", help="first input image")
    parser.add_argument("image2", help="second input image")
    parser.add_argument("--config", default=None, help="config file (default: configs/convart.yaml)")
    parser.add_argument("--out", default=None, help="output directory (default: <output.dir>/<name>)")
    parser.add_argument("--name", default=None, help="run name (default: derived from the inputs)")
    parser.add_argument("--seed", type=int, default=None, help="-1 or omitted for a random seed")
    parser.add_argument("--num-candidates", type=int, default=None)
    parser.add_argument(
        "--delta",
        type=float,
        default=None,
        help="tuning offset in degrees (paper ablation; default 90 = orthogonal)",
    )
    parser.add_argument("--save-lora", action="store_true", help="also write the per-pair adapter")
    return parser.parse_known_args()


def main():
    args, overrides = parse_args()
    config = load_config(args.config, cli_args=overrides)

    if args.num_candidates is not None:
        config.sampling.num_candidates = args.num_candidates
    if args.seed is not None:
        config.seed = args.seed

    name = args.name or f"{Path(args.image1).parent.name or 'pair'}"
    destination = Path(args.out) if args.out else output_dir(config) / name
    destination.mkdir(parents=True, exist_ok=True)

    print("[ConvArt] loading backbone ...")
    pipeline = ConvArtPipeline.from_config(config)

    print(f"[ConvArt] tuning on the pair and sampling {config.sampling.num_candidates} candidates ...")
    result = pipeline.run(
        args.image1,
        args.image2,
        seed=config.seed,
        delta_deg=args.delta,
        lora_path=(destination / "lora.ckpt") if (args.save_lora or config.output.save_lora) else None,
    )

    result.save(
        destination,
        grid_columns=int(config.output.grid_columns),
        save_grid=bool(config.output.save_grid),
    )
    save_image((result.inputs[0] + 1) / 2, destination / "input_01.png")
    save_image((result.inputs[1] + 1) / 2, destination / "input_02.png")

    manifest = {
        "inputs": [str(args.image1), str(args.image2)],
        "seed": result.seed,
        "weights": result.weights,
        "tune_seconds": round(result.tune_seconds, 2),
        "sample_seconds": round(result.sample_seconds, 2),
        **result.metadata,
    }
    (destination / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[ConvArt] tuning {result.tune_seconds:.1f}s, "
        f"sampling {result.sample_seconds:.1f}s, seed {result.seed}"
    )
    print(f"[ConvArt] wrote {destination}")


if __name__ == "__main__":
    main()
