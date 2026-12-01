"""Render each example pair's candidate sweep and store it beside the inputs.

The Gradio app serves these on an example click instead of running the model,
which matters on a Hugging Face Space: the free ZeroGPU allowance is a few
minutes a day shared by everyone who opens it, and a visitor clicking an
example to see what ConvArt does should not spend any of it.

    python tools/precompute_examples.py

Writes ``assets/examples/<pair>/precomputed/`` with one WebP per condition
weight and a ``meta.json`` recording the settings and timings.  Re-run it
whenever the examples, the defaults or the checkpoint change.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from convart.conditioning import uniform_weights  # noqa: E402
from convart.config import ROOT, load_config  # noqa: E402
from convart.imageio import to_numpy  # noqa: E402
from convart.pipeline import ConvArtPipeline, resolve_seed  # noqa: E402


def precompute(examples_dir: Path, seed: int, num_candidates: int, quality: int,
               only=None) -> None:
    config = load_config()
    pipeline = ConvArtPipeline.from_config(config)
    print(f"[examples] backbone on {pipeline.backbone.device}", flush=True)
    weights = uniform_weights(
        num_candidates, float(config.sampling.v_min), float(config.sampling.v_max)
    )

    pairs = sorted(p for p in examples_dir.iterdir() if p.is_dir())
    if only:
        wanted = set(only)
        pairs = [p for p in pairs if p.name in wanted]
        missing = wanted - {p.name for p in pairs}
        if missing:
            raise SystemExit("no such pair: " + ", ".join(sorted(missing)))
    for pair in pairs:
        first, second = pair / "01.png", pair / "02.png"
        if not (first.exists() and second.exists()):
            print(f"[examples] skip {pair.name}: needs 01.png and 02.png", flush=True)
            continue

        destination = pair / "precomputed"
        destination.mkdir(exist_ok=True)
        resolve_seed(seed)
        inputs = pipeline.prepare_inputs(first, second)
        tune_seconds = pipeline.tune(inputs)
        started = time.perf_counter()
        images = pipeline.sample(inputs, weights)
        sample_seconds = time.perf_counter() - started
        pipeline.reset()

        candidates = []
        for weight, image in zip(weights, images):
            name = "v%03d.webp" % round(weight * 100)
            # to_numpy already returns uint8 in [0, 255]; scaling it again wraps.
            Image.fromarray(to_numpy(image)).save(
                destination / name, quality=quality, method=6
            )
            candidates.append({"file": name, "caption": f"v = {weight:.2f}"})

        (destination / "meta.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "guidance_scale": float(config.sampling.guidance_scale),
                    "candidates": candidates,
                    "tune_seconds": round(tune_seconds, 1),
                    "sample_seconds": round(sample_seconds, 1),
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        print(
            f"[examples] {pair.name:<22} tune {tune_seconds:5.1f}s  "
            f"sample {sample_seconds:5.1f}s  -> {len(candidates)} candidates",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--examples-dir", type=Path, default=ROOT / "assets" / "examples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--quality", type=int, default=90, help="WebP quality")
    parser.add_argument("--only", nargs="+", metavar="PAIR",
                        help="redo only these pairs, by directory name")
    args = parser.parse_args()
    precompute(args.examples_dir, args.seed, args.num_candidates, args.quality, args.only)


if __name__ == "__main__":
    main()
