"""Ablation on the tuning offset delta (paper, Sec. 6).

A separate adapter is fitted for every offset in ``--deltas``, so the same pair
is tuned once per offset.  Each model then generates a single candidate at
``v = 0.5`` - the midpoint of the blend - whose actual conditioning angle is
therefore ``delta / 2``.

Two CLIP metrics are reported, averaged over pairs, for each offset:

    mean       s_bar = (s1 + s2) / 2   (higher = both inputs reflected)
    imbalance  |s1 - s2|               (lower  = balanced, no collapse)

    python scripts/ablate_delta.py --pairs-dir assets/examples --out outputs/ablation
    python scripts/ablate_delta.py --pairs-dir assets/examples --out outputs/ablation --score-only
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from convart.config import load_config, output_dir  # noqa: E402
from convart.imageio import save_image  # noqa: E402
from convart.pipeline import ConvArtPipeline  # noqa: E402
from scripts.batch_pairs import find_pairs  # noqa: E402

DEFAULT_DELTAS = [45, 90, 135, 180]
MIDPOINT = 0.5
DEFAULT_CLIP = "openai/clip-vit-large-patch14"


def generate(config, pairs, deltas, destination, overwrite: bool):
    pipeline = ConvArtPipeline.from_config(config)
    for name, first, second in pairs:
        for delta in deltas:
            out = destination / name / f"delta{delta:03d}.png"
            if out.exists() and not overwrite:
                continue
            print(f"[ablation] {name} delta={delta} ...", flush=True)
            result = pipeline.run(
                first, second, weights=[MIDPOINT], seed=config.seed, delta_deg=float(delta)
            )
            save_image(result.images[0], out)


class ClipScorer:
    def __init__(self, model_name: str, device: str):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).eval().to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def features(self, path):
        from PIL import Image

        inputs = self.processor(images=Image.open(path).convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        feature = self.model.get_image_features(**inputs)
        return torch.nn.functional.normalize(feature, dim=-1)

    @staticmethod
    def similarity(a, b) -> float:
        return float((a * b).sum(-1).item())


def score(pairs, deltas, destination, clip_model: str, device: str):
    scorer = ClipScorer(clip_model, device)
    rows = []
    for name, first, second in pairs:
        f1, f2 = scorer.features(first), scorer.features(second)
        for delta in deltas:
            generated = destination / name / f"delta{delta:03d}.png"
            if not generated.exists():
                continue
            fg = scorer.features(generated)
            s1, s2 = scorer.similarity(fg, f1), scorer.similarity(fg, f2)
            rows.append(
                {
                    "pair": name,
                    "delta": delta,
                    "s1": round(s1, 4),
                    "s2": round(s2, 4),
                    "mean": round((s1 + s2) / 2, 4),
                    "imbalance": round(abs(s1 - s2), 4),
                }
            )

    if not rows:
        raise SystemExit(f"no generated images found under {destination}")

    _write_csv(destination / "clip_scores_per_pair.csv", rows)

    summary = []
    for delta in deltas:
        subset = [r for r in rows if r["delta"] == delta]
        if not subset:
            continue
        summary.append(
            {
                "delta": delta,
                "n_pairs": len(subset),
                "mean": round(sum(r["mean"] for r in subset) / len(subset), 4),
                "imbalance": round(sum(r["imbalance"] for r in subset) / len(subset), 4),
            }
        )
    _write_csv(destination / "clip_scores_summary.csv", summary)

    print(f"\n{'delta':>8} {'n':>4} {'mean s_bar (up)':>16} {'imbalance (down)':>18}")
    for row in summary:
        label = f"{row['delta']}*" if row["delta"] == 90 else str(row["delta"])
        print(f"{label:>8} {row['n_pairs']:>4} {row['mean']:>16.3f} {row['imbalance']:>18.3f}")
    print("\n* orthogonal offset (ours)")
    print(f"wrote {destination / 'clip_scores_summary.csv'}")


def _write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs-dir", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--deltas", nargs="+", type=int, default=DEFAULT_DELTAS)
    parser.add_argument("--clip-model", default=DEFAULT_CLIP)
    parser.add_argument("--score-only", action="store_true", help="skip generation")
    parser.add_argument("--overwrite", action="store_true")
    args, overrides = parser.parse_known_args()

    config = load_config(args.config, cli_args=overrides)
    destination = Path(args.out) if args.out else output_dir(config) / "ablation"
    pairs = list(find_pairs(Path(args.pairs_dir)))
    if not pairs:
        raise SystemExit(f"no 01/02 image pairs found under {args.pairs_dir}")

    if not args.score_only:
        generate(config, pairs, args.deltas, destination, args.overwrite)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    score(pairs, args.deltas, destination, args.clip_model, device)


if __name__ == "__main__":
    main()
