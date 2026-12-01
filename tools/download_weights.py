"""Fetch the Zero123-XL checkpoint ConvArt builds on.

ConvArt does not redistribute these weights.  By default the file is pulled
from the official Columbia release:

    https://zero123.cs.columbia.edu/assets/zero123-xl.ckpt   (~15 GB)

    python tools/download_weights.py
    python tools/download_weights.py --out /data/zero123-xl.ckpt

If you keep the checkpoint in a Hugging Face model repository instead, point
``--repo-id`` at it (or set ``$CONVART_WEIGHTS_REPO``); private and gated
repositories authenticate with ``$HF_TOKEN``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from convart.config import ROOT, hf_token, load_config  # noqa: E402

OFFICIAL_URL = "https://zero123.cs.columbia.edu/assets/zero123-xl.ckpt"


def download_url(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"[weights] {url}\n[weights] -> {destination}")

    def progress(block_count, block_size, total_size):
        if total_size > 0:
            done = min(block_count * block_size, total_size)
            print(f"\r[weights] {done / 1e9:.2f} / {total_size / 1e9:.2f} GB", end="")

    urllib.request.urlretrieve(url, partial, reporthook=progress)  # noqa: S310
    print()
    shutil.move(str(partial), str(destination))
    return destination


def download_hub(repo_id: str, filename: str, revision: str, destination: Path) -> Path:
    from huggingface_hub import hf_hub_download

    print(f"[weights] {repo_id}/{filename}@{revision}")
    path = hf_hub_download(
        repo_id=repo_id, filename=filename, revision=revision, token=hf_token()
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="destination (default: backbone.checkpoint)")
    parser.add_argument("--url", default=OFFICIAL_URL)
    parser.add_argument("--repo-id", default=None, help="fetch from a Hugging Face repo instead")
    parser.add_argument("--filename", default="zero123-xl.ckpt")
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    config = load_config()
    destination = Path(args.out) if args.out else Path(config.backbone.checkpoint)
    if not destination.is_absolute():
        destination = ROOT / destination

    if destination.exists():
        print(f"[weights] already present: {destination}")
        return

    repo_id = args.repo_id or config.backbone.hub.get("repo_id")
    if repo_id:
        download_hub(str(repo_id), args.filename, args.revision, destination)
    else:
        download_url(args.url, destination)

    print(f"[weights] done: {destination} ({destination.stat().st_size / 1e9:.2f} GB)")
    print("[weights] tip: tools/prune_checkpoint.py shrinks this to ~2 GB for serving")


if __name__ == "__main__":
    main()
