"""Shrink the Zero123-XL checkpoint for serving (~15 GB -> ~2 GB).

The official release carries non-EMA weights, the EMA shadow buffers and
training state, all in fp32.  Inference only needs the EMA weights, which is
exactly what the loader folds in at startup.  This tool does that fold once,
offline:

1.  copy each EMA buffer over its parameter (what ``LitEma.copy_to`` does),
2.  drop ``model_ema.*`` and any optimizer / training state,
3.  optionally cast floating-point tensors to fp16.

    python tools/prune_checkpoint.py weights/zero123-xl.ckpt \
                                     --out weights/zero123-xl-fp16.ckpt

The result loads through the same code path - point ``backbone.checkpoint`` at
it.  Sampling stays in fp32: only the stored weights are halved.

Check the upstream licence before redistributing either file; this project
does not.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def ema_key_for(param_key: str) -> str:
    """``model.diffusion_model.a.b`` -> ``model_ema.diffusion_modelab``."""
    return "model_ema." + param_key[len("model.") :].replace(".", "")


def prune(source: Path, destination: Path, fp16: bool = True, keep_ema: bool = False) -> Path:
    print(f"[prune] loading {source} ({source.stat().st_size / 1e9:.2f} GB) ...")
    try:
        blob = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:  # torch < 2.1 has no mmap argument
        blob = torch.load(source, map_location="cpu")

    state = blob["state_dict"] if "state_dict" in blob else blob
    ema_keys = {k for k in state if k.startswith("model_ema.")}
    print(f"[prune] {len(state)} tensors, {len(ema_keys)} EMA buffers")

    folded = 0
    if ema_keys and not keep_ema:
        for key in [k for k in state if k.startswith("model.")]:
            shadow = ema_key_for(key)
            if shadow in ema_keys:
                state[key] = state[shadow].clone()
                folded += 1
        print(f"[prune] folded {folded} EMA buffers into the model weights")
        if folded == 0:
            raise SystemExit(
                "no EMA buffer matched a parameter name - refusing to drop them.\n"
                "Re-run with --keep-ema, or prune this checkpoint by hand."
            )

    pruned = {}
    for key, value in state.items():
        if not keep_ema and key.startswith("model_ema."):
            continue
        if isinstance(value, torch.Tensor):
            if fp16 and value.is_floating_point():
                value = value.half()
            pruned[key] = value.contiguous()
        else:
            pruned[key] = value

    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": pruned}, destination)
    print(
        f"[prune] wrote {destination} "
        f"({destination.stat().st_size / 1e9:.2f} GB, {len(pruned)} tensors)"
    )
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fp32", action="store_true", help="keep full precision")
    parser.add_argument("--keep-ema", action="store_true", help="do not fold or drop EMA buffers")
    args = parser.parse_args()

    destination = args.out or args.checkpoint.with_name(
        args.checkpoint.stem + ("-fp32" if args.fp32 else "-fp16") + args.checkpoint.suffix
    )
    prune(args.checkpoint, destination, fp16=not args.fp32, keep_ema=args.keep_ema)


if __name__ == "__main__":
    main()
