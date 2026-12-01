"""ConvArt - Convention-Aware Creative Synthesis via Diffusion for Design Domains.

SIGGRAPH Asia 2026, Technical Communications.
Project page: https://bumsookim00.com/ConvArt/
"""

__version__ = "0.1.0"

from convart.conditioning import OrthogonalConditioning
from convart.config import load_config, resolve_backbone_ckpt

__all__ = [
    "OrthogonalConditioning",
    "load_config",
    "resolve_backbone_ckpt",
    "ConvArtPipeline",
    "__version__",
]


def __getattr__(name):
    # Deferred: importing the pipeline pulls in diffusers, transformers and the
    # vendored LDM tree, which is slow and pointless for `convart.load_config`.
    if name == "ConvArtPipeline":
        from convart.pipeline import ConvArtPipeline

        return ConvArtPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
