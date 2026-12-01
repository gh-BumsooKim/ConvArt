"""Configuration loading and weight resolution.

Nothing environment-specific is hard-coded in the source tree.  Paths,
checkpoint locations and output directories all come from ``configs/convart.yaml``,
which can be overridden in three ways, in increasing order of priority:

1.  a local override file, ``configs/local.yaml`` (git-ignored),
2.  environment variables (see :data:`ENV_OVERRIDES`),
3.  ``key=value`` arguments on the command line.

Credentials are only ever read from the environment - never from a config file
in the repository.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence

from omegaconf import DictConfig, OmegaConf

#: Repository root, i.e. the directory that holds ``configs/`` and ``convart/``.
ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG = ROOT / "configs" / "convart.yaml"
LOCAL_CONFIG = ROOT / "configs" / "local.yaml"

#: ``environment variable -> dotted config key``.
ENV_OVERRIDES = {
    "CONVART_CKPT": "backbone.checkpoint",
    "CONVART_ARCH_CONFIG": "backbone.arch_config",
    "CONVART_WEIGHTS_REPO": "backbone.hub.repo_id",
    "CONVART_WEIGHTS_FILE": "backbone.hub.filename",
    "CONVART_WEIGHTS_REVISION": "backbone.hub.revision",
    "CONVART_OUTPUT_DIR": "output.dir",
}

#: Environment variables holding a Hugging Face token, checked in this order.
TOKEN_ENV_VARS = ("CONVART_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def hf_token() -> Optional[str]:
    """The Hugging Face token, if one is in the environment.

    Used only for gated or private weight repositories.  It is never written
    to disk and never echoed in logs.
    """
    for name in TOKEN_ENV_VARS:
        value = os.environ.get(name)
        if value:
            return value
    return None


def load_config(
    path: Optional[os.PathLike] = None,
    cli_args: Sequence[str] = (),
    use_local: bool = True,
) -> DictConfig:
    """Merge the default config, the local override, the environment and the CLI."""
    base = Path(path) if path else DEFAULT_CONFIG
    if not base.exists():
        raise FileNotFoundError(
            f"config not found: {base}\n"
            "ConvArt reads its defaults from the repository's configs/ directory, so run it\n"
            "from a clone (or `pip install -e .` that clone) rather than a copied package."
        )
    layers: List[DictConfig] = [OmegaConf.load(base)]

    if use_local and LOCAL_CONFIG.exists():
        layers.append(OmegaConf.load(LOCAL_CONFIG))

    env_layer = OmegaConf.create({})
    for env_name, key in ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            OmegaConf.update(env_layer, key, value, force_add=True)
    if len(env_layer) > 0:
        layers.append(env_layer)

    if cli_args:
        layers.append(OmegaConf.from_dotlist(list(cli_args)))

    return OmegaConf.merge(*layers)


def _as_path(value: os.PathLike) -> Path:
    """Resolve a config path against the repository root when it is relative."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path)


def resolve_arch_config(config: DictConfig) -> Path:
    path = _as_path(config.backbone.arch_config)
    if not path.exists():
        raise FileNotFoundError(f"backbone architecture config not found: {path}")
    return path


def resolve_backbone_ckpt(config: DictConfig, allow_download: bool = True) -> Path:
    """Locate the Zero123-XL checkpoint, downloading it from the Hub if configured.

    Resolution order:

    1.  ``backbone.checkpoint`` (or ``$CONVART_CKPT``) if that file exists;
    2.  ``backbone.hub.repo_id`` (or ``$CONVART_WEIGHTS_REPO``) via
        ``huggingface_hub.hf_hub_download``.

    See ``README.md`` for how to obtain the checkpoint in the first place -
    this project does not redistribute it.
    """
    local = config.backbone.get("checkpoint")
    if local:
        path = _as_path(local)
        if path.exists():
            return path

    repo_id = config.backbone.get("hub", {}).get("repo_id")
    if repo_id and allow_download:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=str(repo_id),
            filename=str(config.backbone.hub.filename),
            revision=str(config.backbone.hub.get("revision") or "main"),
            token=hf_token(),
        )
        return Path(downloaded)

    raise FileNotFoundError(
        "Zero123-XL checkpoint not found.\n"
        f"  looked for: {_as_path(local) if local else '(backbone.checkpoint unset)'}\n"
        "  Set CONVART_CKPT to a local file, or CONVART_WEIGHTS_REPO to a Hugging Face\n"
        "  model repository, or run: python tools/download_weights.py"
    )


def output_dir(config: DictConfig) -> Path:
    path = _as_path(config.output.dir)
    path.mkdir(parents=True, exist_ok=True)
    return path
