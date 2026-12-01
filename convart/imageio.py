"""Image loading / saving helpers.

ConvArt operates on 256x256 RGB inputs; everything is resized on load.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch
from PIL import Image

RESOLUTION = 256

ImageLike = Union[str, Path, Image.Image, np.ndarray, torch.Tensor]


def to_pil(image: ImageLike) -> Image.Image:
    """Accept a path, a PIL image, an HWC uint8 array or a CHW float tensor."""
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, torch.Tensor):
        array = image.detach().cpu()
        if array.ndim == 3 and array.shape[0] in (1, 3, 4):
            array = array.permute(1, 2, 0)
        array = array.numpy()
    else:
        array = np.asarray(image)
    if array.dtype != np.uint8:
        array = (np.clip(array, 0.0, 1.0) * 255).round().astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def load_input(image: ImageLike, resolution: int = RESOLUTION) -> torch.Tensor:
    """-> ``[3, H, W]`` float tensor in ``[-1, 1]``, the backbone's input range.

    Resizing uses ``cv2.INTER_AREA``, matching the preprocessing the reported
    results were produced with.
    """
    import cv2

    array = np.asarray(to_pil(image))
    if array.shape[:2] != (resolution, resolution):
        array = cv2.resize(array, (resolution, resolution), interpolation=cv2.INTER_AREA)
    array = array.astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    return tensor * 2.0 - 1.0


def to_numpy(image: torch.Tensor) -> np.ndarray:
    """``[3, H, W]`` in ``[0, 1]`` -> HWC uint8, ready for PIL or any image sink."""
    array = image.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (array * 255).round().astype(np.uint8)


def save_image(image: torch.Tensor, path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_numpy(image)).save(path)
    return path


def make_grid(images: Sequence[torch.Tensor], columns: int, padding: int = 2) -> torch.Tensor:
    """``[N, 3, H, W]`` in ``[0, 1]`` -> a single padded ``[3, H', W']`` contact sheet."""
    from torchvision.utils import make_grid as _make_grid

    batch = torch.stack(list(images)) if not isinstance(images, torch.Tensor) else images
    return _make_grid(batch.clamp(0, 1), nrow=columns, padding=padding)
