"""Datasets for per-pair tuning and candidate sampling.

Both are built from two in-memory tensors plus an
:class:`~convart.conditioning.OrthogonalConditioning`; nothing is written to
or read back from disk.
"""

from __future__ import annotations

import itertools
from typing import Dict, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from convart.conditioning import OrthogonalConditioning
from convart.pose import latlon2mat, make_T, relative_latlon


class _AnchorMixin:
    """Shared state: the two input images and their conditioning anchors."""

    def setup(self, images: torch.Tensor, conditioning: OrthogonalConditioning) -> None:
        if images.ndim != 4 or images.shape[0] < 2:
            raise ValueError(f"expected [N>=2, 3, H, W] inputs, got {tuple(images.shape)}")
        self.images = images
        self.conditioning = conditioning
        self.anchor_mats = latlon2mat(conditioning.anchors()[: images.shape[0]])

    def _pair_sample(self, index_target: int, index_cond: int) -> Dict[str, torch.Tensor]:
        rel = relative_latlon(self.anchor_mats[index_target], self.anchor_mats[index_cond])
        return {
            "image_target": self.images[index_target],
            "image_cond": self.images[index_cond],
            "T": make_T(rel[0], rel[1], rel[2]),
        }


class PairTuningDataset(IterableDataset, _AnchorMixin):
    """Infinite stream of ordered ``(target, cond)`` pairs drawn from the anchors.

    With two inputs this yields the two directions ``x1 -> x2`` and
    ``x2 -> x1``, so the condition weight is effectively sampled from ``{0, 1}``
    during tuning (paper, Sec. 3.2) and each visual heritage stays bound to its
    own orthogonal axis.
    """

    def __init__(self, images: torch.Tensor, conditioning: OrthogonalConditioning):
        self.setup(images, conditioning)
        self.permutations = list(itertools.permutations(range(len(images)), 2))

    def __iter__(self):
        while True:
            index = torch.randint(0, len(self.permutations), size=(1,)).item()
            yield self._pair_sample(*self.permutations[index])

    def loader(self, batch_size: int = 16, num_workers: int = 0, **kwargs) -> DataLoader:
        return DataLoader(self, batch_size=batch_size, num_workers=num_workers, **kwargs)


class CandidateDataset(Dataset, _AnchorMixin):
    """One item per condition weight ``v``, conditioned on *both* inputs."""

    def __init__(
        self,
        images: torch.Tensor,
        conditioning: OrthogonalConditioning,
        weights: Sequence[float],
    ):
        self.setup(images, conditioning)
        self.weights = [float(v) for v in weights]
        self.target_mats = latlon2mat(conditioning.sweep(self.weights))

    def __len__(self) -> int:
        return len(self.weights)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        target = self.target_mats[index]
        rel = torch.stack(
            [relative_latlon(target, self.anchor_mats[i]) for i in range(len(self.images))]
        )
        return {
            "image_cond": self.images,
            "theta": rel[:, 0],
            "azimuth": rel[:, 1],
            "distance": rel[:, 2],
        }

    def loader(self, batch_size: int = 8, num_workers: int = 0, **kwargs) -> DataLoader:
        return DataLoader(
            self, batch_size=batch_size, num_workers=num_workers, shuffle=False, **kwargs
        )
