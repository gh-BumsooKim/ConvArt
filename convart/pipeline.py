"""The ConvArt pipeline: per-pair tuning, then a sweep over the condition weight.

Typical use::

    from convart import load_config
    from convart.pipeline import ConvArtPipeline

    pipeline = ConvArtPipeline.from_config(load_config())
    result = pipeline.run("a.png", "b.png")
    result.save("outputs/a_plus_b")

The backbone is loaded once; :meth:`ConvArtPipeline.run` may be called
repeatedly and always leaves the backbone clean, LoRA removed.
"""

from __future__ import annotations

import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
from omegaconf import DictConfig

from convart.backbone import Zero123Backbone
from convart.conditioning import OrthogonalConditioning, uniform_weights
from convart.config import resolve_arch_config, resolve_backbone_ckpt
from convart.data import CandidateDataset, PairTuningDataset
from convart.imageio import ImageLike, load_input, make_grid, save_image


def set_seed(seed: int) -> int:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return seed


def resolve_seed(seed: Optional[int]) -> int:
    """``None`` or a negative value means "pick one"; the choice is returned."""
    if seed is None or int(seed) < 0:
        seed = random.randint(0, 2**31 - 1)
    return set_seed(int(seed))


@dataclass
class ConvArtResult:
    """Candidates produced from one input pair."""

    weights: List[float]
    images: torch.Tensor  # [N, 3, 256, 256] in [0, 1]
    inputs: torch.Tensor  # [2, 3, 256, 256] in [-1, 1]
    seed: int
    tune_seconds: float = 0.0
    sample_seconds: float = 0.0
    lora_path: Optional[Path] = None
    metadata: dict = field(default_factory=dict)

    def at(self, weight: float) -> torch.Tensor:
        """The candidate closest to a given condition weight."""
        index = min(range(len(self.weights)), key=lambda i: abs(self.weights[i] - weight))
        return self.images[index]

    def grid(self, columns: int = 8) -> torch.Tensor:
        return make_grid(self.images, columns=columns)

    def save(self, directory, grid_columns: int = 8, save_grid: bool = True) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for weight, image in zip(self.weights, self.images):
            save_image(image, directory / f"v{weight:05.2f}.png")
        if save_grid:
            save_image(self.grid(grid_columns), directory / "candidates.png")
        return directory


class ConvArtPipeline:
    """Holds the frozen backbone and runs the per-pair tuning + sampling loop."""

    def __init__(self, backbone: Zero123Backbone, config: DictConfig):
        self.backbone = backbone
        self.config = config
        self.conditioning = OrthogonalConditioning(
            delta_deg=float(config.conditioning.delta_deg),
            theta=tuple(config.conditioning.theta),
            radius=tuple(config.conditioning.radius),
        )

    @classmethod
    def from_config(cls, config: DictConfig, device: Optional[str] = None) -> "ConvArtPipeline":
        """Load the backbone described by ``config``.

        ``device`` defaults to CUDA when it is available.  Pass ``"cpu"`` to load
        it there and move it later - a ZeroGPU Space has to, because no GPU is
        attached outside a request handler.
        """
        backbone = Zero123Backbone(
            checkpoint=resolve_backbone_ckpt(config),
            arch_config=resolve_arch_config(config),
            vram_optimized=bool(config.backbone.get("vram_optimized", False)),
            device=device,
        )
        return cls(backbone, config)

    # --------------------------------------------------------------- tuning

    def prepare_inputs(self, *images: ImageLike) -> torch.Tensor:
        if len(images) < 2:
            raise ValueError("ConvArt needs two input images")
        return torch.stack([load_input(image) for image in images])

    def tune(
        self,
        inputs: torch.Tensor,
        delta_deg: Optional[float] = None,
        on_step: Optional[Callable[[int, int, float], None]] = None,
    ) -> float:
        """Fit a per-pair LoRA in place.  Returns the wall-clock time in seconds.

        The adapter stays injected so that :meth:`sample` can run immediately;
        call :meth:`reset` when done with the pair.

        ``on_step(step, total, loss)`` is called after each optimizer step, for
        progress reporting.  Passing it costs one device sync per step.
        """
        cfg = self.config.tuning
        conditioning = self._conditioning_for(delta_deg)
        started = time.perf_counter()

        self.backbone.inject_lora(
            rank=int(cfg.lora_rank),
            target_replace_module=list(cfg.lora_target_modules),
        )

        dataset = PairTuningDataset(inputs, conditioning)
        loader = iter(
            dataset.loader(
                batch_size=int(cfg.batch_size), num_workers=int(cfg.get("num_workers", 0))
            )
        )
        optimizer = getattr(torch.optim, cfg.optimizer.name)(
            self.backbone.require_grad_params, **cfg.optimizer.args
        )
        scheduler = getattr(torch.optim.lr_scheduler, cfg.scheduler.name)(
            optimizer, **cfg.scheduler.args
        )

        total_steps = int(cfg.steps)
        for step in range(total_steps):
            optimizer.zero_grad()
            batch = {k: v.to(self.backbone.device) for k, v in next(loader).items()}
            loss = self.backbone(batch)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if on_step is not None:
                on_step(step + 1, total_steps, float(loss.item()))

        return time.perf_counter() - started

    def reset(self) -> None:
        """Remove the per-pair adapter, restoring the pristine backbone."""
        self.backbone.remove_lora()

    def save_adapter(self, path: str | Path) -> Path:
        """Write the adapter fitted by :meth:`tune` so it can be reused.

        Tuning is nearly all of the wall-clock cost, and the adapter depends
        only on the pair, so a caller exploring different condition weights on
        the same two inputs should fit it once and keep it.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.backbone.save_lora(
            path, target_replace_module=list(self.config.tuning.lora_target_modules)
        )
        return path

    def load_adapter(self, path: str | Path) -> None:
        """Re-inject an adapter written by :meth:`save_adapter`, skipping tuning."""
        self.backbone.inject_lora(
            ckpt_fp=path,
            rank=int(self.config.tuning.lora_rank),
            target_replace_module=list(self.config.tuning.lora_target_modules),
            eval=True,
        )

    @contextmanager
    def tuned(self, inputs: torch.Tensor, delta_deg: Optional[float] = None):
        """Tune for one pair and guarantee the adapter is removed afterwards."""
        seconds = self.tune(inputs, delta_deg=delta_deg)
        try:
            yield seconds
        finally:
            self.reset()

    # ------------------------------------------------------------- sampling

    @torch.no_grad()
    def sample(
        self,
        inputs: torch.Tensor,
        weights: Sequence[float],
        delta_deg: Optional[float] = None,
        on_batch: Optional[Callable[[int, int], None]] = None,
    ) -> torch.Tensor:
        """Sample one candidate per condition weight.  Requires a tuned adapter.

        ``on_batch(done, total)`` is called with the number of candidates
        finished so far, for progress reporting.
        """
        cfg = self.config.sampling
        dataset = CandidateDataset(inputs, self._conditioning_for(delta_deg), weights)
        loader = dataset.loader(batch_size=int(cfg.batch_size))

        outputs = []
        produced = 0
        for batch in loader:
            batch = {k: v.to(self.backbone.device) for k, v in batch.items()}
            outputs.append(
                self.backbone.sample(
                    image=batch["image_cond"],
                    theta=batch["theta"],
                    azimuth=batch["azimuth"],
                    distance=batch["distance"],
                    guidance_scale=float(cfg.guidance_scale),
                    ddim_steps=int(cfg.ddim_steps),
                    ddim_eta=float(cfg.ddim_eta),
                ).cpu()
            )
            produced += len(outputs[-1])
            if on_batch is not None:
                on_batch(produced, len(dataset))
        return torch.cat(outputs, dim=0)

    # ------------------------------------------------------------------ run

    def run(
        self,
        image1: ImageLike,
        image2: ImageLike,
        weights: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
        delta_deg: Optional[float] = None,
        lora_path: Optional[Path] = None,
    ) -> ConvArtResult:
        """Tune on the pair, then sweep the condition weight.  Always cleans up."""
        cfg = self.config.sampling
        if weights is None:
            weights = uniform_weights(
                int(cfg.num_candidates), float(cfg.v_min), float(cfg.v_max)
            )
        weights = [float(v) for v in weights]

        seed = resolve_seed(seed)
        inputs = self.prepare_inputs(image1, image2)

        try:
            tune_seconds = self.tune(inputs, delta_deg=delta_deg)
            if lora_path is not None:
                self.backbone.save_lora(
                    lora_path, target_replace_module=list(self.config.tuning.lora_target_modules)
                )
            started = time.perf_counter()
            images = self.sample(inputs, weights, delta_deg=delta_deg)
            sample_seconds = time.perf_counter() - started
        finally:
            self.reset()

        return ConvArtResult(
            weights=weights,
            images=images,
            inputs=inputs,
            seed=seed,
            tune_seconds=tune_seconds,
            sample_seconds=sample_seconds,
            lora_path=Path(lora_path) if lora_path else None,
            metadata={
                "delta_deg": float(self._conditioning_for(delta_deg).delta_deg),
                "guidance_scale": float(cfg.guidance_scale),
                "ddim_steps": int(cfg.ddim_steps),
                "ddim_eta": float(cfg.ddim_eta),
                "lora_rank": int(self.config.tuning.lora_rank),
                "tuning_steps": int(self.config.tuning.steps),
            },
        )

    # --------------------------------------------------------------- helpers

    def _conditioning_for(self, delta_deg: Optional[float]) -> OrthogonalConditioning:
        if delta_deg is None:
            return self.conditioning
        return OrthogonalConditioning(
            delta_deg=float(delta_deg),
            theta=self.conditioning.theta,
            radius=self.conditioning.radius,
        )
