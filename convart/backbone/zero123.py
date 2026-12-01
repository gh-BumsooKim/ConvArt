"""Frozen Zero123-XL backbone with injectable LoRA adapters.

ConvArt never fine-tunes the backbone itself: the U-Net stays frozen and a
rank-12 LoRA is injected into the attention layers (``CrossAttention``,
``GEGLU``) for a single input pair.

Adapted from iFusion (https://github.com/chinhsuanwu/ifusion); the vendored
``convart.ldm`` tree comes from Zero123 (https://github.com/cvlab-columbia/zero123).
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from diffusers import DDIMScheduler
from einops import rearrange
from omegaconf import OmegaConf

from convart.ldm.lora import (
    inject_trainable_lora_extended,
    monkeypatch_remove_lora,
    save_lora_weight,
)
from convart.ldm.models.diffusion.ddpm import LatentDiffusion
from convart.ldm.util import load_model_from_config
from convart.pose import make_T

DEFAULT_LORA_TARGETS: Tuple[str, ...] = ("CrossAttention", "GEGLU")


class Zero123Backbone(nn.Module):
    """Loads the checkpoint once; LoRA adapters come and go per pair."""

    def __init__(
        self,
        checkpoint: str | Path,
        arch_config: str | Path,
        device: Optional[str] = None,
        vram_optimized: bool = False,
    ) -> None:
        super().__init__()
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.weights_dtype = torch.float32
        self.require_grad_params: List[torch.nn.Parameter] = []

        self.arch_config = OmegaConf.load(str(arch_config))
        self.model: LatentDiffusion = load_model_from_config(
            self.arch_config,
            str(checkpoint),
            device=str(self._device),
            vram_O=vram_optimized,
        )
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        num_train_timesteps = self.arch_config.model.params.timesteps
        self.scheduler = DDIMScheduler(
            num_train_timesteps,
            self.arch_config.model.params.linear_start,
            self.arch_config.model.params.linear_end,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )

    def to(self, device, *args, **kwargs) -> "Zero123Backbone":  # type: ignore[override]
        super().to(device, *args, **kwargs)
        self.sync_device()
        return self

    def sync_device(self) -> "Zero123Backbone":
        """Re-assert the real device on the inner ``LatentDiffusion``.

        It is a LightningModule, and Lightning caches the device in a value
        refreshed only by that module's own ``.to()``.  A parent
        ``nn.Module.to()`` recurses through ``_apply`` and leaves the cache
        behind, as does a deferred-GPU host (Hugging Face ZeroGPU) moving the
        weights on its own.  The model then sends its own inputs to the stale
        device and the first convolution fails on mismatched types.
        """
        self.model.to(self.device)
        return self

    @property
    def device(self) -> torch.device:
        """Where the weights actually are, read off a parameter.

        Deliberately derived rather than remembered. A deferred-GPU host
        (Hugging Face ZeroGPU) can move the module without going through
        ``to()``; a remembered value would then still say ``cpu`` and every
        input tensor would be sent to the wrong device.
        """
        model = getattr(self, "model", None)
        if model is not None:
            for parameter in model.parameters():
                return parameter.device
        return self._device

    # ------------------------------------------------------------------ LoRA

    def inject_lora(
        self,
        ckpt_fp: Optional[str | Path] = None,
        rank: int = 12,
        target_replace_module: Sequence[str] = DEFAULT_LORA_TARGETS,
        eval: bool = False,
    ) -> "Zero123Backbone":
        lora_params, _ = inject_trainable_lora_extended(
            self.model.model,
            target_replace_module=set(target_replace_module),
            r=rank,
            loras=str(ckpt_fp) if ckpt_fp is not None else None,
            eval=eval,
        )
        # The adapters are constructed fresh; make sure they land where the
        # frozen weights already are.
        self.model.model.to(self.device)
        if not eval:
            self.require_grad_params += itertools.chain(*lora_params)
        return self

    def save_lora(
        self,
        ckpt_fp: str | Path,
        target_replace_module: Sequence[str] = DEFAULT_LORA_TARGETS,
    ) -> None:
        Path(ckpt_fp).parent.mkdir(parents=True, exist_ok=True)
        save_lora_weight(
            self.model.model, str(ckpt_fp), target_replace_module=set(target_replace_module)
        )

    def remove_lora(self) -> "Zero123Backbone":
        monkeypatch_remove_lora(self.model.model)
        self.require_grad_params = []
        return self

    # ------------------------------------------------------------- tuning

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, batch, step_ratio=None):
        """epsilon-prediction loss for one ``(target, cond, T)`` batch."""
        batch = dict(batch)
        batch["image_cond"] = rearrange(batch["image_cond"], "b c h w -> b h w c")
        batch["image_target"] = rearrange(batch["image_target"], "b c h w -> b h w c")
        loss, _ = self.model.shared_step(batch, step_ratio=step_ratio)
        return loss

    # --------------------------------------------------------- conditioning

    @torch.cuda.amp.autocast(enabled=False)
    @torch.no_grad()
    def encode_condition(self, image):
        """-> ``(CLIP embedding [B, 1, 768], latent [B, 4, 32, 32])``."""
        c_crossattn = self.model.get_learned_conditioning(image.to(self.weights_dtype))
        c_concat = self.model.encode_first_stage(image.to(self.weights_dtype)).mode()
        return c_crossattn, c_concat

    @torch.cuda.amp.autocast(enabled=False)
    @torch.no_grad()
    def project_spherical(self, theta, azimuth, distance, c_crossattn, in_deg: bool = False):
        """The MLP of Eq. (1): ``[E_CLIP(x), theta, sin(phi), cos(phi), r] -> c_v``."""
        T = make_T(theta, azimuth, distance, in_deg=in_deg).T[:, None, :]
        return self.model.cc_projection(torch.cat([c_crossattn, T], dim=-1))

    @torch.cuda.amp.autocast(enabled=False)
    def decode_latent(self, latent):
        image = self.model.decode_first_stage(latent)
        return (image * 0.5 + 0.5).clamp(0, 1)

    @staticmethod
    @torch.no_grad()
    def _with_uncond(cond):
        """Prepend the null condition for classifier-free guidance."""
        return {k: [torch.cat([torch.zeros_like(v), v])] for k, v in cond.items()}

    # ---------------------------------------------------------- sampling

    @torch.no_grad()
    def sample(
        self,
        image,
        theta,
        azimuth,
        distance,
        guidance_scale: float = 3.0,
        ddim_steps: int = 50,
        ddim_eta: float = 1.0,
        in_deg: bool = False,
    ):
        """Sample one batch of candidates conditioned on *all* inputs.

        ``image`` is ``[B, N, 3, 256, 256]`` - the same N inputs repeated for
        every candidate - and ``theta``/``azimuth``/``distance`` are ``[B, N]``
        offsets from each input to that candidate's condition weight.
        """
        c_crossattn, c_concat = zip(*[self.encode_condition(x) for x in image])
        c_crossattn, c_concat = torch.stack(c_crossattn), torch.stack(c_concat)
        c_crossattn = torch.stack(
            [
                self.project_spherical(t, a, d, c, in_deg)
                for t, a, d, c in zip(theta, azimuth, distance, c_crossattn)
            ]
        )
        return self._denoise(
            {"c_crossattn": c_crossattn, "c_concat": c_concat},
            guidance_scale=guidance_scale,
            ddim_steps=ddim_steps,
            ddim_eta=ddim_eta,
        )

    @torch.no_grad()
    def _denoise(self, cond, guidance_scale: float, ddim_steps: int, ddim_eta: float):
        batch_size = len(cond["c_crossattn"])
        num_inputs = len(cond["c_crossattn"][0])

        latent = torch.randn((batch_size, 4, 32, 32), device=self.device)
        self.scheduler.set_timesteps(ddim_steps)

        for t in self.scheduler.timesteps:
            x_in = torch.cat([latent] * 2)
            t_in = torch.cat([t.reshape(1).repeat(batch_size)] * 2).to(self.device)

            # Multi-input stochastic conditioning: at each step one of the two
            # inputs is drawn as the conditioning view, so neither heritage
            # dominates the trajectory.
            index = torch.randint(0, num_inputs, (batch_size,))
            arange = torch.arange(batch_size)
            step_cond = self._with_uncond(
                {
                    "c_crossattn": cond["c_crossattn"][arange, index],
                    "c_concat": cond["c_concat"][arange, index],
                }
            )

            noise_pred = self.model.apply_model(x_in, t_in, step_cond)
            noise_uncond, noise_cond = noise_pred.chunk(2)
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

            latent = self.scheduler.step(noise_pred, t, latent, eta=ddim_eta)["prev_sample"]

        return self.decode_latent(latent)
