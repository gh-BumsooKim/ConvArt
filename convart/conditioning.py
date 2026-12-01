"""Orthogonal spherical conditioning (paper, Sec. 3.1).

Each input is embedded with a CLIP image encoder together with a spherical
configuration ``(theta, phi, r)``, following Zero123's convention
``phi -> [sin(phi), cos(phi)]``.  A relative offset ``delta`` places the two
inputs on orthogonal directions of that conditioning space so the features of
one input do not overwrite the other::

    x1 -> phi = 0
    x2 -> phi = delta        (delta = pi/2, the orthogonal offset)

The user-facing knob is the **condition weight** ``v``, which linearly
interpolates the spherical parameters between the two anchors::

    theta(v) = lerp(theta1, theta2, v)
    phi(v)   = lerp(phi1,   phi2,   v) = v * delta
    r(v)     = lerp(r1,     r2,     v)

``v = 0`` and ``v = 1`` reproduce the inputs; everything between (and beyond)
is a candidate design.  Sweeping ``v`` traverses the blend manifold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import torch

#: Orthogonal offset between the two inputs, in degrees (delta = pi/2).
ORTHOGONAL_OFFSET_DEG = 90.0


def lerp(a: float, b: float, v: float) -> float:
    return a + (b - a) * v


@dataclass(frozen=True)
class OrthogonalConditioning:
    """Maps a condition weight ``v`` to a spherical configuration.

    Parameters
    ----------
    delta_deg:
        Relative offset assigned to the second input at tuning time.  The
        paper's ablation (Sec. 6) varies exactly this value; ``90.0`` is the
        orthogonal setting used everywhere else.
    theta:
        Elevation of the two anchors, in degrees.  Both ``0`` in the paper.
    radius:
        Radius of the two anchors.  Both ``1.0`` in the paper.
    """

    delta_deg: float = ORTHOGONAL_OFFSET_DEG
    theta: Tuple[float, float] = (0.0, 0.0)
    radius: Tuple[float, float] = (1.0, 1.0)

    #: Condition weights bound to the inputs during tuning (paper: v ~ {0, 1}).
    anchor_weights: Tuple[float, ...] = field(default=(0.0, 1.0))

    def at(self, v: float) -> List[float]:
        """Spherical configuration ``[theta, phi, r]`` (degrees) at weight ``v``."""
        return [
            lerp(self.theta[0], self.theta[1], v),
            v * self.delta_deg,
            lerp(self.radius[0], self.radius[1], v),
        ]

    def anchors(self) -> torch.Tensor:
        """``[2, 3]`` spherical configurations of the two inputs."""
        return torch.tensor([self.at(v) for v in self.anchor_weights], dtype=torch.float32)

    def sweep(self, weights: Sequence[float]) -> torch.Tensor:
        """``[N, 3]`` spherical configurations for a sequence of weights."""
        return torch.tensor([self.at(float(v)) for v in weights], dtype=torch.float32)

    def weight_of_azimuth(self, azimuth_deg: float) -> float:
        """Inverse of ``at``: the ``v`` that produces this azimuth."""
        return azimuth_deg / self.delta_deg


def uniform_weights(n: int, v_min: float = 0.0, v_max: float = 4.0) -> List[float]:
    """``n`` condition weights evenly spaced over ``[v_min, v_max)``.

    The default range covers a full revolution at ``delta = pi/2`` (``v = 4``),
    which is the sweep shown in the paper's candidate figures: ``v in [0, 1]``
    blends the two inputs, and ``v > 1`` continues past them into designs
    neither input had.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    step = (v_max - v_min) / n
    return [v_min + i * step for i in range(n)]
