"""Spherical <-> matrix conversions for the conditioning space.

Adapted from iFusion (https://github.com/chinhsuanwu/ifusion), which in turn
follows Zero123's camera convention.  In ConvArt these are not cameras: the
same machinery parameterises the *conditioning* space in which the two inputs
are placed orthogonally.
"""

from __future__ import annotations

import numpy as np
import torch


def translate(x, y, z):
    return torch.tensor(
        [
            [1, 0, 0, x],
            [0, 1, 0, y],
            [0, 0, 1, z],
            [0, 0, 0, 1],
        ],
        dtype=torch.float32,
    )


def rotate_x(a):
    s, c = np.sin(a), np.cos(a)
    return torch.tensor(
        [
            [1, 0, 0, 0],
            [0, c, s, 0],
            [0, -s, c, 0],
            [0, 0, 0, 1],
        ],
        dtype=torch.float32,
    )


def rotate_y(a):
    s, c = np.sin(a), np.cos(a)
    return torch.tensor(
        [
            [c, 0, s, 0],
            [0, 1, 0, 0],
            [-s, 0, c, 0],
            [0, 0, 0, 1],
        ],
        dtype=torch.float32,
    )


def latlon2mat(latlon, in_deg: bool = True, default_radius: float = 1.0):
    """``[N, 3]`` spherical configurations -> ``[N, 4, 4]`` matrices.

    The input tensor is never modified in place.
    """
    latlon = torch.as_tensor(latlon, dtype=torch.float32).clone()
    if latlon.ndim == 1:
        latlon = latlon.unsqueeze(0)
    if latlon.shape[-1] == 2:
        radius = torch.full_like(latlon[:, 0], default_radius)
        latlon = torch.cat((latlon, radius.unsqueeze(1)), dim=1)

    if in_deg:
        latlon[:, :2] = latlon[:, :2].deg2rad()

    # w2c = T @ R_x @ R_y
    mv = [
        translate(0, 0, -radius) @ rotate_x(theta) @ rotate_y(-azimuth)
        for theta, azimuth, radius in latlon
    ]
    return torch.linalg.inv(torch.stack(mv))


def mat2latlon(T, in_deg: bool = False, return_radius: bool = False):
    if T.ndim == 2:
        T = T.unsqueeze(0)
    xyz = T[:, :3, 3]
    radius = torch.norm(xyz, dim=1, keepdim=True)
    xyz = xyz / radius
    theta = -torch.asin(xyz[:, 1])
    azimuth = torch.atan2(xyz[:, 0], xyz[:, 2])

    if in_deg:
        theta, azimuth = theta.rad2deg(), azimuth.rad2deg()
    if return_radius:
        return torch.stack((theta, azimuth, radius.squeeze(0))).T
    return torch.stack((theta, azimuth)).T


def make_T(theta, azimuth, distance, in_deg: bool = False):
    """Zero123's 4-vector conditioning: ``[theta, sin(phi), cos(phi), r]``."""
    if in_deg:
        theta, azimuth = theta.deg2rad(), azimuth.deg2rad()
    return torch.stack((theta, torch.sin(azimuth), torch.cos(azimuth), distance))


def relative_latlon(target_mat, cond_mat):
    """Relative ``[theta, phi, r]`` (radians) from a conditioning anchor to a target."""
    rel = mat2latlon(target_mat, return_radius=True) - mat2latlon(cond_mat, return_radius=True)
    rel = rel.squeeze(0)
    rel[1] = (rel[1] + np.pi) % (2 * np.pi) - np.pi  # wrap azimuth to [-pi, pi]
    return rel
