"""Linear transfinite interpolation initialization for elliptic grids."""

from __future__ import annotations

import torch

from ..kernels import _core


def _pack_face(face: dict) -> torch.Tensor:
    return torch.cat((face["x"], face["y"], face["z"])).contiguous()


def linear_tfi(gdinfo: dict, x3d: torch.Tensor, y3d: torch.Tensor,
               z3d: torch.Tensor, bdry: dict, mympi) -> None:
    """Initialize the interior grid from the six boundary faces."""
    total_nx = gdinfo["total_nx"]
    total_ny = gdinfo["total_ny"]
    total_nz = gdinfo["total_nz"]
    siz_x = total_ny * total_nz
    siz_y = total_nx * total_nz
    siz_z = total_nx * total_ny
    for face, expected in (
        ("x1", siz_x), ("x2", siz_x),
        ("y1", siz_y), ("y2", siz_y),
        ("z1", siz_z), ("z2", siz_z),
    ):
        for comp in ("x", "y", "z"):
            if bdry[face][comp].numel() != expected:
                raise ValueError(
                    f"boundary face {face}.{comp}: expected {expected} values, "
                    f"got {bdry[face][comp].numel()}"
                )

    x1 = _pack_face(bdry["x1"])
    x2 = _pack_face(bdry["x2"])
    y1 = _pack_face(bdry["y1"])
    y2 = _pack_face(bdry["y2"])
    z1 = _pack_face(bdry["z1"])
    z2 = _pack_face(bdry["z2"])
    _core.linear_tfi_c(
        x3d, y3d, z3d,
        x1, x2, y1, y2, z1, z2,
        gdinfo["nx"], gdinfo["ny"], gdinfo["nz"],
        gdinfo["ni1"], gdinfo["ni2"], gdinfo["nj1"], gdinfo["nj2"],
        gdinfo["nk1"], gdinfo["nk2"],
        gdinfo["gni1"], gdinfo["gnj1"], gdinfo["gnk1"],
        total_nx, total_ny, total_nz,
        mympi.neighid_tensor,
    )
