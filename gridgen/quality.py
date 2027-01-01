"""Grid quality metrics implemented with CPU torch tensors."""

from __future__ import annotations

from typing import Tuple

import torch

from .grid import GridData
from .io import write_quality_file
from .kernels import _core


def print_quality_checks(cfgs: dict) -> None:
    """Print enabled grid quality check flags."""
    labels = (
        ("check_orth", "orthogonality"),
        ("check_jac", "jacobi"),
        ("check_ratio", "ratio"),
        ("check_step_xi", "step xi direction"),
        ("check_step_et", "step et direction"),
        ("check_step_zt", "step zt direction"),
        ("check_smooth_xi", "smooth xi direction"),
        ("check_smooth_et", "smooth et direction"),
        ("check_smooth_zt", "smooth zt direction"),
    )
    for key, label in labels:
        if int(cfgs.get(key, 0)) == 1:
            print(f"------- check grid {label} -------")


_QUALITY_CHECKS = (
    ("check_orth", "orth_xiet", _core.cal_orth_xiet_c),
    ("check_orth", "orth_xizt", _core.cal_orth_xizt_c),
    ("check_orth", "orth_etzt", _core.cal_orth_etzt_c),
    ("check_jac", "jacobi", _core.cal_jacobi_c),
    ("check_ratio", "ratio", _core.cal_ratio_c),
    ("check_step_xi", "step_xi", _core.cal_step_xi_c),
    ("check_step_et", "step_et", _core.cal_step_et_c),
    ("check_step_zt", "step_zt", _core.cal_step_zt_c),
    ("check_smooth_xi", "smooth_xi", _core.cal_smooth_xi_c),
    ("check_smooth_et", "smooth_et", _core.cal_smooth_et_c),
    ("check_smooth_zt", "smooth_zt", _core.cal_smooth_zt_c),
)


def grid_quality_check(gd: GridData, cfgs: dict) -> None:
    """Compute and export requested quality metrics for one grid."""
    ni, nj, nk = gd.ni, gd.nj, gd.nk
    x3d, y3d, z3d = gd.x3d, gd.y3d, gd.z3d
    expected = (nk, nj, ni)
    for name, arr in (("x3d", x3d), ("y3d", y3d), ("z3d", z3d)):
        if tuple(arr.shape) != expected:
            raise ValueError(
                f"quality check: {name} shape {tuple(arr.shape)} != {expected}"
            )
    output_dir = cfgs["grid_export_dir"]
    var = torch.zeros(expected, dtype=torch.float32)

    for flag, name, kernel in _QUALITY_CHECKS:
        if int(cfgs.get(flag, 0)) != 1:
            continue
        var.zero_()
        kernel(x3d, y3d, z3d, var, ni, nj, nk)
        write_quality_file(gd, var, output_dir, name)


def cal_min_dist(gd: GridData) -> Tuple[int, int, int, float]:
    """Return the minimum grid distance and its (i, j, k) index."""
    indx_i = torch.zeros(1, dtype=torch.int32)
    indx_j = torch.zeros(1, dtype=torch.int32)
    indx_k = torch.zeros(1, dtype=torch.int32)
    dL_min = torch.zeros(1, dtype=torch.float32)
    _core.cal_min_dist_c(
        gd.x3d, gd.y3d, gd.z3d, gd.ni, gd.nj, gd.nk,
        indx_i, indx_j, indx_k, dL_min,
    )
    return (int(indx_i.item()), int(indx_j.item()),
            int(indx_k.item()), float(dL_min.item()))
