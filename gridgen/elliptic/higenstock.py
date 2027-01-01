"""Higenstock elliptic grid generation with SOR iteration."""

from __future__ import annotations

import torch

from ..kernels import _core
from .dirichlet import _allreduce_source, _coef_tensor, _interp_source


def higen_gene(gdinfo: dict, x3d: torch.Tensor, y3d: torch.Tensor,
               z3d: torch.Tensor, bdry: dict, mympi, cfgs: dict) -> None:
    """Run Higenstock elliptic grid generation with SOR iteration."""
    nx, ny, nz = gdinfo["nx"], gdinfo["ny"], gdinfo["nz"]
    ni, nj, nk = gdinfo["ni"], gdinfo["nj"], gdinfo["nk"]
    gni1, gnj1, gnk1 = gdinfo["gni1"], gdinfo["gnj1"], gdinfo["gnk1"]
    total_nx, total_ny, total_nz = (
        gdinfo["total_nx"], gdinfo["total_ny"], gdinfo["total_nz"]
    )

    coef_arr = _coef_tensor(cfgs)
    n_coef = coef_arr.numel()
    iter_err = float(cfgs.get("iter_err", 1e-4))
    max_iter = int(cfgs.get("max_iter", 1000))
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if iter_err <= 0:
        raise ValueError("iter_err must be positive")
    w = 1.0
    verbose = int(cfgs.get("_verbose", 0))

    x3d_c = x3d.clone().contiguous()
    y3d_c = y3d.clone().contiguous()
    z3d_c = z3d.clone().contiguous()
    x3d_tmp_c = torch.zeros_like(x3d_c)
    y3d_tmp_c = torch.zeros_like(y3d_c)
    z3d_tmp_c = torch.zeros_like(z3d_c)

    P = torch.zeros_like(x3d_c)
    Q = torch.zeros_like(x3d_c)
    R = torch.zeros_like(x3d_c)
    siz_bx = (total_ny - 2) * (total_nz - 2)
    siz_by = (total_nx - 2) * (total_nz - 2)
    siz_bz = (total_nx - 2) * (total_ny - 2)
    src_global = {}
    src_local = {}
    for face, siz in (
        ("x1", siz_bx), ("x2", siz_bx),
        ("y1", siz_by), ("y2", siz_by),
        ("z1", siz_bz), ("z2", siz_bz),
    ):
        src_global[face] = {
            "P": torch.zeros(siz, dtype=torch.float32),
            "Q": torch.zeros(siz, dtype=torch.float32),
            "R": torch.zeros(siz, dtype=torch.float32),
        }
        src_local[face] = {
            "P": torch.zeros(siz, dtype=torch.float32),
            "Q": torch.zeros(siz, dtype=torch.float32),
            "R": torch.zeros(siz, dtype=torch.float32),
        }

    dx1 = torch.zeros(nz * ny, dtype=torch.float32)
    dx2 = torch.zeros(nz * ny, dtype=torch.float32)
    dy1 = torch.zeros(nz * nx, dtype=torch.float32)
    dy2 = torch.zeros(nz * nx, dtype=torch.float32)
    dz1 = torch.zeros(ny * nx, dtype=torch.float32)
    dz2 = torch.zeros(ny * nx, dtype=torch.float32)
    neighid = mympi.neighid_tensor

    _core.dist_cal_c(
        x3d_c, y3d_c, z3d_c, nx, ny, nz,
        dx1, dx2, dy1, dy2, dz1, dz2, neighid,
    )
    mympi.exchange_ghost(gdinfo, x3d_c, y3d_c, z3d_c)
    _set_src_higen_c(
        gdinfo, x3d_c, y3d_c, z3d_c, P, Q, R,
        src_global, src_local, dx1, dx2, dy1, dy2, dz1, dz2, neighid,
    )
    _allreduce_source(mympi, src_global)
    _interp_source(gdinfo, P, Q, R, src_global, coef_arr, n_coef)

    x3d_tmp_c.copy_(x3d_c)
    y3d_tmp_c.copy_(y3d_c)
    z3d_tmp_c.copy_(z3d_c)

    for it in range(max_iter):
        if mympi.nproc > 1:
            mympi.copy_ghost_layers(gdinfo, (x3d_c, y3d_c, z3d_c),
                                    (x3d_tmp_c, y3d_tmp_c, z3d_tmp_c))
        _core.update_SOR_c(
            x3d_c, y3d_c, z3d_c, x3d_tmp_c, y3d_tmp_c, z3d_tmp_c,
            nx, ny, nz, P, Q, R, float(w),
        )
        mympi.exchange_ghost(gdinfo, x3d_tmp_c, y3d_tmp_c, z3d_tmp_c)

        local_max = torch.zeros(3, dtype=torch.float32)
        _core.compute_residual_c(
            x3d_c, y3d_c, z3d_c, x3d_tmp_c, y3d_tmp_c, z3d_tmp_c,
            nx, ny, nz, local_max,
        )
        global_max = mympi.allreduce_max(local_max)
        x3d_c, x3d_tmp_c = x3d_tmp_c, x3d_c
        y3d_c, y3d_tmp_c = y3d_tmp_c, y3d_c
        z3d_c, z3d_tmp_c = z3d_tmp_c, z3d_c

        P.zero_()
        Q.zero_()
        R.zero_()
        _set_src_higen_c(
            gdinfo, x3d_c, y3d_c, z3d_c, P, Q, R,
            src_global, src_local, dx1, dx2, dy1, dy2, dz1, dz2, neighid,
        )
        _allreduce_source(mympi, src_global)
        _interp_source(gdinfo, P, Q, R, src_global, coef_arr, n_coef)

        if mympi.is_root() and verbose > 0:
            print(f"iter {it + 1}: res_i={float(global_max[0]):.6e} "
                  f"res_j={float(global_max[1]):.6e} "
                  f"res_k={float(global_max[2]):.6e}")

        if (float(global_max[0]) < iter_err
                and float(global_max[1]) < iter_err
                and float(global_max[2]) < iter_err):
            if mympi.is_root():
                print(f"Higenstock method converged at iteration {it + 1}")
            break
    else:
        if mympi.is_root():
            print(f"Higenstock method reached max iterations ({max_iter})")

    x3d.copy_(x3d_c)
    y3d.copy_(y3d_c)
    z3d.copy_(z3d_c)


def _set_src_higen_c(gdinfo: dict, x3d_c: torch.Tensor, y3d_c: torch.Tensor,
                     z3d_c: torch.Tensor, P: torch.Tensor, Q: torch.Tensor,
                     R: torch.Tensor, src_global: dict, src_local: dict,
                     dx1: torch.Tensor, dx2: torch.Tensor,
                     dy1: torch.Tensor, dy2: torch.Tensor,
                     dz1: torch.Tensor, dz2: torch.Tensor,
                     neighid: torch.Tensor) -> None:
    nx, ny, nz = gdinfo["nx"], gdinfo["ny"], gdinfo["nz"]
    ni, nj, nk = gdinfo["ni"], gdinfo["nj"], gdinfo["nk"]
    gni1, gnj1, gnk1 = gdinfo["gni1"], gdinfo["gnj1"], gdinfo["gnk1"]
    total_nx, total_ny, total_nz = (
        gdinfo["total_nx"], gdinfo["total_ny"], gdinfo["total_nz"]
    )
    _core.set_src_higen_c(
        x3d_c, y3d_c, z3d_c, nx, ny, nz, ni, nj, nk, P, Q, R,
        src_global["x1"]["P"], src_global["x1"]["Q"], src_global["x1"]["R"],
        src_global["x2"]["P"], src_global["x2"]["Q"], src_global["x2"]["R"],
        src_global["y1"]["P"], src_global["y1"]["Q"], src_global["y1"]["R"],
        src_global["y2"]["P"], src_global["y2"]["Q"], src_global["y2"]["R"],
        src_global["z1"]["P"], src_global["z1"]["Q"], src_global["z1"]["R"],
        src_global["z2"]["P"], src_global["z2"]["Q"], src_global["z2"]["R"],
        src_local["x1"]["P"], src_local["x1"]["Q"], src_local["x1"]["R"],
        src_local["x2"]["P"], src_local["x2"]["Q"], src_local["x2"]["R"],
        src_local["y1"]["P"], src_local["y1"]["Q"], src_local["y1"]["R"],
        src_local["y2"]["P"], src_local["y2"]["Q"], src_local["y2"]["R"],
        src_local["z1"]["P"], src_local["z1"]["Q"], src_local["z1"]["R"],
        src_local["z2"]["P"], src_local["z2"]["Q"], src_local["z2"]["R"],
        dx1, dx2, dy1, dy2, dz1, dz2, neighid,
        gni1, gnj1, gnk1, total_nx, total_ny, total_nz,
    )
