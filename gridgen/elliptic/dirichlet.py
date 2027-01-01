"""Dirichlet elliptic grid generation with SOR iteration."""

from __future__ import annotations

import torch

from ..kernels import _core


def _coef_tensor(cfgs: dict) -> torch.Tensor:
    coef = cfgs.get("coef", [1.0] * 6)
    if isinstance(coef, list):
        if len(coef) != 6:
            raise ValueError(
                f"coef must contain 6 values for elliptic generation, got {len(coef)}"
            )
        values = coef
    else:
        values = [float(coef)] * 6
    return torch.tensor(values, dtype=torch.float32)


def diri_gene(gdinfo: dict, x3d: torch.Tensor, y3d: torch.Tensor,
              z3d: torch.Tensor, bdry: dict, mympi, cfgs: dict) -> None:
    """Run Dirichlet elliptic grid generation with SOR iteration."""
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

    p_x = torch.zeros(nz * ny * 3 * 2, dtype=torch.float32)
    p_y = torch.zeros(nz * nx * 3 * 2, dtype=torch.float32)
    p_z = torch.zeros(ny * nx * 3 * 2, dtype=torch.float32)
    g11_x = torch.zeros(nz * ny * 2, dtype=torch.float32)
    g22_y = torch.zeros(nz * nx * 2, dtype=torch.float32)
    g33_z = torch.zeros(ny * nx * 2, dtype=torch.float32)
    neighid = mympi.neighid_tensor

    _core.ghost_cal_c(
        x3d_c, y3d_c, z3d_c, nx, ny, nz,
        p_x, p_y, p_z, g11_x, g22_y, g33_z, neighid,
    )
    mympi.exchange_ghost(gdinfo, x3d_c, y3d_c, z3d_c)
    _set_src_diri_c(
        gdinfo, x3d_c, y3d_c, z3d_c, P, Q, R,
        src_global, src_local, p_x, p_y, p_z, g11_x, g22_y, g33_z,
        neighid,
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
        _set_src_diri_c(
            gdinfo, x3d_c, y3d_c, z3d_c, P, Q, R,
            src_global, src_local, p_x, p_y, p_z, g11_x, g22_y, g33_z,
            neighid,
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
                print(f"Dirichlet method converged at iteration {it + 1}")
            break
    else:
        if mympi.is_root():
            print(f"Dirichlet method reached max iterations ({max_iter})")

    x3d.copy_(x3d_c)
    y3d.copy_(y3d_c)
    z3d.copy_(z3d_c)


def _set_src_diri_c(gdinfo: dict, x3d_c: torch.Tensor, y3d_c: torch.Tensor,
                    z3d_c: torch.Tensor, P: torch.Tensor, Q: torch.Tensor,
                    R: torch.Tensor, src_global: dict, src_local: dict,
                    p_x: torch.Tensor, p_y: torch.Tensor, p_z: torch.Tensor,
                    g11_x: torch.Tensor, g22_y: torch.Tensor,
                    g33_z: torch.Tensor, neighid: torch.Tensor) -> None:
    nx, ny, nz = gdinfo["nx"], gdinfo["ny"], gdinfo["nz"]
    ni, nj, nk = gdinfo["ni"], gdinfo["nj"], gdinfo["nk"]
    gni1, gnj1, gnk1 = gdinfo["gni1"], gdinfo["gnj1"], gdinfo["gnk1"]
    total_nx, total_ny, total_nz = (
        gdinfo["total_nx"], gdinfo["total_ny"], gdinfo["total_nz"]
    )
    _core.set_src_diri_c(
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
        p_x, p_y, p_z, g11_x, g22_y, g33_z, neighid,
        gni1, gnj1, gnk1, total_nx, total_ny, total_nz,
    )


def _allreduce_source(mympi, src_global: dict) -> None:
    """Sum boundary source terms computed on their owning MPI ranks."""
    if mympi.nproc == 1:
        return
    for face in src_global.values():
        for comp in ("P", "Q", "R"):
            face[comp].copy_(mympi.allreduce_sum(face[comp]))


def _interp_source(gdinfo: dict, P: torch.Tensor, Q: torch.Tensor,
                   R: torch.Tensor, src_global: dict,
                   coef_arr: torch.Tensor, n_coef: int) -> None:
    nx, ny, nz = gdinfo["nx"], gdinfo["ny"], gdinfo["nz"]
    gni1, gnj1, gnk1 = gdinfo["gni1"], gdinfo["gnj1"], gdinfo["gnk1"]
    total_nx, total_ny, total_nz = (
        gdinfo["total_nx"], gdinfo["total_ny"], gdinfo["total_nz"]
    )
    _core.interp_inner_source_c(
        P, Q, R, nx, ny, nz,
        src_global["x1"]["P"], src_global["x1"]["Q"], src_global["x1"]["R"],
        src_global["x2"]["P"], src_global["x2"]["Q"], src_global["x2"]["R"],
        src_global["y1"]["P"], src_global["y1"]["Q"], src_global["y1"]["R"],
        src_global["y2"]["P"], src_global["y2"]["Q"], src_global["y2"]["R"],
        src_global["z1"]["P"], src_global["z1"]["Q"], src_global["z1"]["R"],
        src_global["z2"]["P"], src_global["z2"]["Q"], src_global["z2"]["R"],
        gni1, gnj1, gnk1, total_nx, total_ny, total_nz,
        coef_arr, int(n_coef),
    )
