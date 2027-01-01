"""3D parabolic curvilinear grid generation (CPU torch + C++ kernels)."""

from __future__ import annotations

import argparse
import time
from argparse import Namespace
from typing import Optional, Sequence

import torch

from .config import (
    ConfigError,
    as_bool_int,
    as_float,
    as_int,
    load_config,
    merge_subconfig,
    require_keys,
    validate_quality_flags,
)
from .constants import DIRE_MAP, X_DIRE, Y_DIRE, Z_DIRE
from .grid import (
    GridData,
    flip_coord_z,
    flip_step_z,
    parse_coord_lines,
    permute_coord_x_back,
    permute_coord_y_back,
    read_non_comment_lines,
)
from .io import write_coord_shard
from .kernels import _core
from .quality import grid_quality_check, print_quality_checks

try:
    from mpi4py import MPI
except ImportError:  # pragma: no cover - mpi4py is a required dependency
    MPI = None


def validate_parabolic_config(cfgs: dict) -> None:
    merge_subconfig(cfgs, "parabolic")
    require_keys(
        cfgs,
        (
            "number_of_grid_points_x",
            "number_of_grid_points_y",
            "number_of_grid_points_z",
            "geometry_input_file",
            "step_input_file",
            "grid_export_dir",
        ),
        "parabolic config",
    )
    as_int(cfgs["number_of_grid_points_x"], "number_of_grid_points_x", 3)
    as_int(cfgs["number_of_grid_points_y"], "number_of_grid_points_y", 3)
    as_int(cfgs["number_of_grid_points_z"], "number_of_grid_points_z", 3)
    as_int(cfgs.get("number_of_mpiprocs", 1), "number_of_mpiprocs", 1)
    as_float(cfgs.get("coef", 40), "coef")
    t2b = as_bool_int(cfgs.get("t2b", 0), "t2b")
    as_bool_int(cfgs.get("grid_check", 0), "grid_check")
    direction = cfgs.get("direction", "z")
    if direction not in DIRE_MAP:
        raise ConfigError(
            f"direction: expected one of 'x', 'y', 'z', got {direction!r}"
        )
    if t2b not in (0, 1):
        raise ConfigError("t2b must be 0 or 1")
    validate_quality_flags(cfgs)


def cfgs_print(cfgs: dict) -> None:
    print("-------------------------------------------------------")
    print("--> parabolic grid generation parameters:")
    print("-------------------------------------------------------")
    print(f" number_of_grid_points_x  = {cfgs['number_of_grid_points_x']}")
    print(f" number_of_grid_points_y  = {cfgs['number_of_grid_points_y']}")
    print(f" number_of_grid_points_z  = {cfgs['number_of_grid_points_z']}")
    print(f" number_of_mpiprocs       = {cfgs.get('number_of_mpiprocs', 1)}")
    print(f" direction                = {cfgs.get('direction', 'z')}")
    print(f" coef                     = {cfgs.get('coef', 40)}")
    print(f" t2b                      = {cfgs.get('t2b', 0)}")
    print(f" geometry_input_file      = {cfgs['geometry_input_file']}")
    print(f" step_input_file          = {cfgs['step_input_file']}")
    print(f" grid_export_dir          = {cfgs['grid_export_dir']}")
    if int(cfgs.get("grid_check", 0)) == 1:
        print_quality_checks(cfgs)
    print()


def grid_info_set(cfgs: dict, mympi=None) -> dict:
    """Calculate local dimensions with ghost cells for y-direction MPI split."""
    dire_itype = DIRE_MAP[cfgs.get("direction", "z")]
    ngx = int(cfgs["number_of_grid_points_x"])
    ngy = int(cfgs["number_of_grid_points_y"])
    ngz = int(cfgs["number_of_grid_points_z"])

    if dire_itype == Z_DIRE:
        total_nx, total_ny, total_nz = ngx, ngy, ngz
    elif dire_itype == Y_DIRE:
        total_nx, total_ny, total_nz = ngx, ngz, ngy
    else:
        total_nx, total_ny, total_nz = ngz, ngy, ngx

    nproc = int(cfgs.get("number_of_mpiprocs", 1))
    ny_et = total_ny - 2
    if ny_et < nproc:
        raise ConfigError(
            f"number_of_mpiprocs={nproc} exceeds interior y size {ny_et}"
        )
    ny_avg = ny_et // nproc
    ny_left = ny_et % nproc
    topoid = int(mympi.topoid[0]) if mympi is not None else 0

    nj = ny_avg + (1 if topoid < ny_left else 0)
    if topoid == 0:
        gnj1 = 0
    else:
        gnj1 = topoid * ny_avg
    if ny_left != 0:
        gnj1 += topoid if topoid < ny_left else ny_left

    ni = total_nx - 2
    nk = total_nz - 2
    info = {
        "total_nx": total_nx, "total_ny": total_ny, "total_nz": total_nz,
        "nx": ni + 2, "ny": nj + 2, "nz": nk + 2,
        "ni": ni, "nj": nj, "nk": nk,
        "ni1": 1, "ni2": ni,
        "nj1": 1, "nj2": nj,
        "nk1": 1, "nk2": nk,
        "gni1": 0, "gni2": ni - 1,
        "gnj1": gnj1, "gnj2": gnj1 + nj - 1,
        "gnk1": 0, "gnk2": nk - 1,
        "dire_itype": dire_itype,
    }
    return info


class MyMPI1D:
    """1D Cartesian MPI topology decomposing the y-direction."""

    def __init__(self, nproc_y: int, comm=None):
        if MPI is None:
            raise ImportError("mpi4py is required for parabolic grid generation")
        self.comm = comm if comm is not None else MPI.COMM_WORLD
        self.myid = int(self.comm.Get_rank())
        self.nproc = int(self.comm.Get_size())
        self.nproc_y = int(nproc_y)
        if self.nproc_y < 1:
            raise ValueError("number_of_mpiprocs must be positive")
        if self.nproc != self.nproc_y:
            raise ValueError(
                f"MPI world size {self.nproc} does not match "
                f"number_of_mpiprocs={self.nproc_y}"
            )
        self.topocomm = self.comm.Create_cart([self.nproc_y],
                                               periods=[False], reorder=False)
        self.topoid = list(self.topocomm.Get_coords(self.myid))
        lo, hi = self.topocomm.Shift(0, 1)
        self.neighid = [
            int(lo) if lo != MPI.PROC_NULL else -2,
            int(hi) if hi != MPI.PROC_NULL else -2,
        ]

    def is_root(self) -> bool:
        return self.myid == 0

    def exchange_coord(self, gdinfo: dict, x3d: torch.Tensor,
                       y3d: torch.Tensor, z3d: torch.Tensor, k: int) -> None:
        """Exchange ghost coordinates in y for layers k and k+1."""
        if self.nproc == 1:
            return
        nx = gdinfo["nx"]
        nj1 = gdinfo["nj1"]
        nj2 = gdinfo["nj2"]

        send_y1 = torch.empty(6 * nx, dtype=torch.float32)
        send_y2 = torch.empty(6 * nx, dtype=torch.float32)
        send_y1[0:nx].copy_(x3d[k, nj1, :])
        send_y1[nx:2 * nx].copy_(y3d[k, nj1, :])
        send_y1[2 * nx:3 * nx].copy_(z3d[k, nj1, :])
        send_y1[3 * nx:4 * nx].copy_(x3d[k + 1, nj1, :])
        send_y1[4 * nx:5 * nx].copy_(y3d[k + 1, nj1, :])
        send_y1[5 * nx:6 * nx].copy_(z3d[k + 1, nj1, :])

        send_y2[0:nx].copy_(x3d[k, nj2, :])
        send_y2[nx:2 * nx].copy_(y3d[k, nj2, :])
        send_y2[2 * nx:3 * nx].copy_(z3d[k, nj2, :])
        send_y2[3 * nx:4 * nx].copy_(x3d[k + 1, nj2, :])
        send_y2[4 * nx:5 * nx].copy_(y3d[k + 1, nj2, :])
        send_y2[5 * nx:6 * nx].copy_(z3d[k + 1, nj2, :])

        recv_y1 = torch.empty(6 * nx, dtype=torch.float32)
        recv_y2 = torch.empty(6 * nx, dtype=torch.float32)
        neigh_lo, neigh_hi = self.neighid

        if neigh_lo != -2 and neigh_hi != -2:
            self.topocomm.Sendrecv(
                send_y1.numpy(), neigh_lo, 0,
                recv_y2.numpy(), neigh_hi, 0,
            )
            self.topocomm.Sendrecv(
                send_y2.numpy(), neigh_hi, 1,
                recv_y1.numpy(), neigh_lo, 1,
            )
        elif neigh_lo != -2:
            self.topocomm.Sendrecv(
                send_y1.numpy(), neigh_lo, 0,
                recv_y1.numpy(), neigh_lo, 1,
            )
        elif neigh_hi != -2:
            self.topocomm.Sendrecv(
                send_y2.numpy(), neigh_hi, 1,
                recv_y2.numpy(), neigh_hi, 0,
            )

        if neigh_lo != -2:
            x3d[k, nj1 - 1, :].copy_(recv_y1[0:nx])
            y3d[k, nj1 - 1, :].copy_(recv_y1[nx:2 * nx])
            z3d[k, nj1 - 1, :].copy_(recv_y1[2 * nx:3 * nx])
            x3d[k + 1, nj1 - 1, :].copy_(recv_y1[3 * nx:4 * nx])
            y3d[k + 1, nj1 - 1, :].copy_(recv_y1[4 * nx:5 * nx])
            z3d[k + 1, nj1 - 1, :].copy_(recv_y1[5 * nx:6 * nx])
        if neigh_hi != -2:
            x3d[k, nj2 + 1, :].copy_(recv_y2[0:nx])
            y3d[k, nj2 + 1, :].copy_(recv_y2[nx:2 * nx])
            z3d[k, nj2 + 1, :].copy_(recv_y2[2 * nx:3 * nx])
            x3d[k + 1, nj2 + 1, :].copy_(recv_y2[3 * nx:4 * nx])
            y3d[k + 1, nj2 + 1, :].copy_(recv_y2[4 * nx:5 * nx])
            z3d[k + 1, nj2 + 1, :].copy_(recv_y2[5 * nx:6 * nx])


def _read_step_file(path: str, expected: int) -> torch.Tensor:
    lines = read_non_comment_lines(path, "step")
    if not lines:
        raise ValueError(f"step file {path} is empty")
    parts = lines[0].split()
    if len(parts) != 1:
        raise ValueError(f"step file {path}: invalid header {lines[0]!r}")
    try:
        num_step = int(parts[0])
    except ValueError as exc:
        raise ValueError(f"step file {path}: invalid step count") from exc
    if num_step != expected:
        raise ValueError(
            f"step file {path}: num_step={num_step} does not match "
            f"expected {expected} (grid points minus 1)"
        )
    if len(lines) - 1 < num_step:
        raise ValueError(
            f"step file {path}: expected {num_step} values, got {len(lines) - 1}"
        )
    try:
        values = [float(line.split()[0]) for line in lines[1:num_step + 1]]
    except (ValueError, IndexError) as exc:
        raise ValueError(f"step file {path}: invalid step value: {exc}") from exc
    return torch.tensor(values, dtype=torch.float32)


def _read_geometry_pair(path: str, dire_itype: int):
    """Read two boundary surfaces from a parabolic geometry file."""
    lines = read_non_comment_lines(path, "geometry")
    if not lines:
        raise ValueError(f"geometry file {path} is empty")
    idx = 0
    header = lines[idx].split()
    if len(header) >= 2:
        num_point_x = int(header[0])
        num_point_y = int(header[1])
        idx += 1
    else:
        num_point_x = int(lines[idx]); idx += 1
        num_point_y = int(lines[idx]); idx += 1

    if dire_itype == X_DIRE:
        # For x-marching, header is "ny nz" (surface normal to x).
        num_point_x, num_point_y = num_point_y, num_point_x
    if num_point_x < 1 or num_point_y < 1:
        raise ValueError(
            f"geometry file {path}: invalid surface dimensions "
            f"({num_point_x}, {num_point_y})"
        )

    count = num_point_x * num_point_y
    surfaces = []
    for _ in range(2):
        raw = parse_coord_lines(lines, idx, count, path)
        idx += count
        if dire_itype == Z_DIRE:
            bz = raw.view(num_point_y, num_point_x, 3).transpose(0, 1).contiguous()
        elif dire_itype == Y_DIRE:
            # file (x, y, z) -> computational (x, z, y)
            bz = raw.view(num_point_y, num_point_x, 3).transpose(0, 1)[:, :, [0, 2, 1]].contiguous()
        else:  # X_DIR: file (x, y, z) -> computational (z, y, x)
            bz = raw.view(num_point_x, num_point_y, 3)[:, :, [2, 1, 0]].contiguous()
        surfaces.append(bz)
    return surfaces[0], surfaces[1]


def read_bdry_file(gdinfo: dict, cfgs: dict):
    """Read boundary surfaces and step sizes for parabolic generation."""
    nx, ny, nz = gdinfo["nx"], gdinfo["ny"], gdinfo["nz"]
    gnj1 = gdinfo["gnj1"]
    dire_itype = gdinfo["dire_itype"]
    total_nx = gdinfo["total_nx"]
    total_ny = gdinfo["total_ny"]
    total_nz = gdinfo["total_nz"]

    step_arr = _read_step_file(cfgs["step_input_file"], total_nz - 1)
    bz1, bz2 = _read_geometry_pair(cfgs["geometry_input_file"], dire_itype)
    if tuple(bz1.shape) != (total_nx, total_ny, 3):
        raise ValueError(
            f"geometry surface shape {tuple(bz1.shape)} != "
            f"({total_nx}, {total_ny}, 3)"
        )

    if gnj1 < 0 or gnj1 + ny > total_ny:
        raise ValueError(
            f"ghost row range [{gnj1}, {gnj1 + ny}) outside [0, {total_ny})"
        )
    x3d = torch.zeros((nz, ny, nx), dtype=torch.float32)
    y3d = torch.zeros((nz, ny, nx), dtype=torch.float32)
    z3d = torch.zeros((nz, ny, nx), dtype=torch.float32)
    jslice = slice(gnj1, gnj1 + ny)
    x3d[0].copy_(bz1[:, jslice, 0].transpose(0, 1))
    y3d[0].copy_(bz1[:, jslice, 1].transpose(0, 1))
    z3d[0].copy_(bz1[:, jslice, 2].transpose(0, 1))
    x3d[nz - 1].copy_(bz2[:, jslice, 0].transpose(0, 1))
    y3d[nz - 1].copy_(bz2[:, jslice, 1].transpose(0, 1))
    z3d[nz - 1].copy_(bz2[:, jslice, 2].transpose(0, 1))
    return x3d, y3d, z3d, step_arr


def para_gene(gdinfo: dict, x3d: torch.Tensor, y3d: torch.Tensor,
              z3d: torch.Tensor, step: torch.Tensor, mympi: MyMPI1D,
              cfgs: dict) -> None:
    """March layers k=1..nz-2 using predictor-corrector kernels."""
    nx, ny, nz = gdinfo["nx"], gdinfo["ny"], gdinfo["nz"]
    coef = float(cfgs.get("coef", 40))
    t2b = int(cfgs.get("t2b", 0))
    verbose = int(cfgs.get("_verbose", 0))

    if mympi.is_root() and t2b == 1:
        print("march direction from top bdry(k=nz-1) to bottom bdry(k=1)")
        print("so we flip bdry, set top bdry to bottom bdry")

    if t2b == 1:
        flip_coord_z(x3d, y3d, z3d)
        flip_step_z(step)

    step_len = torch.zeros(nz, dtype=torch.float32)
    for k in range(1, nz):
        step_len[k] = step_len[k - 1] + step[k - 1]

    for k in range(1, nz - 1):
        _core.predict_point_c(
            x3d, y3d, z3d, nx, ny, nz, k, t2b, coef, step_len
        )
        mympi.exchange_coord(gdinfo, x3d, y3d, z3d, k)
        _core.update_point_c(x3d, y3d, z3d, nx, ny, nz, k)
        mympi.exchange_coord(gdinfo, x3d, y3d, z3d, k)
        if mympi.is_root() and verbose > 0:
            print(f"number of layer is {k + 1}")

    if t2b == 1:
        flip_coord_z(x3d, y3d, z3d)


def _permute_back(dire_itype: int, x3d: torch.Tensor, y3d: torch.Tensor,
                  z3d: torch.Tensor, gdinfo: dict):
    if dire_itype == X_DIRE:
        x3d, y3d, z3d = permute_coord_x_back(x3d, y3d, z3d)
        gdinfo["nx"], gdinfo["nz"] = gdinfo["nz"], gdinfo["nx"]
        gdinfo["ni"], gdinfo["nk"] = gdinfo["nk"], gdinfo["ni"]
        gdinfo["gni1"], gdinfo["gnk1"] = gdinfo["gnk1"], gdinfo["gni1"]
        gdinfo["total_nx"], gdinfo["total_nz"] = (
            gdinfo["total_nz"], gdinfo["total_nx"]
        )
    elif dire_itype == Y_DIRE:
        x3d, y3d, z3d = permute_coord_y_back(x3d, y3d, z3d)
        gdinfo["ny"], gdinfo["nz"] = gdinfo["nz"], gdinfo["ny"]
        gdinfo["nj"], gdinfo["nk"] = gdinfo["nk"], gdinfo["nj"]
        gdinfo["gnj1"], gdinfo["gnk1"] = gdinfo["gnk1"], gdinfo["gnj1"]
        gdinfo["total_ny"], gdinfo["total_nz"] = (
            gdinfo["total_nz"], gdinfo["total_ny"]
        )
    return x3d, y3d, z3d


def run_parabolic(cfgs: dict, verbose: int = 0, comm=None) -> None:
    validate_parabolic_config(cfgs)
    cfgs["_verbose"] = int(verbose)
    dire_itype = DIRE_MAP[cfgs.get("direction", "z")]
    mympi = MyMPI1D(int(cfgs.get("number_of_mpiprocs", 1)), comm)

    if mympi.is_root():
        cfgs_print(cfgs)
    gdinfo = grid_info_set(cfgs, mympi)
    if verbose > 0:
        print(f"[rank {mympi.myid}] nx={gdinfo['nx']} ny={gdinfo['ny']} "
              f"nz={gdinfo['nz']} ni={gdinfo['ni']} nj={gdinfo['nj']} "
              f"nk={gdinfo['nk']} gnj1={gdinfo['gnj1']}")

    x3d, y3d, z3d, step = read_bdry_file(gdinfo, cfgs)
    if dire_itype == Y_DIRE:
        fname_part = f"px0_py0_pz{mympi.topoid[0]}"
    else:
        fname_part = f"px0_py{mympi.topoid[0]}_pz0"

    t_start = time.perf_counter()
    para_gene(gdinfo, x3d, y3d, z3d, step, mympi, cfgs)
    elapsed = time.perf_counter() - t_start
    if mympi.is_root():
        print("\n************************************")
        print(f"grid generate running time: {elapsed:.2f} s")
        print("************************************\n")

    x3d, y3d, z3d = _permute_back(dire_itype, x3d, y3d, z3d, gdinfo)

    ni_phys = gdinfo["ni"]
    nj_phys = gdinfo["nj"]
    nk_phys = gdinfo["nk"]
    gni1_phys = gdinfo["gni1"]
    gnj1_phys = gdinfo["gnj1"]
    gnk1_phys = gdinfo["gnk1"]

    neigh_lo, neigh_hi = mympi.neighid
    if dire_itype in (Z_DIRE, X_DIRE):
        ni = ni_phys + 2
        nk = nk_phys + 2
        nj = nj_phys
        if neigh_lo == -2:
            nj += 1
        if neigh_hi == -2:
            nj += 1
        gni1 = gni1_phys
        gnj1 = gnj1_phys + (1 if mympi.topoid[0] != 0 else 0)
        gnk1 = gnk1_phys
        j_start = 0 if neigh_lo == -2 else 1
        k_start = 0
        i_start = 0
    else:  # Y_DIR: after permutation decomposition is along physical z
        ni = ni_phys + 2
        nj = nj_phys + 2
        nk = nk_phys
        if neigh_lo == -2:
            nk += 1
        if neigh_hi == -2:
            nk += 1
        gni1 = gni1_phys
        gnj1 = gnj1_phys
        gnk1 = gnk1_phys + (1 if mympi.topoid[0] != 0 else 0)
        j_start = 0
        k_start = 0 if neigh_lo == -2 else 1
        i_start = 0

    if (i_start + ni > x3d.shape[2] or j_start + nj > x3d.shape[1]
            or k_start + nk > x3d.shape[0]):
        raise RuntimeError(
            "export slice exceeds local grid: "
            f"grid={tuple(x3d.shape)}, slice=({k_start}:{k_start+nk}, "
            f"{j_start}:{j_start+nj}, {i_start}:{i_start+ni})"
        )

    output_dir = cfgs["grid_export_dir"]
    ou_file = f"coord_{fname_part}.nc"
    write_coord_shard(
        output_dir, fname_part,
        x3d[k_start:k_start + nk, j_start:j_start + nj, i_start:i_start + ni],
        y3d[k_start:k_start + nk, j_start:j_start + nj, i_start:i_start + ni],
        z3d[k_start:k_start + nk, j_start:j_start + nj, i_start:i_start + ni],
        gni1, gnj1, gnk1, ni, nj, nk,
    )
    if mympi.is_root():
        print(f"export coord to file: {output_dir}/{ou_file}")

    print(f"[rank {mympi.myid}] Computing min dist...")

    if int(cfgs.get("grid_check", 0)) == 1:
        if mympi.is_root():
            print("******************************************************")
            print("***** grid quality check and export quality data *****")
            print("******************************************************")
        gd = GridData(ni_phys, nj_phys, nk_phys)
        gd.x3d.copy_(x3d[1:nk_phys + 1, 1:nj_phys + 1, 1:ni_phys + 1])
        gd.y3d.copy_(y3d[1:nk_phys + 1, 1:nj_phys + 1, 1:ni_phys + 1])
        gd.z3d.copy_(z3d[1:nk_phys + 1, 1:nj_phys + 1, 1:ni_phys + 1])
        gd.gni1 = gni1_phys
        gd.gnj1 = gnj1_phys
        gd.gnk1 = gnk1_phys
        gd.fname_part = fname_part
        grid_quality_check(gd, cfgs)


def _parse_args(args: Optional[Sequence[str]] = None) -> Namespace:
    parser = argparse.ArgumentParser(
        description="3D parabolic grid generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args(args)


def main(args_: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(args_)
    run_parabolic(load_config(args.config_file), verbose=args.verbose)


if __name__ == "__main__":
    main()
