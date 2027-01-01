"""3D hyperbolic curvilinear grid generation (CPU torch + C++ kernels)."""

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
    parse_coord_lines,
    permute_coord_x_back,
    permute_coord_y_back,
    read_non_comment_lines,
)
from .io import write_coord_file
from .kernels import _core
from .quality import grid_quality_check, print_quality_checks


def validate_hyperbolic_config(cfgs: dict) -> None:
    merge_subconfig(cfgs, "hyperbolic")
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
        "hyperbolic config",
    )
    as_int(cfgs["number_of_grid_points_x"], "number_of_grid_points_x", 3)
    as_int(cfgs["number_of_grid_points_y"], "number_of_grid_points_y", 3)
    as_int(cfgs["number_of_grid_points_z"], "number_of_grid_points_z", 3)
    as_float(cfgs.get("coef", 40), "coef")
    t2b = as_bool_int(cfgs.get("t2b", 0), "t2b")
    as_bool_int(cfgs.get("flag_stretch", 0), "flag_stretch")
    as_bool_int(cfgs.get("grid_check", 0), "grid_check")
    as_float(cfgs.get("epsilon_x", 0.0), "epsilon_x")
    as_float(cfgs.get("epsilon_y", 0.0), "epsilon_y")
    if cfgs.get("direction", "z") not in DIRE_MAP:
        raise ConfigError(
            f"direction: expected one of 'x', 'y', 'z', got {cfgs.get('direction')!r}"
        )
    if t2b not in (0, 1):
        raise ConfigError("t2b must be 0 or 1")
    validate_quality_flags(cfgs)


def cfgs_print(cfgs: dict) -> None:
    dire_itype = DIRE_MAP[cfgs.get("direction", "z")]
    print("-------------------------------------------------------")
    print("--> hyperbolic grid generation parameters:")
    print("-------------------------------------------------------")
    print(f" number_of_grid_points_x  = {cfgs['number_of_grid_points_x']}")
    print(f" number_of_grid_points_y  = {cfgs['number_of_grid_points_y']}")
    print(f" number_of_grid_points_z  = {cfgs['number_of_grid_points_z']}")
    print(f" direction                = {cfgs.get('direction', 'z')}")
    print(f" coef                     = {cfgs.get('coef', 40)}")
    print(f" t2b                      = {cfgs.get('t2b', 0)}")
    print(f" flag_stretch             = {cfgs.get('flag_stretch', 0)}")
    print(f" bdry_x_itype             = "
          f"{cfgs.get('bdry_x_itype', cfgs.get('bdry_x_type', 0))}")
    print(f" bdry_y_itype             = "
          f"{cfgs.get('bdry_y_itype', cfgs.get('bdry_y_type', 0))}")
    print(f" epsilon_x                = {cfgs.get('epsilon_x', 0.0)}")
    print(f" epsilon_y                = {cfgs.get('epsilon_y', 0.0)}")
    print(f" geometry_input_file      = {cfgs['geometry_input_file']}")
    print(f" step_input_file          = {cfgs['step_input_file']}")
    print(f" grid_export_dir          = {cfgs['grid_export_dir']}")
    if int(cfgs.get("grid_check", 0)) == 1:
        print_quality_checks(cfgs)
    print()


def _read_step_count(path: str) -> int:
    lines = read_non_comment_lines(path, "step")
    if not lines:
        raise ValueError(f"step file {path} is empty")
    try:
        return int(lines[0].split()[0])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"step file {path}: invalid step count") from exc


def _geometry_header(path: str):
    lines = read_non_comment_lines(path, "geometry")
    if not lines:
        raise ValueError(f"geometry file {path} is empty")
    parts = lines[0].split()
    if len(parts) >= 2:
        return int(parts[0]), int(parts[1])
    if len(lines) < 2:
        raise ValueError(f"geometry file {path}: incomplete header")
    return int(parts[0]), int(lines[1].split()[0])


def grid_info_set(cfgs: dict) -> dict:
    """Calculate grid dimensions for the serial hyperbolic method."""
    dire_itype = DIRE_MAP[cfgs.get("direction", "z")]
    num_step = _read_step_count(cfgs["step_input_file"])
    first, second = _geometry_header(cfgs["geometry_input_file"])
    if dire_itype == Z_DIRE:
        total_nx, total_ny, total_nz = first, second, num_step + 1
    elif dire_itype == Y_DIRE:
        # Header gives physical (nx, nz); y is the marching direction.
        total_nx, total_ny, total_nz = first, second, num_step + 1
    else:  # X_DIR: header gives physical (ny, nz); x is the marching direction.
        total_nx, total_ny, total_nz = second, first, num_step + 1
    if total_nx < 3 or total_ny < 3 or total_nz < 3:
        raise ConfigError(
            f"hyperbolic grid dimensions must be >=3, got "
            f"({total_nx},{total_ny},{total_nz})"
        )
    return {
        "total_nx": total_nx, "total_ny": total_ny, "total_nz": total_nz,
        "nx": total_nx, "ny": total_ny, "nz": total_nz,
        "dire_itype": dire_itype,
    }


def _read_step_values(path: str, expected: int) -> torch.Tensor:
    lines = read_non_comment_lines(path, "step")
    num_step = int(lines[0].split()[0])
    if num_step != expected:
        raise ValueError(
            f"step file {path}: num_step={num_step} does not match {expected}"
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


def read_bdry_file(gdinfo: dict, cfgs: dict):
    """Read the initial boundary surface and step lengths."""
    nx, ny, nz = gdinfo["nx"], gdinfo["ny"], gdinfo["nz"]
    dire_itype = gdinfo["dire_itype"]
    total_nx = gdinfo["total_nx"]
    total_ny = gdinfo["total_ny"]
    total_nz = gdinfo["total_nz"]

    step_arr = _read_step_values(cfgs["step_input_file"], total_nz - 1)
    lines = read_non_comment_lines(cfgs["geometry_input_file"], "geometry")
    if not lines:
        raise ValueError(f"geometry file {cfgs['geometry_input_file']} is empty")
    idx = 0
    header = lines[idx].split()
    if len(header) >= 2:
        first, second = int(header[0]), int(header[1])
        idx += 1
    else:
        first = int(lines[idx]); idx += 1
        second = int(lines[idx]); idx += 1

    if dire_itype in (Z_DIRE, Y_DIRE):
        num_point_x, num_point_y = first, second
    else:  # X_DIR
        num_point_y, num_point_x = first, second

    if num_point_x != total_nx or num_point_y != total_ny:
        raise ValueError(
            f"geometry surface dimensions ({num_point_x}, {num_point_y}) do not "
            f"match expected ({total_nx}, {total_ny})"
        )

    count = num_point_x * num_point_y
    raw = parse_coord_lines(lines, idx, count, cfgs["geometry_input_file"])
    if dire_itype == Z_DIRE:
        bz1 = raw.view(num_point_y, num_point_x, 3).transpose(0, 1).contiguous()
    elif dire_itype == Y_DIRE:
        bz1 = raw.view(num_point_y, num_point_x, 3).transpose(0, 1)[:, :, [0, 2, 1]].contiguous()
    else:
        bz1 = raw.view(num_point_x, num_point_y, 3)[:, :, [2, 1, 0]].contiguous()

    x3d = torch.zeros((nz, ny, nx), dtype=torch.float32)
    y3d = torch.zeros((nz, ny, nx), dtype=torch.float32)
    z3d = torch.zeros((nz, ny, nx), dtype=torch.float32)
    x3d[0].copy_(bz1[:, :, 0].transpose(0, 1))
    y3d[0].copy_(bz1[:, :, 1].transpose(0, 1))
    z3d[0].copy_(bz1[:, :, 2].transpose(0, 1))
    return x3d, y3d, z3d, step_arr


def hyper_gene(gdinfo: dict, x3d: torch.Tensor, y3d: torch.Tensor,
               z3d: torch.Tensor, step: torch.Tensor, cfgs: dict) -> None:
    nx, ny, nz = gdinfo["nx"], gdinfo["ny"], gdinfo["nz"]
    coef = float(cfgs.get("coef", 40))
    t2b = int(cfgs.get("t2b", 0))
    flag_stretch = int(cfgs.get("flag_stretch", 0))
    bdry_x_itype = int(cfgs.get("bdry_x_itype", cfgs.get("bdry_x_type", 0)))
    bdry_y_itype = int(cfgs.get("bdry_y_itype", cfgs.get("bdry_y_type", 0)))
    epsilon_x = float(cfgs.get("epsilon_x", 0.0))
    epsilon_y = float(cfgs.get("epsilon_y", 0.0))
    _core.hyper_gene_c(
        x3d, y3d, z3d, step,
        nx, ny, nz,
        coef, t2b, flag_stretch,
        bdry_x_itype, bdry_y_itype,
        epsilon_x, epsilon_y,
    )


def _permute_back(dire_itype: int, x3d: torch.Tensor, y3d: torch.Tensor,
                  z3d: torch.Tensor, gdinfo: dict):
    if dire_itype == X_DIRE:
        x3d, y3d, z3d = permute_coord_x_back(x3d, y3d, z3d)
        gdinfo["nx"], gdinfo["nz"] = gdinfo["nz"], gdinfo["nx"]
        gdinfo["total_nx"], gdinfo["total_nz"] = (
            gdinfo["total_nz"], gdinfo["total_nx"]
        )
    elif dire_itype == Y_DIRE:
        x3d, y3d, z3d = permute_coord_y_back(x3d, y3d, z3d)
        gdinfo["ny"], gdinfo["nz"] = gdinfo["nz"], gdinfo["ny"]
        gdinfo["total_ny"], gdinfo["total_nz"] = (
            gdinfo["total_nz"], gdinfo["total_ny"]
        )
    return x3d, y3d, z3d


def run_hyperbolic(cfgs: dict, verbose: int = 0) -> None:
    validate_hyperbolic_config(cfgs)
    cfgs["_verbose"] = int(verbose)
    if verbose > 0:
        cfgs_print(cfgs)
    gdinfo = grid_info_set(cfgs)
    if verbose > 0:
        print(f"nx={gdinfo['nx']} ny={gdinfo['ny']} nz={gdinfo['nz']}")
    x3d, y3d, z3d, step = read_bdry_file(gdinfo, cfgs)

    t2b = int(cfgs.get("t2b", 0))
    if verbose > 0 and t2b == 1:
        print("march direction from top bdry(k=nz-1) to bottom bdry(k=1)")
        print("so we flip bdry, set top bdry to bottom bdry")

    t_start = time.perf_counter()
    hyper_gene(gdinfo, x3d, y3d, z3d, step, cfgs)
    elapsed = time.perf_counter() - t_start
    print("\n************************************")
    print(f"grid generate running time: {elapsed:.2f} s")
    print("************************************\n")

    dire_itype = gdinfo["dire_itype"]
    x3d, y3d, z3d = _permute_back(dire_itype, x3d, y3d, z3d, gdinfo)

    nx = gdinfo["total_nx"]
    ny = gdinfo["total_ny"]
    nz = gdinfo["total_nz"]
    gd = GridData(nx, ny, nz)
    gd.x3d = x3d
    gd.y3d = y3d
    gd.z3d = z3d
    output_dir = cfgs["grid_export_dir"]
    write_coord_file(gd, output_dir)
    print(f"export coord to file: {output_dir}/coord_{gd.fname_part}.nc")

    if int(cfgs.get("grid_check", 0)) == 1:
        print("******************************************************")
        print("***** grid quality check and export quality data *****")
        print("******************************************************")
        grid_quality_check(gd, cfgs)


def _parse_args(args: Optional[Sequence[str]] = None) -> Namespace:
    parser = argparse.ArgumentParser(
        description="3D hyperbolic grid generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args(args)


def main(args_: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(args_)
    run_hyperbolic(load_config(args.config_file), verbose=args.verbose)


if __name__ == "__main__":
    main()
