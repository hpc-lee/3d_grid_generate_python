"""Post-processing: read/merge/sample/stretch/quality/export 3D grids."""

from __future__ import annotations

import argparse
import os
import time
from argparse import Namespace
from typing import Optional, Sequence

import torch

from .boundary import (
    et_arc_stretch,
    xi_arc_stretch,
    zt_arc_stretch,
)
from .config import (
    ConfigError,
    as_bool_int,
    as_int,
    load_config,
    require_keys,
    validate_quality_flags,
)
from .grid import GridData
from .io import read_coord_shard, write_coord_file
from .kernels import _core
from .quality import cal_min_dist, grid_quality_check, print_quality_checks


def _validate_grid_info(cfgs: dict, grid_key: str) -> None:
    require_keys(
        cfgs, (grid_key,), "post-process config"
    )
    info = cfgs[grid_key]
    if not isinstance(info, dict):
        raise ConfigError(f"{grid_key}: expected an object")
    require_keys(
        info,
        ("number_of_grid_points", "number_of_mpiprocs_in", "grid_import_dir"),
        grid_key,
    )
    for key in ("number_of_grid_points", "number_of_mpiprocs_in"):
        value = info[key]
        if not isinstance(value, list) or len(value) != 3:
            raise ConfigError(f"{grid_key}.{key} must be [nx, ny, nz]")
        minimum = 3 if key == "number_of_grid_points" else 1
        for idx, entry in enumerate(value):
            as_int(entry, f"{grid_key}.{key}[{idx}]", minimum)
    if "flag_stretch" in info:
        as_bool_int(info["flag_stretch"], f"{grid_key}.flag_stretch")
        if int(info["flag_stretch"]) == 1:
            require_keys(
                info, ("stretch_direction", "stretch_file"), grid_key
            )
            if info["stretch_direction"] not in ("x", "y", "z"):
                raise ConfigError(
                    f"{grid_key}.stretch_direction must be 'x', 'y' or 'z'"
                )


def validate_postprocess_config(cfgs: dict) -> None:
    require_keys(
        cfgs,
        ("input_grid_number", "grid_export_dir"),
        "post-process config",
    )
    grid_count = as_int(cfgs["input_grid_number"], "input_grid_number", 1)
    for i in range(grid_count):
        _validate_grid_info(cfgs, f"input_grid_info_{i}")
    if grid_count >= 2:
        require_keys(cfgs, ("merge_direction",), "post-process config")
        if cfgs["merge_direction"] not in ("x", "y", "z"):
            raise ConfigError("merge_direction must be 'x', 'y' or 'z'")
    sample_flag = as_bool_int(cfgs.get("flag_sample", 0), "flag_sample")
    if sample_flag == 1:
        factor = cfgs.get("sample_factor", [1, 1, 1])
        if not isinstance(factor, list) or len(factor) != 3:
            raise ConfigError("sample_factor must be [fx, fy, fz]")
        for idx, entry in enumerate(factor):
            as_int(entry, f"sample_factor[{idx}]", 1)
    as_bool_int(cfgs.get("flag_min_dist", 0), "flag_min_dist")
    as_bool_int(cfgs.get("grid_check", 0), "grid_check")
    validate_quality_flags(cfgs)


def cfgs_print(cfgs: dict) -> None:
    print("-" * 20 + " input grid info " + "-" * 20)
    print(f"input_grid_number is {cfgs['input_grid_number']}")
    for i in range(cfgs["input_grid_number"]):
        grid_key = f"input_grid_info_{i}"
        print(f"Grid {i}:")
        print(f"  number_of_grid_points = {cfgs[grid_key]['number_of_grid_points']}")
        print(f"  number_of_mpiprocs_in = {cfgs[grid_key]['number_of_mpiprocs_in']}")
        print(f"  grid_import_dir = {cfgs[grid_key]['grid_import_dir']}")
        if int(cfgs[grid_key].get("flag_stretch", 0)) == 1:
            print(f"  stretch_direction = {cfgs[grid_key]['stretch_direction']}")
    print("-" * 20 + " output grid info " + "-" * 20)
    if cfgs["input_grid_number"] >= 2:
        print(f"merge_direction = {cfgs['merge_direction']}")
    if int(cfgs.get("flag_sample", 0)) == 1:
        print(f"sample_factor = {cfgs.get('sample_factor', [1, 1, 1])}")
    print(f"grid_export_dir = {cfgs['grid_export_dir']}")
    print_quality_checks(cfgs)


def _stretch_arc_lengths(cfgs: dict, grid_key: str) -> torch.Tensor:
    stretch_file = cfgs[grid_key]["stretch_file"]
    with open(stretch_file, "r", encoding="utf-8") as fp:
        lines = [
            line.strip() for line in fp
            if line.strip() and not line.strip().startswith("#")
        ]
    if not lines:
        raise ValueError(f"stretch file {stretch_file} is empty")
    first_val = int(float(lines[0]))
    if first_val == len(lines) - 1:
        values = [float(v) for v in lines[1:first_val + 1]]
    else:
        values = [float(v) for v in lines]
    return torch.tensor(values, dtype=torch.float32)


def _read_one_grid(cfgs: dict, grid_key: str) -> GridData:
    info = cfgs[grid_key]
    nx, ny, nz = (int(v) for v in info["number_of_grid_points"])
    nprocx, nprocy, nprocz = (
        int(v) for v in info["number_of_mpiprocs_in"]
    )
    import_dir = info["grid_import_dir"]
    gd = GridData(nx, ny, nz)
    for kk in range(nprocz):
        for jj in range(nprocy):
            for ii in range(nprocx):
                fname = f"coord_px{ii}_py{jj}_pz{kk}.nc"
                in_file = os.path.join(import_dir, fname)
                x, y, z, gni, cnt = read_coord_shard(in_file)
                gni1, gnj1, gnk1 = gni
                ni, nj, nk = cnt
                if (gni1 < 0 or gnj1 < 0 or gnk1 < 0
                        or gni1 + ni > nx or gnj1 + nj > ny
                        or gnk1 + nk > nz):
                    raise ValueError(
                        f"shard {in_file} exceeds configured grid "
                        f"({nx}, {ny}, {nz})"
                    )
                sl = (slice(gnk1, gnk1 + nk),
                      slice(gnj1, gnj1 + nj),
                      slice(gni1, gni1 + ni))
                gd.x3d[sl] = x
                gd.y3d[sl] = y
                gd.z3d[sl] = z

    if int(info.get("flag_stretch", 0)) == 1:
        arc_len = _stretch_arc_lengths(cfgs, grid_key)
        direction = info["stretch_direction"]
        if direction == "x":
            xi_arc_stretch(gd, arc_len)
        elif direction == "y":
            et_arc_stretch(gd, arc_len)
        else:
            zt_arc_stretch(gd, arc_len)
    return gd


def read_import_coord(cfgs: dict) -> GridData:
    """Read input grids, apply optional stretching, and merge if requested."""
    grid_count = int(cfgs["input_grid_number"])
    grids = [
        _read_one_grid(cfgs, f"input_grid_info_{i}")
        for i in range(grid_count)
    ]
    if grid_count == 1:
        return grids[0]

    merge_dir = cfgs["merge_direction"]
    dims = [(g.nx, g.ny, g.nz) for g in grids]
    if merge_dir == "x":
        ref_y, ref_z = dims[0][1], dims[0][2]
        for d in dims[1:]:
            if d[1] != ref_y or d[2] != ref_z:
                raise ValueError(
                    f"grids merged along x must share ny/nz, got {dims}"
                )
        total = (sum(d[0] for d in dims) - grid_count + 1, ref_y, ref_z)
    elif merge_dir == "y":
        ref_x, ref_z = dims[0][0], dims[0][2]
        for d in dims[1:]:
            if d[0] != ref_x or d[2] != ref_z:
                raise ValueError(
                    f"grids merged along y must share nx/nz, got {dims}"
                )
        total = (ref_x, sum(d[1] for d in dims) - grid_count + 1, ref_z)
    else:
        ref_x, ref_y = dims[0][0], dims[0][1]
        for d in dims[1:]:
            if d[0] != ref_x or d[1] != ref_y:
                raise ValueError(
                    f"grids merged along z must share nx/ny, got {dims}"
                )
        total = (ref_x, ref_y, sum(d[2] for d in dims) - grid_count + 1)

    merge_gd = GridData(*total)
    gni1 = gnj1 = gnk1 = 0
    for i, gd_in in enumerate(grids):
        nx_in, ny_in, nz_in = gd_in.nx, gd_in.ny, gd_in.nz
        if i > 0:
            if merge_dir == "x":
                gni1 -= 1
            elif merge_dir == "y":
                gnj1 -= 1
            else:
                gnk1 -= 1
        k_slice = slice(gnk1, gnk1 + nz_in)
        j_slice = slice(gnj1, gnj1 + ny_in)
        i_slice = slice(gni1, gni1 + nx_in)
        merge_gd.x3d[k_slice, j_slice, i_slice] = gd_in.x3d
        merge_gd.y3d[k_slice, j_slice, i_slice] = gd_in.y3d
        merge_gd.z3d[k_slice, j_slice, i_slice] = gd_in.z3d
        if merge_dir == "x":
            gni1 += nx_in
        elif merge_dir == "y":
            gnj1 += ny_in
        else:
            gnk1 += nz_in
    return merge_gd


def grid_sample(gd: GridData, sample_factor) -> GridData:
    """Tri-linear upsampling of a grid by integer factors [fx, fy, fz]."""
    if not isinstance(sample_factor, (list, tuple)) or len(sample_factor) != 3:
        raise ValueError("sample_factor must be [fx, fy, fz]")
    fx, fy, fz = (int(v) for v in sample_factor)
    if fx < 1 or fy < 1 or fz < 1:
        raise ValueError("sample_factor must be >= 1")
    nx_new = (gd.nx - 1) * fx + 1
    ny_new = (gd.ny - 1) * fy + 1
    nz_new = (gd.nz - 1) * fz + 1
    if nx_new == gd.nx and ny_new == gd.ny and nz_new == gd.nz:
        return gd
    gd_new = GridData(nx_new, ny_new, nz_new)
    _core.sample_interp_c(
        gd.x3d, gd.y3d, gd.z3d,
        gd_new.x3d, gd_new.y3d, gd_new.z3d,
        gd.nx, gd.ny, gd.nz,
        nx_new, ny_new, nz_new,
    )
    return gd_new


def run_postprocess(cfgs: dict, verbose: int = 0) -> None:
    validate_postprocess_config(cfgs)
    cfgs["_verbose"] = int(verbose)
    cfgs_print(cfgs)

    t_start = time.perf_counter()
    gd = read_import_coord(cfgs)
    t_import = time.perf_counter()
    print(f"Import completed: {gd.nx} x {gd.ny} x {gd.nz} grid points")
    print(f"Import time: {t_import - t_start:.2f} s")

    if int(cfgs.get("flag_sample", 0)) == 1:
        sample_factor = cfgs.get("sample_factor", [1, 1, 1])
        print(f"Sampling with factor {sample_factor}...")
        gd = grid_sample(gd, sample_factor)
        print(f"After sampling: {gd.nx} x {gd.ny} x {gd.nz} grid points")

    output_dir = cfgs["grid_export_dir"]
    os.makedirs(output_dir, exist_ok=True)
    gd.fname_part = "px0_py0_pz0"
    gd.ni, gd.nj, gd.nk = gd.nx, gd.ny, gd.nz
    gd.gni1 = gd.gnj1 = gd.gnk1 = 0
    write_coord_file(gd, output_dir)

    if int(cfgs.get("flag_min_dist", 0)) == 1:
        print("Calculating minimum distance...")
        indx_i, indx_j, indx_k, dL_min = cal_min_dist(gd)
        print(
            f"min distance index = ({indx_i}, {indx_j}, {indx_k}), "
            f"dL_min = {dL_min:.6e}"
        )

    if int(cfgs.get("grid_check", 0)) == 1:
        print("******************************************************")
        print("***** grid quality check and export quality data *****")
        print("******************************************************")
        grid_quality_check(gd, cfgs)

    t_end = time.perf_counter()
    print("\n************************************")
    print(f"post-processing total time: {t_end - t_start:.2f} s")
    print("************************************")


def _parse_args(args: Optional[Sequence[str]] = None) -> Namespace:
    parser = argparse.ArgumentParser(
        description="3D grid post-processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args(args)


def main(args_: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(args_)
    run_postprocess(load_config(args.config_file), verbose=args.verbose)


if __name__ == "__main__":
    main()
