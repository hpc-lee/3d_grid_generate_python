"""MPI runner for 3D elliptic grid generation."""

from __future__ import annotations

import argparse
import time
from argparse import Namespace
from typing import Optional, Sequence

import torch

from ..config import (
    ConfigError,
    as_float,
    as_int,
    load_config,
    require_keys,
    validate_quality_flags,
)
from ..constants import (
    ELLI_DIRI,
    ELLI_HIGEN,
    LINEAR_TFI,
    METHOD_MAP,
    METHOD_NAMES,
)
from ..grid import GridData
from ..io import write_coord_shard
from ..quality import grid_quality_check, print_quality_checks
from .dirichlet import _coef_tensor, diri_gene
from .grid import check_bdry, grid_info_set, read_bdry_file
from .higenstock import higen_gene
from .mpi import MyMPI3D
from .tfi import linear_tfi


def _parse_method_config(cfgs: dict) -> str:
    if "grid_method" in cfgs:
        method_cfg = cfgs.pop("grid_method")
        if isinstance(method_cfg, str):
            name, params = method_cfg, {}
        elif isinstance(method_cfg, dict):
            if len(method_cfg) != 1:
                raise ConfigError(
                    "grid_method: expected an object with exactly one method "
                    "('linear_tfi', 'elli_diri', or 'elli_higen')"
                )
            name, params = next(iter(method_cfg.items()))
            if params is None:
                params = {}
            if not isinstance(params, dict):
                raise ConfigError(f"grid_method.{name}: expected an object")
        else:
            raise ConfigError("grid_method: expected a string or object")
        if name not in METHOD_MAP:
            raise ConfigError(
                f"grid_method: unsupported method {name!r}; expected "
                "'linear_tfi', 'elli_diri', or 'elli_higen'"
            )
        cfgs["method_itype"] = METHOD_MAP[name]
        cfgs["method_name"] = name
        for key, val in params.items():
            cfgs[key] = val
    elif "method_itype" in cfgs:
        itype = cfgs["method_itype"]
        if itype not in METHOD_NAMES:
            raise ConfigError(f"method_itype: unsupported value {itype!r}")
        cfgs["method_name"] = METHOD_NAMES[itype]
    else:
        cfgs["method_itype"] = LINEAR_TFI
        cfgs["method_name"] = "linear_tfi"
    return cfgs["method_name"]


def validate_elliptic_config(cfgs: dict) -> str:
    method_name = _parse_method_config(cfgs)
    require_keys(
        cfgs,
        (
            "number_of_grid_points_x",
            "number_of_grid_points_y",
            "number_of_grid_points_z",
            "geometry_input_file",
            "grid_export_dir",
        ),
        "elliptic config",
    )
    as_int(cfgs["number_of_grid_points_x"], "number_of_grid_points_x", 3)
    as_int(cfgs["number_of_grid_points_y"], "number_of_grid_points_y", 3)
    as_int(cfgs["number_of_grid_points_z"], "number_of_grid_points_z", 3)
    for key in (
        "number_of_mpiprocs_x", "number_of_mpiprocs_y", "number_of_mpiprocs_z"
    ):
        if key in cfgs:
            as_int(cfgs[key], key, 1)
    validate_quality_flags(cfgs)
    if method_name in ("elli_diri", "elli_higen"):
        _coef_tensor(cfgs)
        if as_float(cfgs.get("iter_err", 1e-4), "iter_err") <= 0:
            raise ConfigError("iter_err must be positive")
        as_int(cfgs.get("max_iter", 1000), "max_iter", 1)
    return method_name


def _print_config(cfgs: dict, method_name: str) -> None:
    print("-------------------------------------------------------")
    print("--> elliptic grid generation parameters:")
    print("-------------------------------------------------------")
    print(f" number_of_grid_points_x  = {cfgs['number_of_grid_points_x']}")
    print(f" number_of_grid_points_y  = {cfgs['number_of_grid_points_y']}")
    print(f" number_of_grid_points_z  = {cfgs['number_of_grid_points_z']}")
    print(f" number_of_mpiprocs_x     = {cfgs.get('number_of_mpiprocs_x', 1)}")
    print(f" number_of_mpiprocs_y     = {cfgs.get('number_of_mpiprocs_y', 1)}")
    print(f" number_of_mpiprocs_z     = {cfgs.get('number_of_mpiprocs_z', 1)}")
    print(f" method                   = {method_name}")
    if method_name in ("elli_diri", "elli_higen"):
        print(f" coef                     = {cfgs.get('coef', [1] * 6)}")
        print(f" iter_err                 = {cfgs.get('iter_err', 1e-4)}")
        print(f" max_iter                 = {cfgs.get('max_iter', 1000)}")
    print(f" geometry_input_file      = {cfgs['geometry_input_file']}")
    print(f" grid_export_dir          = {cfgs['grid_export_dir']}")
    if int(cfgs.get("grid_check", 0)) == 1:
        print_quality_checks(cfgs)
    print()


def run_elliptic(cfgs: dict, verbose: int = 0, comm=None) -> None:
    method_name = validate_elliptic_config(cfgs)
    cfgs["_verbose"] = int(verbose)
    method_itype = cfgs["method_itype"]

    nproc_x = int(cfgs.get("number_of_mpiprocs_x", 1))
    nproc_y = int(cfgs.get("number_of_mpiprocs_y", 1))
    nproc_z = int(cfgs.get("number_of_mpiprocs_z", 1))
    mympi = MyMPI3D(nproc_x, nproc_y, nproc_z, comm)

    if mympi.is_root():
        _print_config(cfgs, method_name)
    gdinfo = grid_info_set(cfgs, mympi)
    if verbose > 0:
        print(f"[rank {mympi.myid}] nx={gdinfo['nx']} ny={gdinfo['ny']} "
              f"nz={gdinfo['nz']} ni={gdinfo['ni']} nj={gdinfo['nj']} "
              f"nk={gdinfo['nk']}")

    bdry = read_bdry_file(gdinfo, cfgs)
    if mympi.is_root():
        check_bdry(
            bdry, gdinfo["total_nx"], gdinfo["total_ny"], gdinfo["total_nz"]
        )

    nx, ny, nz = gdinfo["nx"], gdinfo["ny"], gdinfo["nz"]
    x3d = torch.zeros((nz, ny, nx), dtype=torch.float32)
    y3d = torch.zeros((nz, ny, nx), dtype=torch.float32)
    z3d = torch.zeros((nz, ny, nx), dtype=torch.float32)

    if mympi.is_root():
        print("Initializing grid with linear TFI...")
    linear_tfi(gdinfo, x3d, y3d, z3d, bdry, mympi)
    mympi.exchange_ghost(gdinfo, x3d, y3d, z3d)

    t_start = time.perf_counter()
    if method_itype == ELLI_DIRI:
        if mympi.is_root():
            print("Running Dirichlet elliptic method...")
        diri_gene(gdinfo, x3d, y3d, z3d, bdry, mympi, cfgs)
    elif method_itype == ELLI_HIGEN:
        if mympi.is_root():
            print("Running Higenstock elliptic method...")
        higen_gene(gdinfo, x3d, y3d, z3d, bdry, mympi, cfgs)
    else:
        if mympi.is_root():
            print("Using TFI only (no elliptic iteration)")
    elapsed = time.perf_counter() - t_start
    if mympi.is_root():
        print("\n************************************")
        print(f"grid generate running time: {elapsed:.2f} s")
        print("************************************\n")

    ni, nj, nk = gdinfo["ni"], gdinfo["nj"], gdinfo["nk"]
    gni1, gnj1, gnk1 = gdinfo["gni1"], gdinfo["gnj1"], gdinfo["gnk1"]
    fname_part = (
        f"px{mympi.topoid[0]}_py{mympi.topoid[1]}_pz{mympi.topoid[2]}"
    )
    output_dir = cfgs["grid_export_dir"]
    # Export the full local block including the outermost boundary layer;
    # neighbouring ranks share one overlapping layer with identical values.
    sl = (slice(0, nk + 2), slice(0, nj + 2), slice(0, ni + 2))
    write_coord_shard(
        output_dir, fname_part,
        x3d[sl], y3d[sl], z3d[sl],
        gni1, gnj1, gnk1, ni + 2, nj + 2, nk + 2,
    )
    if mympi.is_root():
        print(f"export coord to file: {output_dir}/coord_{fname_part}.nc")

    if int(cfgs.get("grid_check", 0)) == 1:
        if mympi.is_root():
            print("******************************************************")
            print("***** grid quality check and export quality data *****")
            print("******************************************************")
        gd = GridData(ni + 2, nj + 2, nk + 2)
        gd.x3d.copy_(x3d[sl])
        gd.y3d.copy_(y3d[sl])
        gd.z3d.copy_(z3d[sl])
        gd.gni1, gd.gnj1, gd.gnk1 = gni1, gnj1, gnk1
        gd.fname_part = fname_part
        grid_quality_check(gd, cfgs)


def run_elliptic_from_file(config_file: str, verbose: int = 0, comm=None) -> None:
    run_elliptic(load_config(config_file), verbose=verbose, comm=comm)


def _parse_args(args: Optional[Sequence[str]] = None) -> Namespace:
    parser = argparse.ArgumentParser(
        description="3D elliptic grid generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args(args)


def main(args_: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(args_)
    run_elliptic_from_file(args.config_file, verbose=args.verbose)


if __name__ == "__main__":
    main()
