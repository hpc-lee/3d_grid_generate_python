"""NetCDF input/output for 3D grid coordinates and quality metrics."""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch
from netCDF4 import Dataset

from .grid import GridData


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()


def _from_numpy(array) -> torch.Tensor:
    return torch.tensor(np.asarray(array), dtype=torch.float32).contiguous()


def _write_attrs(ds: Dataset, global_index: Tuple[int, int, int],
                 count: Tuple[int, int, int]) -> None:
    ds.setncattr(
        "global_index_of_first_physical_points",
        np.array([int(v) for v in global_index], dtype=np.int32),
    )
    ds.setncattr(
        "count_of_physical_points",
        np.array([int(v) for v in count], dtype=np.int32),
    )


def write_coord_shard(output_dir: str, fname_part: str,
                      x: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
                      gni1: int, gnj1: int, gnk1: int,
                      ni: int, nj: int, nk: int) -> None:
    os.makedirs(output_dir, exist_ok=True)
    expected = (nk, nj, ni)
    for name, arr in (("x", x), ("y", y), ("z", z)):
        if tuple(arr.shape) != expected:
            raise ValueError(
                f"coordinate shard {name} shape {tuple(arr.shape)} != {expected}"
            )
    path = os.path.join(output_dir, f"coord_{fname_part}.nc")
    with Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("k", nk)
        ds.createDimension("j", nj)
        ds.createDimension("i", ni)
        x_var = ds.createVariable("x", "f4", ("k", "j", "i"))
        y_var = ds.createVariable("y", "f4", ("k", "j", "i"))
        z_var = ds.createVariable("z", "f4", ("k", "j", "i"))
        _write_attrs(ds, (gni1, gnj1, gnk1), (ni, nj, nk))
        x_var[:, :, :] = _to_numpy(x)
        y_var[:, :, :] = _to_numpy(y)
        z_var[:, :, :] = _to_numpy(z)


def write_quality_shard(output_dir: str, fname_part: str,
                        var: torch.Tensor, gni1: int, gnj1: int, gnk1: int,
                        ni: int, nj: int, nk: int, var_name: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    expected = (nk, nj, ni)
    if tuple(var.shape) != expected:
        raise ValueError(
            f"quality array shape {tuple(var.shape)} != {expected}"
        )
    path = os.path.join(output_dir, f"{var_name}_{fname_part}.nc")
    with Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("k", nk)
        ds.createDimension("j", nj)
        ds.createDimension("i", ni)
        out = ds.createVariable(var_name, "f4", ("k", "j", "i"))
        _write_attrs(ds, (gni1, gnj1, gnk1), (ni, nj, nk))
        out[:, :, :] = _to_numpy(var)


def write_coord_file(gd: GridData, output_dir: str) -> None:
    """Write one ``coord_{fname_part}.nc`` shard."""
    write_coord_shard(
        output_dir, gd.fname_part, gd.x3d, gd.y3d, gd.z3d,
        gd.gni1, gd.gnj1, gd.gnk1, gd.ni, gd.nj, gd.nk,
    )


def write_quality_file(gd: GridData, var: torch.Tensor, output_dir: str,
                       var_name: str) -> None:
    """Write one quality shard with the metric as variable name."""
    write_quality_shard(
        output_dir, gd.fname_part, var,
        gd.gni1, gd.gnj1, gd.gnk1, gd.ni, gd.nj, gd.nk, var_name,
    )


def read_coord_shard(path: str) -> Tuple[torch.Tensor, torch.Tensor,
                                         torch.Tensor, Tuple[int, int, int],
                                         Tuple[int, int, int]]:
    """Read one coordinate shard and return tensors and metadata."""
    try:
        with Dataset(path, "r") as ds:
            ds.set_auto_mask(False)
            try:
                global_index = ds.getncattr("global_index_of_first_physical_points")
                count_points = ds.getncattr("count_of_physical_points")
                x = _from_numpy(ds.variables["x"][:])
                y = _from_numpy(ds.variables["y"][:])
                z = _from_numpy(ds.variables["z"][:])
            except (KeyError, AttributeError) as exc:
                raise ValueError(
                    f"coord file {path} is missing required attribute/variable: {exc}"
                ) from exc
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"coord file not found: {path}") from exc
    except OSError as exc:
        raise OSError(f"cannot read coord file {path}: {exc}") from exc
    gni = tuple(int(global_index[i]) for i in range(3))
    cnt = tuple(int(count_points[i]) for i in range(3))
    expected = (cnt[2], cnt[1], cnt[0])
    if x.shape != expected or y.shape != expected or z.shape != expected:
        raise ValueError(
            f"coord file {path}: data shape {tuple(x.shape)} does not match "
            f"count_of_physical_points={cnt}"
        )
    return x, y, z, gni, cnt
