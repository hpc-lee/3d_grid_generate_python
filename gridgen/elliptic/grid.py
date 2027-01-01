"""Grid decomposition and boundary input for 3D elliptic generation."""

from __future__ import annotations

from typing import Dict

import torch

from ..config import ConfigError
from ..grid import parse_xyz, read_non_comment_lines


def _partition_size(total_interior: int, nproc: int, rank: int) -> int:
    avg = total_interior // nproc
    leftover = total_interior % nproc
    return avg + (1 if rank < leftover else 0)


def _partition_start(total_interior: int, nproc: int, rank: int) -> int:
    avg = total_interior // nproc
    leftover = total_interior % nproc
    if rank == 0:
        return 0
    start = rank * avg
    if leftover != 0:
        start += rank if rank < leftover else leftover
    return start


def grid_info_set(cfgs: dict, mympi=None) -> dict:
    """Calculate local dimensions with one ghost layer on each side."""
    total_nx = int(cfgs["number_of_grid_points_x"])
    total_ny = int(cfgs["number_of_grid_points_y"])
    total_nz = int(cfgs["number_of_grid_points_z"])
    if total_nx < 3 or total_ny < 3 or total_nz < 3:
        raise ConfigError(
            f"grid dimensions must be >=3, got ({total_nx},{total_ny},{total_nz})"
        )
    nproc_x = int(cfgs.get("number_of_mpiprocs_x", 1))
    nproc_y = int(cfgs.get("number_of_mpiprocs_y", 1))
    nproc_z = int(cfgs.get("number_of_mpiprocs_z", 1))
    if nproc_x < 1 or nproc_y < 1 or nproc_z < 1:
        raise ConfigError("number_of_mpiprocs_x/y/z must be positive")
    topoid = list(mympi.topoid) if mympi is not None else [0, 0, 0]

    ni_et = total_nx - 2
    nj_et = total_ny - 2
    nk_et = total_nz - 2
    for label, interior, nproc in (
        ("x", ni_et, nproc_x), ("y", nj_et, nproc_y), ("z", nk_et, nproc_z)
    ):
        if interior < nproc:
            raise ConfigError(
                f"number_of_mpiprocs_{label}={nproc} exceeds interior "
                f"{label} size {interior}"
            )

    ni = _partition_size(ni_et, nproc_x, topoid[0])
    gni1 = _partition_start(ni_et, nproc_x, topoid[0])
    nj = _partition_size(nj_et, nproc_y, topoid[1])
    gnj1 = _partition_start(nj_et, nproc_y, topoid[1])
    nk = _partition_size(nk_et, nproc_z, topoid[2])
    gnk1 = _partition_start(nk_et, nproc_z, topoid[2])
    return {
        "total_nx": total_nx, "total_ny": total_ny, "total_nz": total_nz,
        "nx": ni + 2, "ny": nj + 2, "nz": nk + 2,
        "ni": ni, "nj": nj, "nk": nk,
        "ni1": 1, "ni2": ni,
        "nj1": 1, "nj2": nj,
        "nk1": 1, "nk2": nk,
        "gni1": gni1, "gni2": gni1 + ni - 1,
        "gnj1": gnj1, "gnj2": gnj1 + nj - 1,
        "gnk1": gnk1, "gnk2": gnk1 + nk - 1,
        "nproc_x": nproc_x, "nproc_y": nproc_y, "nproc_z": nproc_z,
    }


def read_bdry_file(gdinfo: dict, cfgs: dict) -> Dict[str, Dict[str, torch.Tensor]]:
    """Read the six boundary surfaces from the elliptic geometry file."""
    total_nx = gdinfo["total_nx"]
    total_ny = gdinfo["total_ny"]
    total_nz = gdinfo["total_nz"]
    path = cfgs["geometry_input_file"]
    lines = read_non_comment_lines(path, "geometry")
    if len(lines) < 3:
        raise ValueError(f"geometry file {path}: incomplete header")
    try:
        file_nx = int(lines[0].split()[0])
        file_ny = int(lines[1].split()[0])
        file_nz = int(lines[2].split()[0])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"geometry file {path}: invalid header") from exc
    if (file_nx, file_ny, file_nz) != (total_nx, total_ny, total_nz):
        raise ValueError(
            f"geometry file {path}: dimensions ({file_nx},{file_ny},{file_nz}) "
            f"do not match config ({total_nx},{total_ny},{total_nz})"
        )

    siz_x = total_ny * total_nz
    siz_y = total_nx * total_nz
    siz_z = total_nx * total_ny
    idx = 3
    bdry: Dict[str, Dict[str, torch.Tensor]] = {}
    for face_name, face_size in (
        ("x1", siz_x), ("x2", siz_x),
        ("y1", siz_y), ("y2", siz_y),
        ("z1", siz_z), ("z2", siz_z),
    ):
        xs = [0.0] * face_size
        ys = [0.0] * face_size
        zs = [0.0] * face_size
        for n in range(face_size):
            if idx >= len(lines):
                raise ValueError(
                    f"geometry file {path}: not enough lines for face {face_name}"
                )
            x, y, z = parse_xyz(lines[idx], path)
            xs[n], ys[n], zs[n] = x, y, z
            idx += 1
        bdry[face_name] = {
            "x": torch.tensor(xs, dtype=torch.float32),
            "y": torch.tensor(ys, dtype=torch.float32),
            "z": torch.tensor(zs, dtype=torch.float32),
        }
    return bdry


def check_bdry(bdry: Dict[str, Dict[str, torch.Tensor]], total_nx: int,
               total_ny: int, total_nz: int, tol: float = 1e-4) -> bool:
    """Check consistency of all 12 shared edges of the six boundary faces."""
    nx, ny, nz = total_nx, total_ny, total_nz

    def face_index(face: str, i: int, j: int, k: int) -> int:
        if face in ("x1", "x2"):
            return k * ny + j
        if face in ("y1", "y2"):
            return k * nx + i
        return j * nx + i

    # Build the two index sets for each edge explicitly to avoid relying on
    # ambiguous sentinel values in ``face_index``.
    def make_edge(face_a, face_b, fixed: dict, vary: str):
        count = {"i": nx, "j": ny, "k": nz}[vary]
        idx_a, idx_b = [], []
        for t in range(count):
            coords = dict(fixed)
            coords[vary] = t
            idx_a.append(face_index(face_a, coords["i"], coords["j"], coords["k"]))
            idx_b.append(face_index(face_b, coords["i"], coords["j"], coords["k"]))
        return (torch.tensor(idx_a, dtype=torch.long),
                torch.tensor(idx_b, dtype=torch.long))

    edge_specs = [
        ("x1", "y1", {"i": 0, "j": 0}, "k"),
        ("x1", "y2", {"i": 0, "j": ny - 1}, "k"),
        ("x2", "y1", {"i": nx - 1, "j": 0}, "k"),
        ("x2", "y2", {"i": nx - 1, "j": ny - 1}, "k"),
        ("x1", "z1", {"i": 0, "k": 0}, "j"),
        ("x1", "z2", {"i": 0, "k": nz - 1}, "j"),
        ("x2", "z1", {"i": nx - 1, "k": 0}, "j"),
        ("x2", "z2", {"i": nx - 1, "k": nz - 1}, "j"),
        ("y1", "z1", {"j": 0, "k": 0}, "i"),
        ("y1", "z2", {"j": 0, "k": nz - 1}, "i"),
        ("y2", "z1", {"j": ny - 1, "k": 0}, "i"),
        ("y2", "z2", {"j": ny - 1, "k": nz - 1}, "i"),
    ]

    errors = 0
    max_diff = 0.0
    for face_a, face_b, fixed, vary in edge_specs:
        idx_a, idx_b = make_edge(face_a, face_b, fixed, vary)
        for comp in ("x", "y", "z"):
            diff = (bdry[face_a][comp][idx_a] - bdry[face_b][comp][idx_b]).abs()
            edge_max = float(diff.max().item()) if diff.numel() else 0.0
            if edge_max > max_diff:
                max_diff = edge_max
            if edge_max > tol:
                errors += int((diff > tol).sum().item())
    if errors > 0:
        print(
            f"Warning: {errors} edge mismatches detected in boundary data "
            f"(max diff {max_diff:.3e}, tol {tol:.1e})"
        )
    return errors == 0
