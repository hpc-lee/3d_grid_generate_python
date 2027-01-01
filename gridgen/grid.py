"""Shared grid container and low-level tensor helpers."""

from __future__ import annotations

import torch


class GridData:
    """CPU torch-backed 3D grid coordinates and decomposition metadata.

    Coordinates are stored in ``x3d``, ``y3d`` and ``z3d`` with shape
    ``(nz, ny, nx)`` and dtype ``torch.float32`` (row-major C order).
    """

    def __init__(self, nx: int = 0, ny: int = 0, nz: int = 0):
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        self.ni = self.nx
        self.nj = self.ny
        self.nk = self.nz

        self.fname_part = "px0_py0_pz0"
        self.gni1 = 0
        self.gnj1 = 0
        self.gnk1 = 0

        self.x3d = torch.zeros((self.nz, self.ny, self.nx), dtype=torch.float32)
        self.y3d = torch.zeros((self.nz, self.ny, self.nx), dtype=torch.float32)
        self.z3d = torch.zeros((self.nz, self.ny, self.nx), dtype=torch.float32)
        self.step = torch.zeros((max(self.nz - 1, 0),), dtype=torch.float32)


def flip_coord_z(x3d: torch.Tensor, y3d: torch.Tensor,
                 z3d: torch.Tensor) -> None:
    """Reverse coordinates in the z (first) direction in place."""
    x3d.copy_(x3d.flip(0))
    y3d.copy_(y3d.flip(0))
    z3d.copy_(z3d.flip(0))


def flip_step_z(step: torch.Tensor) -> None:
    """Reverse a 1-D step array in place."""
    step.copy_(step.flip(0))


def permute_coord_x_back(x3d: torch.Tensor, y3d: torch.Tensor,
                         z3d: torch.Tensor):
    """Return coordinates transposed from x-marching to physical order."""
    return (
        z3d.transpose(0, 2).contiguous(),
        y3d.transpose(0, 2).contiguous(),
        x3d.transpose(0, 2).contiguous(),
    )


def permute_coord_y_back(x3d: torch.Tensor, y3d: torch.Tensor,
                         z3d: torch.Tensor):
    """Return coordinates transposed from y-marching to physical order."""
    return (
        x3d.transpose(0, 1).contiguous(),
        z3d.transpose(0, 1).contiguous(),
        y3d.transpose(0, 1).contiguous(),
    )


def read_non_comment_lines(path: str, name: str) -> list[str]:
    """Read stripped non-empty, non-comment lines from a text file."""
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return [
                line.strip()
                for line in fp
                if line.strip() and not line.lstrip().startswith("#")
            ]
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{name} file not found: {path}") from exc
    except OSError as exc:
        raise OSError(f"cannot read {name} file {path}: {exc}") from exc


def parse_xyz(line: str, path: str) -> tuple[float, float, float]:
    parts = line.split()
    if len(parts) < 3:
        raise ValueError(
            f"{path}: expected three coordinate values, got {line!r}"
        )
    try:
        return float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError as exc:
        raise ValueError(f"{path}: invalid coordinate line {line!r}") from exc

def parse_coord_lines(lines: list[str], start: int, count: int,
                      path: str) -> torch.Tensor:
    """Parse ``count`` ``x y z`` lines into a ``(count, 3)`` FP32 tensor."""
    if start + count > len(lines):
        raise ValueError(
            f"{path}: expected {count} coordinate lines from line {start}, "
            f"got {len(lines) - start}"
        )
    rows = []
    append = rows.append
    for offset in range(count):
        parts = lines[start + offset].split()
        if len(parts) < 3:
            raise ValueError(
                f"{path}: expected three coordinate values, got "
                f"{lines[start + offset]!r}"
            )
        try:
            append((float(parts[0]), float(parts[1]), float(parts[2])))
        except ValueError as exc:
            raise ValueError(
                f"{path}: invalid coordinate line {lines[start + offset]!r}"
            ) from exc
    return torch.tensor(rows, dtype=torch.float32)

