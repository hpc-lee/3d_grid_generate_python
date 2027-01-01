"""Boundary preparation, arc-length stretching and geometry file export."""

from __future__ import annotations

from typing import Sequence

import torch

from .grid import GridData
from .kernels import _core


def _as_tensor(values: Sequence[float] | torch.Tensor,
               name: str) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().to(device="cpu", dtype=torch.float32)
    else:
        tensor = torch.tensor(list(values), dtype=torch.float32)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {tuple(tensor.shape)}")
    return tensor


def extend_abs_layer_3d(bdry: torch.Tensor, dx: float, dy: float,
                        nx: int, ny: int, num_pml: int) -> torch.Tensor:
    """Extend a 3D boundary surface with PML layers at both ends.

    ``bdry`` has shape ``(nx, ny, 3)`` with components ``[x, y, z]``.
    """
    if num_pml <= 0:
        return bdry
    if num_pml * 2 >= nx or num_pml * 2 >= ny:
        raise ValueError(
            f"num_pml={num_pml} is too large for surface ({nx}, {ny})"
        )
    if dx == 0 or dy == 0:
        raise ValueError("dx and dy must be non-zero")
    if tuple(bdry.shape) != (nx, ny, 3):
        raise ValueError(
            f"bdry shape {tuple(bdry.shape)} does not match ({nx}, {ny}, 3)"
        )

    coef = 0.7
    # Extend in x-direction (i-axis).
    for j in range(ny):
        for i in range(num_pml - 1, -1, -1):
            dz = bdry[i + 2, j, 2] - bdry[i + 1, j, 2]
            slope = coef * dz / dx
            bdry[i, j, 0] = bdry[i + 1, j, 0] - dx
            bdry[i, j, 1] = bdry[i + 1, j, 1]
            bdry[i, j, 2] = bdry[i + 1, j, 2] - slope * dx

        for i in range(nx - num_pml, nx):
            dz = bdry[i - 1, j, 2] - bdry[i - 2, j, 2]
            slope = coef * dz / dx
            bdry[i, j, 0] = bdry[i - 1, j, 0] + dx
            bdry[i, j, 1] = bdry[i - 1, j, 1]
            bdry[i, j, 2] = bdry[i - 1, j, 2] + slope * dx

    # Extend in y-direction (j-axis).
    for i in range(nx):
        for j in range(num_pml - 1, -1, -1):
            dz = bdry[i, j + 2, 2] - bdry[i, j + 1, 2]
            slope = coef * dz / dy
            bdry[i, j, 0] = bdry[i, j + 1, 0]
            bdry[i, j, 1] = bdry[i, j + 1, 1] - dy
            bdry[i, j, 2] = bdry[i, j + 1, 2] - slope * dy

        for j in range(ny - num_pml, ny):
            dz = bdry[i, j - 1, 2] - bdry[i, j - 2, 2]
            slope = coef * dz / dy
            bdry[i, j, 0] = bdry[i, j - 1, 0]
            bdry[i, j, 1] = bdry[i, j - 1, 1] + dy
            bdry[i, j, 2] = bdry[i, j - 1, 2] + slope * dy

    return bdry


def extend_abs_layer_x_surface(bdry: torch.Tensor, dy: float, dz: float,
                               ny: int, nz: int, num_pml: int) -> torch.Tensor:
    """Extend an x-normal boundary surface, shape ``(nz, ny, 3)``."""
    if num_pml <= 0:
        return bdry
    if num_pml * 2 >= ny or num_pml * 2 >= nz:
        raise ValueError(
            f"num_pml={num_pml} is too large for x-surface ({nz}, {ny})"
        )
    if dy == 0 or dz == 0:
        raise ValueError("dy and dz must be non-zero")
    if tuple(bdry.shape) != (nz, ny, 3):
        raise ValueError(
            f"bdry shape {tuple(bdry.shape)} does not match ({nz}, {ny}, 3)"
        )
    coef = 0.7
    # Extend along physical y (array axis 1).
    for k in range(nz):
        for j in range(num_pml - 1, -1, -1):
            x1, x2 = bdry[k, j + 1, 0], bdry[k, j + 2, 0]
            bdry[k, j, 0] = x1 - coef * (x2 - x1)
            bdry[k, j, 1] = bdry[k, j + 1, 1] - dy
            bdry[k, j, 2] = bdry[k, j + 1, 2]
        for j in range(ny - num_pml, ny):
            x1, x2 = bdry[k, j - 1, 0], bdry[k, j - 2, 0]
            bdry[k, j, 0] = x1 + coef * (x1 - x2)
            bdry[k, j, 1] = bdry[k, j - 1, 1] + dy
            bdry[k, j, 2] = bdry[k, j - 1, 2]
    # Extend along physical z (array axis 0).
    for j in range(ny):
        for k in range(num_pml - 1, -1, -1):
            x1, x2 = bdry[k + 1, j, 0], bdry[k + 2, j, 0]
            bdry[k, j, 0] = x1 - coef * (x2 - x1)
            bdry[k, j, 1] = bdry[k + 1, j, 1]
            bdry[k, j, 2] = bdry[k + 1, j, 2] - dz
        for k in range(nz - num_pml, nz):
            x1, x2 = bdry[k - 1, j, 0], bdry[k - 2, j, 0]
            bdry[k, j, 0] = x1 + coef * (x1 - x2)
            bdry[k, j, 1] = bdry[k - 1, j, 1]
            bdry[k, j, 2] = bdry[k - 1, j, 2] + dz
    return bdry


def extend_abs_layer_y_surface(bdry: torch.Tensor, dx: float, dz: float,
                               nx: int, nz: int, num_pml: int) -> torch.Tensor:
    """Extend a y-normal boundary surface, shape ``(nz, nx, 3)``."""
    if num_pml <= 0:
        return bdry
    if num_pml * 2 >= nx or num_pml * 2 >= nz:
        raise ValueError(
            f"num_pml={num_pml} is too large for y-surface ({nz}, {nx})"
        )
    if dx == 0 or dz == 0:
        raise ValueError("dx and dz must be non-zero")
    if tuple(bdry.shape) != (nz, nx, 3):
        raise ValueError(
            f"bdry shape {tuple(bdry.shape)} does not match ({nz}, {nx}, 3)"
        )
    coef = 0.7
    # Extend along physical x (array axis 1).
    for k in range(nz):
        for i in range(num_pml - 1, -1, -1):
            y1, y2 = bdry[k, i + 1, 1], bdry[k, i + 2, 1]
            bdry[k, i, 0] = bdry[k, i + 1, 0] - dx
            bdry[k, i, 1] = y1 - coef * (y2 - y1)
            bdry[k, i, 2] = bdry[k, i + 1, 2]
        for i in range(nx - num_pml, nx):
            y1, y2 = bdry[k, i - 1, 1], bdry[k, i - 2, 1]
            bdry[k, i, 0] = bdry[k, i - 1, 0] + dx
            bdry[k, i, 1] = y1 + coef * (y1 - y2)
            bdry[k, i, 2] = bdry[k, i - 1, 2]
    # Extend along physical z (array axis 0).
    for i in range(nx):
        for k in range(num_pml - 1, -1, -1):
            y1, y2 = bdry[k + 1, i, 1], bdry[k + 2, i, 1]
            bdry[k, i, 0] = bdry[k + 1, i, 0]
            bdry[k, i, 1] = y1 - coef * (y2 - y1)
            bdry[k, i, 2] = bdry[k + 1, i, 2] - dz
        for k in range(nz - num_pml, nz):
            y1, y2 = bdry[k - 1, i, 1], bdry[k - 2, i, 1]
            bdry[k, i, 0] = bdry[k - 1, i, 0]
            bdry[k, i, 1] = y1 + coef * (y1 - y2)
            bdry[k, i, 2] = bdry[k - 1, i, 2] + dz
    return bdry


def arc_strech(A: float, bdry: torch.Tensor) -> torch.Tensor:
    """Redistribute boundary points with an exponential arc-length law.

    ``bdry`` has shape ``(npoints, 3)``; the historical spelling is kept.
    """
    if bdry.ndim != 2 or bdry.shape[1] != 3:
        raise ValueError(
            f"bdry must have shape (npoints, 3), got {tuple(bdry.shape)}"
        )
    npoints = bdry.shape[0]
    if npoints < 3:
        return bdry
    x0 = bdry[:, 0].clone()
    y0 = bdry[:, 1].clone()
    z0 = bdry[:, 2].clone()

    s = torch.zeros(npoints, dtype=bdry.dtype, device=bdry.device)
    for i in range(1, npoints):
        ds = torch.sqrt(
            (x0[i] - x0[i - 1]) ** 2
            + (y0[i] - y0[i - 1]) ** 2
            + (z0[i] - z0[i - 1]) ** 2
        )
        s[i] = s[i - 1] + ds
    if float(s[-1]) == 0.0:
        raise ValueError("cannot arc-stretch a zero-length boundary")

    u = s / s[-1]
    for i in range(1, npoints - 1):
        xi = i / (npoints - 1)
        if A == 0.0:
            r = torch.as_tensor(xi, dtype=bdry.dtype, device=bdry.device)
        else:
            r = (torch.exp(torch.as_tensor(A * xi, dtype=bdry.dtype,
                                           device=bdry.device)) - 1.0) / (
                torch.exp(torch.as_tensor(A, dtype=bdry.dtype,
                                          device=bdry.device)) - 1.0
            )
        n = 0
        for m in range(npoints - 1):
            if r >= u[m] and r < u[m + 1]:
                n = m
                break
        du = u[n + 1] - u[n]
        ratio = (r - u[n]) / du if float(du) != 0.0 else torch.zeros_like(r)
        bdry[i, 0] = x0[n] + (x0[n + 1] - x0[n]) * ratio
        bdry[i, 1] = y0[n] + (y0[n + 1] - y0[n]) * ratio
        bdry[i, 2] = z0[n] + (z0[n + 1] - z0[n]) * ratio
    return bdry


def _arc_stretch_direction(gd: GridData, arc_len: torch.Tensor,
                           direction: str) -> None:
    expected = {"x": gd.nx, "y": gd.ny, "z": gd.nz}[direction]
    if arc_len.numel() != expected:
        raise ValueError(
            f"arc_len length {arc_len.numel()} does not match {direction} "
            f"dimension {expected}"
        )
    if expected < 2:
        raise ValueError("arc-length stretching requires at least 2 points")
    func = {
        "x": _core.xi_arc_stretch_c,
        "y": _core.et_arc_stretch_c,
        "z": _core.zt_arc_stretch_c,
    }[direction]
    func(gd.x3d, gd.y3d, gd.z3d, gd.nx, gd.ny, gd.nz,
         arc_len, arc_len.numel())


def xi_arc_stretch(gd: GridData, arc_len: torch.Tensor) -> None:
    """Arc-length stretching in the xi (x) direction."""
    _arc_stretch_direction(gd, _as_tensor(arc_len, "arc_len"), "x")


def et_arc_stretch(gd: GridData, arc_len: torch.Tensor) -> None:
    """Arc-length stretching in the eta (y) direction."""
    _arc_stretch_direction(gd, _as_tensor(arc_len, "arc_len"), "y")


def zt_arc_stretch(gd: GridData, arc_len: torch.Tensor) -> None:
    """Arc-length stretching in the zeta (z) direction."""
    _arc_stretch_direction(gd, _as_tensor(arc_len, "arc_len"), "z")


def _write_surface(fd, surface: torch.Tensor, outer_is_first: bool) -> None:
    values = surface.tolist()
    n_first = len(values)
    n_second = len(values[0])
    n_outer = n_first if outer_is_first else n_second
    n_inner = n_second if outer_is_first else n_first
    for outer in range(n_outer):
        for inner in range(n_inner):
            point = values[outer][inner] if outer_is_first else values[inner][outer]
            fd.write(f"{point[0]:.9e} {point[1]:.9e} {point[2]:.9e}\n")


def export_bdry_z(bz1: torch.Tensor, bz2: torch.Tensor, nx: int, ny: int,
                  file_dir: str) -> None:
    """Export z-normal boundary pair; surfaces have shape ``(nx, ny, 3)``."""
    if tuple(bz1.shape) != (nx, ny, 3) or tuple(bz2.shape) != (nx, ny, 3):
        raise ValueError(
            f"expected surfaces of shape ({nx}, {ny}, 3), got "
            f"{tuple(bz1.shape)} and {tuple(bz2.shape)}"
        )
    with open(file_dir, "w", encoding="utf-8") as fd:
        fd.write("# nx ny number\n")
        fd.write(f"{nx} {ny}\n")
        fd.write("# bz1 coords\n")
        _write_surface(fd, bz1, False)
        fd.write("# bz2 coords\n")
        _write_surface(fd, bz2, False)


def export_bdry_x(bx1: torch.Tensor, bx2: torch.Tensor, ny: int, nz: int,
                  file_dir: str) -> None:
    """Export x-normal boundary pair; surfaces have shape ``(nz, ny, 3)``."""
    if tuple(bx1.shape) != (nz, ny, 3) or tuple(bx2.shape) != (nz, ny, 3):
        raise ValueError(
            f"expected surfaces of shape ({nz}, {ny}, 3), got "
            f"{tuple(bx1.shape)} and {tuple(bx2.shape)}"
        )
    with open(file_dir, "w", encoding="utf-8") as fd:
        fd.write("# ny nz number\n")
        fd.write(f"{ny} {nz}\n")
        fd.write("# bx1 coords\n")
        _write_surface(fd, bx1, True)
        fd.write("# bx2 coords\n")
        _write_surface(fd, bx2, True)


def export_bdry_y(by1: torch.Tensor, by2: torch.Tensor, nx: int, nz: int,
                  file_dir: str) -> None:
    """Export y-normal boundary pair; surfaces have shape ``(nz, nx, 3)``."""
    if tuple(by1.shape) != (nz, nx, 3) or tuple(by2.shape) != (nz, nx, 3):
        raise ValueError(
            f"expected surfaces of shape ({nz}, {nx}, 3), got "
            f"{tuple(by1.shape)} and {tuple(by2.shape)}"
        )
    with open(file_dir, "w", encoding="utf-8") as fd:
        fd.write("# nx nz number\n")
        fd.write(f"{nx} {nz}\n")
        fd.write("# by1 coords\n")
        _write_surface(fd, by1, True)
        fd.write("# by2 coords\n")
        _write_surface(fd, by2, True)


def export_bdry_6(x1: torch.Tensor, x2: torch.Tensor, y1: torch.Tensor,
                  y2: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor,
                  nx: int, ny: int, nz: int, file_dir: str) -> None:
    """Export six elliptic boundary faces to a text file."""
    expected = (
        ("x1", x1, (ny, nz, 3)), ("x2", x2, (ny, nz, 3)),
        ("y1", y1, (nx, nz, 3)), ("y2", y2, (nx, nz, 3)),
        ("z1", z1, (nx, ny, 3)), ("z2", z2, (nx, ny, 3)),
    )
    for name, arr, shape in expected:
        if tuple(arr.shape) != shape:
            raise ValueError(
                f"{name}: expected shape {shape}, got {tuple(arr.shape)}"
            )
    with open(file_dir, "w", encoding="utf-8") as fd:
        fd.write(f"{nx}\n{ny}\n{nz}\n")
        for face, face_name in (
            (x1, "x1"), (x2, "x2"), (y1, "y1"),
            (y2, "y2"), (z1, "z1"), (z2, "z2"),
        ):
            fd.write(f"# boundary_{face_name}\n")
            _write_surface(fd, face, False)
