"""MPI 3D Cartesian topology and ghost-cell exchange for the elliptic solver."""

from __future__ import annotations

from typing import List

import torch
from mpi4py import MPI


class MyMPI3D:
    """3D Cartesian MPI topology decomposing x, y and z directions."""

    def __init__(self, nproc_x: int, nproc_y: int, nproc_z: int, comm=None):
        self.comm = comm if comm is not None else MPI.COMM_WORLD
        self.myid = int(self.comm.Get_rank())
        self.nproc = int(self.comm.Get_size())
        self.nproc_x = int(nproc_x)
        self.nproc_y = int(nproc_y)
        self.nproc_z = int(nproc_z)
        if min(self.nproc_x, self.nproc_y, self.nproc_z) < 1:
            raise ValueError("MPI process counts must be positive")
        required = self.nproc_x * self.nproc_y * self.nproc_z
        if required != self.nproc:
            raise ValueError(
                f"MPI process grid [{self.nproc_x}, {self.nproc_y}, "
                f"{self.nproc_z}] requires {required} processes, got {self.nproc}"
            )
        self.topocomm = self.comm.Create_cart(
            dims=[self.nproc_x, self.nproc_y, self.nproc_z],
            periods=[False, False, False],
            reorder=False,
        )
        self.topoid = list(self.topocomm.Get_coords(self.myid))
        x1, x2 = self.topocomm.Shift(0, 1)
        y1, y2 = self.topocomm.Shift(1, 1)
        z1, z2 = self.topocomm.Shift(2, 1)
        raw = [x1, x2, y1, y2, z1, z2]
        self.neighid: List[int] = [
            int(n) if n != MPI.PROC_NULL else -2 for n in raw
        ]
        self.neighid_tensor = torch.tensor(self.neighid, dtype=torch.int32)

    def is_root(self) -> bool:
        return self.myid == 0

    @staticmethod
    def _pack(arrays, index, size: int) -> torch.Tensor:
        return torch.cat([arr[index].reshape(-1) for arr in arrays]).contiguous()

    @staticmethod
    def _unpack(arrays, index, buf: torch.Tensor, size: int) -> None:
        for q, arr in enumerate(arrays):
            view = arr[index]
            view.copy_(buf[q * size:(q + 1) * size].reshape(view.shape))

    def _exchange_direction(self, arrays, lower: int, upper: int,
                            tag_lo: int, tag_hi: int, lo_slice, hi_slice,
                            ghost_lo_slice, ghost_hi_slice,
                            size: int) -> None:
        if lower == -2 and upper == -2:
            return
        send_lo = self._pack(arrays, lo_slice, size)
        send_hi = self._pack(arrays, hi_slice, size)
        recv_lo = torch.empty(3 * size, dtype=torch.float32)
        recv_hi = torch.empty(3 * size, dtype=torch.float32)

        if lower != -2:
            self.topocomm.Sendrecv(
                send_lo.numpy(), lower, tag_lo,
                recv_lo.numpy(), lower, tag_hi,
            )
        if upper != -2:
            self.topocomm.Sendrecv(
                send_hi.numpy(), upper, tag_hi,
                recv_hi.numpy(), upper, tag_lo,
            )
        if lower != -2:
            self._unpack(arrays, ghost_lo_slice, recv_lo, size)
        if upper != -2:
            self._unpack(arrays, ghost_hi_slice, recv_hi, size)

    def exchange_ghost(self, gdinfo: dict, x3d: torch.Tensor,
                       y3d: torch.Tensor, z3d: torch.Tensor) -> None:
        """Exchange one ghost layer in all six directions."""
        if self.nproc == 1:
            return
        nx = gdinfo["nx"]
        ny = gdinfo["ny"]
        nz = gdinfo["nz"]
        ni = gdinfo["ni"]
        nj = gdinfo["nj"]
        nk = gdinfo["nk"]
        arrays = (x3d, y3d, z3d)

        # X direction: interior planes i=1 and i=ni.
        size_x = nj * nk
        self._exchange_direction(
            arrays, self.neighid[0], self.neighid[1], 0, 1,
            (slice(1, nk + 1), slice(1, nj + 1), 1),
            (slice(1, nk + 1), slice(1, nj + 1), ni),
            (slice(1, nk + 1), slice(1, nj + 1), 0),
            (slice(1, nk + 1), slice(1, nj + 1), ni + 1),
            size_x,
        )
        # Y direction: interior planes j=1 and j=nj.
        size_y = ni * nk
        self._exchange_direction(
            arrays, self.neighid[2], self.neighid[3], 2, 3,
            (slice(1, nk + 1), 1, slice(1, ni + 1)),
            (slice(1, nk + 1), nj, slice(1, ni + 1)),
            (slice(1, nk + 1), 0, slice(1, ni + 1)),
            (slice(1, nk + 1), nj + 1, slice(1, ni + 1)),
            size_y,
        )
        # Z direction: interior planes k=1 and k=nk.
        size_z = nj * ni
        self._exchange_direction(
            arrays, self.neighid[4], self.neighid[5], 4, 5,
            (1, slice(1, nj + 1), slice(1, ni + 1)),
            (nk, slice(1, nj + 1), slice(1, ni + 1)),
            (0, slice(1, nj + 1), slice(1, ni + 1)),
            (nk + 1, slice(1, nj + 1), slice(1, ni + 1)),
            size_z,
        )

        # Second pass over complete face planes (including tangential ghost
        # cells) to populate edge ghost lines needed by boundary source and
        # metric kernels in multi-dimensional decompositions.
        size_x_full = ny * nz
        self._exchange_direction(
            arrays, self.neighid[0], self.neighid[1], 0, 1,
            (slice(0, nz), slice(0, ny), 1),
            (slice(0, nz), slice(0, ny), ni),
            (slice(0, nz), slice(0, ny), 0),
            (slice(0, nz), slice(0, ny), ni + 1),
            size_x_full,
        )
        size_y_full = nx * nz
        self._exchange_direction(
            arrays, self.neighid[2], self.neighid[3], 2, 3,
            (slice(0, nz), 1, slice(0, nx)),
            (slice(0, nz), nj, slice(0, nx)),
            (slice(0, nz), 0, slice(0, nx)),
            (slice(0, nz), nj + 1, slice(0, nx)),
            size_y_full,
        )
        size_z_full = nx * ny
        self._exchange_direction(
            arrays, self.neighid[4], self.neighid[5], 4, 5,
            (1, slice(0, ny), slice(0, nx)),
            (nk, slice(0, ny), slice(0, nx)),
            (0, slice(0, ny), slice(0, nx)),
            (nk + 1, slice(0, ny), slice(0, nx)),
            size_z_full,
        )

    @staticmethod
    def copy_ghost_layers(gdinfo: dict, src_arrays, dst_arrays) -> None:
        """Copy outer ghost layers from one coordinate set to another."""
        nx = gdinfo["nx"]
        ny = gdinfo["ny"]
        nz = gdinfo["nz"]
        for src, dst in zip(src_arrays, dst_arrays):
            dst[0, :, :].copy_(src[0, :, :])
            dst[nz - 1, :, :].copy_(src[nz - 1, :, :])
            dst[:, 0, :].copy_(src[:, 0, :])
            dst[:, ny - 1, :].copy_(src[:, ny - 1, :])
            dst[:, :, 0].copy_(src[:, :, 0])
            dst[:, :, nx - 1].copy_(src[:, :, nx - 1])

    def allreduce_max(self, values: torch.Tensor) -> torch.Tensor:
        """Global element-wise maximum reduction over the world communicator."""
        if self.nproc == 1:
            return values
        result = torch.empty_like(values)
        self.comm.Allreduce(values.numpy(), result.numpy(), op=MPI.MAX)
        return result

    def allreduce_sum(self, values: torch.Tensor) -> torch.Tensor:
        """Global element-wise sum reduction over the world communicator."""
        if self.nproc == 1:
            return values
        result = torch.empty_like(values)
        self.comm.Allreduce(values.numpy(), result.numpy(), op=MPI.SUM)
        return result
