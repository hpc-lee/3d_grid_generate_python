"""Create 3D boundary surfaces for z-direction parabolic grid generation."""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from gridgen.boundary import arc_strech, export_bdry_z, extend_abs_layer_3d

flag_topo = 1
flag_extend_abs = 0
flag_arc_stretch = 0

file_dir = "./data_file_3d.txt"

if flag_extend_abs:
    num_pml = 20
else:
    num_pml = 0

nx1 = 501
ny1 = 401
nx = nx1 + 2 * num_pml
ny = ny1 + 2 * num_pml
nz = 301

dx = 10.0
dy = 10.0
dz = 10.0
origin_x = 0.0
origin_y = 0.0
origin_z = 0.0

bz1 = torch.zeros((nx, ny, 3), dtype=torch.float64)
bz2 = torch.zeros((nx, ny, 3), dtype=torch.float64)

for i in range(nx1):
    for j in range(ny1):
        ii = i + num_pml
        jj = j + num_pml
        bz1[ii, jj, 0] = origin_x + i * dx
        bz1[ii, jj, 1] = origin_y + j * dy
        bz1[ii, jj, 2] = origin_z - (nz - 1) * dz

        bz2[ii, jj, 0] = origin_x + i * dx
        bz2[ii, jj, 1] = origin_y + j * dy
        bz2[ii, jj, 2] = origin_z

if flag_topo:
    xc = origin_x + 0.5 * (nx1 - 1) * dx
    yc = origin_y + 0.5 * (ny1 - 1) * dy
    sigma = 500.0
    H = 500.0
    for i in range(nx1):
        for j in range(ny1):
            ii = i + num_pml
            jj = j + num_pml
            x = float(bz2[ii, jj, 0]) - xc
            y = float(bz2[ii, jj, 1]) - yc
            topo = H * math.exp(-(x * x + y * y) / (sigma ** 2))
            bz2[ii, jj, 2] = bz2[ii, jj, 2] + topo

if flag_extend_abs:
    bz1 = extend_abs_layer_3d(bz1, dx, dy, nx, ny, num_pml)
    bz2 = extend_abs_layer_3d(bz2, dx, dy, nx, ny, num_pml)

if flag_arc_stretch:
    A = 1.0e-6
    for j in range(ny):
        bz1[:, j, :] = arc_strech(A, bz1[:, j, :].clone())
        bz2[:, j, :] = arc_strech(A, bz2[:, j, :].clone())

export_bdry_z(bz1, bz2, nx, ny, file_dir)

si = max(1, nx // 60)
sj = max(1, ny // 50)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
for surf, color, label in (
    (bz2, "tab:red", "Top Boundary"),
    (bz1, "tab:blue", "Bottom Boundary"),
):
    x_s = surf[::si, ::sj, 0].numpy() / 1e3
    y_s = surf[::si, ::sj, 1].numpy() / 1e3
    z_s = surf[::si, ::sj, 2].numpy() / 1e3
    ax.plot_surface(
        x_s, y_s, z_s, color=color, alpha=0.6, linewidth=0.1,
        edgecolor="k", label=label,
    )
ax.set_xlabel("X axis (km)")
ax.set_ylabel("Y axis (km)")
ax.set_zlabel("Z axis (km)")
ax.set_xlim(float(bz2[:, :, 0].min()) / 1e3,
            float(bz2[:, :, 0].max()) / 1e3)
ax.set_ylim(float(bz2[:, :, 1].min()) / 1e3,
            float(bz2[:, :, 1].max()) / 1e3)
ax.set_zlim(float(bz1[:, :, 2].min()) / 1e3,
            float(bz2[:, :, 2].max()) / 1e3)
ax.set_box_aspect((float(bz2[:, :, 0].max() - bz2[:, :, 0].min()) / 1e3,
                   float(bz2[:, :, 1].max() - bz2[:, :, 1].min()) / 1e3,
                   float(bz2[:, :, 2].max() - bz1[:, :, 2].min()) / 1e3))
ax.set_title("3D boundary surfaces")
ax.legend()
plt.tight_layout()
plt.savefig("model1.png", dpi=170, bbox_inches="tight")
plt.close(fig)

print(f"nx = {nx}, ny = {ny}, nz = {nz}")
print("Boundary file created:", file_dir)
