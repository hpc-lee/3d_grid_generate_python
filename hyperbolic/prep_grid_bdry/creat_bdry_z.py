"""Create 3D boundary surface for z-direction hyperbolic grid generation."""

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

dx = 10.0
dy = 10.0
origin_x = 0.0
origin_y = 0.0
origin_z = 0.0

bz = torch.zeros((nx, ny, 3), dtype=torch.float64)

for i in range(nx1):
    for j in range(ny1):
        ii = i + num_pml
        jj = j + num_pml
        bz[ii, jj, 0] = origin_x + i * dx
        bz[ii, jj, 1] = origin_y + j * dy
        bz[ii, jj, 2] = origin_z

if flag_topo:
    xc = origin_x + 0.5 * (nx1 - 1) * dx
    yc = origin_y + 0.5 * (ny1 - 1) * dy
    sigma = 500.0
    H = 500.0
    for i in range(nx1):
        for j in range(ny1):
            ii = i + num_pml
            jj = j + num_pml
            x = float(bz[ii, jj, 0]) - xc
            y = float(bz[ii, jj, 1]) - yc
            topo = H * math.exp(-(x * x + y * y) / (sigma ** 2))
            bz[ii, jj, 2] = bz[ii, jj, 2] + topo

if flag_extend_abs:
    bz = extend_abs_layer_3d(bz, dx, dy, nx, ny, num_pml)

if flag_arc_stretch:
    A = 1.0e-6
    for j in range(ny):
        bz[:, j, :] = arc_strech(A, bz[:, j, :].clone())

export_bdry_z(bz, bz, nx, ny, file_dir)

si = max(1, nx // 60)
sj = max(1, ny // 50)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
xs = bz[::si, ::sj, 0].numpy() / 1e3
ys = bz[::si, ::sj, 1].numpy() / 1e3
zs = bz[::si, ::sj, 2].numpy() / 1e3
ax.plot_surface(xs, ys, zs, color="tab:red", alpha=0.65, linewidth=0.1,
                edgecolor="k")
ax.set_xlim(float(bz[:, :, 0].min()) / 1e3, float(bz[:, :, 0].max()) / 1e3)
ax.set_ylim(float(bz[:, :, 1].min()) / 1e3, float(bz[:, :, 1].max()) / 1e3)
ax.set_zlim(float(bz[:, :, 2].min()) / 1e3, float(bz[:, :, 2].max()) / 1e3)
ax.set_xlabel("X axis (km)")
ax.set_ylabel("Y axis (km)")
ax.set_zlabel("Z axis (km)")
ax.set_box_aspect((float(bz[:, :, 0].max() - bz[:, :, 0].min()) / 1e3,
                   float(bz[:, :, 1].max() - bz[:, :, 1].min()) / 1e3,
                   float(bz[:, :, 2].max() - bz[:, :, 2].min()) / 1e3))
ax.set_title("Hyperbolic z-direction boundary surface")
plt.tight_layout()
plt.savefig("model1.png", dpi=170, bbox_inches="tight")
plt.close(fig)

print(f"nx = {nx}, ny = {ny}")
print("Boundary file created:", file_dir)
