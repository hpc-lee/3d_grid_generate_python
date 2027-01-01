"""Create the x-normal boundary surface for hyperbolic grid generation."""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from gridgen.boundary import arc_strech, export_bdry_x

flag_topo_x = 1
flag_arc_stretch = 0

file_dir = "./data_file_3d_bx.txt"

ny = 401
nz = 301

dy = 10.0
dz = 10.0
origin_x = 0.0
origin_y = 0.0
origin_z = 0.0

bx = torch.zeros((nz, ny, 3), dtype=torch.float64)

for k in range(nz):
    for j in range(ny):
        bx[k, j, 0] = origin_x
        bx[k, j, 1] = origin_y + j * dy
        bx[k, j, 2] = origin_z + k * dz

if flag_topo_x:
    yc = origin_y + 0.5 * (ny - 1) * dy
    zc = origin_z + 0.5 * (nz - 1) * dz
    sigma = 500.0
    H = 500.0
    for k in range(nz):
        for j in range(ny):
            y = float(bx[k, j, 1]) - yc
            z = float(bx[k, j, 2]) - zc
            topo = H * math.exp(-(y * y + z * z) / (sigma ** 2))
            bx[k, j, 0] = bx[k, j, 0] + topo

if flag_arc_stretch:
    A = 1.0e-5
    for k in range(nz):
        bx[k, :, :] = arc_strech(A, bx[k, :, :].clone())

export_bdry_x(bx, bx, ny, nz, file_dir)

sk = max(1, nz // 50)
sj = max(1, ny // 60)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
xs = bx[::sk, ::sj, 0].numpy() / 1e3
ys = bx[::sk, ::sj, 1].numpy() / 1e3
zs = bx[::sk, ::sj, 2].numpy() / 1e3
ax.plot_surface(xs, ys, zs, color="tab:red", alpha=0.65, linewidth=0.1,
                edgecolor="k")
ax.set_xlim(float(bx[:, :, 0].min()) / 1e3, float(bx[:, :, 0].max()) / 1e3)
ax.set_ylim(float(bx[:, :, 1].min()) / 1e3, float(bx[:, :, 1].max()) / 1e3)
ax.set_zlim(float(bx[:, :, 2].min()) / 1e3, float(bx[:, :, 2].max()) / 1e3)
ax.set_xlabel("X axis (km)")
ax.set_ylabel("Y axis (km)")
ax.set_zlabel("Z axis (km)")
ax.set_box_aspect((float(bx[:, :, 0].max() - bx[:, :, 0].min()) / 1e3,
                   float(bx[:, :, 1].max() - bx[:, :, 1].min()) / 1e3,
                   float(bx[:, :, 2].max() - bx[:, :, 2].min()) / 1e3))
ax.set_title("Hyperbolic x-direction boundary surface")
plt.tight_layout()
plt.savefig("model1_x.png", dpi=170, bbox_inches="tight")
plt.close(fig)

print(f"ny = {ny}, nz = {nz}")
print("Boundary file created:", file_dir)
