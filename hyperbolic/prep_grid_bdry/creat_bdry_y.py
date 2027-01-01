"""Create the y-normal boundary surface for hyperbolic grid generation."""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from gridgen.boundary import arc_strech, export_bdry_y

flag_topo_y = 1
flag_arc_stretch = 0

file_dir = "./data_file_3d_by.txt"

nx = 501
nz = 301

dx = 10.0
dz = 10.0
origin_x = 0.0
origin_y = 0.0
origin_z = 0.0

by = torch.zeros((nz, nx, 3), dtype=torch.float64)

for k in range(nz):
    for i in range(nx):
        by[k, i, 0] = origin_x + i * dx
        by[k, i, 1] = origin_y
        by[k, i, 2] = origin_z + k * dz

if flag_topo_y:
    xc = origin_x + 0.5 * (nx - 1) * dx
    zc = origin_z + 0.5 * (nz - 1) * dz
    sigma = 500.0
    H = 500.0
    for k in range(nz):
        for i in range(nx):
            x = float(by[k, i, 0]) - xc
            z = float(by[k, i, 2]) - zc
            topo = H * math.exp(-(x * x + z * z) / (sigma ** 2))
            by[k, i, 1] = by[k, i, 1] + topo

if flag_arc_stretch:
    A = 1.0e-5
    for k in range(nz):
        by[k, :, :] = arc_strech(A, by[k, :, :].clone())

export_bdry_y(by, by, nx, nz, file_dir)

sk = max(1, nz // 50)
si = max(1, nx // 60)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
xs = by[::sk, ::si, 0].numpy() / 1e3
ys = by[::sk, ::si, 1].numpy() / 1e3
zs = by[::sk, ::si, 2].numpy() / 1e3
ax.plot_surface(xs, ys, zs, color="tab:red", alpha=0.65, linewidth=0.1,
                edgecolor="k")
ax.set_xlim(float(by[:, :, 0].min()) / 1e3, float(by[:, :, 0].max()) / 1e3)
ax.set_ylim(float(by[:, :, 1].min()) / 1e3, float(by[:, :, 1].max()) / 1e3)
ax.set_zlim(float(by[:, :, 2].min()) / 1e3, float(by[:, :, 2].max()) / 1e3)
ax.set_xlabel("X axis (km)")
ax.set_ylabel("Y axis (km)")
ax.set_zlabel("Z axis (km)")
ax.set_box_aspect((float(by[:, :, 0].max() - by[:, :, 0].min()) / 1e3,
                   float(by[:, :, 1].max() - by[:, :, 1].min()) / 1e3,
                   float(by[:, :, 2].max() - by[:, :, 2].min()) / 1e3))
ax.set_title("Hyperbolic y-direction boundary surface")
plt.tight_layout()
plt.savefig("model1_y.png", dpi=170, bbox_inches="tight")
plt.close(fig)

print(f"nx = {nx}, nz = {nz}")
print("Boundary file created:", file_dir)
