"""Create y-direction parabolic boundary surfaces, normal along y."""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from gridgen.boundary import (
    arc_strech,
    export_bdry_y,
    extend_abs_layer_y_surface,
)

flag_topo_y = 1
flag_extend_abs = 0
flag_arc_stretch = 0

file_dir = "./data_file_3d_by.txt"

if flag_extend_abs:
    num_pml = 20
else:
    num_pml = 0

nx1 = 501
nz1 = 301
nx = nx1 + 2 * num_pml
nz = nz1 + 2 * num_pml

dx = 10.0
dz = 10.0
ny = 401
dy = 10.0
origin_x = 0.0
origin_y = 0.0
origin_z = 0.0

by1 = torch.zeros((nz, nx, 3), dtype=torch.float64)
by2 = torch.zeros((nz, nx, 3), dtype=torch.float64)

for k in range(nz1):
    for i in range(nx1):
        by2[k + num_pml, i + num_pml, 0] = origin_x + i * dx
        by2[k + num_pml, i + num_pml, 1] = origin_y
        by2[k + num_pml, i + num_pml, 2] = origin_z + k * dz

if flag_topo_y:
    xc = origin_x + 0.5 * (nx1 - 1) * dx
    zc = origin_z + 0.5 * (nz1 - 1) * dz
    sigma = 500.0
    H = 500.0
    for k in range(nz1):
        for i in range(nx1):
            kk = k + num_pml
            ii = i + num_pml
            x = float(by2[kk, ii, 0]) - xc
            z = float(by2[kk, ii, 2]) - zc
            topo = H * math.exp(-(x * x + z * z) / (sigma ** 2))
            by2[kk, ii, 1] = by2[kk, ii, 1] - topo

if flag_extend_abs:
    by2 = extend_abs_layer_y_surface(by2, dx, dz, nx, nz, num_pml)

by1[:, :, 0] = by2[:, :, 0]
by1[:, :, 1] = origin_y - (ny - 1) * dy
by1[:, :, 2] = by2[:, :, 2]

if flag_arc_stretch:
    A = 1.0e-6
    for k in range(nz):
        by1[k, :, :] = arc_strech(A, by1[k, :, :].clone())
        by2[k, :, :] = arc_strech(A, by2[k, :, :].clone())

export_bdry_y(by1, by2, nx, nz, file_dir)

sk = max(1, nz // 50)
si = max(1, nx // 60)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
for surf, color, label in (
    (by2, "tab:red", "Boundary (with hill)"),
    (by1, "tab:blue", "Opposite boundary"),
):
    xs = surf[::sk, ::si, 0].numpy() / 1e3
    ys = surf[::sk, ::si, 1].numpy() / 1e3
    zs = surf[::sk, ::si, 2].numpy() / 1e3
    ax.plot_surface(xs, ys, zs, color=color, alpha=0.6, linewidth=0.1,
                    edgecolor="k", label=label)
all_x = torch.cat([by1[:, :, 0].reshape(-1), by2[:, :, 0].reshape(-1)])
all_y = torch.cat([by1[:, :, 1].reshape(-1), by2[:, :, 1].reshape(-1)])
all_z = torch.cat([by1[:, :, 2].reshape(-1), by2[:, :, 2].reshape(-1)])
ax.set_xlim(float(all_x.min()) / 1e3, float(all_x.max()) / 1e3)
ax.set_ylim(float(all_y.min()) / 1e3, float(all_y.max()) / 1e3)
ax.set_zlim(float(all_z.min()) / 1e3, float(all_z.max()) / 1e3)
ax.set_xlabel("X axis (km)")
ax.set_ylabel("Y axis (km)")
ax.set_zlabel("Z axis (km)")
ax.set_box_aspect((float(all_x.max() - all_x.min()) / 1e3,
                   float(all_y.max() - all_y.min()) / 1e3,
                   float(all_z.max() - all_z.min()) / 1e3))
ax.set_title("Parabolic y-direction boundary surfaces")
ax.legend()
plt.tight_layout()
plt.savefig("model1_y.png", dpi=170, bbox_inches="tight")
plt.close(fig)

print(f"nx = {nx}, ny = {ny}, nz = {nz}")
print("Boundary file created:", file_dir)
