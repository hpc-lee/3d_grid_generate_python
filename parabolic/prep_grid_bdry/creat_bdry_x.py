"""Create x-direction parabolic boundary surfaces, normal along x."""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from gridgen.boundary import (
    arc_strech,
    export_bdry_x,
    extend_abs_layer_x_surface,
)

flag_topo_x = 1
flag_extend_abs = 0
flag_arc_stretch = 0

file_dir = "./data_file_3d_bx.txt"

if flag_extend_abs:
    num_pml = 20
else:
    num_pml = 0

ny1 = 401
nz1 = 301
ny = ny1 + 2 * num_pml
nz = nz1 + 2 * num_pml

dy = 10.0
dz = 10.0
nx = 501
dx = 10.0
origin_x = 0.0
origin_y = 0.0
origin_z = 0.0

bx1 = torch.zeros((nz, ny, 3), dtype=torch.float64)
bx2 = torch.zeros((nz, ny, 3), dtype=torch.float64)

for k in range(nz1):
    for j in range(ny1):
        bx2[k + num_pml, j + num_pml, 0] = origin_x
        bx2[k + num_pml, j + num_pml, 1] = origin_y + j * dy
        bx2[k + num_pml, j + num_pml, 2] = origin_z + k * dz

if flag_topo_x:
    yc = origin_y + 0.5 * (ny1 - 1) * dy
    zc = origin_z + 0.5 * (nz1 - 1) * dz
    sigma = 500.0
    H = 500.0
    for k in range(nz1):
        for j in range(ny1):
            kk = k + num_pml
            jj = j + num_pml
            y = float(bx2[kk, jj, 1]) - yc
            z = float(bx2[kk, jj, 2]) - zc
            topo = H * math.exp(-(y * y + z * z) / (sigma ** 2))
            bx2[kk, jj, 0] = bx2[kk, jj, 0] - topo

if flag_extend_abs:
    bx2 = extend_abs_layer_x_surface(bx2, dy, dz, ny, nz, num_pml)

bx1[:, :, 0] = origin_x - (nx - 1) * dx
bx1[:, :, 1] = bx2[:, :, 1]
bx1[:, :, 2] = bx2[:, :, 2]

if flag_arc_stretch:
    A = 1.0e-6
    for k in range(nz):
        bx1[k, :, :] = arc_strech(A, bx1[k, :, :].clone())
        bx2[k, :, :] = arc_strech(A, bx2[k, :, :].clone())

export_bdry_x(bx1, bx2, ny, nz, file_dir)

sk = max(1, nz // 50)
sj = max(1, ny // 60)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
for surf, color, label in (
    (bx2, "tab:red", "Boundary (with hill)"),
    (bx1, "tab:blue", "Opposite boundary"),
):
    xs = surf[::sk, ::sj, 0].numpy() / 1e3
    ys = surf[::sk, ::sj, 1].numpy() / 1e3
    zs = surf[::sk, ::sj, 2].numpy() / 1e3
    ax.plot_surface(xs, ys, zs, color=color, alpha=0.6, linewidth=0.1,
                    edgecolor="k", label=label)
all_x = torch.cat([bx1[:, :, 0].reshape(-1), bx2[:, :, 0].reshape(-1)])
all_y = torch.cat([bx1[:, :, 1].reshape(-1), bx2[:, :, 1].reshape(-1)])
all_z = torch.cat([bx1[:, :, 2].reshape(-1), bx2[:, :, 2].reshape(-1)])
ax.set_xlim(float(all_x.min()) / 1e3, float(all_x.max()) / 1e3)
ax.set_ylim(float(all_y.min()) / 1e3, float(all_y.max()) / 1e3)
ax.set_zlim(float(all_z.min()) / 1e3, float(all_z.max()) / 1e3)
ax.set_xlabel("X axis (km)")
ax.set_ylabel("Y axis (km)")
ax.set_zlabel("Z axis (km)")
ax.set_box_aspect((float(all_x.max() - all_x.min()) / 1e3,
                   float(all_y.max() - all_y.min()) / 1e3,
                   float(all_z.max() - all_z.min()) / 1e3))
ax.set_title("Parabolic x-direction boundary surfaces")
ax.legend()
plt.tight_layout()
plt.savefig("model1_x.png", dpi=170, bbox_inches="tight")
plt.close(fig)

print(f"nx = {nx}, ny = {ny}, nz = {nz}")
print("Boundary file created:", file_dir)
