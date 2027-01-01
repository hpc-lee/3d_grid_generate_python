"""Create six boundary surfaces for 3D elliptic grid generation."""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from gridgen.boundary import export_bdry_6

flag_topo = 1
flag_extend_abs = 0

file_dir = "./bdry_file_3d.txt"

if flag_extend_abs:
    num_pml = 5
else:
    num_pml = 0

nx1 = 301
ny1 = 201
nz1 = 201
nx = nx1 + 2 * num_pml
ny = ny1 + 2 * num_pml
nz = nz1 + 2 * num_pml

dx = 10.0
dy = 10.0
dz = 10.0
origin_x = 0.0
origin_y = 0.0
origin_z = 0.0

z1 = torch.zeros((nx, ny, 3), dtype=torch.float64)
z2 = torch.zeros((nx, ny, 3), dtype=torch.float64)

for j in range(ny):
    for i in range(nx):
        z1[i, j, 0] = origin_x + i * dx
        z1[i, j, 1] = origin_y + j * dy
        z1[i, j, 2] = origin_z - (nz - 1) * dz

        z2[i, j, 0] = origin_x + i * dx
        z2[i, j, 1] = origin_y + j * dy
        z2[i, j, 2] = origin_z

if flag_topo:
    xc = origin_x + 0.5 * (nx - 1) * dx
    yc = origin_y + 0.5 * (ny - 1) * dy
    sigma = 500.0
    H = 500.0
    for j in range(ny):
        for i in range(nx):
            x = float(z2[i, j, 0]) - xc
            y = float(z2[i, j, 1]) - yc
            topo = H * math.exp(-(x * x + y * y) / (sigma ** 2))
            z2[i, j, 2] = z2[i, j, 2] + topo

bx1 = torch.zeros((ny, nz, 3), dtype=torch.float64)
bx2 = torch.zeros((ny, nz, 3), dtype=torch.float64)
for j in range(ny):
    dz1 = (z2[0, j, 2] - z1[0, j, 2]) / (nz - 1)
    dz2 = (z2[nx - 1, j, 2] - z1[nx - 1, j, 2]) / (nz - 1)
    for k in range(nz):
        bx1[j, k, 0] = z1[0, j, 0]
        bx1[j, k, 1] = z1[0, j, 1]
        bx1[j, k, 2] = z1[0, j, 2] + k * dz1

        bx2[j, k, 0] = z1[nx - 1, j, 0]
        bx2[j, k, 1] = z1[nx - 1, j, 1]
        bx2[j, k, 2] = z1[nx - 1, j, 2] + k * dz2

by1 = torch.zeros((nx, nz, 3), dtype=torch.float64)
by2 = torch.zeros((nx, nz, 3), dtype=torch.float64)
for i in range(nx):
    dz1 = (z2[i, 0, 2] - z1[i, 0, 2]) / (nz - 1)
    dz2 = (z2[i, ny - 1, 2] - z1[i, ny - 1, 2]) / (nz - 1)
    for k in range(nz):
        by1[i, k, 0] = z1[i, 0, 0]
        by1[i, k, 1] = z1[i, 0, 1]
        by1[i, k, 2] = z1[i, 0, 2] + k * dz1

        by2[i, k, 0] = z1[i, ny - 1, 0]
        by2[i, k, 1] = z1[i, ny - 1, 1]
        by2[i, k, 2] = z1[i, ny - 1, 2] + k * dz2

export_bdry_6(bx1, bx2, by1, by2, z1, z2, nx, ny, nz, file_dir)

si_x = max(1, nx // 40)
sj_x = max(1, ny // 40)
si_y = max(1, nx // 40)
sj_y = max(1, nz // 40)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
for face, color, label in (
    (bx1, "tab:cyan", "x1"),
    (bx2, "tab:blue", "x2"),
    (by1, "tab:green", "y1"),
    (by2, "tab:olive", "y2"),
    (z1, "tab:gray", "z1"),
    (z2, "tab:red", "z2"),
):
    step_a = max(1, face.shape[0] // 40)
    step_b = max(1, face.shape[1] // 40)
    x_s = face[::step_a, ::step_b, 0].numpy() / 1e3
    y_s = face[::step_a, ::step_b, 1].numpy() / 1e3
    z_s = face[::step_a, ::step_b, 2].numpy() / 1e3
    ax.plot_surface(
        x_s, y_s, z_s, color=color, alpha=0.35, linewidth=0.1,
        edgecolor="k", label=label,
    )
ax.set_xlabel("X axis (km)")
ax.set_ylabel("Y axis (km)")
ax.set_zlabel("Z axis (km)")
ax.set_xlim(float(z2[:, :, 0].min()) / 1e3,
            float(z2[:, :, 0].max()) / 1e3)
ax.set_ylim(float(z2[:, :, 1].min()) / 1e3,
            float(z2[:, :, 1].max()) / 1e3)
ax.set_zlim(float(z1[:, :, 2].min()) / 1e3,
            float(z2[:, :, 2].max()) / 1e3)
ax.set_box_aspect((float(z2[:, :, 0].max() - z2[:, :, 0].min()) / 1e3,
                   float(z2[:, :, 1].max() - z2[:, :, 1].min()) / 1e3,
                   float(z2[:, :, 2].max() - z1[:, :, 2].min()) / 1e3))
ax.set_title("3D boundary faces")
ax.legend()
plt.tight_layout()
plt.savefig("model1.png", dpi=170, bbox_inches="tight")
plt.close(fig)

print(f"nx={nx}, ny={ny}, nz={nz}")
print(f"Boundary file created: {file_dir}")
