"""Generate physical marching step lengths for 3D hyperbolic grid generation."""

import torch

nz = 301
num_of_step = nz - 1
flag_gradient = 0
file_name = "./step_file_3d.txt"

# Physical normal spacing (metres) between consecutive marching layers.
dh = -10.0  # Negative sign indicates negative marching direction along z.
step = torch.full((num_of_step,), dh, dtype=torch.float64)
if flag_gradient:
    incre_layer = 8
    max_ratio = 2
    incre_ratio = torch.exp(
        torch.log(torch.tensor(float(max_ratio), dtype=torch.float64))
        / incre_layer
    )
    step[:10] = dh / 2.0
    start_value = step[9]
    geom_seq = start_value * (
        incre_ratio ** torch.arange(1, incre_layer + 1, dtype=torch.float64)
    )
    step[10:10 + incre_layer] = geom_seq
    step[10 + incre_layer:] = step[10 + incre_layer - 1]

with open(file_name, "w", encoding="utf-8") as fid:
    fid.write(f"# number of step, num_of_step is {num_of_step}\n")
    fid.write(f"{num_of_step}\n")
    fid.write("# step\n")
    for i in range(num_of_step):
        fid.write(f"{float(step[i]):.9e}\n")

print(f"nz = {nz}, num_of_step = {num_of_step}")
print("Step file created:", file_name)
