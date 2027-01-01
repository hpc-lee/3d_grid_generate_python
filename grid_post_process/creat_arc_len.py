"""Create a normalized cumulative arc-length file for 3D grid stretching."""

import os

import torch


def create_arc_len(nz, step=None, flag_flip=True, flag_gradient=False,
                   incre_layer=12, max_ratio=3, dense_start=10,
                   file_name='./arc_len_file1.txt', flag_printf=True):
    """Create an arc-length file for grid stretching."""
    num_of_step = nz - 1
    if step is None:
        step = torch.ones(num_of_step, dtype=torch.float64)
        if flag_gradient:
            incre_ratio = torch.exp(
                torch.log(torch.tensor(float(max_ratio), dtype=torch.float64))
                / incre_layer
            )
            step[:dense_start] = 1.0
            start_value = step[dense_start - 1]
            geom_seq = start_value * (
                incre_ratio
                ** torch.arange(1, incre_layer + 1, dtype=torch.float64)
            )
            step[dense_start:dense_start + incre_layer] = geom_seq
            step[dense_start + incre_layer:] = step[
                dense_start + incre_layer - 1
            ]
    elif not isinstance(step, torch.Tensor):
        step = torch.tensor(step, dtype=torch.float64)
    else:
        step = step.to(dtype=torch.float64)

    if flag_flip:
        step = step.flip(0)
    step_nor = step / torch.sum(step)
    arc_len = torch.zeros(nz, dtype=torch.float64)
    for i in range(1, nz):
        arc_len[i] = arc_len[i - 1] + step_nor[i - 1]
    if abs(float(arc_len[nz - 1]) - 1.0) > 1e-8:
        raise ValueError("step set error, please check and reset")

    with open(file_name, "w", encoding="utf-8") as fid:
        fid.write(f"# number of points is {nz}\n")
        for i in range(nz):
            fid.write(f"{float(arc_len[i]):.9e}\n")

    if flag_printf:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_dir = os.path.join(os.path.dirname(file_name), "..", "plot")
        os.makedirs(plot_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(range(1, nz + 1), arc_len.numpy(), "b-", linewidth=1.5)
        ax.set_xlabel("Point index", fontweight="bold")
        ax.set_ylabel("Arc length", fontweight="bold")
        ax.set_title("Arc length distribution", fontweight="bold")
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "arc_len.png"),
                    dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved: {os.path.join(plot_dir, 'arc_len.png')}")

    print(f"nz is {nz}")
    print(f"Arc length file saved to: {file_name}")
    return arc_len


if __name__ == '__main__':
    nz = 201
    create_arc_len(nz, flag_flip=True, flag_gradient=False)
