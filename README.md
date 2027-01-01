# 3D Curvilinear Grid Generation

3D structured curvilinear grid generation on CPU with **Python + PyTorch + C++ pybind11**.
Supports parabolic, hyperbolic, and elliptic methods plus post-processing.

## Build

Requirements: Python >= 3.10, `torch`, `numpy`, `netCDF4`, `mpi4py`, `matplotlib`
(plotting), `g++` (C++17), `pybind11`, `setuptools`.

```bash
python3 setup.py build_ext --inplace
# or: bash src_cpp/build.sh
```

## Quick Start

Run all commands from the repository root.  Example configs are stored as
`parabolic/config.json`, `hyperbolic/config.json`, `elliptic/config.json` and
`grid_post_process/config.json`.

```bash
# Parabolic (MPI, y-direction decomposition)
cd parabolic/prep_grid_bdry
python3 creat_bdry_z.py
python3 creat_step_norm.py
cd ../..
mpiexec -np 2 python3 -m gridgen parabolic --config-file parabolic/config.json --verbose 1

# Hyperbolic (serial)
cd hyperbolic/prep_grid_bdry
python3 creat_bdry_z.py
python3 creat_step_phy.py
cd ../..
python3 -m gridgen hyperbolic --config-file hyperbolic/config.json --verbose 1

# Elliptic (MPI, 3D Cartesian decomposition)
cd elliptic/prep_grid_bdry
python3 creat_bdry.py
cd ../..
mpiexec -np 1 python3 -m gridgen elliptic --config-file elliptic/config.json --verbose 1

# Post-processing (uses parabolic/generate_grid/output)
python3 -m gridgen postprocess --config-file grid_post_process/config.json --verbose 1
```

CLI form:

```bash
python3 -m gridgen {parabolic,hyperbolic,elliptic,postprocess} --config-file <config.json> [--verbose N]
```

`x` and `y` boundary templates are also provided (`creat_bdry_x.py`,
`creat_bdry_y.py`) with matching `direction` values in the config.

Outputs are written to each method's `generate_grid/output/` directory.

Post-processing always exports a single global grid (`coord_px0_py0_pz0.nc`,
with quality files using the same suffix), regardless of the number of input
partitions or merged grids. Input grids may be MPI-partitioned via
`number_of_mpiprocs_in`; output MPI partitioning and PML weighting are not
supported.

## Layout

- `gridgen/` — Python package: config, grid container, boundary ops, quality, I/O, MPI, CLI
- `src_cpp/` — C++ kernels (`gridgen._core`)
- `parabolic/`, `hyperbolic/`, `elliptic/` — boundary prep scripts, entry wrappers, and JSON configs
- `grid_post_process/` — post-processing wrapper, arc-length helper, and JSON config
- `plotting/` — grid and quality plotting scripts
- `docs/user_manual.tex` — user manual

## Plotting

Edit `cfs_file` at the top of `plotting/draw_grid.py` or `plotting/draw_quality.py`, then:

```bash
cd plotting
python3 draw_grid.py
python3 draw_quality.py
```

## Algorithm references

The grid generation methods implemented in this code are based on the following publications:

1. H. Li, "Structured Grid Generation under Complex Topography Conditions and Heterogeneous Computing for Seismic Wave Simulation," PhD thesis, Southern University of Science and Technology, Shenzhen, China, 2025.
2. H. Li, N. Zang, W. Zhang, and X. Chen, "An efficient structured grid generation scheme for seismic wave simulation in regions with extreme topography," *Geophysics*, 90(5), T155-T166, 2025, https://doi.org/10.1190/geo2024-0538.1 (2-D hyperbolic grid generation to the extreme topographic case).
3. H. Li, N. Zang, W. Zhang, and X. Chen, "An efficient 3-D curvilinear structured grid generation method for large-scale seismic wave simulation in regions with irregular topography," *Geophysical Journal International*, 242(2), ggaf192, 2025, https://doi.org/10.1093/gji/ggaf192 (3-D parabolic grid generation method).

## License

BSD 2-Clause. See `LICENSE`.
