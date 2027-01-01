// C++ accelerated 3D grid generation kernels (pybind11).
//
// The numerical kernels in this directory are compiled as C++17 and exposed
// through the extension module ``gridgen._core``.  All array arguments are
// CPU contiguous float32/int32 tensors; layout is (nz, ny, nx).

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "parabolic.h"
#include "hyperbolic.h"
#include "elliptic.h"
#include "post_process.h"
#include "quality.h"

namespace py = pybind11;

using FArr = py::array_t<float, py::array::c_style>;
using IArr = py::array_t<int32_t, py::array::c_style>;

template <typename Arr>
static void check_shape(const Arr& arr, std::initializer_list<int64_t> dims,
                        const char* name)
{
    if (arr.ndim() != static_cast<int>(dims.size()))
        throw std::runtime_error(
            std::string(name) + ": expected " + std::to_string(dims.size()) +
            " dimensions, got " + std::to_string(arr.ndim()));
    int idx = 0;
    for (int64_t expected : dims)
    {
        if (arr.shape(idx) != expected)
            throw std::runtime_error(
                std::string(name) + ": expected shape dimension " +
                std::to_string(idx) + " = " + std::to_string(expected) +
                ", got " + std::to_string(arr.shape(idx)));
        ++idx;
    }
}

inline void check_grid_dims(int nx, int ny, int nz, const char* where)
{
    if (nx < 3 || ny < 3 || nz < 3)
        throw std::runtime_error(std::string(where) +
            ": grid dimensions must be at least 3x3x3 (got nx=" +
            std::to_string(nx) + ", ny=" + std::to_string(ny) +
            ", nz=" + std::to_string(nz) + ")");
}

void py_predict_point_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, int k, int t2b, float coef, FArr step_len)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "predict_point_c");
    check_shape(step_len, {nz}, "step_len");
    ::predict_point_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, k, t2b, coef, step_len.mutable_data());
}

void py_update_point_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, int k)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "update_point_c");
    ::update_point_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, k);
}

void py_hyper_gene_c(FArr x3d, FArr y3d, FArr z3d, FArr step, int nx, int ny, int nz, float coef, int t2b, int flag_stretch, int bdry_x_itype, int bdry_y_itype, float epsilon_x, float epsilon_y)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "hyper_gene_c");
    check_shape(step, {nz - 1}, "step");
    ::hyper_gene_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), step.mutable_data(), nx, ny, nz, coef, t2b, flag_stretch, bdry_x_itype, bdry_y_itype, epsilon_x, epsilon_y);
}

void py_update_SOR_c(FArr x3d, FArr y3d, FArr z3d, FArr x3d_tmp, FArr y3d_tmp, FArr z3d_tmp, int nx, int ny, int nz, FArr P, FArr Q, FArr R, float w)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(x3d_tmp, {nz, ny, nx}, "x3d_tmp");
    check_shape(y3d_tmp, {nz, ny, nx}, "y3d_tmp");
    check_shape(z3d_tmp, {nz, ny, nx}, "z3d_tmp");
    check_shape(P, {nz, ny, nx}, "P");
    check_shape(Q, {nz, ny, nx}, "Q");
    check_shape(R, {nz, ny, nx}, "R");
    check_grid_dims(nx, ny, nz, "update_SOR_c");
    ::update_SOR_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), x3d_tmp.mutable_data(), y3d_tmp.mutable_data(), z3d_tmp.mutable_data(), nx, ny, nz, P.mutable_data(), Q.mutable_data(), R.mutable_data(), w);
}

void py_linear_tfi_c(FArr x3d, FArr y3d, FArr z3d, FArr x1, FArr x2, FArr y1, FArr y2, FArr z1, FArr z2, int nx, int ny, int nz, int ni1, int ni2, int nj1, int nj2, int nk1, int nk2, int gni1, int gnj1, int gnk1, int total_nx, int total_ny, int total_nz, IArr neighid)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "linear_tfi_c");
    check_shape(x1, {3LL * total_ny * total_nz}, "x1");
    check_shape(x2, {3LL * total_ny * total_nz}, "x2");
    check_shape(y1, {3LL * total_nx * total_nz}, "y1");
    check_shape(y2, {3LL * total_nx * total_nz}, "y2");
    check_shape(z1, {3LL * total_nx * total_ny}, "z1");
    check_shape(z2, {3LL * total_nx * total_ny}, "z2");
    check_shape(neighid, {6}, "neighid");
    ::linear_tfi_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), x1.mutable_data(), x2.mutable_data(), y1.mutable_data(), y2.mutable_data(), z1.mutable_data(), z2.mutable_data(), nx, ny, nz, ni1, ni2, nj1, nj2, nk1, nk2, gni1, gnj1, gnk1, total_nx, total_ny, total_nz, neighid.mutable_data());
}

void py_ghost_cal_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, FArr p_x, FArr p_y, FArr p_z, FArr g11_x, FArr g22_y, FArr g33_z, IArr neighid)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "ghost_cal_c");
    check_shape(p_x, {6LL * ny * nz}, "p_x");
    check_shape(p_y, {6LL * nx * nz}, "p_y");
    check_shape(p_z, {6LL * nx * ny}, "p_z");
    check_shape(g11_x, {2LL * ny * nz}, "g11_x");
    check_shape(g22_y, {2LL * nx * nz}, "g22_y");
    check_shape(g33_z, {2LL * nx * ny}, "g33_z");
    check_shape(neighid, {6}, "neighid");
    ::ghost_cal_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, p_x.mutable_data(), p_y.mutable_data(), p_z.mutable_data(), g11_x.mutable_data(), g22_y.mutable_data(), g33_z.mutable_data(), neighid.mutable_data());
}

void py_interp_inner_source_c(FArr P, FArr Q, FArr R, int nx, int ny, int nz, FArr P_x1, FArr Q_x1, FArr R_x1, FArr P_x2, FArr Q_x2, FArr R_x2, FArr P_y1, FArr Q_y1, FArr R_y1, FArr P_y2, FArr Q_y2, FArr R_y2, FArr P_z1, FArr Q_z1, FArr R_z1, FArr P_z2, FArr Q_z2, FArr R_z2, int gni1, int gnj1, int gnk1, int total_nx, int total_ny, int total_nz, FArr coef, int n_coef)
{
    check_shape(P, {nz, ny, nx}, "P");
    check_shape(Q, {nz, ny, nx}, "Q");
    check_shape(R, {nz, ny, nx}, "R");
    check_grid_dims(nx, ny, nz, "interp_inner_source_c");
    check_shape(coef, {n_coef}, "coef");
    ::interp_inner_source_c(P.mutable_data(), Q.mutable_data(), R.mutable_data(), nx, ny, nz, P_x1.mutable_data(), Q_x1.mutable_data(), R_x1.mutable_data(), P_x2.mutable_data(), Q_x2.mutable_data(), R_x2.mutable_data(), P_y1.mutable_data(), Q_y1.mutable_data(), R_y1.mutable_data(), P_y2.mutable_data(), Q_y2.mutable_data(), R_y2.mutable_data(), P_z1.mutable_data(), Q_z1.mutable_data(), R_z1.mutable_data(), P_z2.mutable_data(), Q_z2.mutable_data(), R_z2.mutable_data(), gni1, gnj1, gnk1, total_nx, total_ny, total_nz, coef.mutable_data(), n_coef);
}

void py_compute_residual_c(FArr x3d, FArr y3d, FArr z3d, FArr x3d_tmp, FArr y3d_tmp, FArr z3d_tmp, int nx, int ny, int nz, FArr local_max)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(x3d_tmp, {nz, ny, nx}, "x3d_tmp");
    check_shape(y3d_tmp, {nz, ny, nx}, "y3d_tmp");
    check_shape(z3d_tmp, {nz, ny, nx}, "z3d_tmp");
    check_shape(local_max, {3}, "local_max");
    check_grid_dims(nx, ny, nz, "compute_residual_c");
    ::compute_residual_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), x3d_tmp.mutable_data(), y3d_tmp.mutable_data(), z3d_tmp.mutable_data(), nx, ny, nz, local_max.mutable_data());
}

void py_set_src_diri_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, int ni, int nj, int nk, FArr P, FArr Q, FArr R, FArr P_x1, FArr Q_x1, FArr R_x1, FArr P_x2, FArr Q_x2, FArr R_x2, FArr P_y1, FArr Q_y1, FArr R_y1, FArr P_y2, FArr Q_y2, FArr R_y2, FArr P_z1, FArr Q_z1, FArr R_z1, FArr P_z2, FArr Q_z2, FArr R_z2, FArr P_x1_loc, FArr Q_x1_loc, FArr R_x1_loc, FArr P_x2_loc, FArr Q_x2_loc, FArr R_x2_loc, FArr P_y1_loc, FArr Q_y1_loc, FArr R_y1_loc, FArr P_y2_loc, FArr Q_y2_loc, FArr R_y2_loc, FArr P_z1_loc, FArr Q_z1_loc, FArr R_z1_loc, FArr P_z2_loc, FArr Q_z2_loc, FArr R_z2_loc, FArr p_x, FArr p_y, FArr p_z, FArr g11_x, FArr g22_y, FArr g33_z, IArr neighid, int gni1, int gnj1, int gnk1, int total_nx, int total_ny, int total_nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(P, {nz, ny, nx}, "P");
    check_shape(Q, {nz, ny, nx}, "Q");
    check_shape(R, {nz, ny, nx}, "R");
    check_grid_dims(nx, ny, nz, "set_src_diri_c");
    ::set_src_diri_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, ni, nj, nk, P.mutable_data(), Q.mutable_data(), R.mutable_data(), P_x1.mutable_data(), Q_x1.mutable_data(), R_x1.mutable_data(), P_x2.mutable_data(), Q_x2.mutable_data(), R_x2.mutable_data(), P_y1.mutable_data(), Q_y1.mutable_data(), R_y1.mutable_data(), P_y2.mutable_data(), Q_y2.mutable_data(), R_y2.mutable_data(), P_z1.mutable_data(), Q_z1.mutable_data(), R_z1.mutable_data(), P_z2.mutable_data(), Q_z2.mutable_data(), R_z2.mutable_data(), P_x1_loc.mutable_data(), Q_x1_loc.mutable_data(), R_x1_loc.mutable_data(), P_x2_loc.mutable_data(), Q_x2_loc.mutable_data(), R_x2_loc.mutable_data(), P_y1_loc.mutable_data(), Q_y1_loc.mutable_data(), R_y1_loc.mutable_data(), P_y2_loc.mutable_data(), Q_y2_loc.mutable_data(), R_y2_loc.mutable_data(), P_z1_loc.mutable_data(), Q_z1_loc.mutable_data(), R_z1_loc.mutable_data(), P_z2_loc.mutable_data(), Q_z2_loc.mutable_data(), R_z2_loc.mutable_data(), p_x.mutable_data(), p_y.mutable_data(), p_z.mutable_data(), g11_x.mutable_data(), g22_y.mutable_data(), g33_z.mutable_data(), neighid.mutable_data(), gni1, gnj1, gnk1, total_nx, total_ny, total_nz);
}

void py_dist_cal_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, FArr dx1, FArr dx2, FArr dy1, FArr dy2, FArr dz1, FArr dz2, IArr neighid)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "dist_cal_c");
    check_shape(dx1, {ny * nz}, "dx1");
    check_shape(dx2, {ny * nz}, "dx2");
    check_shape(dy1, {nx * nz}, "dy1");
    check_shape(dy2, {nx * nz}, "dy2");
    check_shape(dz1, {nx * ny}, "dz1");
    check_shape(dz2, {nx * ny}, "dz2");
    check_shape(neighid, {6}, "neighid");
    ::dist_cal_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, dx1.mutable_data(), dx2.mutable_data(), dy1.mutable_data(), dy2.mutable_data(), dz1.mutable_data(), dz2.mutable_data(), neighid.mutable_data());
}

void py_set_src_higen_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, int ni, int nj, int nk, FArr P, FArr Q, FArr R, FArr P_x1, FArr Q_x1, FArr R_x1, FArr P_x2, FArr Q_x2, FArr R_x2, FArr P_y1, FArr Q_y1, FArr R_y1, FArr P_y2, FArr Q_y2, FArr R_y2, FArr P_z1, FArr Q_z1, FArr R_z1, FArr P_z2, FArr Q_z2, FArr R_z2, FArr P_x1_loc, FArr Q_x1_loc, FArr R_x1_loc, FArr P_x2_loc, FArr Q_x2_loc, FArr R_x2_loc, FArr P_y1_loc, FArr Q_y1_loc, FArr R_y1_loc, FArr P_y2_loc, FArr Q_y2_loc, FArr R_y2_loc, FArr P_z1_loc, FArr Q_z1_loc, FArr R_z1_loc, FArr P_z2_loc, FArr Q_z2_loc, FArr R_z2_loc, FArr dx1, FArr dx2, FArr dy1, FArr dy2, FArr dz1, FArr dz2, IArr neighid, int gni1, int gnj1, int gnk1, int total_nx, int total_ny, int total_nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(P, {nz, ny, nx}, "P");
    check_shape(Q, {nz, ny, nx}, "Q");
    check_shape(R, {nz, ny, nx}, "R");
    check_grid_dims(nx, ny, nz, "set_src_higen_c");
    ::set_src_higen_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, ni, nj, nk, P.mutable_data(), Q.mutable_data(), R.mutable_data(), P_x1.mutable_data(), Q_x1.mutable_data(), R_x1.mutable_data(), P_x2.mutable_data(), Q_x2.mutable_data(), R_x2.mutable_data(), P_y1.mutable_data(), Q_y1.mutable_data(), R_y1.mutable_data(), P_y2.mutable_data(), Q_y2.mutable_data(), R_y2.mutable_data(), P_z1.mutable_data(), Q_z1.mutable_data(), R_z1.mutable_data(), P_z2.mutable_data(), Q_z2.mutable_data(), R_z2.mutable_data(), P_x1_loc.mutable_data(), Q_x1_loc.mutable_data(), R_x1_loc.mutable_data(), P_x2_loc.mutable_data(), Q_x2_loc.mutable_data(), R_x2_loc.mutable_data(), P_y1_loc.mutable_data(), Q_y1_loc.mutable_data(), R_y1_loc.mutable_data(), P_y2_loc.mutable_data(), Q_y2_loc.mutable_data(), R_y2_loc.mutable_data(), P_z1_loc.mutable_data(), Q_z1_loc.mutable_data(), R_z1_loc.mutable_data(), P_z2_loc.mutable_data(), Q_z2_loc.mutable_data(), R_z2_loc.mutable_data(), dx1.mutable_data(), dx2.mutable_data(), dy1.mutable_data(), dy2.mutable_data(), dz1.mutable_data(), dz2.mutable_data(), neighid.mutable_data(), gni1, gnj1, gnk1, total_nx, total_ny, total_nz);
}

void py_sample_interp_c(FArr x3d, FArr y3d, FArr z3d, FArr x3d_new, FArr y3d_new, FArr z3d_new, int nx, int ny, int nz, int nx_new, int ny_new, int nz_new)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "sample_interp_c");
    check_grid_dims(nx_new, ny_new, nz_new, "sample_interp_c");
    check_shape(x3d_new, {nz_new, ny_new, nx_new}, "x3d_new");
    check_shape(y3d_new, {nz_new, ny_new, nx_new}, "y3d_new");
    check_shape(z3d_new, {nz_new, ny_new, nx_new}, "z3d_new");
    ::sample_interp_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), x3d_new.mutable_data(), y3d_new.mutable_data(), z3d_new.mutable_data(), nx, ny, nz, nx_new, ny_new, nz_new);
}

void py_cal_min_dist_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, IArr indx_i, IArr indx_j, IArr indx_k, FArr dL_min)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "cal_min_dist_c");
    check_shape(indx_i, {1}, "indx_i");
    check_shape(indx_j, {1}, "indx_j");
    check_shape(indx_k, {1}, "indx_k");
    check_shape(dL_min, {1}, "dL_min");
    ::cal_min_dist_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, indx_i.mutable_data(), indx_j.mutable_data(), indx_k.mutable_data(), dL_min.mutable_data());
}

void py_xi_arc_stretch_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, FArr arc_len, int n_arc)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "xi_arc_stretch_c");
    check_shape(arc_len, {n_arc}, "arc_len");
    ::xi_arc_stretch_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, arc_len.mutable_data(), n_arc);
}

void py_et_arc_stretch_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, FArr arc_len, int n_arc)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "et_arc_stretch_c");
    check_shape(arc_len, {n_arc}, "arc_len");
    ::et_arc_stretch_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, arc_len.mutable_data(), n_arc);
}

void py_zt_arc_stretch_c(FArr x3d, FArr y3d, FArr z3d, int nx, int ny, int nz, FArr arc_len, int n_arc)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_grid_dims(nx, ny, nz, "zt_arc_stretch_c");
    check_shape(arc_len, {n_arc}, "arc_len");
    ::zt_arc_stretch_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), nx, ny, nz, arc_len.mutable_data(), n_arc);
}

void py_cal_orth_xiet_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_orth_xiet_c");
    ::cal_orth_xiet_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_orth_xizt_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_orth_xizt_c");
    ::cal_orth_xizt_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_orth_etzt_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_orth_etzt_c");
    ::cal_orth_etzt_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_jacobi_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_jacobi_c");
    ::cal_jacobi_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_step_xi_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_step_xi_c");
    ::cal_step_xi_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_step_et_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_step_et_c");
    ::cal_step_et_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_step_zt_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_step_zt_c");
    ::cal_step_zt_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_smooth_xi_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_smooth_xi_c");
    ::cal_smooth_xi_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_smooth_et_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_smooth_et_c");
    ::cal_smooth_et_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_smooth_zt_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_smooth_zt_c");
    ::cal_smooth_zt_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

void py_cal_ratio_c(FArr x3d, FArr y3d, FArr z3d, FArr var, int nx, int ny, int nz)
{
    check_shape(x3d, {nz, ny, nx}, "x3d");
    check_shape(y3d, {nz, ny, nx}, "y3d");
    check_shape(z3d, {nz, ny, nx}, "z3d");
    check_shape(var, {nz, ny, nx}, "var");
    check_grid_dims(nx, ny, nz, "cal_ratio_c");
    ::cal_ratio_c(x3d.mutable_data(), y3d.mutable_data(), z3d.mutable_data(), var.mutable_data(), nx, ny, nz);
}

PYBIND11_MODULE(_core, m)
{
    m.doc() = "3D curvilinear grid kernels (CPU float32 tensors)";
    m.def("predict_point_c", &py_predict_point_c);
    m.def("update_point_c", &py_update_point_c);
    m.def("hyper_gene_c", &py_hyper_gene_c);
    m.def("update_SOR_c", &py_update_SOR_c);
    m.def("linear_tfi_c", &py_linear_tfi_c);
    m.def("ghost_cal_c", &py_ghost_cal_c);
    m.def("interp_inner_source_c", &py_interp_inner_source_c);
    m.def("compute_residual_c", &py_compute_residual_c);
    m.def("set_src_diri_c", &py_set_src_diri_c);
    m.def("dist_cal_c", &py_dist_cal_c);
    m.def("set_src_higen_c", &py_set_src_higen_c);
    m.def("sample_interp_c", &py_sample_interp_c);
    m.def("cal_min_dist_c", &py_cal_min_dist_c);
    m.def("xi_arc_stretch_c", &py_xi_arc_stretch_c);
    m.def("et_arc_stretch_c", &py_et_arc_stretch_c);
    m.def("zt_arc_stretch_c", &py_zt_arc_stretch_c);
    m.def("cal_orth_xiet_c", &py_cal_orth_xiet_c);
    m.def("cal_orth_xizt_c", &py_cal_orth_xizt_c);
    m.def("cal_orth_etzt_c", &py_cal_orth_etzt_c);
    m.def("cal_jacobi_c", &py_cal_jacobi_c);
    m.def("cal_step_xi_c", &py_cal_step_xi_c);
    m.def("cal_step_et_c", &py_cal_step_et_c);
    m.def("cal_step_zt_c", &py_cal_step_zt_c);
    m.def("cal_smooth_xi_c", &py_cal_smooth_xi_c);
    m.def("cal_smooth_et_c", &py_cal_smooth_et_c);
    m.def("cal_smooth_zt_c", &py_cal_smooth_zt_c);
    m.def("cal_ratio_c", &py_cal_ratio_c);
}
