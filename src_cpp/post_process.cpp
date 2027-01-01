#include <math.h>
#include <stdexcept>
#include <vector>

#include "post_process.h"
#include "lib_math.h"

/*
 * Post-processing for 3D curvilinear grids.
 *
 * Index convention (row-major, matches NumPy (nz,ny,nx)):
 *   index = k * ny * nx + j * nx + i
 *
 * siz_iy = nx,  siz_iz = nx * ny   (kept as local variables for clarity)
 */

/* ------------------------------------------------------------------ */
/*  Local helpers                                                      */
/* ------------------------------------------------------------------ */
static int
find_interval(const float *u, int n, float r)
{
  if (r <= u[0]) return 0;
  if (r >= u[n - 1]) return n - 2;
  for (int m = 0; m < n - 1; m++) {
    if (r >= u[m] && r < u[m + 1]) return m;
  }
  return n - 2;
}

static void
axis_weights(int n_old, int n_new,
             std::vector<int> &idx, std::vector<float> &weight)
{
  if (n_old < 2 || n_new < 2) {
    throw std::invalid_argument("sample_interp_c: dimension must be >= 2");
  }
  idx.resize(n_new);
  weight.resize(n_new);
  for (int a = 0; a < n_new; a++) {
    double u = static_cast<double>(a) * (n_old - 1) / (n_new - 1);
    int i0 = static_cast<int>(u);
    if (i0 >= n_old - 1) i0 = n_old - 2;
    if (i0 < 0) i0 = 0;
    idx[a] = i0;
    weight[a] = static_cast<float>(u - i0);
  }
}

/* ------------------------------------------------------------------ */
/*  sample_interp_c                                                    */
/* ------------------------------------------------------------------ */
void
sample_interp_c(float *x3d, float *y3d, float *z3d,
                float *x3d_new, float *y3d_new, float *z3d_new,
                int nx, int ny, int nz,
                int nx_new, int ny_new, int nz_new)
{
  const size_t siz_iy = (size_t)nx;
  const size_t siz_iz = (size_t)nx * (size_t)ny;
  const size_t siz_iy_new = (size_t)nx_new;
  const size_t siz_iz_new = (size_t)nx_new * (size_t)ny_new;

  std::vector<int> z_idx, y_idx, x_idx;
  std::vector<float> z_w, y_w, x_w;
  axis_weights(nz, nz_new, z_idx, z_w);
  axis_weights(ny, ny_new, y_idx, y_w);
  axis_weights(nx, nx_new, x_idx, x_w);

  const size_t old_plane = (size_t)ny * (size_t)nx;
  const size_t new_plane = (size_t)ny_new * (size_t)nx;
  std::vector<float> pz_x(old_plane), pz_y(old_plane), pz_z(old_plane);
  std::vector<float> py_x(new_plane), py_y(new_plane), py_z(new_plane);

  for (int k1 = 0; k1 < nz_new; k1++) {
    const int k0 = z_idx[k1];
    const float wk = z_w[k1];
    const float wk0 = 1.0f - wk;
    const size_t base0 = (size_t)k0 * siz_iz;
    const size_t base1 = (size_t)(k0 + 1) * siz_iz;

    for (size_t t = 0; t < old_plane; t++) {
      pz_x[t] = x3d[base0 + t] * wk0 + x3d[base1 + t] * wk;
      pz_y[t] = y3d[base0 + t] * wk0 + y3d[base1 + t] * wk;
      pz_z[t] = z3d[base0 + t] * wk0 + z3d[base1 + t] * wk;
    }

    for (int i = 0; i < nx; i++) {
      for (int j1 = 0; j1 < ny_new; j1++) {
        const int j0 = y_idx[j1];
        const float wj = y_w[j1];
        const float wj0 = 1.0f - wj;
        const size_t s0 = (size_t)j0 * siz_iy + i;
        const size_t s1 = (size_t)(j0 + 1) * siz_iy + i;
        const size_t d = (size_t)j1 * siz_iy + i;
        py_x[d] = pz_x[s0] * wj0 + pz_x[s1] * wj;
        py_y[d] = pz_y[s0] * wj0 + pz_y[s1] * wj;
        py_z[d] = pz_z[s0] * wj0 + pz_z[s1] * wj;
      }
    }

    const size_t out_plane = (size_t)k1 * siz_iz_new;
    for (int j1 = 0; j1 < ny_new; j1++) {
      const size_t row = (size_t)j1 * siz_iy;
      const size_t out_row = out_plane + (size_t)j1 * siz_iy_new;
      for (int i1 = 0; i1 < nx_new; i1++) {
        const int i0 = x_idx[i1];
        const float wi = x_w[i1];
        const float wi0 = 1.0f - wi;
        const size_t s0 = row + i0;
        const size_t s1 = s0 + 1;
        x3d_new[out_row + i1] = py_x[s0] * wi0 + py_x[s1] * wi;
        y3d_new[out_row + i1] = py_y[s0] * wi0 + py_y[s1] * wi;
        z3d_new[out_row + i1] = py_z[s0] * wi0 + py_z[s1] * wi;
      }
    }
  }
}

/* ------------------------------------------------------------------ */
/*  cal_min_dist_c                                                      */
/* ------------------------------------------------------------------ */
void
cal_min_dist_c(float *x3d, float *y3d, float *z3d,
               int nx, int ny, int nz,
               int *indx_i, int *indx_j, int *indx_k,
               float *dL_min)
{
  const size_t siz_iy = (size_t)nx;
  const size_t siz_iz = (size_t)(nx * ny);

  float dL_min_global = 1.0e10f;

  for (int k = 1; k < nz - 1; k++) {
    for (int j = 1; j < ny - 1; j++) {
      for (int i = 1; i < nx - 1; i++) {
        size_t iptr = (size_t)i + (size_t)j * siz_iy + (size_t)k * siz_iz;
        float p0[3] = { x3d[iptr], y3d[iptr], z3d[iptr] };

        float dL_min_local = 1.0e10f;

        /* Min distance to 8 planes formed by the 6 face-neighbours */
        for (int kk = -1; kk <= 1; kk += 2) {
          for (int jj = -1; jj <= 1; jj += 2) {
            for (int ii = -1; ii <= 1; ii += 2) {
              /* Three points defining each plane:
               *   p1 = neighbour in xi  direction (offset ii)
               *   p2 = neighbour in eta direction (offset jj)
               *   p3 = neighbour in zt  direction (offset kk)  */
              size_t i1 = (size_t)(i - ii) + (size_t)j * siz_iy + (size_t)k * siz_iz;
              size_t i2 = (size_t)i + (size_t)(j - jj) * siz_iy + (size_t)k * siz_iz;
              size_t i3 = (size_t)i + (size_t)j * siz_iy + (size_t)(k - kk) * siz_iz;

              float p1[3] = { x3d[i1], y3d[i1], z3d[i1] };
              float p2[3] = { x3d[i2], y3d[i2], z3d[i2] };
              float p3[3] = { x3d[i3], y3d[i3], z3d[i3] };

              float L = dist_point2plane(p0, p1, p2, p3);
              if (dL_min_local > L) dL_min_local = L;
            }
          }
        }

        if (dL_min_global > dL_min_local) {
          dL_min_global = dL_min_local;
          *dL_min = dL_min_global;
          *indx_i = i;
          *indx_j = j;
          *indx_k = k;
        }
      }
    }
  }
}

/* ------------------------------------------------------------------ */
/*  xi_arc_stretch_c                                                    */
/* ------------------------------------------------------------------ */
void
xi_arc_stretch_c(float *x3d, float *y3d, float *z3d,
                 int nx, int ny, int nz, float *arc_len, int n_arc)
{
  (void)n_arc; /* arc_len size must equal nx; n_arc kept for API clarity */
  const size_t siz_iy = (size_t)nx;
  const size_t siz_iz = (size_t)(nx * ny);

  float *x3d_temp = (float *)calloc(nx, sizeof(float));
  float *y3d_temp = (float *)calloc(nx, sizeof(float));
  float *z3d_temp = (float *)calloc(nx, sizeof(float));
  float *s = (float *)calloc(nx, sizeof(float));
  float *u = (float *)calloc(nx, sizeof(float));

  for (int k = 0; k < nz; k++) {
    for (int j = 0; j < ny; j++) {
      /* Copy coords to temp */
      for (int i = 0; i < nx; i++) {
        size_t iptr = (size_t)k * siz_iz + (size_t)j * siz_iy + i;
        x3d_temp[i] = x3d[iptr];
        y3d_temp[i] = y3d[iptr];
        z3d_temp[i] = z3d[iptr];
      }
      /* Compute cumulative arc length */
      s[0] = 0.0f;
      for (int i = 1; i < nx; i++) {
        float dx = x3d_temp[i] - x3d_temp[i - 1];
        float dy = y3d_temp[i] - y3d_temp[i - 1];
        float dz = z3d_temp[i] - z3d_temp[i - 1];
        s[i] = s[i - 1] + sqrtf(dx * dx + dy * dy + dz * dz);
      }
      /* Normalize arc length to [0,1] */
      if (s[nx - 1] <= 0.0f) continue;
      for (int i = 0; i < nx; i++) {
        u[i] = s[i] / s[nx - 1];
      }
      /* Redistribute interior points based on arc_len */
      for (int i = 1; i < nx - 1; i++) {
        float r = arc_len[i];
        int n = find_interval(u, nx, r);
        /* Linear interpolation */
        size_t iptr = (size_t)k * siz_iz + (size_t)j * siz_iy + i;
        float dx = x3d_temp[n + 1] - x3d_temp[n];
        float dy = y3d_temp[n + 1] - y3d_temp[n];
        float dz = z3d_temp[n + 1] - z3d_temp[n];
        float du = u[n + 1] - u[n];
        float ratio = du != 0.0f ? (r - u[n]) / du : 0.0f;
        x3d[iptr] = x3d_temp[n] + dx * ratio;
        y3d[iptr] = y3d_temp[n] + dy * ratio;
        z3d[iptr] = z3d_temp[n] + dz * ratio;
      }
    }
  }

  free(x3d_temp);
  free(y3d_temp);
  free(z3d_temp);
  free(s);
  free(u);
}

/* ------------------------------------------------------------------ */
/*  et_arc_stretch_c                                                    */
/* ------------------------------------------------------------------ */
void
et_arc_stretch_c(float *x3d, float *y3d, float *z3d,
                 int nx, int ny, int nz, float *arc_len, int n_arc)
{
  (void)n_arc; /* arc_len size must equal ny; n_arc kept for API clarity */
  const size_t siz_iy = (size_t)nx;
  const size_t siz_iz = (size_t)(nx * ny);

  float *x3d_temp = (float *)calloc(ny, sizeof(float));
  float *y3d_temp = (float *)calloc(ny, sizeof(float));
  float *z3d_temp = (float *)calloc(ny, sizeof(float));
  float *s = (float *)calloc(ny, sizeof(float));
  float *u = (float *)calloc(ny, sizeof(float));

  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      /* Copy coords to temp */
      for (int j = 0; j < ny; j++) {
        size_t iptr = (size_t)k * siz_iz + (size_t)j * siz_iy + i;
        x3d_temp[j] = x3d[iptr];
        y3d_temp[j] = y3d[iptr];
        z3d_temp[j] = z3d[iptr];
      }
      /* Compute cumulative arc length */
      s[0] = 0.0f;
      for (int j = 1; j < ny; j++) {
        float dx = x3d_temp[j] - x3d_temp[j - 1];
        float dy = y3d_temp[j] - y3d_temp[j - 1];
        float dz = z3d_temp[j] - z3d_temp[j - 1];
        s[j] = s[j - 1] + sqrtf(dx * dx + dy * dy + dz * dz);
      }
      /* Normalize arc length to [0,1] */
      if (s[ny - 1] <= 0.0f) continue;
      for (int j = 0; j < ny; j++) {
        u[j] = s[j] / s[ny - 1];
      }
      /* Redistribute interior points based on arc_len */
      for (int j = 1; j < ny - 1; j++) {
        float r = arc_len[j];
        int n = find_interval(u, ny, r);
        /* Linear interpolation */
        size_t iptr = (size_t)k * siz_iz + (size_t)j * siz_iy + i;
        float dx = x3d_temp[n + 1] - x3d_temp[n];
        float dy = y3d_temp[n + 1] - y3d_temp[n];
        float dz = z3d_temp[n + 1] - z3d_temp[n];
        float du = u[n + 1] - u[n];
        float ratio = du != 0.0f ? (r - u[n]) / du : 0.0f;
        x3d[iptr] = x3d_temp[n] + dx * ratio;
        y3d[iptr] = y3d_temp[n] + dy * ratio;
        z3d[iptr] = z3d_temp[n] + dz * ratio;
      }
    }
  }

  free(x3d_temp);
  free(y3d_temp);
  free(z3d_temp);
  free(s);
  free(u);
}

/* ------------------------------------------------------------------ */
/*  zt_arc_stretch_c                                                    */
/* ------------------------------------------------------------------ */
void
zt_arc_stretch_c(float *x3d, float *y3d, float *z3d,
                 int nx, int ny, int nz, float *arc_len, int n_arc)
{
  (void)n_arc; /* arc_len size must equal nz; n_arc kept for API clarity */
  const size_t siz_iy = (size_t)nx;
  const size_t siz_iz = (size_t)(nx * ny);

  float *x3d_temp = (float *)calloc(nz, sizeof(float));
  float *y3d_temp = (float *)calloc(nz, sizeof(float));
  float *z3d_temp = (float *)calloc(nz, sizeof(float));
  float *s = (float *)calloc(nz, sizeof(float));
  float *u = (float *)calloc(nz, sizeof(float));

  for (int j = 0; j < ny; j++) {
    for (int i = 0; i < nx; i++) {
      /* Copy coords to temp */
      for (int k = 0; k < nz; k++) {
        size_t iptr = (size_t)k * siz_iz + (size_t)j * siz_iy + i;
        x3d_temp[k] = x3d[iptr];
        y3d_temp[k] = y3d[iptr];
        z3d_temp[k] = z3d[iptr];
      }
      /* Compute cumulative arc length */
      s[0] = 0.0f;
      for (int k = 1; k < nz; k++) {
        float dx = x3d_temp[k] - x3d_temp[k - 1];
        float dy = y3d_temp[k] - y3d_temp[k - 1];
        float dz = z3d_temp[k] - z3d_temp[k - 1];
        s[k] = s[k - 1] + sqrtf(dx * dx + dy * dy + dz * dz);
      }
      /* Normalize arc length to [0,1] */
      if (s[nz - 1] <= 0.0f) continue;
      for (int k = 0; k < nz; k++) {
        u[k] = s[k] / s[nz - 1];
      }
      /* Redistribute interior points based on arc_len */
      for (int k = 1; k < nz - 1; k++) {
        float r = arc_len[k];
        int n = find_interval(u, nz, r);
        /* Linear interpolation */
        size_t iptr = (size_t)k * siz_iz + (size_t)j * siz_iy + i;
        float dx = x3d_temp[n + 1] - x3d_temp[n];
        float dy = y3d_temp[n + 1] - y3d_temp[n];
        float dz = z3d_temp[n + 1] - z3d_temp[n];
        float du = u[n + 1] - u[n];
        float ratio = du != 0.0f ? (r - u[n]) / du : 0.0f;
        x3d[iptr] = x3d_temp[n] + dx * ratio;
        y3d[iptr] = y3d_temp[n] + dy * ratio;
        z3d[iptr] = z3d_temp[n] + dz * ratio;
      }
    }
  }

  free(x3d_temp);
  free(y3d_temp);
  free(z3d_temp);
  free(s);
  free(u);
}
