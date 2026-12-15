// Geometric multigrid V-cycle used as the preconditioner of CG (MGPCG) for the
// variable-coefficient pressure Poisson equation
//      A p = b,  A = sum over faces of beta_f (p_i - p_j)   (+ Dirichlet terms)
// stored as a 5-point stencil: Ad (diagonal), Ax (coupling to i+1), Ay (to j+1).
// Ax is zero on the last column and Ay on the last row.
//
// Cell-centred hierarchy (coarse dims = ceil(fine/2), odd sizes allowed).
//   prolongation P : bilinear (weights 3/4, 1/4 per axis), clamped at walls
//   restriction    : P^T (so that the V-cycle is a symmetric operator)
//   coarse operator: re-discretised; a coarse face coefficient is the mean of
//                    the fine face coefficients on it; Dirichlet terms likewise
//   smoother       : damped Jacobi (omega = 0.8), nu sweeps down and up —
//                    contiguous, so it vectorises (AVX2) and maps to the GPU
//   coarsest level : 2k Jacobi sweeps from zero
// Jacobi smoothing with the same sweeps before and after the coarse-grid
// correction makes the cycle a fixed, symmetric positive-definite operator, as
// CG requires. T = float runs the preconditioner in single precision (the
// outer CG stays in double).
#pragma once
#include "common.h"

namespace tp {

// bilinear-prolongation weight of coarse index I for fine index i (1-D)
inline double mgW(int i, int I, int nCoarse) {
  int own = i >> 1, nb = (i & 1) ? own + 1 : own - 1;
  if (nb < 0 || nb >= nCoarse) nb = own;
  return (own == I ? 0.75 : 0.0) + (nb == I ? 0.25 : 0.0);
}

namespace mgk { // vectorisable kernels (restrict pointers, canonical loops)
// r = b - A x on cells [a, e), all of which have valid neighbour indices
template <class T>
inline void resid(const T* __restrict Ad, const T* __restrict Ax, const T* __restrict Ay, const T* __restrict x,
                  const T* __restrict b, T* __restrict r, int a, int e, int nx) {
  for (int c = a; c < e; c++)
    r[c] = b[c] - (Ad[c] * x[c] + Ax[c] * x[c + 1] + Ax[c - 1] * x[c - 1] + Ay[c] * x[c + nx] + Ay[c - nx] * x[c - nx]);
}
// xo = x + iD (b - A x)   (iD = omega / Ad)
template <class T>
inline void jac(const T* __restrict Ad, const T* __restrict Ax, const T* __restrict Ay, const T* __restrict iD,
                const T* __restrict x, const T* __restrict b, T* __restrict xo, int a, int e, int nx) {
  for (int c = a; c < e; c++)
    xo[c] = x[c] + iD[c] * (b[c] - (Ad[c] * x[c] + Ax[c] * x[c + 1] + Ax[c - 1] * x[c - 1] + Ay[c] * x[c + nx] + Ay[c - nx] * x[c - nx]));
}
// guarded version of A x for any cell
template <class T>
inline T ax1(const T* Ad, const T* Ax, const T* Ay, const T* x, int c, int nx, int n) {
  T s = Ad[c] * x[c];
  if (c + nx < n) s += Ay[c] * x[c + nx];
  if (c >= nx) s += Ay[c - nx] * x[c - nx];
  if (c > 0) s += Ax[c - 1] * x[c - 1];
  if (c + 1 < n) s += Ax[c] * x[c + 1];
  return s;
}
template <class T> inline void scale(const T* __restrict a, const T* __restrict b, T* __restrict o, int n) {
  for (int c = 0; c < n; c++) o[c] = a[c] * b[c];
}
template <class T> inline void blend(const T* __restrict a, const T* __restrict b, T* __restrict o, int n, T wa, T wb) {
  for (int c = 0; c < n; c++) o[c] = wa * a[c] + wb * b[c];
}
} // namespace mgk

template <class T> class MultigridCPU {
 public:
  struct Level {
    int nx = 0, ny = 0, n = 0;
    std::vector<T> Ad, Ax, Ay, iD, dir, x, x2, b, r, rowA, rowB;
  };
  std::vector<Level> L;
  int nu = 4, coarseSweeps = 12;
  T omega = T(0.8);

  void setup(int nx, int ny) {
    L.clear();
    int x = nx, y = ny;
    while (true) {
      Level lv; lv.nx = x; lv.ny = y; lv.n = x * y;
      L.push_back(lv);
      if (x * y <= 64 || x <= 3 || y <= 3) break;
      x = (x + 1) / 2; y = (y + 1) / 2;
    }
    for (Level& lv : L) {
      for (auto* a : { &lv.Ad, &lv.Ax, &lv.Ay, &lv.iD, &lv.dir, &lv.x, &lv.x2, &lv.b, &lv.r }) a->assign(lv.n, T(0));
      lv.rowA.assign(lv.nx + 2, T(0)); lv.rowB.assign(lv.nx + 2, T(0));
    }
  }

  // Build the hierarchy from the fine operator.
  void build(const double* Ad, const double* Ax, const double* Ay) {
    Level& f0 = L[0];
    { const int nx = f0.nx, ny = f0.ny;
      T* d0 = f0.Ad.data(); T* x0 = f0.Ax.data(); T* y0 = f0.Ay.data(); T* dir = f0.dir.data();
      pfor(ny, f0.n, [&](int j0, int j1) {
        for (int j = j0; j < j1; j++) for (int i = 0; i < nx; i++) {
          int c = i + j * nx;
          d0[c] = (T)Ad[c]; x0[c] = (T)Ax[c]; y0[c] = (T)Ay[c];
          double s = -Ax[c] - Ay[c];
          if (i > 0) s -= Ax[c - 1];
          if (j > 0) s -= Ay[c - nx];
          double d = Ad[c] - s; // Dirichlet part of the diagonal
          dir[c] = d > 1e-9 * Ad[c] ? (T)d : T(0);
        }
      });
    }
    for (size_t l = 1; l < L.size(); l++) {
      Level& F = L[l - 1]; Level& C = L[l];
      const T* fAx = F.Ax.data(); const T* fAy = F.Ay.data(); const T* fd = F.dir.data();
      const int fnx = F.nx, fny = F.ny, cnx = C.nx, cny = C.ny;
      T* cAx = C.Ax.data(); T* cAy = C.Ay.data(); T* cd = C.dir.data();
      for (int J = 0; J < cny; J++) for (int I = 0; I < cnx; I++) {
        const int c = I + J * cnx;
        double sx = 0; int nxs = 0; // fine faces between columns 2I+1 and 2I+2
        if (I + 1 < cnx) for (int j = 2 * J; j <= 2 * J + 1 && j < fny; j++) { sx += fAx[2 * I + 1 + j * fnx]; nxs++; }
        cAx[c] = nxs ? (T)(sx / nxs) : T(0);
        double sy = 0; int nys = 0;
        if (J + 1 < cny) for (int i = 2 * I; i <= 2 * I + 1 && i < fnx; i++) { sy += fAy[i + (2 * J + 1) * fnx]; nys++; }
        cAy[c] = nys ? (T)(sy / nys) : T(0);
        double sd = 0; int ncol = 0; // Dirichlet part: mean over the covered fine boundary faces
        for (int i = 2 * I; i <= 2 * I + 1 && i < fnx; i++) {
          ncol++;
          for (int j = 2 * J; j <= 2 * J + 1 && j < fny; j++) sd += fd[i + j * fnx];
        }
        cd[c] = (T)(sd / ncol);
      }
      for (int J = 0; J < cny; J++) for (int I = 0; I < cnx; I++) {
        const int c = I + J * cnx;
        double s = -(double)cAx[c] - cAy[c];
        if (I > 0) s -= cAx[c - 1];
        if (J > 0) s -= cAy[c - cnx];
        double d = s + cd[c];
        C.Ad[c] = (T)(d > 0 ? d : 1e-30);
      }
    }
    for (Level& lv : L) for (int c = 0; c < lv.n; c++) lv.iD[c] = omega / lv.Ad[c];
  }

  // z = M^-1 r
  void apply(const double* r, double* z) {
    Level& f0 = L[0];
    T* b0 = f0.b.data(); const int n = f0.n;
    pfor(n, n, [&](int a, int e) { for (int c = a; c < e; c++) b0[c] = (T)r[c]; });
    vcycle(0);
    const T* x0 = f0.x.data();
    pfor(n, n, [&](int a, int e) { for (int c = a; c < e; c++) z[c] = (double)x0[c]; });
  }

  // ---- kernels (public for benchmarking)
  // in -> out Jacobi sweep
  static void jacobi(Level& lv, const T* x, T* xo) {
    const int nx = lv.nx, ny = lv.ny, n = lv.n;
    const T *Ad = lv.Ad.data(), *Ax = lv.Ax.data(), *Ay = lv.Ay.data(), *iD = lv.iD.data(), *b = lv.b.data();
    pfor(ny, n, [&](int j0, int j1) {
      const int c0 = j0 * nx, c1 = j1 * nx, a = std::max(c0, nx), e = std::max(std::min(c1, n - nx), a);
      for (int c = c0; c < std::min(c1, a); c++) xo[c] = x[c] + iD[c] * (b[c] - mgk::ax1(Ad, Ax, Ay, x, c, nx, n));
      mgk::jac(Ad, Ax, Ay, iD, x, b, xo, a, e, nx);
      for (int c = std::max(c0, e); c < c1; c++) xo[c] = x[c] + iD[c] * (b[c] - mgk::ax1(Ad, Ax, Ay, x, c, nx, n));
    });
  }
  static void residual(Level& lv) {
    const int nx = lv.nx, ny = lv.ny, n = lv.n;
    const T *Ad = lv.Ad.data(), *Ax = lv.Ax.data(), *Ay = lv.Ay.data(), *b = lv.b.data(), *x = lv.x.data();
    T* r = lv.r.data();
    pfor(ny, n, [&](int j0, int j1) {
      const int c0 = j0 * nx, c1 = j1 * nx, a = std::max(c0, nx), e = std::max(std::min(c1, n - nx), a);
      for (int c = c0; c < std::min(c1, a); c++) r[c] = b[c] - mgk::ax1(Ad, Ax, Ay, x, c, nx, n);
      mgk::resid(Ad, Ax, Ay, x, b, r, a, e, nx);
      for (int c = std::max(c0, e); c < c1; c++) r[c] = b[c] - mgk::ax1(Ad, Ax, Ay, x, c, nx, n);
    });
  }
  // nu Jacobi sweeps; the first from x = 0 (x = iD b)
  void smooth(Level& lv, int sweeps, bool fromZero) {
    T* x = lv.x.data(); T* x2 = lv.x2.data();
    int k = 0;
    if (fromZero) { mgk::scale(lv.iD.data(), lv.b.data(), x, lv.n); k = 1; }
    for (; k < sweeps; k++) { jacobi(lv, x, x2); std::swap(lv.x, lv.x2); x = lv.x.data(); x2 = lv.x2.data(); }
  }
  void restrictTo(Level& F, Level& C) { // C.b = P^T F.r
    const int fnx = F.nx, fny = F.ny, cnx = C.nx, cny = C.ny;
    const T* r = F.r.data(); T* cb = C.b.data();
    pfor(cny, F.n, [&](int J0, int J1) {
      for (int J = J0; J < J1; J++) {
        T* out = cb + (size_t)J * cnx;
        for (int I = 0; I < cnx; I++) out[I] = 0;
        for (int j = std::max(2 * J - 1, 0); j <= std::min(2 * J + 2, fny - 1); j++) {
          const T wy = (T)mgW(j, J, cny); if (wy == 0) continue;
          const T* rr = r + (size_t)j * fnx;
          // x-direction taps: fine 2I-1 (1/4), 2I (3/4), 2I+1 (3/4), 2I+2 (1/4), clamped at the ends
          for (int I = 0; I < cnx; I++) {
            const int i0 = 2 * I, i1 = 2 * I + 1;
            T s = T(0.75) * rr[i0];
            if (i1 < fnx) s += T(0.75) * rr[i1];
            if (I > 0) s += T(0.25) * rr[i0 - 1]; else s += T(0.25) * rr[i0];             // fine 0 maps fully to coarse 0
            if (i1 + 1 < fnx && I + 1 < cnx) s += T(0.25) * rr[i1 + 1];
            else if (i1 < fnx) s += T(0.25) * rr[i1];                                     // clamped right end
            out[I] += wy * s;
          }
        }
      }
    });
  }
  void prolongAdd(Level& C, Level& F) { // F.x += P C.x
    const int fnx = F.nx, fny = F.ny, cnx = C.nx, cny = C.ny;
    const T* xc = C.x.data(); T* x = F.x.data();
    pfor(fny, F.n, [&](int j0, int j1) {
      std::vector<T> row(cnx);
      for (int j = j0; j < j1; j++) {
        int oJ = j >> 1, nJ = (j & 1) ? oJ + 1 : oJ - 1; if (nJ < 0 || nJ >= cny) nJ = oJ;
        mgk::blend(xc + (size_t)oJ * cnx, xc + (size_t)nJ * cnx, row.data(), cnx, T(0.75), T(0.25));
        T* xx = x + (size_t)j * fnx;
        for (int i = 0; i < fnx; i++) {
          const int o = i >> 1; int nb = (i & 1) ? o + 1 : o - 1; if (nb < 0 || nb >= cnx) nb = o;
          xx[i] += T(0.75) * row[o] + T(0.25) * row[nb];
        }
      }
    });
  }

 private:
  void vcycle(size_t l) {
    Level& lv = L[l];
    if (l + 1 == L.size()) { smooth(lv, 2 * coarseSweeps, true); return; }
    smooth(lv, nu, true);
    residual(lv);
    Level& C = L[l + 1];
    restrictTo(lv, C);
    vcycle(l + 1);
    prolongAdd(C, lv);
    smooth(lv, nu, false);
  }
};

} // namespace tp
