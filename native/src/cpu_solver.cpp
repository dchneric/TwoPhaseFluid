// Two-phase incompressible Navier–Stokes, 2D MAC grid — CPU implementation.
// A line-by-line port of solver.js (see the comments there for the method),
// with OpenMP-parallel loops and a multigrid-preconditioned CG pressure solve.
#include "cpu_solver.h"
#include "simd.h"
#include <chrono>

namespace tp {

namespace {
inline double bil(const double* f, int w, int mi, int mj, double gx, double gy) {
  if (gx < 0) gx = 0; else if (gx > mi) gx = mi;
  if (gy < 0) gy = 0; else if (gy > mj) gy = mj;
  int i = (int)gx, j = (int)gy;
  if (i >= mi) i = mi - 1; if (j >= mj) j = mj - 1;
  double fx = gx - i, fy = gy - j; int k = i + j * w;
  double a = f[k], b = f[k + 1], c = f[k + w], d = f[k + w + 1];
  return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
}
inline double bilMM(const double* f, int w, int mi, int mj, double gx, double gy, double& mn, double& mx) {
  if (gx < 0) gx = 0; else if (gx > mi) gx = mi;
  if (gy < 0) gy = 0; else if (gy > mj) gy = mj;
  int i = (int)gx, j = (int)gy;
  if (i >= mi) i = mi - 1; if (j >= mj) j = mj - 1;
  double fx = gx - i, fy = gy - j; int k = i + j * w;
  double a = f[k], b = f[k + 1], c = f[k + w], d = f[k + w + 1];
  mn = std::min(std::min(a, b), std::min(c, d)); mx = std::max(std::max(a, b), std::max(c, d));
  return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
}
inline double mm(double x, double y) { return x * y <= 0 ? 0 : (std::fabs(x) < std::fabs(y) ? x : y); }

// Sub-cell root between a (s=0) and b (s=1), quadratic with limited 2nd difference d2.
inline double crossing(double a, double b, double d2) {
  double s;
  if (std::fabs(d2) < 1e-10 * (std::fabs(a) + std::fabs(b))) s = a / (a - b);
  else {
    double A = 0.5 * d2, B = b - a - 0.5 * d2, C = a;
    double disc = B * B - 4 * A * C;
    if (disc < 0) s = a / (a - b);
    else {
      double sq = std::sqrt(disc);
      double q = -0.5 * (B + (B >= 0 ? sq : -sq));
      double r1 = q / A, r2 = q != 0 ? C / q : r1;
      if (r1 >= 0 && r1 <= 1) s = r1; else if (r2 >= 0 && r2 <= 1) s = r2; else s = a / (a - b);
    }
  }
  return s < 1e-6 ? 1e-6 : (s > 1 - 1e-6 ? 1 - 1e-6 : s);
}
double nowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
} // namespace

CpuSolver::CpuSolver(int nx_, int ny_, double W_, int liq) : Solver(nx_, ny_, W_, liq) {
  auto F = [](std::vector<double>& a, int n) { a.assign(n, 0.0); };
  int N = std::max(nc, std::max(nu, nv));
  F(phi, nc); F(phiN, nc); F(phi0, nc);
  F(u, nu); F(v, nv); F(u0, nu); F(v0, nv); F(uN, nu); F(vN, nv); F(uE, nu); F(vE, nv);
  kU.assign(nu, 0); kV.assign(nv, 0); kU2.assign(nu, 0); kV2.assign(nv, 0);
  F(sFwd, N); F(sMn, N); F(sMx, N);
  F(p, nc); F(kappa, nc);
  F(betaU, nu); F(betaV, nv); F(cU, nu); F(cV, nv); F(betaTop, nx);
  F(Ad, nc); F(Ax, nc); F(Ay, nc); F(pc, nc);
  F(rhs, nc); F(r, nc); F(z, nc); F(s, nc); F(q, nc);
  F(tauXX, nc); F(tauYY, nc); F(tauXY, (nx + 1) * (ny + 1)); F(muC, nc);
  F(gxp, nc); F(gxm, nc); F(gyp, nc); F(gym, nc); F(dxx, nc); F(dyy, nc);
  au = u0.data(); av = v0.data();
  mg.setup(nx, ny);
}

void CpuSolver::load(const std::vector<double>& phi_, const std::vector<double>& u_, const std::vector<double>& v_, int reinitSteps) {
  phi = phi_; u = u_; v = v_;
  std::fill(p.begin(), p.end(), 0.0);
  t = 0; stats = Stats();
  reinitialize(reinitSteps);
  double A, L; liquidVolume(A, L); volTarget = A;
  computeCurvature();
}

// ---------------------------------------------------------------- advection
void CpuSolver::advect(const double* f, int kind, double* out, double dt) {
  const double dts = dt * invh;
  int ni, nj, mi, mj; double ox, oy;
  if (kind == 0) { ni = nx; nj = ny; ox = 0.5; oy = 0.5; mi = nx - 1; mj = ny - 1; }
  else if (kind == 1) { ni = nx + 1; nj = ny; ox = 0; oy = 0.5; mi = nx; mj = ny - 1; }
  else { ni = nx; nj = ny + 1; ox = 0.5; oy = 0; mi = nx - 1; mj = ny; }
  double* fwd = sFwd.data(); double* mn = sMn.data(); double* mx = sMx.data();
  const double* U = au; const double* V = av;
  const int NX = nx, NY = ny; const double hh = h;
  auto trace = [U, V, NX, NY](double X, double Y, double d, double& tx, double& ty) {
    double ax = bil(U, NX + 1, NX, NY - 1, X, Y - 0.5), ay = bil(V, NX, NX - 1, NY, X - 0.5, Y);
    double mxp = X + 0.5 * d * ax, myp = Y + 0.5 * d * ay;
    double bx = bil(U, NX + 1, NX, NY - 1, mxp, myp - 0.5), by = bil(V, NX, NX - 1, NY, mxp - 0.5, myp);
    tx = X + d * bx; ty = Y + d * by;
  };
  pfor(nj, ni * nj * 8, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) {
      double Y = j + oy;
      for (int i = 0; i < ni; i++) {
        int k = i + j * ni; double tx, ty, lo, hi;
        trace(i + ox, Y, -dts, tx, ty);
        double val = bilMM(f, ni, mi, mj, tx - ox, ty - oy, lo, hi);
        if (kind == 0 && ty > NY) { // came in through the open top: outside is air
          double da = (ty - NY) * hh;
          if (val < da) val = da;
          if (val < lo) lo = val; if (val > hi) hi = val;
        }
        fwd[k] = val; mn[k] = lo; mx[k] = hi;
      }
    }
  });
  const double* ph = phi.data(); const double band = 2 * h;
  pfor(nj, ni * nj * 8, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) {
      double Y = j + oy;
      for (int i = 0; i < ni; i++) {
        int k = i + j * ni;
        if (kind != 0) {
          double pa, pb;
          if (kind == 1) { pa = ph[std::max(i - 1, 0) + j * NX]; pb = ph[std::min(i, NX - 1) + j * NX]; }
          else { pa = ph[i + std::max(j - 1, 0) * NX]; pb = ph[i + std::min(j, NY - 1) * NX]; }
          if (std::fabs(pa) < band || std::fabs(pb) < band || pa * pb <= 0) { out[k] = fwd[k]; continue; }
        }
        double tx, ty;
        trace(i + ox, Y, dts, tx, ty);
        double rev = bil(fwd, ni, mi, mj, tx - ox, ty - oy);
        double val = fwd[k] + 0.5 * (f[k] - rev);
        if (val < mn[k] || val > mx[k]) val = fwd[k];
        out[k] = val;
      }
    }
  });
}

// ---------------------------------------------------------------- level set
void CpuSolver::reinitialize(int iters) {
  const int NX = nx, NY = ny; const double hh = h;
  phi0 = phi;
  double* ph = phi.data(); double* p0 = phi0.data(); double* tmp = phiN.data();
  std::fill(gxp.begin(), gxp.end(), 0.0); std::fill(gxm.begin(), gxm.end(), 0.0);
  std::fill(gyp.begin(), gyp.end(), 0.0); std::fill(gym.begin(), gym.end(), 0.0);
  double *GXP = gxp.data(), *GXM = gxm.data(), *GYP = gyp.data(), *GYM = gym.data();
  pfor(NY, nc, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) for (int i = 0; i < NX - 1; i++) {
      int c = i + j * NX; double a = p0[c], b = p0[c + 1];
      if (a * b >= 0) continue;
      double dl = i > 0 ? p0[c - 1] - 2 * a + b : a - 2 * b + (i + 2 < NX ? p0[c + 2] : b);
      double dr = i + 2 < NX ? a - 2 * b + p0[c + 2] : dl;
      double sx = crossing(a, b, mm(dl, dr));
      GXP[c] = sx * hh; GXM[c + 1] = (1 - sx) * hh;
    }
  });
  pfor(NY - 1, nc, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) for (int i = 0; i < NX; i++) {
      int c = i + j * NX; double a = p0[c], b = p0[c + NX];
      if (a * b >= 0) continue;
      double dl = j > 0 ? p0[c - NX] - 2 * a + b : a - 2 * b + (j + 2 < NY ? p0[c + 2 * NX] : b);
      double dr = j + 2 < NY ? a - 2 * b + p0[c + 2 * NX] : dl;
      double sy = crossing(a, b, mm(dl, dr));
      GYP[c] = sy * hh; GYM[c + NX] = (1 - sy) * hh;
    }
  });
  const double ih = 1 / hh, ih2 = ih * ih;
  double* DXX = dxx.data(); double* DYY = dyy.data();
  for (int it = 0; it < iters; it++) {
    pfor(NY, nc, [&](int j0, int j1) {
      for (int j = j0; j < j1; j++) for (int i = 0; i < NX; i++) {
        int c = i + j * NX; double pp = ph[c];
        DXX[c] = ((i < NX - 1 ? ph[c + 1] : pp) - 2 * pp + (i > 0 ? ph[c - 1] : pp)) * ih2;
        DYY[c] = ((j < NY - 1 ? ph[c + NX] : pp) - 2 * pp + (j > 0 ? ph[c - NX] : pp)) * ih2;
      }
    });
    pfor(NY, nc * 4, [&](int j0, int j1) {
      for (int j = j0; j < j1; j++) for (int i = 0; i < NX; i++) {
        int c = i + j * NX; double pp = ph[c], pz = p0[c];
        if (pz == 0) { tmp[c] = 0; continue; }
        double dmin = hh, a, b, cc, d;
        double xl = i > 0 ? DXX[c - 1] : DXX[c], xr = i < NX - 1 ? DXX[c + 1] : DXX[c];
        double yb = j > 0 ? DYY[c - NX] : DYY[c], yt = j < NY - 1 ? DYY[c + NX] : DYY[c];
        double mxl = mm(DXX[c], xl), mxr = mm(DXX[c], xr), myb = mm(DYY[c], yb), myt = mm(DYY[c], yt);
        if (GXM[c] > 0) { double g = GXM[c]; a = pp / g + 0.5 * g * mxl; if (g < dmin) dmin = g; }
        else a = i > 0 ? (pp - ph[c - 1]) * ih + 0.5 * hh * mxl : 0;
        if (GXP[c] > 0) { double g = GXP[c]; b = -pp / g - 0.5 * g * mxr; if (g < dmin) dmin = g; }
        else b = i < NX - 1 ? (ph[c + 1] - pp) * ih - 0.5 * hh * mxr : 0;
        if (GYM[c] > 0) { double g = GYM[c]; cc = pp / g + 0.5 * g * myb; if (g < dmin) dmin = g; }
        else cc = j > 0 ? (pp - ph[c - NX]) * ih + 0.5 * hh * myb : 0;
        if (GYP[c] > 0) { double g = GYP[c]; d = -pp / g - 0.5 * g * myt; if (g < dmin) dmin = g; }
        else d = j < NY - 1 ? (ph[c + NX] - pp) * ih - 0.5 * hh * myt : 0;
        if (pz > 0) {
          double ap = a > 0 ? a : 0, bm = b < 0 ? b : 0, cp = cc > 0 ? cc : 0, dm = d < 0 ? d : 0;
          double G = std::sqrt(std::max(ap * ap, bm * bm) + std::max(cp * cp, dm * dm)) - 1;
          tmp[c] = pp - 0.45 * dmin * G;
        } else {
          double am = a < 0 ? a : 0, bp = b > 0 ? b : 0, cm = cc < 0 ? cc : 0, dp = d > 0 ? d : 0;
          double G = std::sqrt(std::max(am * am, bp * bp) + std::max(cm * cm, dp * dp)) - 1;
          tmp[c] = pp + 0.45 * dmin * G;
        }
      }
    });
    std::swap(phi, phiN);
    ph = phi.data(); tmp = phiN.data();
  }
}

void CpuSolver::liquidVolume(double& A, double& L) {
  const double* ph = phi.data();
  A = psum(nc, nc, [&](int b, int e) { double s = 0; for (int c = b; c < e; c++) s += heav(ph[c]); return s; }) * h * h;
  L = psum(nc, nc, [&](int b, int e) { double s = 0; for (int c = b; c < e; c++) s += delta(ph[c]); return s; }) * h * h;
}
double CpuSolver::liquidArea() { double A, L; liquidVolume(A, L); return A; }

void CpuSolver::correctVolume() {
  double A, L; liquidVolume(A, L);
  stats.volDrift = volTarget > 0 ? (A - volTarget) / volTarget : 0;
  if (L <= 0 || volTarget <= 0) return;
  const double sh = (A - volTarget) / L;
  double* ph = phi.data();
  pfor(nc, nc, [&](int b, int e) { for (int c = b; c < e; c++) ph[c] += sh; });
}

void CpuSolver::computeCurvature() {
  const int NX = nx, NY = ny; const double hh = h;
  const double i2h = 0.5 / hh, ih2 = 1 / (hh * hh), i4h2 = 0.25 / (hh * hh), kmax = 1 / hh;
  const double* ph = phi.data(); double* K = kappa.data();
  pfor(NY, nc * 2, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) {
      int jm = j > 0 ? j - 1 : 0, jp = j < NY - 1 ? j + 1 : NY - 1;
      for (int i = 0; i < NX; i++) {
        int c = i + j * NX; double pp = ph[c];
        if (std::fabs(pp) > 3 * hh) { K[c] = 0; continue; }
        int im = i > 0 ? i - 1 : 0, ip = i < NX - 1 ? i + 1 : NX - 1;
        double pl = ph[im + j * NX], pr = ph[ip + j * NX], pb = ph[i + jm * NX], pt = ph[i + jp * NX];
        double px = (pr - pl) * i2h, py = (pt - pb) * i2h;
        double pxx = (pr - 2 * pp + pl) * ih2, pyy = (pt - 2 * pp + pb) * ih2;
        double pxy = (ph[ip + jp * NX] - ph[ip + jm * NX] - ph[im + jp * NX] + ph[im + jm * NX]) * i4h2;
        double g2 = px * px + py * py, k = 0;
        if (g2 > 1e-10) k = (pxx * py * py - 2 * px * py * pxy + pyy * px * px) / (g2 * std::sqrt(g2));
        double den = 1 - pp * k; if (den < 0.25) den = 0.25;
        k = k / den;
        if (k > kmax) k = kmax; else if (k < -kmax) k = -kmax;
        K[c] = k;
      }
    }
  });
}

// ---------------------------------------------------------------- forces
void CpuSolver::applyBodyForces(double dt) {
  const int NX = nx, NY = ny;
  const double dux = gx * dt, dvy = gy * dt;
  double* U = u.data(); double* V = v.data();
  pfor(NY, nc, [&](int j0, int j1) { for (int j = j0; j < j1; j++) for (int i = 1; i < NX; i++) U[i + j * (NX + 1)] += dux; });
  pfor(NY, nc, [&](int j0, int j1) { for (int j = j0 + 1; j < j1 + 1; j++) for (int i = 0; i < NX; i++) V[i + j * NX] += dvy; });
  const Mouse m = mouse;
  if (m.active) {
    const double hh = h, rr = m.r, r2 = rr * rr, rate = std::min(1.0, dt * 60);
    int i0 = std::max(0, (int)std::floor((m.x - rr) / hh) - 1), i1 = std::min(NX, (int)std::ceil((m.x + rr) / hh) + 1);
    int j0 = std::max(0, (int)std::floor((m.y - rr) / hh) - 1), j1 = std::min(NY, (int)std::ceil((m.y + rr) / hh) + 1);
    for (int j = j0; j < std::min(j1, NY); j++) for (int i = std::max(i0, 1); i < std::min(i1, NX); i++) {
      double dx = i * hh - m.x, dy = (j + 0.5) * hh - m.y, d2 = dx * dx + dy * dy;
      if (d2 < r2) { double w = 1 - d2 / r2; int k = i + j * (NX + 1); U[k] += rate * w * w * (m.vx - U[k]); }
    }
    for (int j = std::max(j0, 1); j <= std::min(j1, NY); j++) for (int i = i0; i < std::min(i1, NX); i++) {
      double dx = (i + 0.5) * hh - m.x, dy = j * hh - m.y, d2 = dx * dx + dy * dy;
      if (d2 < r2) { double w = 1 - d2 / r2; int k = i + j * NX; V[k] += rate * w * w * (m.vy - V[k]); }
    }
  }
}

void CpuSolver::applyViscosity(double dt) {
  const int NX = nx, NY = ny, nu1 = nx + 1; const double ih = invh, e = epsH();
  double* U = u.data(); double* V = v.data(); const double* ph = phi.data();
  const double mL = muL, mG = muG, rL = rhoL, rG = rhoG;
  double* MU = muC.data(); double* TXX = tauXX.data(); double* TYY = tauYY.data(); double* TXY = tauXY.data();
  double* UN = uN.data(); double* VN = vN.data();
  pfor(nc, nc, [&](int b, int en) { for (int c = b; c < en; c++) MU[c] = mG + (mL - mG) * heavL(ph[c], e); });
  pfor(NY, nc, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) for (int i = 0; i < NX; i++) {
      int c = i + j * NX;
      TXX[c] = 2 * MU[c] * (U[i + 1 + j * nu1] - U[i + j * nu1]) * ih;
      TYY[c] = 2 * MU[c] * (V[i + (j + 1) * NX] - V[i + j * NX]) * ih;
    }
  });
  pfor(NY + 1, nc * 2, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) for (int i = 0; i <= NX; i++) {
      int n = i + j * nu1;
      if (j == NY) { TXY[n] = 0; continue; } // open top: stress-free
      int im = std::max(i - 1, 0), ip = std::min(i, NX - 1), jm = std::max(j - 1, 0), jp = std::min(j, NY - 1);
      double phN = 0.25 * (ph[im + jm * NX] + ph[ip + jm * NX] + ph[im + jp * NX] + ph[ip + jp * NX]);
      double mu = mG + (mL - mG) * heavL(phN, e);
      double dudy = j == 0 ? 2 * U[i] * ih : (U[i + j * nu1] - U[i + (j - 1) * nu1]) * ih;
      double dvdx;
      if (i == 0) dvdx = 2 * V[j * NX] * ih;
      else if (i == NX) dvdx = -2 * V[NX - 1 + j * NX] * ih;
      else dvdx = (V[i + j * NX] - V[i - 1 + j * NX]) * ih;
      TXY[n] = mu * (dudy + dvdx);
    }
  });
  pfor(NY, nc * 2, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) for (int i = 1; i < NX; i++) {
      int k = i + j * nu1, c = i + j * NX;
      double f = (TXX[c] - TXX[c - 1]) * ih + (TXY[i + (j + 1) * nu1] - TXY[i + j * nu1]) * ih;
      double rho = rG + (rL - rG) * heavL(0.5 * (ph[c] + ph[c - 1]), e);
      UN[k] = U[k] + dt * f / rho;
    }
  });
  pfor(NY - 1, nc * 2, [&](int j0, int j1) {
    for (int j = j0 + 1; j < j1 + 1; j++) for (int i = 0; i < NX; i++) {
      int k = i + j * NX, c = k;
      double f = (TXY[i + 1 + j * nu1] - TXY[i + j * nu1]) * ih + (TYY[c] - TYY[c - NX]) * ih;
      double rho = rG + (rL - rG) * heavL(0.5 * (ph[c] + ph[c - NX]), e);
      VN[k] = V[k] + dt * f / rho;
    }
  });
  pfor(NY, nc, [&](int j0, int j1) { for (int j = j0; j < j1; j++) for (int i = 1; i < NX; i++) { int k = i + j * nu1; U[k] = UN[k]; } });
  pfor(NY - 1, nc, [&](int j0, int j1) { for (int j = j0 + 1; j < j1 + 1; j++) for (int i = 0; i < NX; i++) { int k = i + j * NX; V[k] = VN[k]; } });
}

void CpuSolver::enforceWalls() {
  for (int j = 0; j < ny; j++) { u[j * (nx + 1)] = 0; u[nx + j * (nx + 1)] = 0; }
  for (int i = 0; i < nx; i++) v[i] = 0;
}

// ---------------------------------------------------------------- projection
void CpuSolver::buildPressureSystem(double dt) {
  const int NX = nx, NY = ny, nu1 = nx + 1;
  const double* ph = phi.data(); const double* K = kappa.data();
  const double sig = surfaceTension ? sigma : 0, rL = rhoL, rG = rhoG;
  double *bU = betaU.data(), *bV = betaV.data(), *CU = cU.data(), *CV = cV.data(), *bT = betaTop.data();
  auto face = [=](double pL, double pR, double kL, double kR, double& c) {
    bool lL = pL < 0, lR = pR < 0;
    if (lL == lR) { c = 0; return lL ? 1 / rL : 1 / rG; }
    double th = pL / (pL - pR); if (th < 0) th = 0; else if (th > 1) th = 1;
    double rhoE = th * (lL ? rL : rG) + (1 - th) * (lR ? rL : rG);
    double J = sig * ((1 - th) * kL + th * kR);
    c = lL ? J : -J;
    return 1 / rhoE;
  };
  pfor(NY, nc, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) {
      bU[j * nu1] = 0; CU[j * nu1] = 0; bU[NX + j * nu1] = 0; CU[NX + j * nu1] = 0;
      for (int i = 1; i < NX; i++) { int L = i - 1 + j * NX, R = L + 1, k = i + j * nu1; bU[k] = face(ph[L], ph[R], K[L], K[R], CU[k]); }
    }
  });
  for (int i = 0; i < NX; i++) {
    bV[i] = 0; CV[i] = 0; bV[i + NY * NX] = 0; CV[i + NY * NX] = 0;
    bT[i] = ph[i + (NY - 1) * NX] < 0 ? 1 / rL : 1 / rG;
  }
  pfor(NY - 1, nc, [&](int j0, int j1) {
    for (int j = j0 + 1; j < j1 + 1; j++) for (int i = 0; i < NX; i++) {
      int B = i + (j - 1) * NX, T = B + NX, k = i + j * NX; bV[k] = face(ph[B], ph[T], K[B], K[T], CV[k]);
    }
  });
  const double sc = h / dt;
  const double* U = u.data(); const double* V = v.data();
  double *AD = Ad.data(), *AX = Ax.data(), *AY = Ay.data(), *RHS = rhs.data();
  pfor(NY, nc, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) for (int i = 0; i < NX; i++) {
      int c = i + j * NX, kl = i + j * nu1, kr = kl + 1, kb = c, kt = c + NX;
      double bt = j == NY - 1 ? bT[i] : bV[kt];
      AD[c] = bU[kl] + bU[kr] + bV[kb] + bt;
      AX[c] = i < NX - 1 ? -bU[kr] : 0;
      AY[c] = j < NY - 1 ? -bV[kt] : 0;
      double div = U[kr] - U[kl] + V[kt] - V[kb];
      RHS[c] = -sc * div + bU[kr] * CU[kr] - bU[kl] * CU[kl] + (j < NY - 1 ? bV[kt] * CV[kt] : 0) - bV[kb] * CV[kb];
    }
  });
}

void CpuSolver::applyA(const double* x, double* out) {
  // Ax is 0 on the last column and Ay on the last row, so couplings that wrap
  // to the next/previous row vanish: only the first and last rows need guards.
  const int NX = nx, n = nc; const double *AD = Ad.data(), *AX = Ax.data(), *AY = Ay.data();
  pfor(ny, nc, [&](int j0, int j1) {
    const int c0 = j0 * NX, c1 = j1 * NX, a = std::max(c0, NX), e = std::min(c1, n - NX);
    for (int c = c0; c < std::min(c1, a); c++) {
      double t = AD[c] * x[c];
      if (c + NX < n) t += AY[c] * x[c + NX];
      if (c > 0) t += AX[c - 1] * x[c - 1];
      if (c + 1 < n) t += AX[c] * x[c + 1];
      out[c] = t;
    }
    if (e > a) simd::stencil(AD, AX, AY, x, out, a, e, NX);
    for (int c = std::max(std::max(c0, e), a); c < c1; c++) {
      double t = AD[c] * x[c] + AX[c - 1] * x[c - 1];
      if (c >= NX) t += AY[c - NX] * x[c - NX];
      if (c + 1 < n) t += AX[c] * x[c + 1];
      if (c + NX < n) t += AY[c] * x[c + NX];
      out[c] = t;
    }
  });
}

void CpuSolver::buildMIC() {
  const double tau = 0.97, sg = 0.25;
  for (int c = 0; c < nc; c++) {
    double e = Ad[c];
    if (c > 0) { double pp = pc[c - 1], a = Ax[c - 1] * pp; e -= a * a + tau * Ax[c - 1] * Ay[c - 1] * pp * pp; }
    if (c >= nx) { double pp = pc[c - nx], a = Ay[c - nx] * pp; e -= a * a + tau * Ay[c - nx] * Ax[c - nx] * pp * pp; }
    if (e < sg * Ad[c]) e = Ad[c];
    pc[c] = 1 / std::sqrt(e);
  }
}
void CpuSolver::applyMIC(const double* rr, double* zz) {
  const int n = nc; double* Q = q.data();
  Q[0] = rr[0] * pc[0];
  for (int c = 1; c < nx; c++) Q[c] = (rr[c] - Ax[c - 1] * pc[c - 1] * Q[c - 1]) * pc[c];
  for (int c = nx; c < n; c++) Q[c] = (rr[c] - Ax[c - 1] * pc[c - 1] * Q[c - 1] - Ay[c - nx] * pc[c - nx] * Q[c - nx]) * pc[c];
  zz[n - 1] = Q[n - 1] * pc[n - 1];
  for (int c = n - 2; c >= n - nx; c--) zz[c] = (Q[c] - Ax[c] * pc[c] * zz[c + 1]) * pc[c];
  for (int c = n - nx - 1; c >= 0; c--) zz[c] = (Q[c] - pc[c] * (Ax[c] * zz[c + 1] + Ay[c] * zz[c + nx])) * pc[c];
}

void CpuSolver::solvePressure() {
  const int n = nc;
  double *P = p.data(), *R = r.data(), *Z = z.data(), *S = s.data(), *Q = q.data(); const double* B = rhs.data();
  double bn = pmax(n, n, [&](int b, int e) { double m = 0; for (int c = b; c < e; c++) m = std::max(m, std::fabs(B[c])); return m; });
  const double tol = std::max(pcgTol * h / lastDt, 1e-14);
  applyA(P, Q);
  double rn = pmax(n, n, [&](int b, int e) { return simd::subMax(B, Q, R, b, e); });
  if (rn <= tol) { stats.pcgIters = 0; stats.pcgRes = rn / (bn > 0 ? bn : 1); return; }
  const bool useMG = precond == PRECOND_MG;
  if (useMG) mg.build(Ad.data(), Ax.data(), Ay.data()); else buildMIC();
  auto prec = [&]() { if (useMG) mg.apply(R, Z); else applyMIC(R, Z); };
  prec();
  double sigmaV = psum(n, n, [&](int b, int e) { double sm = 0; for (int c = b; c < e; c++) { S[c] = Z[c]; sm += Z[c] * R[c]; } return sm; });
  const int maxIt = 400; int it;
  for (it = 1; it <= maxIt; it++) {
    applyA(S, Q);
    double sq = psum(n, n, [&](int b, int e) { return simd::dot(S, Q, b, e); });
    const double alpha = sigmaV / sq;
    rn = pmax(n, n, [&](int b, int e) { return simd::updatePR(P, R, S, Q, alpha, b, e); });
    if (rn <= tol) break;
    prec();
    double sn = psum(n, n, [&](int b, int e) { return simd::dot(Z, R, b, e); });
    const double beta = sn / sigmaV; sigmaV = sn;
    pfor(n, n, [&](int b, int e) { simd::updateS(S, Z, beta, b, e); });
  }
  stats.pcgIters = std::min(it, maxIt);
  stats.pcgRes = rn / (bn > 0 ? bn : 1);
}

void CpuSolver::project(double dt) {
  lastDt = dt;
  buildPressureSystem(dt);
  double t0 = nowMs();
  solvePressure();
  stats.msPressure = nowMs() - t0;
  const int NX = nx, NY = ny, nu1 = nx + 1; const double k0 = dt / h;
  const double *P = p.data(), *bU = betaU.data(), *bV = betaV.data(), *CU = cU.data(), *CV = cV.data();
  double* U = u.data(); double* V = v.data();
  pfor(NY, nc, [&](int j0, int j1) {
    for (int j = j0; j < j1; j++) for (int i = 1; i < NX; i++) { int k = i + j * nu1, c = i + j * NX; U[k] -= k0 * bU[k] * (P[c] - P[c - 1] + CU[k]); }
  });
  pfor(NY - 1, nc, [&](int j0, int j1) {
    for (int j = j0 + 1; j < j1 + 1; j++) for (int i = 0; i < NX; i++) { int k = i + j * NX; V[k] -= k0 * bV[k] * (P[k] - P[k - NX] + CV[k]); }
  });
  for (int i = 0; i < NX; i++) V[i + NY * NX] -= k0 * betaTop[i] * (0 - P[i + (NY - 1) * NX]);
  enforceWalls();
}

// ---------------------------------------------------------------- velocity extension
void CpuSolver::extendLiquidVelocity(int layers) {
  const int NX = nx, NY = ny, nu1 = nx + 1; const double* ph = phi.data();
  uE = u0; vE = v0;
  uint8_t *KU = kU.data(), *KV = kV.data(), *KU2 = kU2.data(), *KV2 = kV2.data();
  for (int j = 0; j < NY; j++) for (int i = 0; i <= NX; i++) {
    bool l = i > 0 ? ph[i - 1 + j * NX] < 0 : false, rr = i < NX ? ph[i + j * NX] < 0 : false;
    KU[i + j * nu1] = (l || rr) ? 1 : 0;
  }
  for (int j = 0; j <= NY; j++) for (int i = 0; i < NX; i++) {
    bool b = j > 0 ? ph[i + (j - 1) * NX] < 0 : false, tt = j < NY ? ph[i + j * NX] < 0 : false;
    KV[i + j * NX] = (b || tt) ? 1 : 0;
  }
  double* UE = uE.data(); double* VE = vE.data();
  for (int it = 0; it < layers; it++) {
    std::memcpy(KU2, KU, nu); std::memcpy(KV2, KV, nv);
    pfor(NY, nc, [&](int j0, int j1) {
      for (int j = j0; j < j1; j++) for (int i = 1; i < NX; i++) {
        int k = i + j * nu1; if (KU[k]) continue;
        double sm = 0; int n = 0;
        if (KU[k - 1]) { sm += UE[k - 1]; n++; } if (KU[k + 1]) { sm += UE[k + 1]; n++; }
        if (j > 0 && KU[k - nu1]) { sm += UE[k - nu1]; n++; } if (j < NY - 1 && KU[k + nu1]) { sm += UE[k + nu1]; n++; }
        if (n) { UE[k] = sm / n; KU2[k] = 1; }
      }
    });
    pfor(NY, nc, [&](int j0, int j1) {
      for (int j = j0 + 1; j < j1 + 1; j++) for (int i = 0; i < NX; i++) {
        int k = i + j * NX; if (KV[k]) continue;
        double sm = 0; int n = 0;
        if (i > 0 && KV[k - 1]) { sm += VE[k - 1]; n++; } if (i < NX - 1 && KV[k + 1]) { sm += VE[k + 1]; n++; }
        if (KV[k - NX]) { sm += VE[k - NX]; n++; } if (j < NY && KV[k + NX]) { sm += VE[k + NX]; n++; }
        if (n) { VE[k] = sm / n; KV2[k] = 1; }
      }
    });
    std::swap(KU, KU2); std::swap(KV, KV2);
  }
}

void CpuSolver::capAirVelocity() {
  const int NX = nx, NY = ny, nu1 = nx + 1; const double* ph = phi.data();
  double* U = u.data(); double* V = v.data();
  const double cap = std::max(airCapFactor * maxVelocityLiquid(), 1.0);
  int n = 0;
  for (int j = 0; j < NY; j++) for (int i = 1; i < NX; i++) {
    int k = i + j * nu1;
    if ((U[k] > cap || U[k] < -cap) && ph[i - 1 + j * NX] > 0 && ph[i + j * NX] > 0) { U[k] = U[k] > 0 ? cap : -cap; n++; }
  }
  for (int j = 1; j <= NY; j++) for (int i = 0; i < NX; i++) {
    int k = i + j * NX;
    if ((V[k] > cap || V[k] < -cap) && ph[k - NX] > 0 && (j == NY || ph[k] > 0)) { V[k] = V[k] > 0 ? cap : -cap; n++; }
  }
  stats.airCapped = n;
}

// ---------------------------------------------------------------- time step
double CpuSolver::maxVelocityAll() {
  const double* U = u.data(); const double* V = v.data();
  double a = pmax(nu, nu, [&](int b, int e) { double m = 0; for (int k = b; k < e; k++) m = std::max(m, std::fabs(U[k])); return m; });
  double c = pmax(nv, nv, [&](int b, int e) { double m = 0; for (int k = b; k < e; k++) m = std::max(m, std::fabs(V[k])); return m; });
  return std::max(a, c);
}
double CpuSolver::maxVelocityLiquid() {
  const int NX = nx; const double* U = u.data(); const double* V = v.data(); const double* ph = phi.data();
  return pmax(ny, nc, [&](int j0, int j1) {
    double m = 0;
    for (int j = j0; j < j1; j++) for (int i = 0; i < NX; i++) {
      int c = i + j * NX;
      if (ph[c] > 0) continue;
      double a = std::max(std::max(std::fabs(U[i + j * (NX + 1)]), std::fabs(U[i + 1 + j * (NX + 1)])), std::max(std::fabs(V[c]), std::fabs(V[c + NX])));
      m = std::max(m, a);
    }
    return m;
  });
}
double CpuSolver::stableDt() {
  const double um = maxVelocityLiquid();
  stats.umax = um;
  double dt = 1.0 / 120;
  if (um > 1e-9) dt = std::min(dt, cfl * h / um);
  const double ua = maxVelocityAll();
  if (ua > 1e-9) dt = std::min(dt, 3 * h / ua);
  const double gm = std::sqrt(gx * gx + gy * gy);
  if (gm > 0) dt = std::min(dt, std::sqrt(h / gm));
  if (surfaceTension && sigma > 0) dt = std::min(dt, 0.8 * std::sqrt(0.5 * (rhoL + rhoG) * h * h * h / (2 * PI * sigma)));
  const double nuMax = std::max(muL / rhoL, muG / rhoG);
  dt = std::min(dt, 0.15 * h * h / nuMax);
  return dt;
}

void CpuSolver::step(double dt) {
  const double tStart = nowMs();
  u0 = u; v0 = v;
  double flux = 0;
  for (int i = 0; i < nx; i++) { double vt = v[i + ny * nx]; if (vt > 0) flux += vt * heav(phi[i + (ny - 1) * nx]); }
  volTarget -= flux * h * dt;

  double tk = nowMs();
  auto lap = [&](int k) { double n2 = nowMs(); prof[k] += n2 - tk; tk = n2; };
  extendLiquidVelocity(4); lap(0);
  au = uE.data(); av = vE.data();
  advect(phi.data(), 0, phiN.data(), dt); std::swap(phi, phiN);
  advect(uE.data(), 1, u.data(), dt);
  advect(vE.data(), 2, v.data(), dt);
  au = u0.data(); av = v0.data();
  enforceWalls(); lap(1);
  reinitialize(reinitIters);
  correctVolume(); lap(2);
  computeCurvature();
  if (muL > 0) applyViscosity(dt);
  applyBodyForces(dt);
  enforceWalls(); lap(3);
  project(dt); lap(4);
  if (airCapFactor > 0) capAirVelocity(); lap(5);
  t += dt;
  stats.dt = dt;
  stats.steps++;
  stats.msTotal = nowMs() - tStart;
}

void CpuSolver::download(HostFields& f) {
  f.nx = nx; f.ny = ny; f.phi = phi; f.u = u; f.v = v; f.p = p;
}

} // namespace tp
