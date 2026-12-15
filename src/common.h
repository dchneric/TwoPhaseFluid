// Shared definitions for the native two-phase Navier–Stokes tank.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace tp {

constexpr double PI = 3.14159265358979323846;

struct Liquid { const char* key; const char* name; double rhoL, muL, sigma; };
static const Liquid LIQUIDS[] = {
  { "water",    "Water (20 \xC2\xB0""C)",    998.2, 1.002e-3, 0.0728 },
  { "oil",      "Light oil",                 870.0, 0.030,    0.032  },
  { "glycerol", "Glycerol (20 \xC2\xB0""C)", 1261,  1.41,     0.0634 },
};
constexpr int NUM_LIQUIDS = 3;

// Second liquid (immiscible with water) for three-phase runs: water + it + air.
// sigOA: surface tension against air, sigWO: interfacial tension against water.
struct Liquid2 { const char* key; const char* name; double rho, mu, sigOA, sigWO; };
static const Liquid2 LIQUIDS2[] = {
  { "mineral",  "Light mineral oil (floats, forms lenses)", 850.0, 0.030,  0.030,  0.050 },
  { "silicone", "Silicone oil 100 cSt (floats, spreads)",   965.0, 0.0965, 0.0209, 0.040 },
  { "fluoro",   "Fluorinated oil (sinks)",                  1917.0, 0.0051, 0.0177, 0.055 },
};
constexpr int NUM_LIQUIDS2 = 3;
constexpr double RHO_AIR = 1.204, MU_AIR = 1.81e-5;

struct Mouse { bool active = false; double x = 0, y = 0, vx = 0, vy = 0, r = 0.035; };

struct Stats {
  double dt = 0, pcgRes = 0, volDrift = 0, umax = 0;
  int pcgIters = 0, airCapped = 0;
  long long steps = 0;
  double msTotal = 0, msPressure = 0; // timing of the last step
};

// Host copy of the solver state (double precision, JS layout).
struct HostFields {
  int nx = 0, ny = 0, nz = 1;
  std::vector<double> phi, u, v, p, w; // w only in 3D
};

// ------------------------------------------------------------------ threads
// Static block partition over [0, n): f(begin, end). Deterministic for a fixed
// thread count, so reductions give identical results run to run.
inline int numThreads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}
template <class F> inline void pfor(int n, int work, F&& f) {
#ifdef _OPENMP
  if (work >= 6000 && n > 1 && omp_get_max_threads() > 1) {
#pragma omp parallel
    {
      int nt = omp_get_num_threads(), t = omp_get_thread_num();
      int b = (int)((long long)n * t / nt), e = (int)((long long)n * (t + 1) / nt);
      if (b < e) f(b, e);
    }
    return;
  }
#endif
  f(0, n);
}
// reductions: f(begin, end) returns the partial result
template <class F> inline double pmax(int n, int work, F&& f) {
#ifdef _OPENMP
  if (work >= 6000 && n > 1 && omp_get_max_threads() > 1) {
    double part[256]; int used = 1;
#pragma omp parallel
    {
      int nt = omp_get_num_threads(), t = omp_get_thread_num();
      int b = (int)((long long)n * t / nt), e = (int)((long long)n * (t + 1) / nt);
      part[t] = b < e ? f(b, e) : -1e300;
      if (t == 0) used = nt;
    }
    double m = part[0];
    for (int i = 1; i < used; i++) m = std::max(m, part[i]);
    return m;
  }
#endif
  return f(0, n);
}
template <class F> inline double psum(int n, int work, F&& f) {
#ifdef _OPENMP
  if (work >= 6000 && n > 1 && omp_get_max_threads() > 1) {
    double part[256]; int used = 1;
#pragma omp parallel
    {
      int nt = omp_get_num_threads(), t = omp_get_thread_num();
      int b = (int)((long long)n * t / nt), e = (int)((long long)n * (t + 1) / nt);
      part[t] = b < e ? f(b, e) : 0.0;
      if (t == 0) used = nt;
    }
    double s = 0;
    for (int i = 0; i < used; i++) s += part[i];
    return s;
  }
#endif
  return f(0, n);
}

// ------------------------------------------------------------------ scenes
// SCENE_FINGERS and SCENE_PLUME need a second liquid (they are defined in makeScene3D only).
enum SceneId { SCENE_DAM, SCENE_DOUBLE, SCENE_DROP, SCENE_BUBBLES, SCENE_SLOSH, SCENE_POOL, SCENE_CORNER, SCENE_FINGERS, SCENE_PLUME, NUM_SCENES };
static const char* SCENE_NAMES[NUM_SCENES] = {
  "Dam break", "Double dam break", "Drop impact", "Rising air bubbles", "Resonant sloshing", "Still pool (stir it)", "Corner dam break (3D)",
  "Heavy layer on top (Rayleigh-Taylor)", "Rising oil blob" };
static const char* SCENE_KEYS[NUM_SCENES] = { "dam", "double", "drop", "bubbles", "slosh", "pool", "corner", "fingers", "plume" };
inline bool sceneNeedsLiquid2(int s) { return s == SCENE_FINGERS || s == SCENE_PLUME; }

inline double sdBox(double x, double y, double x0, double y0, double x1, double y1) {
  double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1), hx = 0.5 * (x1 - x0), hy = 0.5 * (y1 - y0);
  double dx = std::fabs(x - cx) - hx, dy = std::fabs(y - cy) - hy;
  double ox = std::max(dx, 0.0), oy = std::max(dy, 0.0);
  return std::sqrt(ox * ox + oy * oy) + std::min(std::max(dx, dy), 0.0);
}
inline double sdCircle(double x, double y, double cx, double cy, double r) {
  return std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy)) - r;
}

struct SceneInit {
  std::vector<double> phi, u, v; // initial fields (phi not yet reinitialised)
  double sloshAmp = 0, sloshRatio = 1;
};

// Initial level set and velocity of a scene on an nx x ny grid with spacing h.
inline SceneInit makeScene(int scene, int nx, int ny, double h) {
  SceneInit S;
  S.phi.assign((size_t)nx * ny, 0); S.u.assign((size_t)(nx + 1) * ny, 0); S.v.assign((size_t)nx * (ny + 1), 0);
  struct G { int kind; double a, b, c, d; };
  std::vector<G> liq; std::vector<G> bub;
  switch (scene) {
    case SCENE_DOUBLE: liq = { {0, -1, -1, 0.11, 0.24}, {0, 0.49, -1, 1.6, 0.24}, {0, -1, -1, 1.6, 0.02} }; break;
    case SCENE_DROP:   liq = { {0, -1, -1, 1.6, 0.10}, {1, 0.30, 0.24, 0.032, 0} }; break;
    case SCENE_BUBBLES:
      liq = { {0, -1, -1, 1.6, 0.31} };
      bub = { {1, 0.17, 0.07, 0.035, 0}, {1, 0.37, 0.05, 0.022, 0}, {1, 0.47, 0.13, 0.014, 0}, {1, 0.27, 0.17, 0.011, 0}, {1, 0.08, 0.20, 0.008, 0} };
      break;
    case SCENE_SLOSH: liq = { {0, -1, -1, 1.6, 0.12} }; S.sloshAmp = 0.012; S.sloshRatio = 1.0; break;
    case SCENE_POOL:  liq = { {0, -1, -1, 1.6, 0.16} }; break;
    default:          liq = { {0, -1, -1, 0.12, 0.24} }; break; // dam: a x 2a column, a = 12 cm
  }
  for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    double x = (i + 0.5) * h, y = (j + 0.5) * h, d = 1e9;
    for (auto& g : liq) d = std::min(d, g.kind == 0 ? sdBox(x, y, g.a, g.b, g.c, g.d) : sdCircle(x, y, g.a, g.b, g.c));
    for (auto& b : bub) d = std::max(d, -sdCircle(x, y, b.a, b.b, b.c));
    S.phi[i + (size_t)j * nx] = d;
  }
  if (scene == SCENE_DROP) // the drop starts moving downward at 1.5 m/s
    for (int j = 1; j < ny; j++) for (int i = 0; i < nx; i++)
      if (sdCircle((i + 0.5) * h, j * h, 0.30, 0.24, 0.032) < 2 * h) S.v[i + (size_t)j * nx] = -1.5;
  return S;
}

// ------------------------------------------------------------------ diagnostics on host fields
inline double heavL(double ph, double e) {
  if (ph < -e) return 1; if (ph > e) return 0;
  return 0.5 * (1 - ph / e - std::sin(PI * ph / e) / PI);
}
inline double hostKineticEnergy(const HostFields& F, double h, double rhoL) {
  int nx = F.nx, ny = F.ny; double e = 0;
  for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    int c = i + j * nx;
    double uc = 0.5 * (F.u[i + j * (nx + 1)] + F.u[i + 1 + j * (nx + 1)]), vc = 0.5 * (F.v[c] + F.v[c + nx]);
    e += heavL(F.phi[c], 1.5 * h) * (uc * uc + vc * vc);
  }
  return 0.5 * rhoL * e * h * h;
}
inline double hostMaxDivergence(const HostFields& F, double h) {
  int nx = F.nx, ny = F.ny; double m = 0;
  for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    double d = std::fabs(F.u[i + 1 + j * (nx + 1)] - F.u[i + j * (nx + 1)] + F.v[i + (j + 1) * nx] - F.v[i + j * nx]) / h;
    m = std::max(m, d);
  }
  return m;
}
inline double hostFrontPosition(const HostFields& F, double h, double W) {
  int nx = F.nx;
  for (int i = nx - 1; i >= 0; i--) if (F.phi[i] < 0) {
    if (i == nx - 1) return W;
    double a = F.phi[i], b = F.phi[i + 1];
    return (i + 0.5 + a / (a - b)) * h;
  }
  return 0;
}

} // namespace tp
