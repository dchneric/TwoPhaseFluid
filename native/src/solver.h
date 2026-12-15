// Abstract two-phase solver interface, implemented on the CPU (cpu_solver.cpp)
// and on the GPU with OpenGL compute shaders (gpu_solver.cpp).
#pragma once
#include "common.h"

namespace tp {

enum Precond { PRECOND_MG = 0, PRECOND_MIC = 1 };

class Solver {
 public:
  int nx, ny, nc, nu, nv;
  double W, h, H, invh;
  int liquid;
  double rhoL, muL, sigma, rhoG = RHO_AIR, muG = MU_AIR;
  double g = 9.81, gx = 0, gy = -9.81, cfl = 0.8;
  int reinitIters = 3;
  bool surfaceTension = true;
  double pcgTol = 1e-6;     // m/s of residual net outflow per cell
  double airCapFactor = 4;  // air-face speed cap, multiple of the liquid speed
  int precond = PRECOND_MG;
  double t = 0, volTarget = 0;
  Mouse mouse;
  Stats stats;

  Solver(int nx_, int ny_, double W_, int liq) : nx(nx_), ny(ny_), W(W_), liquid(liq) {
    h = W / nx; H = h * ny; invh = 1 / h;
    nc = nx * ny; nu = (nx + 1) * ny; nv = nx * (ny + 1);
    const Liquid& L = LIQUIDS[(liq >= 0 && liq < NUM_LIQUIDS) ? liq : 0];
    rhoL = L.rhoL; muL = L.muL; sigma = L.sigma;
  }
  virtual ~Solver() {}
  virtual const char* name() const = 0;
  // Set phi, u, v (p = 0); re-initialise phi with `reinitSteps` iterations;
  // set the liquid volume target and the curvature.
  virtual void load(const std::vector<double>& phi, const std::vector<double>& u,
                    const std::vector<double>& v, int reinitSteps = 40) = 0;
  virtual double stableDt() = 0;
  virtual void step(double dt) = 0;
  virtual void download(HostFields& f) = 0; // phi, u, v, p
  virtual double liquidArea() = 0;          // smoothed liquid area (m^2 per m depth)
  virtual double maxVelocityAll() = 0;

  double epsH() const { return 1.5 * h; }
};

} // namespace tp
