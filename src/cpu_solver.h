// CPU implementation: double precision, OpenMP threads, AVX2 auto-vectorised.
#pragma once
#include "solver.h"
#include "multigrid.h"

namespace tp {

class CpuSolver : public Solver {
 public:
  CpuSolver(int nx, int ny, double W, int liquid);
  const char* name() const override { return precond == PRECOND_MG ? "CPU multigrid-PCG" : "CPU MIC(0)-PCG"; }
  void load(const std::vector<double>& phi, const std::vector<double>& u, const std::vector<double>& v, int reinitSteps) override;
  double stableDt() override;
  void step(double dt) override;
  void download(HostFields& f) override;
  double liquidArea() override;
  double maxVelocityAll() override;

  // fields (public for tests)
  std::vector<double> phi, phiN, phi0, u, v, u0, v0, uN, vN, uE, vE;
  std::vector<double> p, kappa, betaU, betaV, cU, cV, betaTop;
  std::vector<double> Ad, Ax, Ay, pc, rhs, r, z, s, q;
  std::vector<double> tauXX, tauYY, tauXY, muC;
  std::vector<double> sFwd, sMn, sMx, gxp, gxm, gyp, gym, dxx, dyy;
  std::vector<uint8_t> kU, kV, kU2, kV2;
  const double* au = nullptr; const double* av = nullptr; // velocity used for tracing
  MultigridCPU<float> mg;
  double lastDt = 1e-3;
  double prof[8] = { 0 }; // ms: extend, advect, reinit+volume, curvature+viscosity+forces, projection, air cap

  void advect(const double* f, int kind, double* out, double dt);
  void reinitialize(int iters);
  void liquidVolume(double& A, double& L);
  void correctVolume();
  void computeCurvature();
  void applyBodyForces(double dt);
  void applyViscosity(double dt);
  void enforceWalls();
  void buildPressureSystem(double dt);
  void applyA(const double* x, double* out);
  void buildMIC();
  void applyMIC(const double* r, double* z);
  void solvePressure();
  void project(double dt);
  void extendLiquidVelocity(int layers);
  void capAirVelocity();
  double maxVelocityLiquid();

 private:
  double heav(double ph) const { return heavL(ph, epsH()); }
  double delta(double ph) const {
    double e = epsH();
    if (ph <= -e || ph >= e) return 0;
    return 0.5 / e * (1 + std::cos(PI * ph / e));
  }
};

} // namespace tp
