// Drives a solver: picks stable time steps, lands exactly on output times
// (for replay), applies tank motion (tilt + harmonic sloshing) as a
// fictitious body force, and produces frames for the renderer.
#pragma once
#include "solver.h"
#include <chrono>
#include <memory>
#include <functional>
#include <stdexcept>

namespace tp {

struct Frame {
  double t = 0; int nx = 0, ny = 0; double W = 0, H = 0;
  int nz = 1; double D = 0;               // 3D: depth cells / depth (m)
  int nls = 1, liquid2 = -1;              // level sets in phi3 (3: water, liquid 2, air)
  std::vector<float> phi, speed, vort, pres; // 2D fields (3D: mid-depth slice)
  std::vector<float> phi3;                   // 3D level set (nx*ny*nz)
  double tilt = 0, tankX = 0;
  bool record = false; int index = -1;
  // stats
  Stats st; double stepMs = 0, ke = 0, front = 0, divMax = 0, divMaxAll = -1, f1 = 0;
  double rhoL = 0, muL = 0, sigma = 0;
  size_t bytes() const { return (phi.size() + speed.size() + vort.size() + pres.size() + phi3.size()) * sizeof(float) + sizeof(Frame); }
};

inline double wallMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct RunOptions { int nx = 128, ny = 80, scene = SCENE_DAM, liquid = 0, nz = 1, liquid2 = -1; };

using SolverFactory = std::function<std::unique_ptr<Solver>(int nx, int ny, double W, int liquid)>;

class Runner {
 public:
  std::unique_ptr<Solver> sim;
  RunOptions opts;
  double frameDt = 1.0 / 30;
  double tilt = 0, sloshAmp = 0, sloshRatio = 1, sloshPhase = 0;
  double nextOut = 0; int frameIndex = 0;
  double wallSimStart = -1, lastPost = 0, stepMs = 0;
  bool pendingOut = true;
  double speedCap = 1; // never run faster than real time
  HostFields hf;

  void reset(const RunOptions& o, const SolverFactory& make) {
    opts = o;
    const double W = 0.6;
    sim = make(o.nx, o.ny, W, o.liquid);
    SceneInit si = makeScene(o.scene, o.nx, o.ny, sim->h);
    sim->load(si.phi, si.u, si.v, 40);
    tilt = 0; sloshAmp = si.sloshAmp; sloshRatio = si.sloshRatio; sloshPhase = 0;
    nextOut = 0; frameIndex = 0; wallSimStart = -1; lastPost = 0; stepMs = 0; pendingOut = true;
  }
  double naturalFrequency() const { // first sloshing mode, linear theory (rad/s)
    const Solver& S = *sim; double d = S.volTarget / S.W, L = S.W;
    return std::sqrt(PI * S.g / L * std::tanh(PI * d / L));
  }
  void updateGravity() {
    Solver& S = *sim; double w = naturalFrequency() * sloshRatio;
    double ax = sloshAmp * w * w * std::sin(sloshPhase);
    S.gx = -S.g * std::sin(tilt) + ax;
    S.gy = -S.g * std::cos(tilt);
  }
  // one step with the given dt cap (returns dt used)
  double stepOnce(double dtMax) {
    updateGravity();
    double dt = std::min(sim->stableDt(), dtMax);
    double ts = wallMs();
    sim->step(dt);
    stepMs = 0.9 * stepMs + 0.1 * (wallMs() - ts);
    sloshPhase += naturalFrequency() * sloshRatio * dt;
    return dt;
  }
  Frame makeFrame(bool record) {
    Solver& S = *sim;
    S.download(hf);
    Frame f = buildFrame(hf, S, S.t, S.stats, stepMs, tilt, sloshAmp * std::sin(sloshPhase), naturalFrequency() / (2 * PI));
    f.record = record; f.index = record ? frameIndex++ : -1;
    return f;
  }
  // Frame (render fields + statistics) from a host copy of the solver state.
  static Frame buildFrame(const HostFields& hf, const Solver& S, double t, const Stats& st, double stepMs, double tilt, double tankX, double f1) {
    Frame f;
    f.t = t; f.nx = S.nx; f.ny = S.ny; f.W = S.W; f.H = S.H;
    f.tilt = tilt; f.tankX = tankX;
    const int nx = S.nx, ny = S.ny, nc = nx * ny;
    f.phi.resize(nc); f.speed.resize(nc); f.vort.resize(nc); f.pres.resize(nc);
    std::vector<double> uc(nc), vc(nc);
    for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
      int c = i + j * nx;
      uc[c] = 0.5 * (hf.u[i + j * (nx + 1)] + hf.u[i + 1 + j * (nx + 1)]);
      vc[c] = 0.5 * (hf.v[c] + hf.v[c + nx]);
      f.phi[c] = (float)hf.phi[c];
      f.speed[c] = (float)std::sqrt(uc[c] * uc[c] + vc[c] * vc[c]);
      f.pres[c] = (float)hf.p[c];
    }
    const double i2h = 0.5 / S.h;
    for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
      int c = i + j * nx;
      double vr = vc[std::min(i + 1, nx - 1) + j * nx], vl = vc[std::max(i - 1, 0) + j * nx];
      double ut = uc[i + std::min(j + 1, ny - 1) * nx], ub = uc[i + std::max(j - 1, 0) * nx];
      f.vort[c] = (float)((vr - vl) * i2h - (ut - ub) * i2h);
    }
    f.st = st; f.stepMs = stepMs;
    f.ke = hostKineticEnergy(hf, S.h, S.rhoL);
    f.front = hostFrontPosition(hf, S.h, S.W);
    f.divMax = hostMaxDivergence(hf, S.h);
    f.f1 = f1;
    f.rhoL = S.rhoL; f.muL = S.muL; f.sigma = S.sigma;
    return f;
  }
  static double naturalFrequencyOf(const Solver& S) {
    double d = S.volTarget / S.W, L = S.W;
    return std::sqrt(PI * S.g / L * std::tanh(PI * d / L));
  }
  // Advance for up to budgetMs of wall time; calls emit(frame) for each frame.
  template <class Emit> void advance(double budgetMs, Emit&& emit) {
    Solver& S = *sim;
    if (pendingOut) { emit(makeFrame(true)); nextOut = frameDt; pendingOut = false; }
    double now = wallMs();
    if (wallSimStart < 0) wallSimStart = now - S.t * 1000;
    const double t0 = now; bool any = false;
    while (wallMs() - t0 < budgetMs) {
      double wallT = (wallMs() - wallSimStart) / 1000 * speedCap;
      if (S.t > wallT) break;
      updateGravity();
      double dt = S.stableDt();
      double remain = nextOut - S.t; bool hit = false;
      if (dt >= remain - 1e-12) { dt = remain; hit = true; }
      else if (dt > 0.5 * remain) dt = 0.5 * remain;
      double ts = wallMs();
      S.step(dt);
      stepMs = 0.9 * stepMs + 0.1 * (wallMs() - ts);
      sloshPhase += naturalFrequency() * sloshRatio * dt;
      if (!std::isfinite(S.stats.umax) || S.stats.umax > 1e3) throw std::runtime_error("simulation diverged");
      if (hit) { S.t = nextOut; emit(makeFrame(true)); any = true; nextOut += frameDt; lastPost = wallMs(); }
    }
    double wallT = (wallMs() - wallSimStart) / 1000 * speedCap;
    if (wallT > S.t + 0.05) wallSimStart = wallMs() - (S.t + 0.05) * 1000 / speedCap;
    if (!any && wallMs() - lastPost > 40) { emit(makeFrame(false)); lastPost = wallMs(); }
  }
  void pauseClock() { wallSimStart = -1; }
};

} // namespace tp
