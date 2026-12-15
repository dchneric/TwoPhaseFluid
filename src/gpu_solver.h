// GPU implementation: every stage of the time step runs as OpenGL 4.3 compute
// shaders (shaders/solver.comp) on single-precision fields; reductions are
// accumulated in double. Needs a current GL 4.3 context on the calling thread.
//
// Two ways to drive it:
//  * the synchronous Solver interface (stableDt/step), used by the tests: it
//    reads results back every step, which costs a GPU round trip (~3-15 ms on
//    some Windows drivers);
//  * the asynchronous interface (advance/requestSnapshot/pollSnapshot): the
//    GPU computes its own time step, tank motion and convergence, the CPU only
//    queues work and collects snapshots whose fences have already signalled.
#pragma once
#include "solver.h"
#include "gl_context.h"
#include <deque>

namespace tp {

struct GpuSnapshot {
  HostFields f;
  double t = 0, dt = 0, umaxL = 0, umaxA = 0, volTarget = 0, volDrift = 0, rn = 0;
  double steps = 0, chunkSteps = 0, itMax = 0, itSum = 0, unconv = 0, gpuMs = -1;
  int airCapped = 0; double target = 0, phase = 0; int tag = 0;
};

class GpuSolver : public Solver {
 public:
  GpuSolver(int nx, int ny, double W, int liquid);
  ~GpuSolver() override;
  const char* name() const override { return "GPU multigrid-PCG"; }
  void load(const std::vector<double>& phi, const std::vector<double>& u, const std::vector<double>& v, int reinitSteps) override;
  double stableDt() override;
  void step(double dt) override;
  void download(HostFields& f) override;
  double liquidArea() override;
  double maxVelocityAll() override;

  // ---- asynchronous interface
  // tank motion used by the GPU-side gravity (async mode)
  double tilt = 0, sloshAmp = 0, sloshRatio = 1;
  // queue n steps (GPU-chosen dt), each with `pcgIters` CG iterations at most;
  // the GPU stops exactly at tStop and skips the remaining steps.
  void advance(int n, int pcgIters, double tStop);
  // queue a copy of the state; tag/target are returned with the snapshot
  void requestSnapshot(double target, int tag);
  // non-blocking: true if the oldest snapshot is ready (it is moved to out)
  bool pollSnapshot(GpuSnapshot& out, bool wait = false);
  size_t pendingSnapshots() const { return snaps.size(); }
  void benchmark();
  void profileStep(int pcgIters); // GPU time per kernel type for one step

  int nuSweeps = 4, coarseSweeps = 12;
  float omega = 0.8f;
  int dispatches = 0;           // dispatches of the last step
  static std::string shaderDir; // folder holding solver.comp (auto-detected if empty)
  static bool available(std::string* why);

  enum K { K_DT, K_START, K_EXT, K_ADV1, K_ADV2P, K_ADV2V, K_RIPREP, K_RIUPD, K_VOLSUM, K_VOLAPPLY, K_TAU, K_VISCUPD,
           K_FORCES, K_PFACES, K_PCELLS, K_PCGINIT, K_MGBUILD, K_SMOOTH0, K_JAC, K_RESID, K_RESTRICT, K_COARSE, K_PROLONG,
           K_PCGS, K_PCGAQ, K_PCGUPD, K_PROJECT, K_UMAX, K_AIRCAP, K_PRE, K_POST, K_TAIL, K_COUNT };

 private:
  struct Prog { GLuint id = 0; GLint uA = -1, uB = -1, uC = -1; };
  struct Snap { GLuint buf = 0; GLsync fence = nullptr; GLuint q0 = 0, q1 = 0; bool timed = false; double target = 0; int tag = 0; };
  Prog prog[K_COUNT];
  GLuint bufF = 0, bufS = 0, bufI = 0, bufP = 0;
  std::deque<Snap> snaps; std::vector<GLuint> freeBufs;
  GLuint chunkQ[2] = { 0, 0 }; bool chunkTimed = false;
  size_t total = 0;
  int ngc = 0, ngf = 0, ngMax = 0;
  struct Lv { int nx, ny, n; size_t Ad, Ax, Ay, iD, dir, x, x2, b, res; };
  std::vector<Lv> lv;
  size_t oPHI, oPHIN, oPHI0, oU, oV, oUN, oVN, oUE, oVE, oKU, oKV, oKU2, oKV2, oFWD, oMN, oMX, oP;
  size_t oBU, oBV, oCU, oCV, oBT, oAD, oAX, oAY, oRHS, oR, oZ, oZ2, oS, oQ, oDIR0, oID0, oTXX, oTYY, oTXY;
  size_t oGXP, oGXM, oGYP, oGYM, oPA, oPB, oPR, oPB2, oPZR, oPSQ, oPUL, oPUA;
  int lastIters = 8;
  int tail = 1;                 // first multigrid level handled by the one-work-group tail kernel
  bool profiling = false; std::vector<std::pair<int, GLuint>> profQ;
  double umaxL = 0, umaxA = 0;

  std::string prelude() const;
  void compileAll();
  void setParams(double tStop, double dtCap, bool forceDt, int pcgIssued, bool hostGravity);
  void D(K k, int count, int a = 0, int b = 0, int c = 0);
  void stepKernelsBeforePressure();
  void stepKernelsAfterPressure();
  void vcycle(int k);
  void pcgIteration(int k);
  void readScalars(double* s, int n);
  void readVelocityStats();
  void writeScalar(int slot, double v);
  void uploadRegion(size_t off, const std::vector<double>& v);
  void downloadRegion(size_t off, size_t n, std::vector<double>& v);
};

} // namespace tp
