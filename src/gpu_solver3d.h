// 3D two-phase solver on the GPU (shaders/solver3d.comp). Same structure and
// driving interface as GpuSolver (2D): synchronous step() for tests,
// asynchronous advance()/requestSnapshot()/pollSnapshot() for the app.
#pragma once
#include "gpu_solver.h"
#include "runner.h"

namespace tp {

constexpr double TANK_DEPTH_3D = 0.15; // m, z extent of the 3D tank

// phi: liquid 1 (water); phi2: liquid 2 (three-phase runs only, else empty)
struct Scene3D { std::vector<double> phi, phi2, u, v, w; double sloshAmp = 0, sloshRatio = 1; };
Scene3D makeScene3D(int scene, int nx, int ny, int nz, double h, int liquid2 = -1);

class GpuSolver3D {
 public:
  int nx, ny, nz, nc, nu, nv, nw;
  double W, H, D, h;
  int liquid; double rhoL, muL, sigma, rhoG = RHO_AIR, muG = MU_AIR;
  int liquid2 = -1; int nls = 1;   // second liquid (LIQUIDS2 index) and number of level sets (1 or 3)
  double rhoO = 0, muO = 0, sigOA = 0, sigWO = 0, volTarget2 = 0, volDrift2 = 0;
  double g = 9.81, gx = 0, gy = -9.81, cfl = 0.8, pcgTol = 1e-6, airCapFactor = 4;
  int reinitIters = 3; bool surfaceTension = true;
  double tilt = 0, sloshAmp = 0, sloshRatio = 1;
  double t = 0, volTarget = 0;
  Mouse mouse; Stats stats;
  int nuSweeps = 4, coarseSweeps = 12; float omega = 0.8f;
  int dispatches = 0;

  GpuSolver3D(int nx, int ny, int nz, double W, int liquid, int liquid2 = -1);
  ~GpuSolver3D();
  void load(const Scene3D& s, int reinitSteps = 40);
  // synchronous interface (tests)
  double stableDt();
  void step(double dt);
  void download(HostFields& f);
  double liquidVolume(int which = 0); // 0: liquid 1, 1: liquid 2
  double maxVelocityAll();
  // asynchronous interface (app)
  void advance(int n, int pcgIters, double tStop);
  void requestSnapshot(double target, int tag);
  bool pollSnapshot(GpuSnapshot& out, bool wait = false);
  size_t pendingSnapshots() const { return snaps.size(); }
  void profileStep(int pcgIters);

  double fieldMB() const { return total * 4.0 / 1048576.0; }
  int fieldBuffers() const { return (int)bufF.size(); }

  enum K { K_DT, K_START, K_EXT, K_ADV1, K_ADV2P, K_ADV2V, K_RIPREP, K_RIUPD, K_VOLSUM, K_VOLAPPLY, K_TAU, K_VISCUPD,
           K_FORCES, K_PFACES, K_PCELLS, K_PCGINIT, K_MGBUILD, K_SMOOTH0, K_JAC, K_RESID, K_RESTRICT, K_PROLONG, K_TAIL,
           K_PCGS, K_PCGAQ, K_PCGUPD, K_PROJECT, K_UMAX, K_AIRCAP, K_COUNT };

 private:
  struct Prog { GLuint id = 0; GLint uA = -1, uB = -1, uC = -1; };
  struct Snap { GLuint buf = 0; GLsync fence = nullptr; GLuint q0 = 0, q1 = 0; bool timed = false; double target = 0; int tag = 0; };
  struct Lv { int nx, ny, nz, n; size_t Ad, Ax, Ay, Az, iD, dir, x, x2, b, res; };
  Prog prog[K_COUNT];
  // The float fields: one buffer, or on big grids several of 2^fShift floats each (fShift 0 = one buffer).
  std::vector<GLuint> bufF; int fShift = 0;
  GLuint bufS = 0, bufI = 0, bufP = 0, chunkQ = 0;
  bool chunkTimed = false, profiling = false;
  std::vector<std::pair<int, GLuint>> profQ;
  std::deque<Snap> snaps; std::vector<GLuint> freeBufs;
  std::vector<Lv> lv; int tail = 1;
  int ngc = 0, ngf = 0, ngMax = 0, lastIters = 8;
  size_t total = 0;
  size_t oPHI, oPHIN, oPHI0, oU, oV, oW, oUN, oVN, oWN, oUE, oVE, oWE, oKU, oKV, oKW, oKU2, oKV2, oKW2, oFWD, oMN, oMX, oP;
  size_t oBU, oBV, oBW, oCU, oCV, oCW, oBT, oAD, oAX, oAY, oAZ, oRHS, oR, oZ, oZ2, oS, oQ, oDIR0, oID0;
  size_t oTXX, oTYY, oTZZ, oTXY, oTXZ, oTYZ, oGXP, oGXM, oGYP, oGYM, oGZP, oGZM;
  size_t oPA, oPB, oPR, oPB2, oPZR, oPSQ, oPUL, oPUA, oPA2, oPB2V;
  double umaxL = 0, umaxA = 0;

  // Run fn(buffer, byte offset in it, floats, floats already done) over the pieces of [off, off + n).
  template <class Fn> void forPieces(size_t off, size_t n, Fn fn) const {
    size_t done = 0;
    while (done < n) {
      const size_t a = off + done, b = fShift ? a >> fShift : 0, lo = fShift ? a & ((size_t(1) << fShift) - 1) : a;
      const size_t cnt = fShift ? std::min(n - done, (size_t(1) << fShift) - lo) : n;
      fn(bufF[b], lo * 4, cnt, done); done += cnt;
    }
  }
  void putF(size_t off, const std::vector<float>& f);
  void getF(size_t off, size_t n, float* out);

  std::string prelude() const;
  void compileAll();
  void setParams(double tStop, double dtCap, bool forceDt, int pcgIssued, bool hostGravity);
  void Dk(K k, int count, int a = 0, int b = 0, int c = 0);
  void beforePressure();
  void afterPressure();
  void vcycle(int k);
  void pcgIteration(int k);
  void readScalars(double* s, int n);
  void readVelocityStats();
  void downloadRegion(size_t off, size_t n, std::vector<double>& v);
};

// Frame for the renderer: full 3D level set + mid-depth slice fields.
Frame buildFrame3D(const HostFields& hf, const GpuSolver3D& S, double t, const Stats& st, double stepMs, double tilt, double tankX);

} // namespace tp
