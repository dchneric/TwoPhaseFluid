#include "gpu_solver.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace tp {

std::string GpuSolver::shaderDir;

namespace {
double nowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
std::string exeDir() {
  char buf[MAX_PATH]; GetModuleFileNameA(nullptr, buf, MAX_PATH);
  std::string s(buf); size_t p = s.find_last_of("\\/");
  return p == std::string::npos ? "." : s.substr(0, p);
}
std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary); if (!f) return "";
  std::stringstream ss; ss << f.rdbuf(); return ss.str();
}
std::string solverSource() {
  static std::string src;
  if (!src.empty()) return src;
  std::vector<std::string> dirs;
  if (!GpuSolver::shaderDir.empty()) dirs.push_back(GpuSolver::shaderDir);
  std::string e = exeDir();
  dirs.push_back(e + "\\shaders"); dirs.push_back(e + "\\..\\shaders"); dirs.push_back("shaders"); dirs.push_back("..\\shaders");
  for (auto& d : dirs) { src = readFile(d + "\\solver.comp"); if (!src.empty()) return src; }
  throw std::runtime_error("shaders\\solver.comp not found next to the executable");
}
const char* KNAME[] = { "K_DT", "K_START", "K_EXT", "K_ADV1", "K_ADV2P", "K_ADV2V", "K_RIPREP", "K_RIUPD", "K_VOLSUM", "K_VOLAPPLY",
                        "K_TAU", "K_VISCUPD", "K_FORCES", "K_PFACES", "K_PCELLS", "K_PCGINIT", "K_MGBUILD", "K_SMOOTH0", "K_JAC",
                        "K_RESID", "K_RESTRICT", "K_COARSE", "K_PROLONG", "K_PCGS", "K_PCGAQ", "K_PCGUPD", "K_PROJECT", "K_UMAX", "K_AIRCAP", "K_PRE", "K_POST", "K_TAIL" };
// scalar slots (must match solver.comp)
enum { S_VOLT = 0, S_FLUX = 1, S_DRIFT = 2, S_DONE = 3, S_ITERS = 4, S_RN = 5, S_SIG = 6, S_UMAXL = 8, S_BN = 9, S_VOLA = 10,
       S_T = 11, S_DT = 12, S_GX = 13, S_GY = 14, S_PHASE = 15, S_HALT = 16, S_STEPS = 17, S_UMAXA = 18, S_ITMAX = 19,
       S_UNCONV = 20, S_ITSUM = 21, S_NSTEP = 22, S_COUNT = 32 };

struct Params { // std140, matches PB in solver.comp
  double tStop, dtCap;
  float rhoL, rhoG, muL, muG;
  float sigma, mAct, mX, mY;
  float mVX, mVY, mR, pcgTol;
  float omega, tilt, amp, ratio;
  float grav, cfl, Wt, capF;
  int nu, coarseSweeps, capOn, viscOn;
  int forceDt, pcgIssued, pad0, pad1;
};
static_assert(sizeof(Params) == 128, "std140 layout");

// programs are per GL context (= per thread) and per grid size
thread_local std::map<std::string, GLuint> tCache;

// Wait for the GPU by spinning on a fence (the driver's own waits can sleep).
void spinWait() {
  GLsync f = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  GLbitfield flags = GL_SYNC_FLUSH_COMMANDS_BIT;
  while (glClientWaitSync(f, flags, 0) == GL_TIMEOUT_EXPIRED) { flags = 0; YieldProcessor(); }
  glDeleteSync(f);
}
} // namespace

bool GpuSolver::available(std::string* why) {
  GLint maj = 0, min = 0;
  glGetIntegerv(GL_MAJOR_VERSION, &maj); glGetIntegerv(GL_MINOR_VERSION, &min);
  if (maj * 10 + min < 43) { if (why) *why = "OpenGL 4.3 compute shaders are not available"; return false; }
  try { solverSource(); } catch (std::exception& e) { if (why) *why = e.what(); return false; }
  return true;
}

GpuSolver::GpuSolver(int nx_, int ny_, double W_, int liq) : Solver(nx_, ny_, W_, liq) {
  size_t off = 0;
  auto A = [&](size_t n) { size_t o = off; off += (n + 63) & ~size_t(63); return o; };
  const size_t NN1 = (size_t)(nx + 1) * (ny + 1);
  ngc = (nc + 255) / 256; ngf = (nu + nv + 255) / 256; ngMax = std::max(ngc, std::max(ngf, (nc + nu + nv + 255) / 256));
  oPHI = A(nc); oPHIN = A(nc); oPHI0 = A(nc); oU = A(nu); oV = A(nv); oUN = A(nu); oVN = A(nv); oUE = A(nu); oVE = A(nv);
  oKU = A(nu); oKV = A(nv); oKU2 = A(nu); oKV2 = A(nv);
  oFWD = A(nc + nu + nv); oMN = A(nc + nu + nv); oMX = A(nc + nu + nv); oP = A(nc);
  oBU = A(nu); oBV = A(nv); oCU = A(nu); oCV = A(nv); oBT = A(nx);
  oAD = A(nc); oAX = A(nc); oAY = A(nc); oRHS = A(nc); oR = A(nc); oZ = A(nc); oZ2 = A(nc); oS = A(nc); oQ = A(nc);
  oDIR0 = A(nc); oID0 = A(nc); oTXX = A(nc); oTYY = A(nc); oTXY = A(NN1);
  oGXP = A(nc); oGXM = A(nc); oGYP = A(nc); oGYM = A(nc);
  oPA = A(ngMax); oPB = A(ngMax); oPR = A(ngMax); oPB2 = A(ngMax); oPZR = A(ngMax); oPSQ = A(ngMax);
  oPUL = off; off += ngMax; oPUA = off; off += ngMax; off = (off + 63) & ~size_t(63);
  { int x = nx, y = ny;
    while (true) {
      Lv l{}; l.nx = x; l.ny = y; l.n = x * y; lv.push_back(l);
      if (x * y <= 64 || x <= 3 || y <= 3) break;
      x = (x + 1) / 2; y = (y + 1) / 2;
    }
    if (lv.size() < 2 || lv.back().n > 256) throw std::runtime_error("grid too small/odd for the GPU multigrid");
    tail = (int)lv.size() - 1;
    for (int l = 1; l < (int)lv.size(); l++) if (lv[l].n <= 1024) { tail = l; break; }
    lv[0].Ad = oAD; lv[0].Ax = oAX; lv[0].Ay = oAY; lv[0].iD = oID0; lv[0].dir = oDIR0; lv[0].x = oZ; lv[0].x2 = oZ2; lv[0].b = oR; lv[0].res = A(nc);
    for (size_t l = 1; l < lv.size(); l++) {
      int n = lv[l].n;
      lv[l].Ad = A(n); lv[l].Ax = A(n); lv[l].Ay = A(n); lv[l].iD = A(n); lv[l].dir = A(n); lv[l].x = A(n); lv[l].x2 = A(n); lv[l].b = A(n); lv[l].res = A(n);
    }
  }
  total = off;
  GLint maxBlock = 0; glGetIntegerv(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxBlock);
  if (maxBlock > 0 && (double)total * 4 > (double)(unsigned)maxBlock) throw std::runtime_error("grid too large for one GPU storage buffer");
  glGenBuffers(1, &bufF); glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufF);
  { std::vector<float> zero(total, 0.0f); glBufferData(GL_SHADER_STORAGE_BUFFER, total * 4, zero.data(), GL_DYNAMIC_COPY); }
  glGenBuffers(1, &bufS); glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufS);
  { std::vector<double> sz(S_COUNT, 0.0); glBufferData(GL_SHADER_STORAGE_BUFFER, S_COUNT * 8, sz.data(), GL_DYNAMIC_COPY); }
  glGenBuffers(1, &bufI); glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufI);
  { int iz[4] = { 0, 0, 0, 0 }; glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof iz, iz, GL_DYNAMIC_COPY); }
  glGenBuffers(1, &bufP); glBindBuffer(GL_UNIFORM_BUFFER, bufP);
  glBufferData(GL_UNIFORM_BUFFER, sizeof(Params), nullptr, GL_DYNAMIC_DRAW);
  glGenQueries(2, chunkQ);
  compileAll();
}

GpuSolver::~GpuSolver() {
  for (auto& s : snaps) { if (s.fence) glDeleteSync(s.fence); glDeleteBuffers(1, &s.buf); GLuint q[2] = { s.q0, s.q1 }; if (s.timed) glDeleteQueries(2, q); }
  for (GLuint b : freeBufs) glDeleteBuffers(1, &b);
  GLuint b[4] = { bufF, bufS, bufI, bufP };
  glDeleteBuffers(4, b);
  glDeleteQueries(2, chunkQ);
}

std::string GpuSolver::prelude() const {
  std::ostringstream s;
  s << "#version 430\n";
  s << "#define NX " << nx << "\n#define NY " << ny << "\n#define NC " << nc << "\n#define NU " << nu << "\n#define NV " << nv << "\n";
  s << "#define NGC " << ngc << "\n#define NGF " << ngf << "\n";
  s.precision(9); s << "#define HH " << std::scientific << (float)h << std::defaultfloat << "\n";
  auto O = [&](const char* n, size_t v) { s << "#define " << n << " " << v << "\n"; };
  O("O_PHI", oPHI); O("O_PHIN", oPHIN); O("O_PHI0", oPHI0); O("O_U", oU); O("O_V", oV); O("O_UN", oUN); O("O_VN", oVN);
  O("O_UE", oUE); O("O_VE", oVE); O("O_KU", oKU); O("O_KV", oKV); O("O_KU2", oKU2); O("O_KV2", oKV2);
  O("O_FWD", oFWD); O("O_MN", oMN); O("O_MX", oMX); O("O_P", oP); O("O_BU", oBU); O("O_BV", oBV); O("O_CU", oCU); O("O_CV", oCV);
  O("O_BT", oBT); O("O_AD", oAD); O("O_AX", oAX); O("O_AY", oAY); O("O_RHS", oRHS); O("O_R", oR); O("O_Z", oZ); O("O_Z2", oZ2);
  O("O_S", oS); O("O_Q", oQ); O("O_DIR0", oDIR0); O("O_ID0", oID0); O("O_TXX", oTXX); O("O_TYY", oTYY); O("O_TXY", oTXY);
  O("O_GXP", oGXP); O("O_GXM", oGXM); O("O_GYP", oGYP); O("O_GYM", oGYM);
  O("O_PA", oPA); O("O_PB", oPB); O("O_PR", oPR); O("O_PB2", oPB2); O("O_PZR", oPZR); O("O_PSQ", oPSQ); O("O_PUL", oPUL); O("O_PUA", oPUA);
  s << "#define NLEV " << lv.size() << "\n";
  s << "#define NUH " << nuSweeps << "\n#define TAIL " << tail << "\n";
  s << "#define NT0 " << ((nx + 15) / 16) * ((ny + 15) / 16) << "\n";
  { size_t tn = 0; s << "const int TOFF[NLEV] = int[](";
    for (size_t l = 0; l < lv.size(); l++) { s << (l ? "," : "") << ((int)l >= tail ? tn : 0); if ((int)l >= tail) tn += lv[l].n; }
    s << ");\n#define TAILN " << tn << "\n"; }
  auto arr = [&](const char* n, auto get) {
    s << "const int " << n << "[NLEV] = int[](";
    for (size_t l = 0; l < lv.size(); l++) s << (l ? "," : "") << get(lv[l]);
    s << ");\n";
  };
  arr("LNX", [](const Lv& l) { return (size_t)l.nx; }); arr("LNY", [](const Lv& l) { return (size_t)l.ny; });
  arr("LAD", [](const Lv& l) { return l.Ad; }); arr("LAX", [](const Lv& l) { return l.Ax; }); arr("LAY", [](const Lv& l) { return l.Ay; });
  arr("LDINV", [](const Lv& l) { return l.iD; }); arr("LDIR", [](const Lv& l) { return l.dir; });
  arr("LX", [](const Lv& l) { return l.x; }); arr("LX2", [](const Lv& l) { return l.x2; }); arr("LB", [](const Lv& l) { return l.b; }); arr("LRES", [](const Lv& l) { return l.res; });
  return s.str();
}

void GpuSolver::compileAll() {
  const std::string pre = prelude(), body = solverSource();
  for (int k = 0; k < K_COUNT; k++) {
    const std::string key = pre + "|" + KNAME[k];
    GLuint id;
    auto it = tCache.find(key);
    if (it != tCache.end()) id = it->second;
    else {
      std::string log;
      id = compileCompute(pre + (k == K_TAIL ? "#define LSIZE 1024\n" : "") + "#define " + KNAME[k] + "\n#line 1\n" + body, &log);
      if (!id) throw std::runtime_error(std::string("compute shader ") + KNAME[k] + " failed:\n" + log);
      tCache[key] = id;
    }
    prog[k].id = id;
    prog[k].uA = glGetUniformLocation(id, "uA"); prog[k].uB = glGetUniformLocation(id, "uB"); prog[k].uC = glGetUniformLocation(id, "uC");
  }
}

// hostGravity: use the solver's gx, gy (sync mode / tests) instead of the tank motion
void GpuSolver::setParams(double tStop, double dtCap, bool forceDt, int pcgIssued, bool hostGravity) {
  Params P{};
  P.tStop = tStop; P.dtCap = dtCap;
  P.rhoL = (float)rhoL; P.rhoG = (float)rhoG; P.muL = (float)muL; P.muG = (float)muG;
  P.sigma = surfaceTension ? (float)sigma : 0.0f;
  P.mAct = mouse.active ? 1.0f : 0.0f; P.mX = (float)mouse.x; P.mY = (float)mouse.y; P.mVX = (float)mouse.vx; P.mVY = (float)mouse.vy; P.mR = (float)mouse.r;
  P.pcgTol = (float)pcgTol; P.omega = omega;
  if (hostGravity) { P.grav = (float)std::sqrt(gx * gx + gy * gy); P.tilt = (float)std::atan2(-gx, -gy); P.amp = 0; P.ratio = 1; }
  else { P.grav = (float)g; P.tilt = (float)tilt; P.amp = (float)sloshAmp; P.ratio = (float)sloshRatio; }
  P.cfl = (float)cfl; P.Wt = (float)W; P.capF = (float)airCapFactor;
  P.nu = nuSweeps; P.coarseSweeps = coarseSweeps; P.capOn = airCapFactor > 0; P.viscOn = muL > 0;
  P.forceDt = forceDt ? 1 : 0; P.pcgIssued = pcgIssued;
  glBindBuffer(GL_UNIFORM_BUFFER, bufP);
  glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof P, &P);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufF);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufS);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, bufI);
  glBindBufferBase(GL_UNIFORM_BUFFER, 3, bufP);
}

void GpuSolver::D(K k, int count, int a, int b, int c) {
  const Prog& p = prog[k];
  glUseProgram(p.id);
  if (p.uA >= 0) glUniform1i(p.uA, a);
  if (p.uB >= 0) glUniform1i(p.uB, b);
  if (p.uC >= 0) glUniform1i(p.uC, c);
  glDispatchCompute((GLuint)((count + 255) / 256), 1, 1);
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  dispatches++;
  if (profiling) { GLuint q; glGenQueries(1, &q); glQueryCounter(q, GL_TIMESTAMP); profQ.push_back({ (int)k, q }); }
}

void GpuSolver::profileStep(int pcgIters) {
  setParams(1e30, 1e30, false, pcgIters, false);
  glFinish();
  GLuint q0; glGenQueries(1, &q0); glQueryCounter(q0, GL_TIMESTAMP);
  profiling = true; profQ.clear();
  stepKernelsBeforePressure();
  for (int k = 1; k <= pcgIters; k++) pcgIteration(k);
  stepKernelsAfterPressure();
  profiling = false;
  glFinish();
  GLuint64 prev = 0; glGetQueryObjectui64v(q0, GL_QUERY_RESULT, &prev);
  double tot[K_COUNT] = { 0 }; int cnt[K_COUNT] = { 0 };
  for (auto& e : profQ) { GLuint64 t1 = 0; glGetQueryObjectui64v(e.second, GL_QUERY_RESULT, &t1); tot[e.first] += (t1 - prev) * 1e-3; cnt[e.first]++; prev = t1; glDeleteQueries(1, &e.second); }
  glDeleteQueries(1, &q0);
  double all = 0; for (double x : tot) all += x;
  printf("  GPU profile %dx%d, %d PCG iterations, %zu dispatches, %.2f ms total:\n", nx, ny, pcgIters, profQ.size(), all / 1000);
  for (int k = 0; k < K_COUNT; k++) if (cnt[k]) printf("    %-11s %4d x %7.1f us = %7.1f us\n", KNAME[k], cnt[k], tot[k] / cnt[k], tot[k]);
  fflush(stdout);
}

void GpuSolver::readScalars(double* s, int n) {
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  spinWait();
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufS);
  glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, n * 8, s);
}
void GpuSolver::writeScalar(int slot, double v) {
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufS);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, slot * 8, 8, &v);
}
void GpuSolver::uploadRegion(size_t off, const std::vector<double>& v) {
  std::vector<float> f(v.begin(), v.end());
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufF);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, off * 4, f.size() * 4, f.data());
}
void GpuSolver::downloadRegion(size_t off, size_t n, std::vector<double>& v) {
  std::vector<float> f(n);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  spinWait();
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufF);
  glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, off * 4, n * 4, f.data());
  v.assign(f.begin(), f.end());
}

void GpuSolver::load(const std::vector<double>& phi, const std::vector<double>& u, const std::vector<double>& v, int reinitSteps) {
  uploadRegion(oPHIN, phi); uploadRegion(oU, u); uploadRegion(oV, v);
  uploadRegion(oP, std::vector<double>(nc, 0.0));
  { std::vector<double> sz(S_COUNT, 0.0); glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufS); glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, S_COUNT * 8, sz.data()); }
  t = 0; stats = Stats();
  setParams(1e30, 1e-3, true, 0, true);
  D(K_RIPREP, nc);
  for (int it = 0; it < reinitSteps; it++) D(K_RIUPD, nc, it & 1);
  const int src = (reinitSteps % 2 == 1) ? 0 : 1;
  D(K_VOLSUM, nc, src);
  D(K_VOLAPPLY, nc, src, 1);
  D(K_UMAX, nc);
  D(K_AIRCAP, nu + nv, 0, 0);
  double s[S_COUNT]; readScalars(s, S_COUNT);
  volTarget = s[S_VOLT];
  readVelocityStats();
}

void GpuSolver::readVelocityStats() {
  std::vector<float> part(oPUA + ngf - oPUL);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  spinWait();
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufF);
  glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, oPUL * 4, part.size() * 4, part.data());
  float a = 0, b = 0;
  for (int i = 0; i < ngc; i++) a = std::max(a, part[i]);
  for (int i = 0; i < ngf; i++) b = std::max(b, part[oPUA - oPUL + i]);
  umaxL = a; umaxA = b;
  int ic[4]; glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufI); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof ic, ic);
  stats.airCapped = ic[0];
}

double GpuSolver::stableDt() {
  double s[S_COUNT]; readScalars(s, S_COUNT);
  volTarget = s[S_VOLT]; stats.volDrift = s[S_DRIFT];
  readVelocityStats();
  const double um = umaxL;
  stats.umax = um;
  double dt = 1.0 / 120;
  if (um > 1e-9) dt = std::min(dt, cfl * h / um);
  if (umaxA > 1e-9) dt = std::min(dt, 3 * h / umaxA);
  const double gm = std::sqrt(gx * gx + gy * gy);
  if (gm > 0) dt = std::min(dt, std::sqrt(h / gm));
  if (surfaceTension && sigma > 0) dt = std::min(dt, 0.8 * std::sqrt(0.5 * (rhoL + rhoG) * h * h * h / (2 * PI * sigma)));
  const double nuMax = std::max(muL / rhoL, muG / rhoG);
  dt = std::min(dt, 0.15 * h * h / nuMax);
  return dt;
}

// ------------------------------------------------------------------ step pieces
void GpuSolver::stepKernelsBeforePressure() {
  D(K_DT, 256);
  D(K_START, nu + nv);
  for (int l = 0; l < 4; l++) D(K_EXT, nu + nv, l & 1);
  D(K_ADV1, nc + nu + nv);
  D(K_ADV2P, nc);
  D(K_ADV2V, nu + nv);
  D(K_RIPREP, nc);
  for (int it = 0; it < reinitIters; it++) D(K_RIUPD, nc, it & 1);
  const int src = reinitIters == 0 ? 1 : ((reinitIters % 2 == 1) ? 0 : 1);
  D(K_VOLSUM, nc, src);
  D(K_VOLAPPLY, nc, src, 0);
  if (muL > 0) { D(K_TAU, nc + (nx + 1) * (ny + 1)); D(K_VISCUPD, nu + nv); }
  D(K_FORCES, nu + nv);
  D(K_PFACES, nu + nv);
  D(K_PCELLS, nc);
  D(K_PCGINIT, nc);
  for (size_t l = 1; l < lv.size(); l++) D(K_MGBUILD, lv[l].n, (int)l);
  vcycle(0);
  D(K_PCGS, nc, 0);
}
void GpuSolver::stepKernelsAfterPressure() {
  D(K_PROJECT, nu + nv);
  D(K_UMAX, nc);
  D(K_AIRCAP, nu + nv, 0, airCapFactor > 0 ? 1 : 0);
}
void GpuSolver::pcgIteration(int k) {
  D(K_PCGAQ, nc, k); D(K_PCGUPD, nc, k); vcycle(k); D(K_PCGS, nc, k);
}

void GpuSolver::vcycle(int k) {
  auto tiles = [&](int l) { return ((lv[l].nx + 15) / 16) * ((lv[l].ny + 15) / 16) * 256; };
  for (int l = 0; l < tail; l++) {
    D(K_PRE, tiles(l), l, l == 0 ? 1 : 0, k);
    D(K_RESTRICT, lv[l + 1].n, l + 1);
  }
  D(K_TAIL, 256);
  for (int l = tail - 1; l >= 0; l--) D(K_POST, tiles(l), l, 0, l == 0 ? 1 : 0);
}
// synchronous step (tests): dt chosen by the host, convergence read back
void GpuSolver::step(double dt) {
  const double tStart = nowMs();
  dispatches = 0;
  setParams(t + dt, dt, true, 200, true);
  stepKernelsBeforePressure();
  const double tp = nowMs();
  const int maxIt = 200;
  int k = 1, batch = std::max(lastIters, 2);
  double s[S_COUNT];
  while (true) {
    for (int b = 0; b < batch && k <= maxIt; b++, k++) pcgIteration(k);
    readScalars(s, S_COUNT);
    if (s[S_DONE] > 0.5 || k > maxIt) break;
    batch = 3;
  }
  stats.pcgIters = (int)s[S_ITERS];
  lastIters = std::max(stats.pcgIters, 1);
  stats.pcgRes = s[S_RN];
  stats.msPressure = nowMs() - tp;
  stepKernelsAfterPressure();
  t += dt;
  stats.dt = dt;
  stats.steps++;
  stats.msTotal = nowMs() - tStart;
}

// ------------------------------------------------------------------ asynchronous interface
void GpuSolver::advance(int n, int pcgIters, double tStop) {
  setParams(tStop, 1e30, false, pcgIters, false);
  if (!chunkTimed) { glQueryCounter(chunkQ[0], GL_TIMESTAMP); chunkTimed = true; }
  for (int s = 0; s < n; s++) {
    dispatches = 0;
    stepKernelsBeforePressure();
    for (int k = 1; k <= pcgIters; k++) pcgIteration(k);
    stepKernelsAfterPressure();
  }
}

void GpuSolver::requestSnapshot(double target, int tag) {
  Snap sn; sn.target = target; sn.tag = tag;
  const size_t fieldBytes = (size_t)(2 * nc + nu + nv) * 4, bytes = fieldBytes + S_COUNT * 8 + 16;
  if (!freeBufs.empty()) { sn.buf = freeBufs.back(); freeBufs.pop_back(); }
  else { glGenBuffers(1, &sn.buf); glBindBuffer(GL_COPY_WRITE_BUFFER, sn.buf); glBufferData(GL_COPY_WRITE_BUFFER, bytes, nullptr, GL_STREAM_READ); }
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glBindBuffer(GL_COPY_WRITE_BUFFER, sn.buf);
  glBindBuffer(GL_COPY_READ_BUFFER, bufF);
  size_t o = 0;
  glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, oPHI * 4, o, nc * 4); o += nc * 4;
  glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, oU * 4, o, nu * 4); o += nu * 4;
  glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, oV * 4, o, nv * 4); o += nv * 4;
  glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, oP * 4, o, nc * 4); o += nc * 4;
  glBindBuffer(GL_COPY_READ_BUFFER, bufS);
  glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, o, S_COUNT * 8); o += S_COUNT * 8;
  glBindBuffer(GL_COPY_READ_BUFFER, bufI);
  glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, o, 16);
  if (chunkTimed) {
    // the chunk's start query moves into this snapshot; stamp the end
    sn.q0 = chunkQ[0]; glGenQueries(1, &chunkQ[0]);
    glGenQueries(1, &sn.q1); glQueryCounter(sn.q1, GL_TIMESTAMP);
    sn.timed = true; chunkTimed = false;
  }
  sn.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  glFlush();
  // reset the per-chunk counters for the next chunk (ordered after the copy)
  double z[4] = { 0, 0, 0, 0 };
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufS);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, S_ITMAX * 8, 4 * 8, z);
  snaps.push_back(sn);
}

bool GpuSolver::pollSnapshot(GpuSnapshot& out, bool wait) {
  if (snaps.empty()) return false;
  Snap& sn = snaps.front();
  GLenum r = glClientWaitSync(sn.fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
  if (r == GL_TIMEOUT_EXPIRED) {
    if (!wait) return false;
    while (glClientWaitSync(sn.fence, 0, 0) == GL_TIMEOUT_EXPIRED) YieldProcessor();
  }
  glDeleteSync(sn.fence);
  const size_t fieldBytes = (size_t)(2 * nc + nu + nv) * 4, bytes = fieldBytes + S_COUNT * 8 + 16;
  glBindBuffer(GL_COPY_WRITE_BUFFER, sn.buf);
  const char* m = (const char*)glMapBufferRange(GL_COPY_WRITE_BUFFER, 0, bytes, GL_MAP_READ_BIT);
  if (m) {
    const float* fp = (const float*)m;
    out.f.nx = nx; out.f.ny = ny;
    out.f.phi.assign(fp, fp + nc); fp += nc;
    out.f.u.assign(fp, fp + nu); fp += nu;
    out.f.v.assign(fp, fp + nv); fp += nv;
    out.f.p.assign(fp, fp + nc); fp += nc;
    double s[S_COUNT]; memcpy(s, m + fieldBytes, S_COUNT * 8);
    int ic[4]; memcpy(ic, m + fieldBytes + S_COUNT * 8, 16);
    out.t = s[S_T]; out.dt = s[S_DT]; out.umaxL = s[S_UMAXL]; out.umaxA = s[S_UMAXA];
    out.volTarget = s[S_VOLT]; out.volDrift = s[S_DRIFT]; out.rn = s[S_RN]; out.steps = s[S_STEPS];
    out.itMax = s[S_ITMAX]; out.itSum = s[S_ITSUM]; out.chunkSteps = s[S_NSTEP]; out.unconv = s[S_UNCONV];
    out.airCapped = ic[0]; out.phase = s[S_PHASE];
  }
  glUnmapBuffer(GL_COPY_WRITE_BUFFER);
  out.gpuMs = -1;
  if (sn.timed) {
    GLuint64 a = 0, b = 0;
    glGetQueryObjectui64v(sn.q0, GL_QUERY_RESULT, &a); glGetQueryObjectui64v(sn.q1, GL_QUERY_RESULT, &b);
    out.gpuMs = (b - a) * 1e-6;
    GLuint q[2] = { sn.q0, sn.q1 }; glDeleteQueries(2, q);
  }
  out.target = sn.target; out.tag = sn.tag;
  freeBufs.push_back(sn.buf);
  snaps.pop_front();
  t = out.t; volTarget = out.volTarget; stats.umax = out.umaxL; stats.dt = out.dt; stats.volDrift = out.volDrift;
  stats.steps = (long long)out.steps; stats.airCapped = out.airCapped; stats.pcgRes = out.rn;
  if (out.chunkSteps > 0) stats.pcgIters = (int)std::lround(out.itSum / out.chunkSteps);
  return true;
}

void GpuSolver::download(HostFields& f) {
  f.nx = nx; f.ny = ny;
  downloadRegion(oPHI, nc, f.phi); downloadRegion(oU, nu, f.u); downloadRegion(oV, nv, f.v); downloadRegion(oP, nc, f.p);
}

double GpuSolver::liquidArea() {
  std::vector<double> phi; downloadRegion(oPHI, nc, phi);
  double A = 0; for (double p : phi) A += heavL(p, epsH());
  return A * h * h;
}

double GpuSolver::maxVelocityAll() { readVelocityStats(); return umaxA; }

void GpuSolver::benchmark() {
  setParams(1e30, 1e-3, true, 0, true);
  glFinish();
  const int n = 20000; double t0 = nowMs();
  glUseProgram(prog[K_UMAX].id);
  for (int i = 0; i < n; i++) { glDispatchCompute((GLuint)ngc, 1, 1); glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT); }
  glFinish();
  printf("  sustained dispatch + barrier: %.2f us\n", (nowMs() - t0) * 1000 / n);
  t0 = nowMs(); for (int i = 0; i < 20; i++) spinWait();
  printf("  GPU round trip (fence): %.2f ms\n", (nowMs() - t0) / 20);
  fflush(stdout);
}

} // namespace tp
