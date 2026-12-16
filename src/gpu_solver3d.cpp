#include "gpu_solver3d.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace tp {

namespace {
double nowMs() { using namespace std::chrono; return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count(); }
std::string source3d() {
  static std::string src;
  if (!src.empty()) return src;
  src = loadShaderSource("solver3d.comp", GpuSolver::shaderDir);
  if (src.empty()) throw std::runtime_error("shader solver3d.comp is neither embedded nor in shaders\\");
  return src;
}
const char* KN[] = { "K_DT", "K_START", "K_EXT", "K_ADV1", "K_ADV2P", "K_ADV2V", "K_RIPREP", "K_RIUPD", "K_VOLSUM", "K_VOLAPPLY", "K_TAU",
                     "K_VISCUPD", "K_FORCES", "K_PFACES", "K_PCELLS", "K_PCGINIT", "K_MGBUILD", "K_SMOOTH0", "K_JAC", "K_RESID",
                     "K_RESTRICT", "K_PROLONG", "K_TAIL", "K_PCGS", "K_PCGAQ", "K_PCGUPD", "K_PROJECT", "K_UMAX", "K_AIRCAP" };
enum { S_VOLT = 0, S_DRIFT = 2, S_DONE = 3, S_ITERS = 4, S_RN = 5, S_UMAXL = 8, S_T = 11, S_DT = 12, S_PHASE = 15,
       S_STEPS = 17, S_UMAXA = 18, S_ITMAX = 19, S_UNCONV = 20, S_ITSUM = 21, S_NSTEP = 22, S_VOLT2 = 23, S_DRIFT2 = 24, S_COUNT = 32 };
struct Params {
  double tStop, dtCap;
  float rhoL, rhoG, muL, muG, sigma, mAct, mX, mY, mVX, mVY, mR, pcgTol, omega, tilt, amp, ratio, grav, cfl, Wt, capF;
  int nu, coarseSweeps, capOn, viscOn, forceDt, pcgIssued, pad0, pad1;
  float rhoO, muO, sigOA, sigWO;
};
static_assert(sizeof(Params) == 144, "std140 layout");
thread_local std::map<std::string, GLuint> tCache3;
void spinWait() {
  GLsync f = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  GLbitfield flags = GL_SYNC_FLUSH_COMMANDS_BIT;
  while (glClientWaitSync(f, flags, 0) == GL_TIMEOUT_EXPIRED) { flags = 0; YieldProcessor(); }
  glDeleteSync(f);
}
} // namespace

// ------------------------------------------------------------------ scenes
Scene3D makeScene3D(int scene, int nx, int ny, int nz, double h, int liquid2) {
  Scene3D S; const double D = nz * h, zc = 0.5 * D;
  const bool multi = liquid2 >= 0, heavy = multi && LIQUIDS2[liquid2].rho > 998.2;
  if (multi) S.phi2.assign((size_t)nx * ny * nz, 0);
  S.phi.assign((size_t)nx * ny * nz, 0); S.u.assign((size_t)(nx + 1) * ny * nz, 0); S.v.assign((size_t)nx * (ny + 1) * nz, 0); S.w.assign((size_t)nx * ny * (nz + 1), 0);
  auto box = [](double x, double y, double z, double x0, double y0, double z0, double x1, double y1, double z1) {
    double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1), cz = 0.5 * (z0 + z1);
    double dx = std::fabs(x - cx) - 0.5 * (x1 - x0), dy = std::fabs(y - cy) - 0.5 * (y1 - y0), dz = std::fabs(z - cz) - 0.5 * (z1 - z0);
    double ox = std::max(dx, 0.0), oy = std::max(dy, 0.0), oz = std::max(dz, 0.0);
    return std::sqrt(ox * ox + oy * oy + oz * oz) + std::min(std::max(dx, std::max(dy, dz)), 0.0);
  };
  auto sph = [](double x, double y, double z, double cx, double cy, double cz, double r) { return std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz)) - r; };
  const double B = 9; // "infinite" box extent
  // Rayleigh-Taylor: interface perturbation, a sum of wall-compatible cosine modes
  // cos(m pi x / W) cos(n pi z / D) with fixed pseudo-random weights, peak about 3 mm
  struct Mode { int m, n; double a; };
  std::vector<Mode> modes;
  if (scene == SCENE_FINGERS) {
    unsigned s = 12345u; auto rnd = [&] { s = s * 1664525u + 1013904223u; return (s >> 8) / 16777216.0; };
    double sum = 0;
    for (int m = 2; m <= 9; m++) for (int n = 0; n <= (nz > 1 ? 4 : 0); n++) {
      double a = (rnd() - 0.5) / (1 + 0.15 * (m + n)); modes.push_back({ m, n, a }); sum += std::fabs(a);
    }
    for (auto& md : modes) md.a *= 0.003 / sum * 2.5; // the extreme of the sum is rarely reached: scale for ~3 mm peaks
  }
  const double W = nx * h;
  for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    double x = (i + 0.5) * h, y = (j + 0.5) * h, z = (k + 0.5) * h, d;
    switch (scene) {
      case SCENE_DOUBLE: d = std::min(std::min(box(x, y, z, -1, -1, -1, 0.11, 0.24, B), box(x, y, z, 0.49, -1, -1, B, 0.24, B)), box(x, y, z, -1, -1, -1, B, 0.02, B)); break;
      case SCENE_DROP: d = std::min(box(x, y, z, -1, -1, -1, B, 0.10, B), sph(x, y, z, 0.30, 0.24, zc, 0.032)); break;
      case SCENE_BUBBLES: {
        d = box(x, y, z, -1, -1, -1, B, 0.31, B);
        const double bb[5][4] = { {0.17, 0.07, 0.5, 0.035}, {0.37, 0.05, 0.3, 0.022}, {0.47, 0.13, 0.7, 0.014}, {0.27, 0.17, 0.25, 0.011}, {0.08, 0.20, 0.6, 0.008} };
        for (auto& b : bb) d = std::max(d, -sph(x, y, z, b[0], b[1], b[2] * D, b[3]));
        break;
      }
      case SCENE_SLOSH: d = box(x, y, z, -1, -1, -1, B, 0.12, B); S.sloshAmp = 0.012; break;
      case SCENE_POOL: d = box(x, y, z, -1, -1, -1, B, 0.16, B); break;
      case SCENE_CORNER: d = std::min(box(x, y, z, -1, -1, -1, 0.15, 0.26, 0.5 * D), box(x, y, z, -1, -1, -1, B, 0.015, B)); break;
      case SCENE_FINGERS: d = box(x, y, z, -1, -1, -1, B, 0.15, B); break; // one liquid: just a pool
      case SCENE_PLUME: d = box(x, y, z, -1, -1, -1, B, 0.20, B); break;
      default: d = box(x, y, z, -1, -1, -1, 0.12, 0.24, B); break;
    }
    double d2 = 1e9; // liquid 2
    if (multi) {
      switch (scene) {
        case SCENE_DOUBLE: d = std::min(box(x, y, z, -1, -1, -1, 0.11, 0.24, B), box(x, y, z, -1, -1, -1, B, 0.02, B)); d2 = box(x, y, z, 0.49, -1, -1, B, 0.24, B); d2 = std::max(d2, -d); break;
        case SCENE_DROP: d = box(x, y, z, -1, -1, -1, B, 0.10, B); d2 = sph(x, y, z, 0.30, 0.24, zc, 0.032); break;
        case SCENE_BUBBLES: {
          d = box(x, y, z, -1, -1, -1, B, 0.31, B);
          const double bb[5][4] = { {0.17, 0.07, 0.5, 0.035}, {0.37, 0.05, 0.3, 0.022}, {0.47, 0.13, 0.7, 0.014}, {0.27, 0.17, 0.25, 0.011}, {0.08, 0.20, 0.6, 0.008} };
          for (auto& b : bb) d2 = std::min(d2, sph(x, y, z, b[0], heavy ? 0.33 - b[1] : b[1], b[2] * D, b[3]));
          d = std::max(d, -d2); break;
        }
        case SCENE_SLOSH: case SCENE_POOL: {
          const double a = scene == SCENE_SLOSH ? 0.08 : 0.10, b = scene == SCENE_SLOSH ? 0.05 : 0.06; // water / liquid-2 layer thickness
          if (heavy) { d2 = box(x, y, z, -1, -1, -1, B, b, B); d = std::max(box(x, y, z, -1, -1, -1, B, a + b, B), -d2); }
          else { d = box(x, y, z, -1, -1, -1, B, a, B); d2 = std::max(box(x, y, z, -1, -1, -1, B, a + b, B), -d); }
          if (scene == SCENE_SLOSH) S.sloshAmp = 0.010;
          break;
        }
        case SCENE_CORNER: d = box(x, y, z, -1, -1, -1, 0.15, 0.26, 0.5 * D); d2 = box(x, y, z, 0.45, -1, 0.5 * D, B, 0.20, B); break;
        case SCENE_FINGERS: {
          // the heavier liquid on top of the lighter one, air above: 10 cm lower layer, 5 cm upper layer
          double eta = 0.10;
          for (auto& md : modes) eta += md.a * std::cos(md.m * PI * x / W) * (nz > 1 ? std::cos(md.n * PI * z / D) : 1.0);
          const double lower = y - eta, upper = std::max(eta - y, y - 0.15);
          if (heavy) { d = lower; d2 = upper; } else { d2 = lower; d = upper; }
          break;
        }
        case SCENE_PLUME: {
          // a 5 cm-radius blob of liquid 2 in a 20 cm pool: at the bottom if it floats, under the surface if it sinks
          d2 = sph(x, y, z, 0.27, heavy ? 0.13 : 0.065, zc, 0.05);
          d = std::max(box(x, y, z, -1, -1, -1, B, 0.20, B), -d2);
          break;
        }
        default: d = box(x, y, z, -1, -1, -1, 0.12, 0.24, B); d2 = box(x, y, z, 0.12, -1, -1, 0.24, 0.24, B); d2 = std::max(d2, -d); break;
      }
      S.phi2[i + (size_t)nx * (j + (size_t)ny * k)] = d2;
    }
    S.phi[i + (size_t)nx * (j + (size_t)ny * k)] = d;
  }
  if (scene == SCENE_DROP)
    for (int k = 0; k < nz; k++) for (int j = 1; j < ny; j++) for (int i = 0; i < nx; i++)
      if (sph((i + 0.5) * h, j * h, (k + 0.5) * h, 0.30, 0.24, zc, 0.032) < 2 * h) S.v[i + (size_t)nx * (j + (size_t)(ny + 1) * k)] = -1.5;
  return S;
}

// ------------------------------------------------------------------ setup
GpuSolver3D::GpuSolver3D(int nx_, int ny_, int nz_, double W_, int liq, int liq2) : nx(nx_), ny(ny_), nz(nz_), W(W_), liquid(liq) {
  h = W / nx; H = h * ny; D = h * nz;
  const Liquid& L = LIQUIDS[(liq >= 0 && liq < NUM_LIQUIDS) ? liq : 0];
  rhoL = L.rhoL; muL = L.muL; sigma = L.sigma;
  if (const char* e = getenv("TP_NU3")) nuSweeps = atoi(e);
  if (liq2 >= 0 && liq2 < NUM_LIQUIDS2) {
    liquid2 = liq2; nls = 3;
    const Liquid2& L2 = LIQUIDS2[liq2]; rhoO = L2.rho; muO = L2.mu; sigOA = L2.sigOA; sigWO = L2.sigWO;
    rhoL = LIQUIDS[0].rhoL; muL = LIQUIDS[0].muL; sigma = LIQUIDS[0].sigma; // liquid 1 is water
  }
  nc = nx * ny * nz; nu = (nx + 1) * ny * nz; nv = nx * (ny + 1) * nz; nw = nx * ny * (nz + 1);
  size_t off = 0;
  auto A = [&](size_t n) { size_t o = off; off += (n + 63) & ~size_t(63); return o; };
  ngc = (nc + 255) / 256; ngf = (nu + nv + nw + 255) / 256; ngMax = std::max(ngc, ngf);
  const size_t NL = (size_t)nls * nc, NA = NL + nu + nv + nw;
  oPHI = A(NL); oPHIN = A(NL); oPHI0 = A(NL);
  oU = A(nu); oV = A(nv); oW = A(nw); oUN = A(nu); oVN = A(nv); oWN = A(nw); oUE = A(nu); oVE = A(nv); oWE = A(nw);
  oKU = A(nu); oKV = A(nv); oKW = A(nw); oKU2 = A(nu); oKV2 = A(nv); oKW2 = A(nw);
  oFWD = A(NA); oMN = A(NA); oMX = A(NA); oP = A(nc);
  oBU = A(nu); oBV = A(nv); oBW = A(nw); oCU = A(nu); oCV = A(nv); oCW = A(nw); oBT = A((size_t)nx * nz);
  oAD = A(nc); oAX = A(nc); oAY = A(nc); oAZ = A(nc); oRHS = A(nc); oR = A(nc); oZ = A(nc); oZ2 = A(nc); oS = A(nc); oQ = A(nc);
  oDIR0 = A(nc); oID0 = A(nc);
  oTXX = A(nc); oTYY = A(nc); oTZZ = A(nc);
  oTXY = A((size_t)(nx + 1) * (ny + 1) * nz); oTXZ = A((size_t)(nx + 1) * ny * (nz + 1)); oTYZ = A((size_t)nx * (ny + 1) * (nz + 1));
  oGXP = A(NL); oGXM = A(NL); oGYP = A(NL); oGYM = A(NL); oGZP = A(NL); oGZM = A(NL);
  oPA = A(ngMax); oPB = A(ngMax); oPR = A(ngMax); oPB2 = A(ngMax); oPZR = A(ngMax); oPSQ = A(ngMax); oPA2 = A(ngMax); oPB2V = A(ngMax);
  oPUL = off; off += ngMax; oPUA = off; off += ngMax; off = (off + 63) & ~size_t(63);
  { int x = nx, y = ny, z = nz;
    while (true) {
      Lv l{}; l.nx = x; l.ny = y; l.nz = z; l.n = x * y * z; lv.push_back(l);
      if (l.n <= 128 || (x <= 2 && y <= 2 && z <= 2)) break;
      x = (x + 1) / 2; y = (y + 1) / 2; z = (z + 1) / 2;
    }
    if (lv.size() < 2 || lv.back().n > 1024) throw std::runtime_error("grid unsuitable for the 3D multigrid");
    lv[0].Ad = oAD; lv[0].Ax = oAX; lv[0].Ay = oAY; lv[0].Az = oAZ; lv[0].iD = oID0; lv[0].dir = oDIR0; lv[0].x = oZ; lv[0].x2 = oZ2; lv[0].b = oR; lv[0].res = A(nc);
    for (size_t l = 1; l < lv.size(); l++) {
      int n = lv[l].n;
      lv[l].Ad = A(n); lv[l].Ax = A(n); lv[l].Ay = A(n); lv[l].Az = A(n); lv[l].iD = A(n); lv[l].dir = A(n); lv[l].x = A(n); lv[l].x2 = A(n); lv[l].b = A(n); lv[l].res = A(n);
    }
    tail = (int)lv.size() - 1;
    for (int l = 1; l < (int)lv.size(); l++) if (lv[l].n <= 1024) { tail = l; break; }
  }
  total = off;
  { // Above splitMB the fields go into several buffers of 2^fShift floats instead of one: the driver
    // has to find room in video memory for each allocation as a whole, and a single large one can be
    // pushed out to (much slower) shared system memory while smaller pieces still fit. Each field
    // access then picks its buffer, which costs about 20 % per step, so grids below splitMB, which
    // have fitted as one buffer, keep it. (Two liquids at 128x80x64, 220 MB as one buffer, landed in
    // shared memory on a 4 GB card with 2.8 GB in use and ran 20x slower than as 64 MB pieces.)
    double splitMB = 192; if (const char* e = getenv("TP_FSPLIT_MB")) splitMB = atof(e);
    const double pieceMB = std::min(64.0, splitMB);
    GLint maxCS = 8; glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &maxCS);
    const size_t slots = (size_t)std::max(1, std::min(8, (int)maxCS - 2)); // S and I take two bindings
    fShift = 0;
    if (splitMB > 0 && (double)total * 4 > splitMB * 1048576.0 && slots > 1) {
      fShift = 10; while ((double)(size_t(1) << fShift) * 4 < pieceMB * 1048576.0) fShift++;
      while (((total + (size_t(1) << fShift) - 1) >> fShift) > slots) fShift++;
    }
  }
  const size_t chunk = fShift ? size_t(1) << fShift : total, nBuf = (total + chunk - 1) / chunk;
  GLint maxBlock = 0; glGetIntegerv(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxBlock);
  if (maxBlock > 0 && (double)chunk * 4 > (double)(unsigned)maxBlock) throw std::runtime_error("grid too large for the GPU storage buffers");
  bufF.assign(nBuf, 0); glGenBuffers((GLsizei)nBuf, bufF.data());
  { // Immutable storage without CPU-mapping flags tells the driver the buffer is GPU-only, so it goes
    // to video memory; glBufferData's usage is only a hint, and a large buffer placed in system memory
    // makes every kernel many times slower. (GL 4.4 / ARB_buffer_storage; uploads use glBufferSubData.)
    typedef void(APIENTRY * PFN_BufferStorage)(GLenum, ptrdiff_t, const void*, GLbitfield);
    static PFN_BufferStorage bufferStorage = (PFN_BufferStorage)wglGetProcAddress("glBufferStorage");
    std::vector<float> z(chunk, 0.0f);
    for (size_t b = 0; b < nBuf; b++) {
      const size_t n = std::min(chunk, total - b * chunk);
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufF[b]);
      if (bufferStorage) bufferStorage(GL_SHADER_STORAGE_BUFFER, (ptrdiff_t)(n * 4), z.data(), 0x0100 /* GL_DYNAMIC_STORAGE_BIT */);
      else glBufferData(GL_SHADER_STORAGE_BUFFER, n * 4, z.data(), GL_DYNAMIC_COPY);
    }
  }
  glGenBuffers(1, &bufS); glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufS);
  { std::vector<double> z(S_COUNT, 0.0); glBufferData(GL_SHADER_STORAGE_BUFFER, S_COUNT * 8, z.data(), GL_DYNAMIC_COPY); }
  glGenBuffers(1, &bufI); glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufI);
  { int z[4] = { 0, 0, 0, 0 }; glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof z, z, GL_DYNAMIC_COPY); }
  glGenBuffers(1, &bufP); glBindBuffer(GL_UNIFORM_BUFFER, bufP); glBufferData(GL_UNIFORM_BUFFER, sizeof(Params), nullptr, GL_DYNAMIC_DRAW);
  glGenQueries(1, &chunkQ);
  compileAll();
}

GpuSolver3D::~GpuSolver3D() {
  for (auto& s : snaps) { if (s.fence) glDeleteSync(s.fence); glDeleteBuffers(1, &s.buf); if (s.timed) { GLuint q[2] = { s.q0, s.q1 }; glDeleteQueries(2, q); } }
  for (GLuint b : freeBufs) glDeleteBuffers(1, &b);
  glDeleteBuffers((GLsizei)bufF.size(), bufF.data());
  GLuint b[3] = { bufS, bufI, bufP }; glDeleteBuffers(3, b);
  glDeleteQueries(1, &chunkQ);
}

std::string GpuSolver3D::prelude() const {
  std::ostringstream s;
  s << "#version 430\n" << (nls == 3 ? "#define MULTI\n" : "") << "#define NX " << nx << "\n#define NY " << ny << "\n#define NZ " << nz << "\n#define NC " << nc << "\n#define NU " << nu
    << "\n#define NV " << nv << "\n#define NW " << nw << "\n#define NGC " << ngc << "\n#define NGF " << ngf << "\n";
  if (fShift) s << "#define FSPLIT " << bufF.size() << "\n#define FSHIFT " << fShift << "\n";
  s.precision(9); s << std::scientific << "#define HH " << (float)h << "\n#define DEPTH " << (float)D << "\n" << std::defaultfloat;
  auto O = [&](const char* n, size_t v) { s << "#define " << n << " " << v << "\n"; };
  O("O_PHI", oPHI); O("O_PHIN", oPHIN); O("O_PHI0", oPHI0); O("O_U", oU); O("O_V", oV); O("O_W", oW); O("O_UN", oUN); O("O_VN", oVN); O("O_WN", oWN);
  O("O_UE", oUE); O("O_VE", oVE); O("O_WE", oWE); O("O_KU", oKU); O("O_KV", oKV); O("O_KW", oKW); O("O_KU2", oKU2); O("O_KV2", oKV2); O("O_KW2", oKW2);
  O("O_FWD", oFWD); O("O_MN", oMN); O("O_MX", oMX); O("O_P", oP);
  O("O_BU", oBU); O("O_BV", oBV); O("O_BW", oBW); O("O_CU", oCU); O("O_CV", oCV); O("O_CW", oCW); O("O_BT", oBT);
  O("O_AD", oAD); O("O_AX", oAX); O("O_AY", oAY); O("O_AZ", oAZ); O("O_RHS", oRHS); O("O_R", oR); O("O_Z", oZ); O("O_Z2", oZ2);
  O("O_S", oS); O("O_Q", oQ); O("O_DIR0", oDIR0); O("O_ID0", oID0);
  O("O_TXX", oTXX); O("O_TYY", oTYY); O("O_TZZ", oTZZ); O("O_TXY", oTXY); O("O_TXZ", oTXZ); O("O_TYZ", oTYZ);
  O("O_GXP", oGXP); O("O_GXM", oGXM); O("O_GYP", oGYP); O("O_GYM", oGYM); O("O_GZP", oGZP); O("O_GZM", oGZM);
  O("O_PA", oPA); O("O_PB", oPB); O("O_PR", oPR); O("O_PB2", oPB2); O("O_PZR", oPZR); O("O_PSQ", oPSQ); O("O_PUL", oPUL); O("O_PUA", oPUA); O("O_PA2", oPA2); O("O_PB2V", oPB2V);
  s << "#define NLEV " << lv.size() << "\n#define TAIL " << tail << "\n";
  auto arr = [&](const char* n, auto get) { s << "const int " << n << "[NLEV] = int[]("; for (size_t l = 0; l < lv.size(); l++) s << (l ? "," : "") << get(lv[l]); s << ");\n"; };
  arr("LNX", [](const Lv& l) { return (size_t)l.nx; }); arr("LNY", [](const Lv& l) { return (size_t)l.ny; }); arr("LNZ", [](const Lv& l) { return (size_t)l.nz; });
  arr("LAD", [](const Lv& l) { return l.Ad; }); arr("LAX", [](const Lv& l) { return l.Ax; }); arr("LAY", [](const Lv& l) { return l.Ay; }); arr("LAZ", [](const Lv& l) { return l.Az; });
  arr("LDINV", [](const Lv& l) { return l.iD; }); arr("LDIR", [](const Lv& l) { return l.dir; }); arr("LX", [](const Lv& l) { return l.x; });
  arr("LX2", [](const Lv& l) { return l.x2; }); arr("LB", [](const Lv& l) { return l.b; }); arr("LRES", [](const Lv& l) { return l.res; });
  size_t tn = 0; s << "const int TOFF[NLEV] = int[](";
  for (size_t l = 0; l < lv.size(); l++) { s << (l ? "," : "") << ((int)l >= tail ? tn : 0); if ((int)l >= tail) tn += lv[l].n; }
  s << ");\n#define TAILN " << tn << "\n";
  return s.str();
}

void GpuSolver3D::compileAll() {
  const std::string pre = prelude(), body = source3d();
  for (int k = 0; k < K_COUNT; k++) {
    const std::string key = pre + "|" + KN[k];
    auto it = tCache3.find(key); GLuint id;
    if (it != tCache3.end()) id = it->second;
    else {
      std::string log;
      id = compileCompute(pre + (k == K_TAIL ? "#define LSIZE 1024\n" : "") + "#define " + KN[k] + "\n#line 1\n" + body, &log);
      if (!id) throw std::runtime_error(std::string("3D compute shader ") + KN[k] + " failed:\n" + log);
      tCache3[key] = id;
    }
    prog[k].id = id;
    prog[k].uA = glGetUniformLocation(id, "uA"); prog[k].uB = glGetUniformLocation(id, "uB"); prog[k].uC = glGetUniformLocation(id, "uC");
  }
}

void GpuSolver3D::setParams(double tStop, double dtCap, bool forceDt, int pcgIssued, bool hostGravity) {
  Params P{};
  P.tStop = tStop; P.dtCap = dtCap;
  P.rhoL = (float)rhoL; P.rhoG = (float)rhoG; P.muL = (float)muL; P.muG = (float)muG; P.sigma = surfaceTension ? (float)sigma : 0.0f;
  P.mAct = mouse.active ? 1.0f : 0.0f; P.mX = (float)mouse.x; P.mY = (float)mouse.y; P.mVX = (float)mouse.vx; P.mVY = (float)mouse.vy; P.mR = (float)mouse.r;
  P.pcgTol = (float)pcgTol; P.omega = omega;
  if (hostGravity) { P.grav = (float)std::sqrt(gx * gx + gy * gy); P.tilt = (float)std::atan2(-gx, -gy); P.amp = 0; P.ratio = 1; }
  else { P.grav = (float)g; P.tilt = (float)tilt; P.amp = (float)sloshAmp; P.ratio = (float)sloshRatio; }
  P.cfl = (float)cfl; P.Wt = (float)W; P.capF = (float)airCapFactor;
  P.nu = nuSweeps; P.coarseSweeps = coarseSweeps; P.capOn = airCapFactor > 0; P.viscOn = muL > 0; P.forceDt = forceDt; P.pcgIssued = pcgIssued;
  P.rhoO = (float)(nls == 3 ? rhoO : 1000.0); P.muO = (float)muO; P.sigOA = surfaceTension ? (float)sigOA : 0.0f; P.sigWO = surfaceTension ? (float)sigWO : 0.0f;
  glBindBuffer(GL_UNIFORM_BUFFER, bufP); glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof P, &P);
  for (size_t b = 0; b < bufF.size(); b++) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b ? (GLuint)(3 + b) : 0, bufF[b]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufS);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, bufI); glBindBufferBase(GL_UNIFORM_BUFFER, 3, bufP);
}

void GpuSolver3D::Dk(K k, int count, int a, int b, int c) {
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

void GpuSolver3D::readScalars(double* s, int n) {
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT); spinWait();
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufS); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, n * 8, s);
}
void GpuSolver3D::putF(size_t off, const std::vector<float>& f) {
  forPieces(off, f.size(), [&](GLuint buf, size_t byteOff, size_t n, size_t done) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf); glBufferSubData(GL_SHADER_STORAGE_BUFFER, byteOff, n * 4, f.data() + done);
  });
}
void GpuSolver3D::getF(size_t off, size_t n, float* out) {
  forPieces(off, n, [&](GLuint buf, size_t byteOff, size_t cnt, size_t done) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, byteOff, cnt * 4, out + done);
  });
}
void GpuSolver3D::downloadRegion(size_t off, size_t n, std::vector<double>& v) {
  std::vector<float> f(n);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT); spinWait();
  getF(off, n, f.data());
  v.assign(f.begin(), f.end());
}
void GpuSolver3D::readVelocityStats() {
  std::vector<float> part(oPUA + ngf - oPUL);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT); spinWait();
  getF(oPUL, part.size(), part.data());
  float a = 0, b = 0;
  for (int i = 0; i < ngc; i++) a = std::max(a, part[i]);
  for (int i = 0; i < ngf; i++) b = std::max(b, part[oPUA - oPUL + i]);
  umaxL = a; umaxA = b;
}

void GpuSolver3D::load(const Scene3D& sc, int reinitSteps) {
  auto up = [&](size_t off, const std::vector<double>& v) { putF(off, std::vector<float>(v.begin(), v.end())); };
  if (nls == 3) {
    std::vector<double> all((size_t)3 * nc);
    for (int c = 0; c < nc; c++) {
      const double a = sc.phi[c], b = sc.phi2.empty() ? 1e3 : sc.phi2[c];
      all[c] = a; all[(size_t)nc + c] = b; all[(size_t)2 * nc + c] = -std::min(a, b);
    }
    up(oPHIN, all);
  } else up(oPHIN, sc.phi);
  up(oU, sc.u); up(oV, sc.v); up(oW, sc.w); up(oP, std::vector<double>(nc, 0.0));
  { std::vector<double> z(S_COUNT, 0.0); glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufS); glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, S_COUNT * 8, z.data()); }
  sloshAmp = sc.sloshAmp; sloshRatio = sc.sloshRatio;
  t = 0; stats = Stats();
  setParams(1e30, 1e-3, true, 0, true);
  Dk(K_RIPREP, nls * nc);
  for (int it = 0; it < reinitSteps; it++) Dk(K_RIUPD, nls * nc, it & 1);
  const int src = (reinitSteps % 2 == 1) ? 0 : 1;
  Dk(K_VOLSUM, nc, src); Dk(K_VOLAPPLY, nc, src, 1);
  Dk(K_UMAX, nc); Dk(K_AIRCAP, nu + nv + nw, 0, 0);
  double s[S_COUNT]; readScalars(s, S_COUNT);
  volTarget = s[S_VOLT]; volTarget2 = s[S_VOLT2];
  readVelocityStats();
}

double GpuSolver3D::stableDt() {
  double s[S_COUNT]; readScalars(s, S_COUNT);
  volTarget = s[S_VOLT]; stats.volDrift = s[S_DRIFT]; volTarget2 = s[S_VOLT2]; volDrift2 = s[S_DRIFT2];
  readVelocityStats();
  stats.umax = umaxL;
  double dt = 1.0 / 120;
  if (umaxL > 1e-9) dt = std::min(dt, cfl * h / umaxL);
  if (umaxA > 1e-9) dt = std::min(dt, 3 * h / umaxA);
  const double gm = std::sqrt(gx * gx + gy * gy);
  if (gm > 0) dt = std::min(dt, std::sqrt(h / gm));
  if (surfaceTension && sigma > 0) dt = std::min(dt, 0.8 * std::sqrt(0.5 * (rhoL + rhoG) * h * h * h / (2 * PI * sigma)));
  double nuMax = std::max(muL / rhoL, muG / rhoG);
  if (nls == 3) {
    nuMax = std::max(nuMax, muO / rhoO);
    if (surfaceTension && sigOA > 0) dt = std::min(dt, 0.8 * std::sqrt(0.5 * (rhoO + rhoG) * h * h * h / (2 * PI * sigOA)));
    if (surfaceTension && sigWO > 0) dt = std::min(dt, 0.8 * std::sqrt(0.5 * (rhoO + rhoL) * h * h * h / (2 * PI * sigWO)));
  }
  dt = std::min(dt, 0.12 * h * h / nuMax);
  return dt;
}

void GpuSolver3D::beforePressure() {
  Dk(K_DT, 256);
  Dk(K_START, nu + nv + nw);
  for (int l = 0; l < 4; l++) Dk(K_EXT, nu + nv + nw, l & 1);
  Dk(K_ADV1, nc + nu + nv + nw);
  Dk(K_ADV2P, nc);
  Dk(K_ADV2V, nu + nv + nw);
  Dk(K_RIPREP, nls * nc);
  for (int it = 0; it < reinitIters; it++) Dk(K_RIUPD, nls * nc, it & 1);
  const int src = reinitIters == 0 ? 1 : ((reinitIters % 2 == 1) ? 0 : 1);
  Dk(K_VOLSUM, nc, src); Dk(K_VOLAPPLY, nc, src, 0);
  if (muL > 0) { Dk(K_TAU, nc + (nx + 1) * (ny + 1) * nz + (nx + 1) * ny * (nz + 1) + nx * (ny + 1) * (nz + 1)); Dk(K_VISCUPD, nu + nv + nw); }
  Dk(K_FORCES, nu + nv + nw);
  Dk(K_PFACES, nu + nv + nw);
  Dk(K_PCELLS, nc);
  Dk(K_PCGINIT, nc);
  for (size_t l = 1; l < lv.size(); l++) Dk(K_MGBUILD, lv[l].n, (int)l);
  vcycle(0);
  Dk(K_PCGS, nc, 0);
}
void GpuSolver3D::afterPressure() {
  Dk(K_PROJECT, nu + nv + nw);
  Dk(K_UMAX, nc);
  Dk(K_AIRCAP, nu + nv + nw, 0, airCapFactor > 0 ? 1 : 0);
}
void GpuSolver3D::pcgIteration(int k) { Dk(K_PCGAQ, nc, k); Dk(K_PCGUPD, nc, k); vcycle(k); Dk(K_PCGS, nc, k); }

void GpuSolver3D::vcycle(int k) {
  int xpar[16] = { 0 };
  for (int l = 0; l < tail; l++) {
    Dk(K_SMOOTH0, lv[l].n, l, l == 0 ? 1 : 0, k);
    int par = 0;
    for (int s = 0; s < nuSweeps - 2; s++) { Dk(K_JAC, lv[l].n, l, par, 0); par ^= 1; }
    xpar[l] = par;
    Dk(K_RESID, lv[l].n, l, par);
    Dk(K_RESTRICT, lv[l + 1].n, l + 1);
  }
  Dk(K_TAIL, 256);
  for (int l = tail - 1; l >= 0; l--) {
    Dk(K_PROLONG, lv[l].n, l, xpar[l], (l == 0 && nuSweeps == 1) ? 1 : 0);
    int par = xpar[l] ^ 1;
    for (int s = 0; s < nuSweeps - 1; s++) { const bool last = l == 0 && s == nuSweeps - 2; Dk(K_JAC, lv[l].n, l, par, last ? 1 : 0); par ^= 1; }
  }
}

void GpuSolver3D::step(double dt) {
  const double t0 = nowMs();
  dispatches = 0;
  setParams(t + dt, dt, true, 200, true);
  beforePressure();
  const int maxIt = 200; int k = 1, batch = std::max(lastIters, 2);
  double s[S_COUNT];
  while (true) {
    for (int b = 0; b < batch && k <= maxIt; b++, k++) pcgIteration(k);
    readScalars(s, S_COUNT);
    if (s[S_DONE] > 0.5 || k > maxIt) break;
    batch = 3;
  }
  stats.pcgIters = (int)s[S_ITERS]; lastIters = std::max(stats.pcgIters, 1); stats.pcgRes = s[S_RN];
  afterPressure();
  t += dt; stats.dt = dt; stats.steps++; stats.msTotal = nowMs() - t0;
}

void GpuSolver3D::advance(int n, int pcgIters, double tStop) {
  setParams(tStop, 1e30, false, pcgIters, false);
  if (!chunkTimed) { glQueryCounter(chunkQ, GL_TIMESTAMP); chunkTimed = true; }
  for (int s = 0; s < n; s++) { dispatches = 0; beforePressure(); for (int k = 1; k <= pcgIters; k++) pcgIteration(k); afterPressure(); }
}

void GpuSolver3D::requestSnapshot(double target, int tag) {
  Snap sn; sn.target = target; sn.tag = tag;
  const size_t fieldBytes = ((size_t)(nls + 1) * nc + nu + nv + nw) * 4, bytes = fieldBytes + S_COUNT * 8 + 16;
  if (!freeBufs.empty()) { sn.buf = freeBufs.back(); freeBufs.pop_back(); }
  else { glGenBuffers(1, &sn.buf); glBindBuffer(GL_COPY_WRITE_BUFFER, sn.buf); glBufferData(GL_COPY_WRITE_BUFFER, bytes, nullptr, GL_STREAM_READ); }
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glBindBuffer(GL_COPY_WRITE_BUFFER, sn.buf);
  size_t o = 0;
  auto cp = [&](size_t src, size_t n) {
    forPieces(src, n, [&](GLuint buf, size_t byteOff, size_t cnt, size_t) {
      glBindBuffer(GL_COPY_READ_BUFFER, buf); glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, byteOff, o, cnt * 4); o += cnt * 4;
    });
  };
  cp(oPHI, (size_t)nls * nc); cp(oU, nu); cp(oV, nv); cp(oW, nw); cp(oP, nc);
  glBindBuffer(GL_COPY_READ_BUFFER, bufS); glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, o, S_COUNT * 8); o += S_COUNT * 8;
  glBindBuffer(GL_COPY_READ_BUFFER, bufI); glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, o, 16);
  if (chunkTimed) { sn.q0 = chunkQ; glGenQueries(1, &chunkQ); glGenQueries(1, &sn.q1); glQueryCounter(sn.q1, GL_TIMESTAMP); sn.timed = true; chunkTimed = false; }
  sn.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  glFlush();
  double z[4] = { 0, 0, 0, 0 };
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufS); glBufferSubData(GL_SHADER_STORAGE_BUFFER, S_ITMAX * 8, 4 * 8, z);
  snaps.push_back(sn);
}

bool GpuSolver3D::pollSnapshot(GpuSnapshot& out, bool wait) {
  if (snaps.empty()) return false;
  Snap& sn = snaps.front();
  if (glClientWaitSync(sn.fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0) == GL_TIMEOUT_EXPIRED) {
    if (!wait) return false;
    while (glClientWaitSync(sn.fence, 0, 0) == GL_TIMEOUT_EXPIRED) YieldProcessor();
  }
  glDeleteSync(sn.fence);
  const size_t fieldBytes = ((size_t)(nls + 1) * nc + nu + nv + nw) * 4, bytes = fieldBytes + S_COUNT * 8 + 16;
  glBindBuffer(GL_COPY_WRITE_BUFFER, sn.buf);
  const char* m = (const char*)glMapBufferRange(GL_COPY_WRITE_BUFFER, 0, bytes, GL_MAP_READ_BIT);
  if (m) {
    const float* fp = (const float*)m;
    out.f.nx = nx; out.f.ny = ny; out.f.nz = nz;
    out.f.phi.assign(fp, fp + (size_t)nls * nc); fp += (size_t)nls * nc; out.f.u.assign(fp, fp + nu); fp += nu; out.f.v.assign(fp, fp + nv); fp += nv;
    out.f.w.assign(fp, fp + nw); fp += nw; out.f.p.assign(fp, fp + nc);
    double s[S_COUNT]; memcpy(s, m + fieldBytes, S_COUNT * 8);
    int ic[4]; memcpy(ic, m + fieldBytes + S_COUNT * 8, 16);
    out.t = s[S_T]; out.dt = s[S_DT]; out.umaxL = s[S_UMAXL]; out.umaxA = s[S_UMAXA]; out.volTarget = s[S_VOLT]; out.volDrift = s[S_DRIFT];
    volTarget2 = s[S_VOLT2]; volDrift2 = s[S_DRIFT2];
    out.rn = s[S_RN]; out.steps = s[S_STEPS]; out.itMax = s[S_ITMAX]; out.itSum = s[S_ITSUM]; out.chunkSteps = s[S_NSTEP]; out.unconv = s[S_UNCONV];
    out.airCapped = ic[0]; out.phase = s[S_PHASE];
  }
  glUnmapBuffer(GL_COPY_WRITE_BUFFER);
  out.gpuMs = -1;
  if (sn.timed) {
    GLuint64 a = 0, b = 0;
    glGetQueryObjectui64v(sn.q0, GL_QUERY_RESULT, &a); glGetQueryObjectui64v(sn.q1, GL_QUERY_RESULT, &b);
    out.gpuMs = (b - a) * 1e-6; GLuint q[2] = { sn.q0, sn.q1 }; glDeleteQueries(2, q);
  }
  out.target = sn.target; out.tag = sn.tag;
  freeBufs.push_back(sn.buf); snaps.pop_front();
  t = out.t; volTarget = out.volTarget; stats.umax = out.umaxL; stats.dt = out.dt; stats.volDrift = out.volDrift;
  stats.steps = (long long)out.steps; stats.airCapped = out.airCapped; stats.pcgRes = out.rn;
  if (out.chunkSteps > 0) stats.pcgIters = (int)std::lround(out.itSum / out.chunkSteps);
  return true;
}

void GpuSolver3D::download(HostFields& f) {
  f.nx = nx; f.ny = ny; f.nz = nz;
  downloadRegion(oPHI, (size_t)nls * nc, f.phi); downloadRegion(oU, nu, f.u); downloadRegion(oV, nv, f.v); downloadRegion(oW, nw, f.w); downloadRegion(oP, nc, f.p);
}
double GpuSolver3D::liquidVolume(int which) {
  std::vector<double> phi; downloadRegion(oPHI + (size_t)(which == 1 && nls == 3 ? nc : 0), nc, phi);
  double V = 0; for (double p : phi) V += heavL(p, 1.5 * h);
  return V * h * h * h;
}
double GpuSolver3D::maxVelocityAll() { readVelocityStats(); return umaxA; }

void GpuSolver3D::profileStep(int pcgIters) {
  setParams(1e30, 1e30, false, pcgIters, false);
  glFinish();
  GLuint q0; glGenQueries(1, &q0); glQueryCounter(q0, GL_TIMESTAMP);
  profiling = true; profQ.clear();
  beforePressure(); for (int k = 1; k <= pcgIters; k++) pcgIteration(k); afterPressure();
  profiling = false; glFinish();
  GLuint64 prev = 0; glGetQueryObjectui64v(q0, GL_QUERY_RESULT, &prev);
  double tot[K_COUNT] = { 0 }; int cnt[K_COUNT] = { 0 };
  for (auto& e : profQ) { GLuint64 t1 = 0; glGetQueryObjectui64v(e.second, GL_QUERY_RESULT, &t1); tot[e.first] += (t1 - prev) * 1e-3; cnt[e.first]++; prev = t1; glDeleteQueries(1, &e.second); }
  glDeleteQueries(1, &q0);
  double all = 0; for (double x : tot) all += x;
  printf("  3D GPU profile %dx%dx%d, %d PCG iterations, %zu dispatches, %.2f ms:\n", nx, ny, nz, pcgIters, profQ.size(), all / 1000);
  for (int k = 0; k < K_COUNT; k++) if (cnt[k]) printf("    %-11s %4d x %7.1f us = %8.1f us\n", KN[k], cnt[k], tot[k] / cnt[k], tot[k]);
  fflush(stdout);
}

// ------------------------------------------------------------------ frames
Frame buildFrame3D(const HostFields& hf, const GpuSolver3D& S, double t, const Stats& st, double stepMs, double tilt, double tankX) {
  Frame f;
  const int nx = S.nx, ny = S.ny, nz = S.nz, k0 = nz / 2;
  f.t = t; f.nx = nx; f.ny = ny; f.nz = nz; f.W = S.W; f.H = S.H; f.D = nz == 1 ? 0.12 : S.D; // 2D section: rendered depth f.tilt = tilt; f.tankX = tankX;
  f.phi3.assign(hf.phi.begin(), hf.phi.end()); f.nls = S.nls; f.liquid2 = S.liquid2;
  auto U = [&](int i, int j, int k) { return hf.u[i + (size_t)(nx + 1) * (j + (size_t)ny * k)]; };
  auto V = [&](int i, int j, int k) { return hf.v[i + (size_t)nx * (j + (size_t)(ny + 1) * k)]; };
  auto Wv = [&](int i, int j, int k) { return hf.w[i + (size_t)nx * (j + (size_t)ny * k)]; };
  const size_t n2 = (size_t)nx * ny;
  f.phi.resize(n2); f.speed.resize(n2); f.vort.resize(n2); f.pres.resize(n2);
  std::vector<double> uc(n2), vc(n2);
  for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    const size_t c = i + (size_t)nx * j, c3 = c + n2 * k0;
    uc[c] = 0.5 * (U(i, j, k0) + U(i + 1, j, k0)); vc[c] = 0.5 * (V(i, j, k0) + V(i, j + 1, k0));
    const double wc = 0.5 * (Wv(i, j, k0) + Wv(i, j, k0 + 1));
    f.phi[c] = (float)(S.nls == 3 ? -hf.phi[c3 + 2 * n2 * nz] : hf.phi[c3]); f.pres[c] = (float)hf.p[c3]; // liquid contour
    f.speed[c] = (float)std::sqrt(uc[c] * uc[c] + vc[c] * vc[c] + wc * wc);
  }
  const double i2h = 0.5 / S.h;
  for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    const double vr = vc[std::min(i + 1, nx - 1) + (size_t)nx * j], vl = vc[std::max(i - 1, 0) + (size_t)nx * j];
    const double ut = uc[i + (size_t)nx * std::min(j + 1, ny - 1)], ub = uc[i + (size_t)nx * std::max(j - 1, 0)];
    f.vort[i + (size_t)nx * j] = (float)((vr - vl) * i2h - (ut - ub) * i2h);
  }
  // diagnostics over the whole volume
  double ke = 0, dmax = 0, dmaxL = 0;
  for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    const double a = 0.5 * (U(i, j, k) + U(i + 1, j, k)), b = 0.5 * (V(i, j, k) + V(i, j + 1, k)), c = 0.5 * (Wv(i, j, k) + Wv(i, j, k + 1));
    const size_t cc = i + n2 * k + (size_t)nx * j;
    const double wl = heavL(hf.phi[cc], 1.5 * S.h), wo = S.nls == 3 ? heavL(hf.phi[cc + n2 * nz], 1.5 * S.h) : 0.0;
    ke += (S.rhoL * wl + S.rhoO * wo) * (a * a + b * b + c * c);
    const double dv = std::fabs(U(i + 1, j, k) - U(i, j, k) + V(i, j + 1, k) - V(i, j, k) + Wv(i, j, k + 1) - Wv(i, j, k)) / S.h;
    dmax = std::max(dmax, dv);
    const bool liq = S.nls == 3 ? hf.phi[cc + 2 * n2 * nz] > 0 : hf.phi[cc] < 0;
    if (liq) dmaxL = std::max(dmaxL, dv);
  }
  f.ke = 0.5 * ke * S.h * S.h * S.h;
  f.divMax = dmaxL; f.divMaxAll = dmax; // liquid cells (air cells see the air-speed cap)
  f.front = 0;
  for (int i = nx - 1; i >= 0; i--) { double a = f.phi[i]; if (a < 0) { f.front = i == nx - 1 ? S.W : (i + 0.5 + a / (a - f.phi[i + 1])) * S.h; break; } }
  f.st = st; f.stepMs = stepMs;
  const double d = (S.volTarget + S.volTarget2) / (S.W * S.D);
  f.f1 = std::sqrt(PI * S.g / S.W * std::tanh(PI * d / S.W)) / (2 * PI);
  f.rhoL = S.rhoL; f.muL = S.muL; f.sigma = S.sigma;
  return f;
}

} // namespace tp
