// Two-phase flow tank — native Windows app.
//  * UI thread: Win32 controls + OpenGL 3.3 renderer (ray-traced tank, science views)
//  * simulation thread: CPU solver (OpenMP + AVX2) or GPU solver (OpenGL 4.3
//    compute shaders in the thread's own context, driven asynchronously)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <windowsx.h>
#include <commctrl.h>
#include <dwmapi.h>
#include <uxtheme.h>
#include <mmsystem.h>
#include <shellapi.h>
#include "gl_context.h"
#include "cpu_solver.h"
#include "gpu_solver.h"
#include "gpu_solver3d.h"
#include "runner.h"
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#pragma comment(lib, "winmm.lib")

using namespace tp;
using FramePtr = std::shared_ptr<Frame>;

// ======================================================================= helpers
static std::string exeDirA() {
  char buf[MAX_PATH]; GetModuleFileNameA(nullptr, buf, MAX_PATH);
  std::string s(buf); size_t p = s.find_last_of("\\/"); return p == std::string::npos ? "." : s.substr(0, p);
}
static std::string readText(const std::string& name) { return loadShaderSource(name); }
static std::wstring widen(const std::string& s) {
  if (s.empty()) return L"";
  int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
  std::wstring w(n, 0); MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &w[0], n); return w;
}
static uint32_t crc32(const uint8_t* d, size_t n, uint32_t c = 0xFFFFFFFFu) {
  static uint32_t T[256]; static bool init = false;
  if (!init) { for (uint32_t i = 0; i < 256; i++) { uint32_t x = i; for (int k = 0; k < 8; k++) x = (x & 1) ? 0xEDB88320u ^ (x >> 1) : x >> 1; T[i] = x; } init = true; }
  for (size_t i = 0; i < n; i++) c = T[(c ^ d[i]) & 255] ^ (c >> 8);
  return c;
}
// minimal PNG writer (stored deflate blocks), rgb rows top to bottom
static bool writePNG(const std::string& path, int w, int h, const std::vector<uint8_t>& rgb) {
  std::vector<uint8_t> raw; raw.reserve((size_t)(w * 3 + 1) * h);
  for (int y = 0; y < h; y++) { raw.push_back(0); raw.insert(raw.end(), rgb.begin() + (size_t)y * w * 3, rgb.begin() + (size_t)(y + 1) * w * 3); }
  std::vector<uint8_t> z = { 0x78, 0x01 };
  uint32_t a = 1, b = 0;
  for (uint8_t v : raw) { a = (a + v) % 65521; b = (b + a) % 65521; }
  for (size_t pos = 0; pos < raw.size();) {
    size_t n = std::min<size_t>(65535, raw.size() - pos); bool last = pos + n == raw.size();
    z.push_back(last ? 1 : 0); z.push_back(n & 255); z.push_back((n >> 8) & 255); z.push_back(~n & 255); z.push_back((~n >> 8) & 255);
    z.insert(z.end(), raw.begin() + pos, raw.begin() + pos + n); pos += n;
  }
  uint32_t ad = (b << 16) | a; for (int s = 24; s >= 0; s -= 8) z.push_back((ad >> s) & 255);
  std::ofstream f(path, std::ios::binary); if (!f) return false;
  const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 }; f.write((const char*)sig, 8);
  auto chunk = [&](const char* type, const std::vector<uint8_t>& d) {
    uint8_t len[4] = { uint8_t(d.size() >> 24), uint8_t(d.size() >> 16), uint8_t(d.size() >> 8), uint8_t(d.size()) };
    f.write((const char*)len, 4);
    std::vector<uint8_t> td(type, type + 4); td.insert(td.end(), d.begin(), d.end());
    f.write((const char*)td.data(), td.size());
    uint32_t c = crc32(td.data(), td.size()) ^ 0xFFFFFFFFu;
    uint8_t cc[4] = { uint8_t(c >> 24), uint8_t(c >> 16), uint8_t(c >> 8), uint8_t(c) }; f.write((const char*)cc, 4);
  };
  std::vector<uint8_t> ihdr = { uint8_t(w >> 24), uint8_t(w >> 16), uint8_t(w >> 8), uint8_t(w), uint8_t(h >> 24), uint8_t(h >> 16), uint8_t(h >> 8), uint8_t(h), 8, 2, 0, 0, 0 };
  chunk("IHDR", ihdr); chunk("IDAT", z); chunk("IEND", {});
  return true;
}

// ======================================================================= simulation thread
enum Backend { BK_AUTO = 0, BK_CPU = 1, BK_GPU = 2 };
struct SimControls {
  double tilt = 0, amp = 0, ratio = 1; Mouse mouse; bool running = true;
  double stopAt = 0;   // > 0: stop computing at this simulated time (offline runs)
  bool offline = false; // compute as fast as possible, not paced to real time
};

class SimThread {
 public:
  std::mutex m;
  std::deque<FramePtr> out;
  SimControls ctl;
  bool resetPending = false; RunOptions resetOpt; int resetBackend = BK_AUTO; int resetGen = 0;
  std::atomic<bool> quit{ false };
  // Offline runs queue seconds of GPU work, and any GL call of the UI thread would wait behind it.
  // The UI asks for a preview (previewReq); the simulation then stops queueing, and once its queue
  // has drained it reports gpuIdle, the UI draws and clears previewReq.
  std::atomic<bool> previewReq{ false }, gpuIdle{ true };
  // status (guarded by m)
  std::string error, backendName, gpuName, gpuWhy;
  bool gpuOk = false;
  int gen = 0;
  std::thread th;

  void start() { th = std::thread([this] { run(); }); }
  void stop() { quit = true; if (th.joinable()) th.join(); }
  void requestReset(const RunOptions& o, int backend, int g) {
    std::lock_guard<std::mutex> lk(m); resetPending = true; resetOpt = o; resetBackend = backend; resetGen = g;
  }

 private:
  // GPU pipeline state
  std::unique_ptr<GpuSolver> G;
  std::unique_ptr<GpuSolver3D> G3;
  std::unique_ptr<Runner> R;
  int curGen = 0; int nextFrame = 1, frameIndex = 0; double dtEst = 1e-3; int iters = 30;
  double wallStart = -1, tKnown = 0, lastLive = 0; double gpuStepMs = 0; bool useGpu = false;

  void emit(Frame&& f) {
    if (const char* lp = getenv("TP_LOG")) { if (FILE* fl = fopen(lp, "a")) { fprintf(fl, "t=%.4f rec=%d divLiq=%.3e divAll=%.3e capped=%d drift=%.3e pcg=%d dt=%.3e umax=%.3f\n", f.t, (int)f.record, f.divMax, f.divMaxAll, f.st.airCapped, f.st.volDrift, f.st.pcgIters, f.st.dt, f.st.umax); fclose(fl); } }
    FramePtr p = std::make_shared<Frame>(std::move(f));
    std::lock_guard<std::mutex> lk(m);
    if (curGen != gen) return;
    out.push_back(p);
    while (out.size() > 600) out.pop_front(); // UI stalled: drop oldest
  }
  void setError(const std::string& e) {
    if (const char* lp = getenv("TP_LOG")) { if (FILE* fl = fopen(lp, "a")) { fprintf(fl, "ERROR %s\n", e.c_str()); fclose(fl); } }
    std::lock_guard<std::mutex> lk(m); error = e;
  }

  void doReset(const RunOptions& o, int backend) {
    G.reset(); G3.reset(); R.reset();
    nextFrame = 1; frameIndex = 1; dtEst = 1e-3; iters = 60; wallStart = -1; tKnown = 0; lastLive = 0; gpuStepMs = 0;
    if (o.nz > 1 || o.liquid2 >= 0) { // 3D or three-phase: GPU 3D solver (one depth cell for a 2D section)
      if (!gpuOk) throw std::runtime_error("3D and two-liquid runs need the GPU solver (OpenGL 4.3 compute), which is unavailable: " + gpuWhy);
      G3 = std::make_unique<GpuSolver3D>(o.nx, o.ny, o.nz, 0.6, o.liquid, o.liquid2);
      G3->load(makeScene3D(o.scene, o.nx, o.ny, o.nz, G3->h, o.liquid2));
      HostFields hf; G3->download(hf);
      Frame f = buildFrame3D(hf, *G3, 0, G3->stats, 0, 0, 0);
      f.record = true; f.index = 0;
      { std::lock_guard<std::mutex> lk(m); backendName = std::string(o.nz > 1 ? "GPU 3D" : "GPU 2D section") + (o.liquid2 >= 0 ? ", 3 phases" : "") + " (OpenGL compute)"; error.clear(); }
      emit(std::move(f));
      return;
    }
    useGpu = backend == BK_GPU || (backend == BK_AUTO && o.nx * o.ny >= 192 * 120);
    if (useGpu && !gpuOk) useGpu = false;
    std::string name;
    if (useGpu) {
      try {
        G = std::make_unique<GpuSolver>(o.nx, o.ny, 0.6, o.liquid);
        SceneInit si = makeScene(o.scene, o.nx, o.ny, G->h);
        G->load(si.phi, si.u, si.v, 40);
        G->sloshAmp = si.sloshAmp; G->sloshRatio = si.sloshRatio;
        HostFields hf; G->download(hf);
        Frame f = Runner::buildFrame(hf, *G, 0, G->stats, 0, 0, 0, Runner::naturalFrequencyOf(*G) / (2 * PI));
        f.record = true; f.index = 0;
        nextFrame = 1; frameIndex = 1; dtEst = 1e-3; iters = 30; wallStart = -1; tKnown = 0; lastLive = 0; gpuStepMs = 0;
        name = "GPU (OpenGL compute)";
        { std::lock_guard<std::mutex> lk(m); backendName = name; error.clear(); }
        emit(std::move(f));
        return;
      } catch (std::exception& e) {
        G.reset(); useGpu = false;
        setError(std::string("GPU solver unavailable, using the CPU: ") + e.what());
      }
    }
    R = std::make_unique<Runner>();
    R->reset(o, [](int nx, int ny, double W, int liq) { return std::unique_ptr<Solver>(new CpuSolver(nx, ny, W, liq)); });
    char b[96]; snprintf(b, sizeof b, "CPU (%d threads, AVX2)", numThreads());
    std::lock_guard<std::mutex> lk(m); backendName = b;
  }

  // asynchronous GPU driving (2D or 3D solver); make(snapshot) builds the frame
  template <class T, class Make> void gpuAdvance(T* G, const SimControls& c, Make&& make) {
    const double frameDt = 1.0 / 30, now = wallMs();
    G->tilt = c.tilt; G->sloshAmp = c.amp; G->sloshRatio = c.ratio; G->mouse = c.mouse;
    if (c.running) {
      if (wallStart < 0) wallStart = now - tKnown * 1000;
      const double wallT = (now - wallStart) / 1000;
      const int maxPending = c.offline ? 2 : 3;
      while (!(c.offline && previewReq) && G->pendingSnapshots() < maxPending) {
        const double target = nextFrame * frameDt;
        if (c.stopAt > 0 && target > c.stopAt + 1e-9) break; // offline run complete
        if (!c.offline && target > wallT + 0.1) break; // never more than 0.1 s ahead of real time
        // Steps issued after the GPU reaches the target exit at once, so a generous count is cheap; a
        // chunk that falls short of its target loses that frame, which an offline run must not do.
        int n = c.offline ? (int)std::ceil(frameDt / dtEst * 2.0) + 4 : (int)std::ceil(frameDt / dtEst * 1.15) + 1;
        n = std::min(n, 400);
        G->advance(n, iters, target);
        G->requestSnapshot(target, nextFrame);
        glFlush(); // submit now: the queue may then sit idle (offline preview), and unflushed commands never run
        nextFrame++;
      }
    } else wallStart = -1;
    GpuSnapshot sn;
    bool any = false;
    while (G->pollSnapshot(sn, false)) {
      any = true;
      tKnown = sn.t;
      if (sn.chunkSteps > 0) {
        dtEst = std::max(1e-5, frameDt / sn.chunkSteps);
        iters = (int)std::min(100.0, std::max(12.0, sn.itMax * 1.5 + 8 + (sn.unconv > 0 ? 15 : 0)));
        if (sn.gpuMs > 0) gpuStepMs = sn.gpuMs / sn.chunkSteps;
      }
      Stats st = G->stats; st.msTotal = gpuStepMs;
      Frame f = make(sn, st);
      f.record = std::fabs(sn.t - sn.target) < 1e-7;
      f.index = f.record ? frameIndex++ : -1;
      if (!std::isfinite(sn.umaxL) || sn.umaxL > 1e3) throw std::runtime_error("simulation diverged");
      emit(std::move(f));
    }
    gpuIdle = G->pendingSnapshots() == 0; // the snapshot ends each chunk, so none pending = no GPU work queued
    if (c.running && wallStart >= 0) { // keep the real-time clock honest when slower than real time
      const double wallT = (wallMs() - wallStart) / 1000;
      if (wallT > tKnown + 0.3) wallStart = wallMs() - (tKnown + 0.3) * 1000;
    }
    if (!any) Sleep(1);
  }

  void run() {
    timeBeginPeriod(1);
#ifdef _OPENMP
    omp_set_num_threads(std::max(1, std::min(4, (int)std::thread::hardware_concurrency() / 2)));
#endif
    { // GPU context for the compute solver (this thread only)
      std::string why;
      bool ok = createHiddenGLContext();
      if (ok) ok = GpuSolver::available(&why); else why = "cannot create an OpenGL 4.3 context";
      std::lock_guard<std::mutex> lk(m);
      gpuOk = ok; gpuWhy = why; if (ok) gpuName = glRendererString();
    }
    while (!quit) {
      MSG msg; while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessage(&msg); }
      SimControls c; bool doR = false; RunOptions o; int bk = 0;
      { std::lock_guard<std::mutex> lk(m);
        c = ctl;
        if (resetPending) { doR = true; o = resetOpt; bk = resetBackend; resetPending = false; gen = resetGen; curGen = gen; out.clear(); } }
      try {
        if (doR) doReset(o, bk);
        if (G) gpuAdvance(G.get(), c, [&](const GpuSnapshot& sn, const Stats& st) {
          return Runner::buildFrame(sn.f, *G, sn.t, st, gpuStepMs, c.tilt, c.amp * std::sin(sn.phase), Runner::naturalFrequencyOf(*G) / (2 * PI)); });
        else if (G3) gpuAdvance(G3.get(), c, [&](const GpuSnapshot& sn, const Stats& st) {
          return buildFrame3D(sn.f, *G3, sn.t, st, gpuStepMs, c.tilt, c.amp * std::sin(sn.phase)); });
        else if (R) {
          gpuIdle = true; // the CPU back end queues no GPU work
          if (!c.running) { R->pauseClock(); Sleep(15); continue; }
          if (c.stopAt > 0 && R->sim->t >= c.stopAt - 1e-9) { Sleep(15); continue; } // offline run complete
          R->speedCap = c.offline ? 1e9 : 1;
          R->tilt = c.tilt; R->sloshAmp = c.amp; R->sloshRatio = c.ratio; R->sim->mouse = c.mouse;
          bool any = false;
          R->advance(30, [&](Frame&& f) { any = true; emit(std::move(f)); });
          if (!any) Sleep(2);
        } else Sleep(10);
      } catch (std::exception& e) {
        setError(std::string("Simulation stopped: ") + e.what() + " - press Restart.");
        G.reset(); G3.reset(); R.reset();
      }
    }
    G.reset(); G3.reset(); R.reset();
    destroyHiddenGLContext();
    timeEndPeriod(1);
  }
};

// ======================================================================= renderer
struct Cam { double yaw = 0.30, pitch = 0.17, dist = 1.32, target[3] = { 0, 0.17, 0 }; };
static Cam defaultCam(bool is3D) { Cam c; if (is3D) { c.yaw = 0.62; c.pitch = 0.48; c.dist = 1.40; c.target[1] = 0.12; } return c; }
struct CamXf { float pos[3], basis[9], tanFov, shift[2]; double r[3], u[3], f[3]; };
struct TankXf { float rot[9], pos[3]; double c, s; };
struct Look { float absorb[3], scatter, scatCol[3], ior; };
static const double TANK_DEPTH = 0.12, GLASS_BASE = 0.012;

// liquid 2: mineral oil (amber), silicone oil (water-clear), fluorinated oil (dyed magenta)
static Look liquid2Look(int l2) {
  Look L; L.scatter = 0.2f; L.scatCol[0] = 0.9f; L.scatCol[1] = 0.7f; L.scatCol[2] = 0.3f;
  if (l2 == 1) { L.absorb[0] = 0.25f; L.absorb[1] = 0.22f; L.absorb[2] = 0.45f; L.ior = 1.403f; L.scatter = 0.05f; L.scatCol[0] = 0.8f; L.scatCol[1] = 0.8f; L.scatCol[2] = 0.8f; }
  else if (l2 == 2) { L.absorb[0] = 1.5f; L.absorb[1] = 22.0f; L.absorb[2] = 2.5f; L.ior = 1.31f; L.scatter = 0.15f; L.scatCol[0] = 0.7f; L.scatCol[1] = 0.2f; L.scatCol[2] = 0.6f; }
  else { L.absorb[0] = 1.0f; L.absorb[1] = 3.2f; L.absorb[2] = 14.0f; L.ior = 1.47f; }
  return L;
}
static Look liquidLook(int liq, double dye) {
  Look L;
  auto set = [&](float a0, float a1, float a2, float sc, float c0, float c1, float c2, float ior) {
    L.absorb[0] = a0; L.absorb[1] = a1; L.absorb[2] = a2; L.scatter = sc; L.scatCol[0] = c0; L.scatCol[1] = c1; L.scatCol[2] = c2; L.ior = ior;
  };
  float d = (float)dye;
  if (liq == 1) set(1.2f + 25 * d, 3.0f + 45 * d, 9 + 90 * d, 0.4f, 0.9f, 0.7f, 0.3f, 1.47f);
  else if (liq == 2) set(0.4f + 14 * d, 0.08f + 4 * d, 0.05f + 1 * d, 0.2f, 0.5f, 0.7f, 0.8f, 1.473f);
  else set(0.45f + 16 * d, 0.065f + 5.5f * d, 0.02f + 0.8f * d, 0.15f + 0.6f * d, 0.12f, 0.35f, 0.55f, 1.333f);
  return L;
}
static void norm3(double* a) { double l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); a[0] /= l; a[1] /= l; a[2] /= l; }
static void cross3(const double* a, const double* b, double* o) { o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0]; }
static CamXf cameraXf(const Cam& c) {
  CamXf x; const double cp = std::cos(c.pitch), sp = std::sin(c.pitch);
  double pos[3] = { c.target[0] + c.dist * cp * std::sin(c.yaw), c.target[1] + c.dist * sp, c.target[2] + c.dist * cp * std::cos(c.yaw) };
  double f[3] = { c.target[0] - pos[0], c.target[1] - pos[1], c.target[2] - pos[2] }; norm3(f);
  double up[3] = { 0, 1, 0 }, r[3], u[3]; cross3(f, up, r); norm3(r); cross3(r, f, u);
  for (int i = 0; i < 3; i++) { x.pos[i] = (float)pos[i]; x.basis[i] = (float)r[i]; x.basis[3 + i] = (float)u[i]; x.basis[6 + i] = (float)-f[i]; x.r[i] = r[i]; x.u[i] = u[i]; x.f[i] = f[i]; }
  x.tanFov = (float)std::tan(17 * PI / 180); x.shift[0] = 0; x.shift[1] = -0.06f;
  return x;
}
static TankXf tankXf(double W, double tilt, double tankX) {
  TankXf t; const double c = std::cos(tilt), s = std::sin(tilt);
  float rot[9] = { (float)c, (float)s, 0, (float)-s, (float)c, 0, 0, 0, 1 };
  memcpy(t.rot, rot, sizeof rot);
  const double lift = 0.5 * W * std::fabs(s);
  t.pos[0] = (float)(tankX - c * 0.5 * W); t.pos[1] = (float)(GLASS_BASE + lift - s * 0.5 * W); t.pos[2] = 0;
  t.c = c; t.s = s; return t;
}

class Renderer {
 public:
  GLuint progUp = 0, progRay = 0, progRay3 = 0, progSci = 0, vao = 0, vbo = 0;
  GLuint tex3A = 0, tex3B = 0; int n3[3] = { 0, 0, 0 }; const Frame* up3A = nullptr; const Frame* up3B = nullptr;
  GLuint texA = 0, texB = 0, texF = 0, texPhi1 = 0, texHi = 0, fboHi = 0, texOut = 0, fboOut = 0;
  int nx = 0, ny = 0, hiW = 0, hiH = 0, outW = 0, outH = 0;
  const Frame* upA = nullptr; const Frame* upB = nullptr; const Frame* upF = nullptr; const Frame* upP1 = nullptr; int upMode = -1;

  bool init(std::string& err) {
    std::string vs = readText("quad.vert"), fu = readText("upsample.frag"), fr = readText("raytrace.frag"), fs = readText("science.frag");
    if (vs.empty() || fu.empty() || fr.empty() || fs.empty()) { err = "render shaders are neither embedded nor in shaders\\"; return false; }
    progUp = compileProgram(vs, fu, &err); if (!progUp) return false;
    progRay = compileProgram(vs, fr, &err); if (!progRay) return false;
    { std::string f3 = fr; size_t p = f3.find("#version 330 core"); f3.insert(f3.find('\n', p) + 1, "#define PHI3D\n");
      progRay3 = compileProgram(vs, f3, &err); if (!progRay3) return false; }
    progSci = compileProgram(vs, fs, &err); if (!progSci) return false;
    const float quad[8] = { -1, -1, 1, -1, -1, 1, 1, 1 };
    glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    glGenBuffers(1, &vbo); glBindBuffer(GL_ARRAY_BUFFER, vbo); glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    return true;
  }
  static GLuint makeTex(int w, int h, GLenum ifmt, GLenum fmt, GLenum type, GLint filter) {
    GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, ifmt, w, h, 0, fmt, type, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return t;
  }
  void ensureSize(int nx_, int ny_) {
    if (nx_ == nx && ny_ == ny) return;
    GLuint old[5] = { texA, texB, texF, texPhi1, texHi }; glDeleteTextures(5, old);
    if (fboHi) glDeleteFramebuffers(1, &fboHi);
    nx = nx_; ny = ny_;
    texA = makeTex(nx, ny, GL_R32F, GL_RED, GL_FLOAT, GL_LINEAR); texB = makeTex(nx, ny, GL_R32F, GL_RED, GL_FLOAT, GL_LINEAR);
    texF = makeTex(nx, ny, GL_R32F, GL_RED, GL_FLOAT, GL_LINEAR); texPhi1 = makeTex(nx, ny, GL_R32F, GL_RED, GL_FLOAT, GL_LINEAR);
    int S = std::max(1, std::min(4, 2048 / nx)); hiW = nx * S; hiH = ny * S;
    texHi = makeTex(hiW, hiH, GL_R32F, GL_RED, GL_FLOAT, GL_LINEAR);
    glGenFramebuffers(1, &fboHi); glBindFramebuffer(GL_FRAMEBUFFER, fboHi);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texHi, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    upA = upB = upF = upP1 = nullptr;
  }
  void ensureOut(int w, int h) {
    if (w == outW && h == outH) return;
    if (texOut) glDeleteTextures(1, &texOut);
    if (fboOut) glDeleteFramebuffers(1, &fboOut);
    outW = w; outH = h;
    texOut = makeTex(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_LINEAR);
    glGenFramebuffers(1, &fboOut); glBindFramebuffer(GL_FRAMEBUFFER, fboOut);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texOut, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
  }
  void upload(GLuint tex, const std::vector<float>& d) {
    glBindTexture(GL_TEXTURE_2D, tex); glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, nx, ny, GL_RED, GL_FLOAT, d.data());
  }
  void bindTex(int unit, GLuint tex, GLuint prog, const char* name) {
    glActiveTexture(GL_TEXTURE0 + unit); glBindTexture(GL_TEXTURE_2D, tex); glUniform1i(glGetUniformLocation(prog, name), unit);
  }
  // render into the offscreen target (w x h), then blit to the window (winW x winH)
  void drawReal(const Frame& a, const Frame& b, float alpha, const CamXf& cam, const Look& L, const TankXf& T, int w, int h, float timeSeed) {
    ensureSize(a.nx, a.ny); ensureOut(w, h);
    if (upA != &a) { upload(texA, a.phi); upA = &a; }
    if (upB != &b) { upload(texB, b.phi); upB = &b; }
    glUseProgram(progUp);
    glBindFramebuffer(GL_FRAMEBUFFER, fboHi); glViewport(0, 0, hiW, hiH);
    bindTex(0, texA, progUp, "uA"); bindTex(1, texB, progUp, "uB");
    glUniform1f(glGetUniformLocation(progUp, "uMix"), alpha);
    glUniform2i(glGetUniformLocation(progUp, "uN"), nx, ny);
    glUniform2f(glGetUniformLocation(progUp, "uHi"), (float)hiW, (float)hiH);
    glBindVertexArray(vao); glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    GLuint p = progRay; glUseProgram(p);
    glBindFramebuffer(GL_FRAMEBUFFER, fboOut); glViewport(0, 0, w, h);
    bindTex(0, texHi, p, "uPhi");
    glUniform2f(glGetUniformLocation(p, "uPhiTexel"), 1.0f / hiW, 1.0f / hiH);
    glUniform3f(glGetUniformLocation(p, "uTank"), (float)a.W, (float)a.H, (float)TANK_DEPTH);
    glUniformMatrix3fv(glGetUniformLocation(p, "uTankRot"), 1, GL_FALSE, T.rot);
    glUniform3fv(glGetUniformLocation(p, "uTankPos"), 1, T.pos);
    glUniform3fv(glGetUniformLocation(p, "uCamPos"), 1, cam.pos);
    glUniformMatrix3fv(glGetUniformLocation(p, "uCam"), 1, GL_FALSE, cam.basis);
    glUniform1f(glGetUniformLocation(p, "uTanFov"), cam.tanFov);
    glUniform2f(glGetUniformLocation(p, "uShift"), cam.shift[0], cam.shift[1]);
    glUniform2f(glGetUniformLocation(p, "uRes"), (float)w, (float)h);
    glUniform3fv(glGetUniformLocation(p, "uAbsorb"), 1, L.absorb);
    glUniform1f(glGetUniformLocation(p, "uScatter"), L.scatter);
    glUniform3fv(glGetUniformLocation(p, "uScatCol"), 1, L.scatCol);
    glUniform1f(glGetUniformLocation(p, "uIor"), L.ior);
    glUniform1f(glGetUniformLocation(p, "uMinStep"), (float)(0.3 * a.W / a.nx));
    glUniform1f(glGetUniformLocation(p, "uTime"), timeSeed);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
  }
  static GLuint makeTex3(int w, int h, int d) {
    GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_3D, t);
    glTexImage3D(GL_TEXTURE_3D, 0, 0x8815 /* GL_RGB32F */, w, h, d, 0, GL_RGB, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    return t;
  }
  std::vector<float> rgb;
  void upload3(GLuint tex, const Frame& f) {
    const size_t n = (size_t)f.nx * f.ny * f.nz; rgb.resize(3 * n);
    for (size_t c = 0; c < n; c++) {
      if (f.nls == 3) { rgb[3 * c] = f.phi3[c]; rgb[3 * c + 1] = f.phi3[n + c]; rgb[3 * c + 2] = f.phi3[2 * n + c]; }
      else { rgb[3 * c] = f.phi3[c]; rgb[3 * c + 1] = 1e3f; rgb[3 * c + 2] = -f.phi3[c]; }
    }
    glBindTexture(GL_TEXTURE_3D, tex); glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, f.nx, f.ny, f.nz, GL_RGB, GL_FLOAT, rgb.data());
  }
  // 3D: ray march the volume level set (blended between two frames)
  void drawReal3(const Frame& a, const Frame& b, float alpha, const CamXf& cam, const Look& L, const Look& L2, const TankXf& T, int w, int h, float timeSeed) {
    ensureOut(w, h);
    if (a.nx != n3[0] || a.ny != n3[1] || a.nz != n3[2]) {
      GLuint old[2] = { tex3A, tex3B }; glDeleteTextures(2, old);
      tex3A = makeTex3(a.nx, a.ny, a.nz); tex3B = makeTex3(a.nx, a.ny, a.nz);
      n3[0] = a.nx; n3[1] = a.ny; n3[2] = a.nz; up3A = up3B = nullptr;
    }
    if (up3A != &a) { upload3(tex3A, a); up3A = &a; }
    if (up3B != &b) { upload3(tex3B, b); up3B = &b; }
    GLuint p = progRay3; glUseProgram(p);
    glBindFramebuffer(GL_FRAMEBUFFER, fboOut); glViewport(0, 0, w, h);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_3D, tex3A); glUniform1i(glGetUniformLocation(p, "uPhi3"), 0);
    glActiveTexture(GL_TEXTURE0 + 1); glBindTexture(GL_TEXTURE_3D, tex3B); glUniform1i(glGetUniformLocation(p, "uPhi3B"), 1);
    glUniform1f(glGetUniformLocation(p, "uMix3"), alpha);
    glUniform3f(glGetUniformLocation(p, "uPhi3Texel"), 1.0f / a.nx, 1.0f / a.ny, 1.0f / a.nz);
    glUniform3f(glGetUniformLocation(p, "uTank"), (float)a.W, (float)a.H, (float)a.D);
    glUniformMatrix3fv(glGetUniformLocation(p, "uTankRot"), 1, GL_FALSE, T.rot);
    glUniform3fv(glGetUniformLocation(p, "uTankPos"), 1, T.pos);
    glUniform3fv(glGetUniformLocation(p, "uCamPos"), 1, cam.pos);
    glUniformMatrix3fv(glGetUniformLocation(p, "uCam"), 1, GL_FALSE, cam.basis);
    glUniform1f(glGetUniformLocation(p, "uTanFov"), cam.tanFov);
    glUniform2f(glGetUniformLocation(p, "uShift"), cam.shift[0], cam.shift[1]);
    glUniform2f(glGetUniformLocation(p, "uRes"), (float)w, (float)h);
    glUniform3fv(glGetUniformLocation(p, "uAbsorb"), 1, L.absorb);
    glUniform1f(glGetUniformLocation(p, "uScatter"), L.scatter);
    glUniform3fv(glGetUniformLocation(p, "uScatCol"), 1, L.scatCol);
    glUniform1f(glGetUniformLocation(p, "uIor"), L.ior);
    glUniform3fv(glGetUniformLocation(p, "uAbsorb2"), 1, L2.absorb);
    glUniform1f(glGetUniformLocation(p, "uScatter2"), L2.scatter);
    glUniform3fv(glGetUniformLocation(p, "uScatCol2"), 1, L2.scatCol);
    glUniform1f(glGetUniformLocation(p, "uIor2"), L2.ior);
    glUniform1f(glGetUniformLocation(p, "uMinStep"), (float)(0.25 * a.W / a.nx));
    glUniform1f(glGetUniformLocation(p, "uTime"), timeSeed);
    glBindVertexArray(vao); glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glActiveTexture(GL_TEXTURE0);
  }
  void drawSci(const Frame& f, int mode, float r0, float r1, const float rect[4], int w, int h) {
    ensureSize(f.nx, f.ny); ensureOut(w, h);
    const std::vector<float>& fld = mode == 1 ? f.vort : mode == 2 ? f.speed : f.pres;
    if (upF != &f || upMode != mode) { upload(texF, fld); upF = &f; upMode = mode; }
    if (upP1 != &f) { upload(texPhi1, f.phi); upP1 = &f; }
    GLuint p = progSci; glUseProgram(p);
    glBindFramebuffer(GL_FRAMEBUFFER, fboOut); glViewport(0, 0, w, h);
    bindTex(0, texF, p, "uField"); bindTex(1, texPhi1, p, "uPhiRaw");
    glUniform1i(glGetUniformLocation(p, "uMode"), mode == 1 ? 1 : 0);
    glUniform2f(glGetUniformLocation(p, "uRange"), r0, r1);
    glUniform4f(glGetUniformLocation(p, "uRect"), rect[0], rect[1], rect[2], rect[3]);
    glBindVertexArray(vao); glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
  }
  void present(int winW, int winH) {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fboOut); glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glViewport(0, 0, winW, winH);
    glBlitFramebuffer(0, 0, outW, outH, 0, 0, winW, winH, GL_COLOR_BUFFER_BIT, GL_LINEAR);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
  }
  std::vector<uint8_t> readOut() { // rgb, top row first
    std::vector<uint8_t> px((size_t)outW * outH * 4), rgb((size_t)outW * outH * 3);
    glBindFramebuffer(GL_FRAMEBUFFER, fboOut); glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, outW, outH, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    for (int y = 0; y < outH; y++) for (int x = 0; x < outW; x++)
      for (int k = 0; k < 3; k++) rgb[((size_t)y * outW + x) * 3 + k] = px[((size_t)(outH - 1 - y) * outW + x) * 4 + k];
    return rgb;
  }
};

// ======================================================================= UI
enum {
  ID_SCENE = 101, ID_LIQUID, ID_GRID, ID_BACKEND, ID_RESET, ID_RUN, ID_TILT, ID_AMP, ID_FREQ, ID_VIEW, ID_DYE, ID_SCALE,
  ID_LIQUID2 = 140, ID_LENGTH, ID_PROGRESS,
  ID_STATS = 113, ID_LEGEND, ID_LIVE, ID_REPLAY, ID_PSPEED, ID_TIMELINE, ID_TLABEL, ID_STATUS, ID_TILTV, ID_AMPV, ID_FREQV, ID_DYEV, ID_SCALEV,
};
// 2D grids first, then 3D tanks (0.6 m wide; depth = nz*h). The "deep" tanks are 0.3 m deep so the
// flow across the depth is plainly visible; the "slim" ones are the original 0.15 m tank.
static const int GRIDS[][3] = { {96, 60, 1}, {128, 80, 1}, {192, 120, 1}, {256, 160, 1}, {384, 240, 1}, {512, 320, 1},
  {48, 30, 24}, {64, 40, 32}, {96, 60, 48}, {64, 40, 16}, {96, 60, 24}, {128, 80, 32},
  {768, 480, 1}, {112, 70, 56}, {128, 80, 64}, {160, 100, 80} };
static const wchar_t* GRID_NAMES[] = { L"96 \u00D7 60 (fast)", L"128 \u00D7 80", L"192 \u00D7 120", L"256 \u00D7 160", L"384 \u00D7 240", L"512 \u00D7 320 (slow)",
  L"3D deep 48\u00D730\u00D724 (interactive)", L"3D deep 64\u00D740\u00D732 (fine)", L"3D deep 96\u00D760\u00D748 (very fine, replay)",
  L"3D slim 64\u00D740\u00D716", L"3D slim 96\u00D760\u00D724 (replay)", L"3D slim 128\u00D780\u00D732 (replay)",
  L"2D 768 \u00D7 480 (offline)", L"3D deep 112\u00D770\u00D756 (offline)", L"3D deep 128\u00D780\u00D764 (offline)",
  L"3D deep 160\u00D7100\u00D780 (offline, large GPU)" };
// Offline grids are too slow to watch live: the run is computed without interaction for the chosen
// length, with a progress bar, and then played back.
static const bool GRID_OFFLINE[] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1 };
static const double OFFLINE_LENGTHS[] = { 1, 2, 3, 5, 8 };
static const int NUM_GRIDS = (int)(sizeof(GRIDS) / sizeof(GRIDS[0])), GRID_3D_DEFAULT = 6;
static_assert(sizeof(GRID_OFFLINE) / sizeof(GRID_OFFLINE[0]) == sizeof(GRIDS) / sizeof(GRIDS[0]), "one flag per grid");
static const COLORREF C_BG = RGB(22, 24, 28), C_PANEL = RGB(30, 33, 38), C_TEXT = RGB(225, 228, 233), C_MUTE = RGB(150, 157, 167);

struct App {
  HINSTANCE inst = nullptr; HWND hwnd = nullptr, view = nullptr; HDC viewDC = nullptr; HGLRC rc = nullptr;
  HFONT font = nullptr, fontBold = nullptr, fontMono = nullptr, fontSmall = nullptr; HBRUSH brPanel = nullptr, brBg = nullptr;
  float dpi = 1;
  std::map<int, HWND> ctl; std::vector<std::pair<HWND, RECT>> layoutItems;
  Renderer R; bool glOk = false; std::string glErr;
  SimThread sim;
  // state
  std::vector<FramePtr> frames; FramePtr live; size_t memBytes = 0;
  bool replay = false, playing = false, running = true, dirty = true; double playT = 0, playSpeed = 1;
  int view3 = 0; double dye = 0.35, scale = 0.8; Cam cam; bool camIs3D = false; int gen = 0;
  // offline run: computed without interaction to offlineT, then played back
  bool offline = false, offlineDone = false; double offlineT = 3, offlineWall0 = 0, lastPreview = 0, lastProgressWall = 0;
  double rateT = 0, rateWall = 0, rate = 0; double lastStatsUi = 0, lastWall = 0;
  float legend[3] = { 0, 0, 1 }; int legendMode = 0;
  // drag
  enum { DRAG_NONE, DRAG_ORBIT, DRAG_STIR } drag = DRAG_NONE; int dx0 = 0, dy0 = 0; double stirX = 0, stirY = 0, stirVx = 0, stirVy = 0, stirT = 0;
  // command line
  std::string shotPath; double shotAfter = 8; double startWall = 0; bool shotDone = false;
  // --record DIR: once the simulation reaches recUntil, replay [recFrom, recUntil] at recFps (simulated time)
  // and write each rendered view as DIR/fNNNN.ppm; recOrbit turns the camera (rad per simulated second)
  std::string recDir; double recFrom = 0, recUntil = 3, recFps = 25, recOrbit = 0, recScale = 0.5; bool recStarted = false; int recK = 0;
  std::string backendNameCached; std::string errorShown;

  int S(int v) const { return (int)std::lround(v * dpi); }
  HWND get(int id) { return ctl[id]; }

  // ---- control creation helpers
  HWND add(const wchar_t* cls, const wchar_t* text, DWORD style, int id, HFONT f = nullptr) {
    HWND h = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style, 0, 0, 10, 10, hwnd, (HMENU)(INT_PTR)id, inst, nullptr);
    SendMessageW(h, WM_SETFONT, (WPARAM)(f ? f : font), TRUE);
    if (id) ctl[id] = h;
    if (wcscmp(cls, WC_BUTTONW) == 0 || wcscmp(cls, TRACKBAR_CLASSW) == 0) SetWindowTheme(h, L"DarkMode_Explorer", nullptr);
    if (wcscmp(cls, WC_COMBOBOXW) == 0) SetWindowTheme(h, L"DarkMode_CFD", nullptr);
    return h;
  }
  HWND combo(int id, std::initializer_list<const wchar_t*> items, int sel) {
    HWND h = add(WC_COMBOBOXW, L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, id);
    for (auto s : items) SendMessageW(h, CB_ADDSTRING, 0, (LPARAM)s);
    SendMessageW(h, CB_SETCURSEL, sel, 0); return h;
  }
  HWND slider(int id, int lo, int hi, int val) {
    HWND h = add(TRACKBAR_CLASSW, L"", TBS_HORZ | TBS_NOTICKS | WS_TABSTOP, id);
    SendMessageW(h, TBM_SETRANGE, TRUE, MAKELPARAM(lo, hi)); SendMessageW(h, TBM_SETPOS, TRUE, val); return h;
  }
  int sel(int id) { return (int)SendMessageW(get(id), CB_GETCURSEL, 0, 0); }
  int pos(int id) { return (int)SendMessageW(get(id), TBM_GETPOS, 0, 0); }
  void setPos(int id, int v) { SendMessageW(get(id), TBM_SETPOS, TRUE, v); }
  void setText(int id, const std::wstring& s) {
    wchar_t cur[1024]; GetWindowTextW(get(id), cur, 1024);
    if (s != cur) SetWindowTextW(get(id), s.c_str());
  }

  void createControls() {
    LOGFONTW lf = {}; lf.lfHeight = -S(13); lf.lfQuality = CLEARTYPE_QUALITY; wcscpy_s(lf.lfFaceName, L"Segoe UI");
    font = CreateFontIndirectW(&lf);
    lf.lfWeight = FW_SEMIBOLD; lf.lfHeight = -S(15); fontBold = CreateFontIndirectW(&lf);
    lf.lfWeight = FW_NORMAL; lf.lfHeight = -S(11); fontSmall = CreateFontIndirectW(&lf);
    lf.lfHeight = -S(12); wcscpy_s(lf.lfFaceName, L"Consolas"); fontMono = CreateFontIndirectW(&lf);
    brPanel = CreateSolidBrush(C_PANEL); brBg = CreateSolidBrush(C_BG);
    add(WC_STATICW, L"Two-phase flow tank", 0, 1001, fontBold);
    add(WC_STATICW, L"Incompressible Navier\u2013Stokes with sharp interfaces and surface tension: one or two liquids + air, as a 2D section or a full 3D tank.", 0, 1002, fontSmall);
    add(WC_STATICW, L"Scenario", 0, 1003);
    combo(ID_SCENE, { L"Dam break", L"Double dam break", L"Drop impact", L"Rising air bubbles", L"Resonant sloshing", L"Still pool (stir it)", L"Corner dam break (3D)",
                      L"Heavy layer on top (Rayleigh\u2013Taylor)", L"Rising oil blob" }, 0);
    add(WC_STATICW, L"Liquid", 0, 1004);
    combo(ID_LIQUID, { L"Water (20 °C)", L"Light oil", L"Glycerol (20 °C)" }, 0);
    add(WC_STATICW, L"2nd liquid", 0, 1017);
    combo(ID_LIQUID2, { L"None (one liquid + air)", L"Light mineral oil (floats)", L"Silicone oil (floats, spreads)", L"Fluorinated oil (sinks)" }, 0);
    add(WC_STATICW, L"Grid", 0, 1005);
    { HWND h = add(WC_COMBOBOXW, L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, ID_GRID);
      for (auto s : GRID_NAMES) SendMessageW(h, CB_ADDSTRING, 0, (LPARAM)s);
      SendMessageW(h, CB_SETCURSEL, 1, 0); }
    add(WC_STATICW, L"Solver", 0, 1006);
    combo(ID_BACKEND, { L"Auto (CPU small, GPU large)", L"CPU — OpenMP + AVX2", L"GPU — OpenGL compute" }, 0);
    add(WC_STATICW, L"Length", 0, 1018);
    combo(ID_LENGTH, { L"1 s (offline grids)", L"2 s (offline grids)", L"3 s (offline grids)", L"5 s (offline grids)", L"8 s (offline grids)" }, 2);
    add(WC_BUTTONW, L"Restart simulation", BS_PUSHBUTTON | WS_TABSTOP, ID_RESET);
    add(WC_BUTTONW, L"Pause", BS_PUSHBUTTON | WS_TABSTOP, ID_RUN);
    add(WC_STATICW, L"TANK MOTION", 0, 1007, fontSmall);
    add(WC_STATICW, L"Tilt", 0, 1008); slider(ID_TILT, -40, 40, 0); add(WC_STATICW, L"", SS_RIGHT, ID_TILTV);
    add(WC_STATICW, L"Shake ampl.", 0, 1009); slider(ID_AMP, 0, 50, 0); add(WC_STATICW, L"", SS_RIGHT, ID_AMPV);
    add(WC_STATICW, L"Shake freq.", 0, 1010); slider(ID_FREQ, 50, 160, 100); add(WC_STATICW, L"", SS_RIGHT, ID_FREQV);
    add(WC_STATICW, L"Frequency is relative to the first sloshing mode f₁ (linear theory). Drag in the tank to stir; right-drag orbits, wheel zooms, double-click resets the view.", 0, 1011, fontSmall);
    add(WC_STATICW, L"VIEW", 0, 1012, fontSmall);
    add(WC_STATICW, L"View", 0, 1013);
    combo(ID_VIEW, { L"Realistic (ray traced)", L"Vorticity", L"Speed", L"Pressure" }, 0);
    add(WC_STATICW, L"Dye", 0, 1014); slider(ID_DYE, 0, 100, 35); add(WC_STATICW, L"", SS_RIGHT, ID_DYEV);
    add(WC_STATICW, L"Render scale", 0, 1015); slider(ID_SCALE, 8, 20, 16); add(WC_STATICW, L"", SS_RIGHT, ID_SCALEV);
    add(WC_STATICW, L"", SS_OWNERDRAW, ID_LEGEND);
    add(WC_STATICW, L"SOLVER", 0, 1016, fontSmall);
    add(WC_STATICW, L"", 0, ID_STATS, fontMono);
    add(WC_BUTTONW, L"Live", BS_PUSHBUTTON, ID_LIVE);
    add(WC_BUTTONW, L"▶ Replay", BS_PUSHBUTTON, ID_REPLAY);
    combo(ID_PSPEED, { L"0.25×", L"0.5×", L"1×" }, 2);
    slider(ID_TIMELINE, 0, 1000, 0);
    { HWND pb = add(PROGRESS_CLASSW, L"", PBS_SMOOTH, ID_PROGRESS); SendMessageW(pb, PBM_SETRANGE32, 0, 1000); ShowWindow(pb, SW_HIDE); }
    add(WC_STATICW, L"t = 0.000 s", SS_RIGHT, ID_TLABEL, fontMono);
    add(WC_STATICW, L"", 0, ID_STATUS, fontSmall);
    syncLabels();
  }

  void layout() {
    RECT rc; GetClientRect(hwnd, &rc);
    const int W = rc.right, H = rc.bottom, PW = S(312), BH = S(46), pad = S(14), x0 = W - PW + pad, cw = PW - 2 * pad;
    MoveWindow(view, 0, 0, std::max(1, W - PW), std::max(1, H - BH), TRUE);
    int y = S(12);
    auto row = [&](int labelId, int ctrlId, int valId, int h) {
      const int lw = S(92), vw = valId ? S(56) : 0;
      MoveWindow(get(labelId), x0, y + S(3), lw, S(20), TRUE);
      MoveWindow(get(ctrlId), x0 + lw, y, cw - lw - vw, h, TRUE);
      if (valId) MoveWindow(get(valId), x0 + cw - vw, y + S(3), vw, S(20), TRUE);
      y += S(30);
    };
    auto full = [&](int id, int h) { MoveWindow(get(id), x0, y, cw, h, TRUE); y += h + S(6); };
    full(1001, S(22)); full(1002, S(46)); y += S(4);
    row(1003, ID_SCENE, 0, S(300)); row(1004, ID_LIQUID, 0, S(300)); row(1017, ID_LIQUID2, 0, S(300)); row(1005, ID_GRID, 0, S(300)); row(1006, ID_BACKEND, 0, S(300)); row(1018, ID_LENGTH, 0, S(300));
    MoveWindow(get(ID_RESET), x0, y, cw - S(96), S(28), TRUE); MoveWindow(get(ID_RUN), x0 + cw - S(88), y, S(88), S(28), TRUE); y += S(40);
    full(1007, S(16));
    row(1008, ID_TILT, ID_TILTV, S(26)); row(1009, ID_AMP, ID_AMPV, S(26)); row(1010, ID_FREQ, ID_FREQV, S(26));
    full(1011, S(44)); y += S(2);
    full(1012, S(16));
    row(1013, ID_VIEW, 0, S(300)); row(1014, ID_DYE, ID_DYEV, S(26)); row(1015, ID_SCALE, ID_SCALEV, S(26));
    full(ID_LEGEND, S(46));
    full(1016, S(16));
    MoveWindow(get(ID_STATS), x0, y, cw, std::max(S(40), H - y - S(8)), TRUE);
    // bottom bar
    int bx = S(10), by = H - BH + S(9);
    MoveWindow(get(ID_LIVE), bx, by, S(56), S(28), TRUE); bx += S(62);
    MoveWindow(get(ID_REPLAY), bx, by, S(84), S(28), TRUE); bx += S(90);
    MoveWindow(get(ID_PSPEED), bx, by + S(2), S(70), S(300), TRUE); bx += S(78);
    const int lab = S(170), stat = std::max(S(120), (W - PW) / 3);
    MoveWindow(get(ID_TIMELINE), bx, by + S(2), std::max(S(60), W - PW - bx - lab - stat - S(16)), S(26), TRUE);
    MoveWindow(get(ID_PROGRESS), bx, by + S(6), std::max(S(60), W - PW - bx - lab - stat - S(16)), S(18), TRUE);
    MoveWindow(get(ID_TLABEL), W - PW - lab - stat - S(10), by + S(6), lab, S(20), TRUE);
    MoveWindow(get(ID_STATUS), W - PW - stat - S(4), by - S(2), stat, S(36), TRUE);
    dirty = true;
  }

  void syncLabels() {
    wchar_t b[64];
    swprintf_s(b, L"%.1f°", pos(ID_TILT) * 0.5); setText(ID_TILTV, b);
    swprintf_s(b, L"%.1f mm", pos(ID_AMP) * 0.5); setText(ID_AMPV, b);
    swprintf_s(b, L"%.2f f₁", pos(ID_FREQ) * 0.01); setText(ID_FREQV, b);
    swprintf_s(b, L"%.2f", pos(ID_DYE) * 0.01); setText(ID_DYEV, b);
    swprintf_s(b, L"%.2f", pos(ID_SCALE) * 0.05); setText(ID_SCALEV, b);
  }
  void sendControls() {
    std::lock_guard<std::mutex> lk(sim.m);
    sim.ctl.tilt = pos(ID_TILT) * 0.5 * PI / 180; sim.ctl.amp = pos(ID_AMP) * 0.5e-3; sim.ctl.ratio = pos(ID_FREQ) * 0.01;
    sim.ctl.running = running;
    sim.ctl.stopAt = offline ? offlineT : 0; sim.ctl.offline = offline;
  }
  void reset() {
    const int scene = sel(ID_SCENE);
    // a 3D-only scenario on a 2D grid would just be a slice: move to the interactive 3D tank
    if (scene == SCENE_CORNER && GRIDS[std::max(0, sel(ID_GRID))][2] == 1) SendMessageW(get(ID_GRID), CB_SETCURSEL, GRID_3D_DEFAULT, 0);
    // scenarios that need a second liquid get a sensible default if none is chosen
    if (sceneNeedsLiquid2(scene) && sel(ID_LIQUID2) <= 0) SendMessageW(get(ID_LIQUID2), CB_SETCURSEL, scene == SCENE_FINGERS ? 3 : 1, 0);
    const int gi = std::max(0, sel(ID_GRID));
    offline = GRID_OFFLINE[gi]; offlineDone = false; offlineWall0 = lastProgressWall = wallMs(); lastPreview = 0; sim.previewReq = false;
    offlineT = OFFLINE_LENGTHS[std::max(0, std::min(4, sel(ID_LENGTH)))];
    { const bool is3D = GRIDS[gi][2] > 1; if (is3D != camIs3D) { cam = defaultCam(is3D); camIs3D = is3D; } }
    if (scene == SCENE_SLOSH) { setPos(ID_AMP, sel(ID_LIQUID2) > 0 ? 20 : 24); setPos(ID_FREQ, 100); } else setPos(ID_AMP, 0);
    if (sel(ID_LIQUID2) > 0) SendMessageW(get(ID_LIQUID), CB_SETCURSEL, 0, 0); // liquid 1 is water in two-liquid runs
    if (scene != SCENE_POOL) setPos(ID_TILT, 0);
    syncLabels();
    frames.clear(); live.reset(); memBytes = 0; replay = false; playing = false; rate = 0; rateWall = 0;
    gen++;
    RunOptions o; o.nx = GRIDS[gi][0]; o.ny = GRIDS[gi][1]; o.nz = GRIDS[gi][2];
    if (const char* gd = getenv("TP_GRID_DIMS")) sscanf(gd, "%d,%d,%d", &o.nx, &o.ny, &o.nz); // testing: override the grid
    o.liquid2 = sel(ID_LIQUID2) - 1; o.scene = scene; o.liquid = std::max(0, sel(ID_LIQUID));
    sendControls();
    sim.requestReset(o, std::max(0, sel(ID_BACKEND)), gen);
    setModeButtons(); updateLock(); dirty = true;
  }
  // While an offline run computes, the run cannot be touched: no stirring, no tank motion, no replay.
  void updateLock() {
    const bool computing = offline && !offlineDone;
    for (int id : { ID_TILT, ID_AMP, ID_FREQ }) EnableWindow(get(id), !offline);
    EnableWindow(get(ID_LENGTH), offline);
    for (int id : { ID_LIVE, ID_REPLAY, ID_PSPEED }) EnableWindow(get(id), !computing);
    ShowWindow(get(ID_TIMELINE), computing ? SW_HIDE : SW_SHOW);
    ShowWindow(get(ID_PROGRESS), computing ? SW_SHOW : SW_HIDE);
  }
  void setModeButtons() {
    SetWindowTextW(get(ID_REPLAY), replay && playing ? L"❚❚ Pause" : L"▶ Replay");
    SetWindowTextW(get(ID_LIVE), replay ? L"Live" : L"● Live");
  }

  void onCommand(int id, int code) {
    switch (id) {
      case ID_SCENE: case ID_LIQUID: case ID_LIQUID2: case ID_GRID: case ID_BACKEND: case ID_LENGTH: if (code == CBN_SELCHANGE) reset(); break;
      case ID_RESET: reset(); break;
      case ID_RUN: running = !running; SetWindowTextW(get(ID_RUN), running ? L"Pause" : L"Run"); sendControls(); break;
      case ID_VIEW: if (code == CBN_SELCHANGE) { view3 = sel(ID_VIEW); InvalidateRect(get(ID_LEGEND), nullptr, TRUE); dirty = true; } break;
      case ID_LIVE: replay = false; playing = false; setModeButtons(); dirty = true; break;
      case ID_REPLAY:
        if (frames.empty()) break;
        if (replay && playing) playing = false;
        else { if (!replay || playT >= frames.back()->t - 1e-6) playT = frames.front()->t; replay = true; playing = true; }
        setModeButtons(); dirty = true; break;
      case ID_PSPEED: if (code == CBN_SELCHANGE) { const double sp[] = { 0.25, 0.5, 1.0 }; playSpeed = sp[std::max(0, sel(ID_PSPEED))]; } break;
    }
  }
  void onScroll(HWND h) {
    int id = GetDlgCtrlID(h);
    syncLabels();
    if (id == ID_TILT || id == ID_AMP || id == ID_FREQ) sendControls();
    if (id == ID_DYE) { dye = pos(ID_DYE) * 0.01; dirty = true; }
    if (id == ID_SCALE) { scale = pos(ID_SCALE) * 0.05; dirty = true; }
    if (id == ID_TIMELINE && !frames.empty()) {
      replay = true; playing = false;
      playT = frames.front()->t + pos(ID_TIMELINE) / 1000.0 * (frames.back()->t - frames.front()->t);
      setModeButtons(); dirty = true;
    }
  }

  // ---- picking: mouse in view -> simulation coordinates (m)
  bool pick(int mx, int my, double& sx, double& sy) {
    if (!live) return false;
    RECT rc; GetClientRect(view, &rc); const double w = std::max(1L, rc.right), h = std::max(1L, rc.bottom);
    const double ux = mx / w, uy = 1 - my / h;
    const Frame& f = *live;
    if (view3 != 0) {
      float r[4]; domainRect(f, (int)w, (int)h, r);
      sx = (ux - r[0]) / (r[2] - r[0]) * f.W; sy = (uy - r[1]) / (r[3] - r[1]) * f.H; return true;
    }
    CamXf c = cameraXf(cam); const double asp = w / h;
    const double x = (ux * 2 - 1 + c.shift[0]) * c.tanFov * asp, y = (uy * 2 - 1 + c.shift[1]) * c.tanFov;
    double d[3] = { c.r[0] * x + c.u[0] * y + c.f[0], c.r[1] * x + c.u[1] * y + c.f[1], c.r[2] * x + c.u[2] * y + c.f[2] }; norm3(d);
    TankXf T = tankXf(f.W, f.tilt, f.tankX);
    auto toL = [&](const double* v, double* o) { o[0] = T.c * v[0] + T.s * v[1]; o[1] = -T.s * v[0] + T.c * v[1]; o[2] = v[2]; };
    double rel[3] = { c.pos[0] - T.pos[0], c.pos[1] - T.pos[1], c.pos[2] - T.pos[2] }, o[3], dl[3];
    toL(rel, o); toL(d, dl);
    if (std::fabs(dl[2]) < 1e-6) return false;
    const double t = -o[2] / dl[2]; if (t < 0) return false;
    sx = o[0] + dl[0] * t; sy = o[1] + dl[1] * t; return true;
  }
  void sendMouse(bool active, double x, double y, double vx, double vy) {
    std::lock_guard<std::mutex> lk(sim.m);
    sim.ctl.mouse.active = active; sim.ctl.mouse.x = x; sim.ctl.mouse.y = y; sim.ctl.mouse.vx = vx; sim.ctl.mouse.vy = vy; sim.ctl.mouse.r = 0.035;
  }
  LRESULT viewProc(UINT msg, WPARAM wp, LPARAM lp) {
    const int mx = GET_X_LPARAM(lp), my = GET_Y_LPARAM(lp);
    switch (msg) {
      case WM_LBUTTONDOWN: case WM_RBUTTONDOWN: case WM_MBUTTONDOWN: {
        SetFocus(view); SetCapture(view);
        if (msg != WM_LBUTTONDOWN || (wp & MK_SHIFT) || offline) { drag = DRAG_ORBIT; dx0 = mx; dy0 = my; return 0; }
        double x, y; if (!pick(mx, my, x, y)) return 0;
        drag = DRAG_STIR; stirX = x; stirY = y; stirVx = stirVy = 0; stirT = wallMs();
        sendMouse(true, x, y, 0, 0); return 0;
      }
      case WM_MOUSEMOVE:
        if (drag == DRAG_ORBIT) {
          cam.yaw -= (mx - dx0) * 0.005; cam.pitch = std::max(-0.1, std::min(1.3, cam.pitch + (my - dy0) * 0.005));
          dx0 = mx; dy0 = my; dirty = true;
        } else if (drag == DRAG_STIR) {
          double x, y; if (!pick(mx, my, x, y)) return 0;
          const double now = wallMs(), dt = std::max((now - stirT) / 1000, 1e-3), a = std::min(1.0, dt / 0.06);
          stirVx += a * ((x - stirX) / dt - stirVx); stirVy += a * ((y - stirY) / dt - stirVy);
          const double sp = std::hypot(stirVx, stirVy), cap = 2.5; if (sp > cap) { stirVx *= cap / sp; stirVy *= cap / sp; }
          stirX = x; stirY = y; stirT = now;
          sendMouse(true, x, y, stirVx, stirVy);
        }
        return 0;
      case WM_LBUTTONUP: case WM_RBUTTONUP: case WM_MBUTTONUP:
        if (drag == DRAG_STIR) sendMouse(false, stirX, stirY, 0, 0);
        drag = DRAG_NONE; ReleaseCapture(); return 0;
      case WM_MOUSEWHEEL:
        cam.dist = std::max(0.45, std::min(2.5, cam.dist * std::exp(-GET_WHEEL_DELTA_WPARAM(wp) / 120.0 * 0.1))); dirty = true; return 0;
      case WM_LBUTTONDBLCLK: cam = defaultCam(GRIDS[std::max(0, sel(ID_GRID))][2] > 1); dirty = true; return 0;
      case WM_KEYDOWN:
        if (wp == VK_SPACE) onCommand(ID_RUN, 0);
        else if (wp == 'R') reset();
        else if (wp >= '1' && wp <= '4') { SendMessageW(get(ID_VIEW), CB_SETCURSEL, wp - '1', 0); onCommand(ID_VIEW, CBN_SELCHANGE); }
        return 0;
      case WM_PAINT: { PAINTSTRUCT ps; BeginPaint(view, &ps); EndPaint(view, &ps); dirty = true; return 0; }
      case WM_ERASEBKGND: return 1;
    }
    return DefWindowProcW(view, msg, wp, lp);
  }

  void domainRect(const Frame& f, int cw, int ch, float r[4]) {
    const double availW = cw - S(48), availH = ch - S(48);
    const double sc = std::min(availW / f.W, availH / f.H);
    const double w = f.W * sc, h = f.H * sc, x0 = S(24) + (availW - w) / 2, y0 = S(24) + (availH - h) / 2;
    r[0] = (float)(x0 / cw); r[1] = (float)(1 - (y0 + h) / ch); r[2] = (float)((x0 + w) / cw); r[3] = (float)(1 - y0 / ch);
  }
  void fieldRange(const Frame& f, int mode, float& lo, float& hi) {
    const std::vector<float>& a = mode == 1 ? f.vort : mode == 2 ? f.speed : f.pres;
    std::vector<float> vals; const size_t step = std::max<size_t>(1, a.size() / 6000);
    for (size_t i = 0; i < a.size(); i += step) if (f.phi[i] < 3 * f.W / f.nx) vals.push_back(a[i]);
    if (vals.empty()) { lo = 0; hi = 1; return; }
    if (mode == 1) {
      for (float& v : vals) v = std::fabs(v);
      std::sort(vals.begin(), vals.end());
      float v = std::max(vals[(size_t)(vals.size() * 0.985)], 1.0f); lo = -v; hi = v; return;
    }
    std::sort(vals.begin(), vals.end());
    if (mode == 2) { lo = 0; hi = std::max(vals[(size_t)(vals.size() * 0.995)], 0.01f); return; }
    lo = std::min(vals.front(), 0.0f); hi = std::max(vals.back(), 1.0f);
  }

  void drawLegend(DRAWITEMSTRUCT* d) {
    HDC dc = d->hDC; RECT r = d->rcItem;
    FillRect(dc, &r, brPanel);
    if (view3 == 0) return;
    SetBkMode(dc, TRANSPARENT); SetTextColor(dc, C_TEXT); SelectObject(dc, font);
    const wchar_t* titles[] = { L"", L"Vorticity ω (1/s)", L"Speed |u| (m/s)", L"Pressure p (Pa, gauge)" };
    RECT tr = { r.left, r.top, r.right, r.top + S(16) }; DrawTextW(dc, titles[view3], -1, &tr, DT_LEFT | DT_SINGLELINE);
    const int bx = r.left, bw = r.right - r.left, by = r.top + S(19), bh = S(9);
    for (int x = 0; x < bw; x++) {
      const double t = (double)x / std::max(1, bw - 1); double c[3];
      if (view3 == 1) {
        const double a[3] = { 0.17, 0.32, 0.70 }, m[3] = { 0.94, 0.94, 0.93 }, b[3] = { 0.74, 0.13, 0.16 };
        for (int k = 0; k < 3; k++) { double s = t < 0.5 ? t * 2 : t * 2 - 1; s = s * s * (3 - 2 * s); c[k] = t < 0.5 ? a[k] + (m[k] - a[k]) * s : m[k] + (b[k] - m[k]) * s; }
      } else {
        const double c0[3] = { 0.2777, 0.0054, 0.3341 }, c1[3] = { 0.1051, 1.4046, 1.3846 }, c2[3] = { -0.3309, 0.2148, 0.0951 }, c3[3] = { -4.6342, -5.7991, -19.3324 },
                     c4[3] = { 6.2283, 14.1799, 56.6906 }, c5[3] = { 4.7764, -13.7451, -65.3530 }, c6[3] = { -5.4355, 4.6459, 26.3124 };
        for (int k = 0; k < 3; k++) c[k] = c0[k] + t * (c1[k] + t * (c2[k] + t * (c3[k] + t * (c4[k] + t * (c5[k] + t * c6[k])))));
      }
      HBRUSH b = CreateSolidBrush(RGB((int)(255 * std::min(1.0, std::max(0.0, c[0]))), (int)(255 * std::min(1.0, std::max(0.0, c[1]))), (int)(255 * std::min(1.0, std::max(0.0, c[2])))));
      RECT px = { bx + x, by, bx + x + 1, by + bh }; FillRect(dc, &px, b); DeleteObject(b);
    }
    SelectObject(dc, fontMono); SetTextColor(dc, C_MUTE);
    auto fmt = [](double v) { wchar_t b[32]; if (std::fabs(v) >= 100) swprintf_s(b, L"%.0f", v); else if (std::fabs(v) >= 1) swprintf_s(b, L"%.2f", v); else swprintf_s(b, L"%.3f", v); return std::wstring(b); };
    RECT lr = { r.left, by + bh + S(2), r.right, r.bottom };
    DrawTextW(dc, fmt(legend[0]).c_str(), -1, &lr, DT_LEFT | DT_SINGLELINE);
    DrawTextW(dc, fmt(0.5 * (legend[0] + legend[1])).c_str(), -1, &lr, DT_CENTER | DT_SINGLELINE);
    DrawTextW(dc, fmt(legend[1]).c_str(), -1, &lr, DT_RIGHT | DT_SINGLELINE);
  }

  void updateStats(const Frame& f) {
    const double now = wallMs();
    if (now - lastStatsUi < 250) return;
    lastStatsUi = now;
    std::string bk, gpu, err;
    { std::lock_guard<std::mutex> lk(sim.m); bk = sim.backendName; gpu = sim.gpuOk ? sim.gpuName : "unavailable: " + sim.gpuWhy; err = sim.error; }
    const Stats& s = f.st;
    wchar_t b[2048], gridStr[96];
    if (f.nz > 1) swprintf_s(gridStr, L"%d×%d×%d, 3D %.2f m deep", f.nx, f.ny, f.nz, f.D);
    else swprintf_s(gridStr, L"%d×%d (2D section)", f.nx, f.ny);
    swprintf_s(b,
      L"backend        %s\n"
      L"sim time       %.3f s\n"
      L"speed          %.3f× real time\n"
      L"grid           %s\n"
      L"cell size h    %.2f mm\n"
      L"time step      %.3f ms\n"
      L"compute        %.2f ms/step\n"
      L"PCG iters      %d (res %.1e)\n"
      L"max |u| liquid %.3f m/s\n"
      L"max |∇·u|      %.1e 1/s\n"
      L"vol. correct.  %.1e %%/step\n"
      L"kinetic energy %.4f %s\n"
      L"f₁ sloshing    %.3f Hz\n"
      L"ρ, μ, σ         %.1f kg/m³, %.4g Pa·s, %.4g N/m\n"
      L"frames         %zu (%.0f MB)\n"
      L"\nGPU: %s",
      widen(bk).c_str(), f.t, rate, gridStr, f.W / f.nx * 1000, s.dt * 1000, f.stepMs, s.pcgIters, s.pcgRes, s.umax, f.divMax,
      s.volDrift * 100, f.ke, (f.nz > 1 ? L"J" : L"J/m"), f.f1, f.rhoL, f.muL, f.sigma, frames.size(), memBytes / 1e6, widen(gpu).c_str());
    setText(ID_STATS, b);
    if (!err.empty()) setText(ID_STATUS, widen(err));
  }

  void consumeFrames() {
    std::deque<FramePtr> in;
    { std::lock_guard<std::mutex> lk(sim.m); if (sim.gen == gen) in.swap(sim.out); else sim.out.clear(); }
    for (auto& f : in) {
      live = f; dirty = !replay || dirty;
      if (f->record) {
        frames.push_back(f); memBytes += f->bytes(); lastProgressWall = wallMs();
        // live runs keep the last 1.5 GB of frames; an offline run must keep all of its frames
        const double cap = offline ? 8e9 : 1.5e9;
        while (memBytes > cap && frames.size() > 2) { memBytes -= frames.front()->bytes(); frames.erase(frames.begin()); }
      }
      const double now = wallMs();
      if (now - rateWall > 1000) { if (rateWall > 0) rate = (f->t - rateT) / ((now - rateWall) / 1000); rateT = f->t; rateWall = now; }
    }
    if (!in.empty()) updateStats(*live);
  }

  void tick() {
    const double now = wallMs(), wdt = (now - lastWall) / 1000; lastWall = now;
    consumeFrames();
    if (!recDir.empty()) {
      if (!recStarted) {
        if (!frames.empty() && frames.back()->t >= recUntil) {
          recStarted = true; replay = true; playing = false; running = false; sendControls(); recK = 0; scale = recScale;
        }
      }
      if (recStarted) {
        playT = recFrom + recK / recFps;
        if (playT > recUntil + 1e-9) { recDir.clear(); PostMessageW(hwnd, WM_CLOSE, 0, 0); return; }
        dirty = true;
      }
    }
    if (offline && !offlineDone && !frames.empty() && frames.back()->t >= offlineT - 1e-6) {
      offlineDone = true; updateLock();
      if (recDir.empty()) { replay = true; playing = true; playT = frames.front()->t; setModeButtons(); } // play it back
      dirty = true;
    }
    if (replay && playing && !frames.empty()) {
      playT += wdt * playSpeed;
      if (playT >= frames.back()->t) { playT = frames.back()->t; playing = false; setModeButtons(); }
      dirty = true;
    }
    FramePtr fa, fb; float alpha = 0;
    if (!replay) fa = fb = live;
    else if (!frames.empty()) {
      size_t lo = 0, hi = frames.size() - 1;
      while (hi - lo > 1) { size_t m = (lo + hi) / 2; if (frames[m]->t <= playT) lo = m; else hi = m; }
      fa = frames[lo]; fb = frames[hi];
      alpha = fb->t > fa->t ? (float)std::min(1.0, std::max(0.0, (playT - fa->t) / (fb->t - fa->t))) : 0.0f;
      if (playT <= fa->t) alpha = 0;
    }
    if (fa) {
      wchar_t b[512];
      swprintf_s(b, L"t = %.3f s%s", replay ? playT : fa->t, replay ? L"" : L" (live)"); setText(ID_TLABEL, b);
      std::string err; { std::lock_guard<std::mutex> lk(sim.m); err = sim.error; }
      if (err.empty()) {
        if (!replay) swprintf_s(b, L"computing… %.2f× real time. Replay plays the recorded frames at true speed.", rate);
        else swprintf_s(b, L"replay %.2g× · %zu frames at 30 fps of simulated time", playSpeed, frames.size());
        if (offline && !offlineDone) {
          const double tDone = frames.empty() ? 0 : frames.back()->t, el = (now - offlineWall0) / 1000;
          const double left = tDone > 0.02 ? el * (offlineT - tDone) / tDone : -1;
          wchar_t eta[48];
          if (left < 0) wcscpy_s(eta, L"estimating time left");
          else if (left < 90) swprintf_s(eta, L"about %.0f s left", left);
          else swprintf_s(eta, L"about %.0f min left", left / 60);
          swprintf_s(b, L"offline run: %.2f of %.0f s computed (%.0f %%), %s. Playback starts when it is done.", tDone, offlineT, 100 * tDone / offlineT, eta);
          if (running && now - lastProgressWall > 45000) // no frame for 45 s: almost always the solver's memory outside the GPU
            wcscpy_s(b, L"offline run: no progress for 45 s. The GPU is probably short of memory (other programs use it) and the "
                        L"solver ended up in slow shared memory. Close GPU-heavy programs and press Restart, or pick a smaller grid.");
          SendMessageW(get(ID_PROGRESS), PBM_SETPOS, (WPARAM)std::lround(1000 * std::min(1.0, tDone / offlineT)), 0);
        }
        setText(ID_STATUS, b);      }
      if (!frames.empty() && GetCapture() != get(ID_TIMELINE)) {
        const double t0 = frames.front()->t, t1 = frames.back()->t, t = replay ? playT : t1;
        setPos(ID_TIMELINE, t1 > t0 ? (int)std::lround(1000 * (t - t0) / (t1 - t0)) : 1000);
      }
    }
    // While an offline run computes, draw a preview every 1.5 s, and only once the simulation has
    // drained its GPU queue (see SimThread::previewReq): the UI thread never waits on the GPU.
    if (!shotPath.empty() && !shotDone && now - startWall > shotAfter * 1000) dirty = true; // a screenshot needs a fresh frame
    const bool gated = offline && !offlineDone && !recStarted;
    if (gated) {
      if (!sim.previewReq && now - lastPreview >= 1500) sim.previewReq = true;
      if (!(sim.previewReq && sim.gpuIdle)) { Sleep(4); return; }
      if (!(fa && dirty && glOk)) { sim.previewReq = false; lastPreview = now; Sleep(4); return; }
    }
    if (!(fa && dirty && glOk)) { Sleep(4); return; }
    lastPreview = now;
    dirty = false;
    RECT rc; GetClientRect(view, &rc); const int w = std::max(1L, rc.right), h = std::max(1L, rc.bottom);
    wglMakeCurrent(viewDC, this->rc);
    if (view3 == 0) {
      Look L = liquidLook(std::max(0, sel(ID_LIQUID)), dye);
      TankXf T = alpha > 0 && fb != fa ? tankXf(fa->W, fa->tilt + (fb->tilt - fa->tilt) * alpha, fa->tankX + (fb->tankX - fa->tankX) * alpha)
                                       : tankXf(fa->W, fa->tilt, fa->tankX);
      const int rw = std::max(1, (int)(w * scale)), rh = std::max(1, (int)(h * scale));
      if (!fa->phi3.empty()) R.drawReal3(*fa, *fb, alpha, cameraXf(cam), fa->liquid2 >= 0 ? liquidLook(0, dye) : L, liquid2Look(fa->liquid2), T, rw, rh, recStarted ? (float)playT : (float)fmod(now, 1000.0));
      else R.drawReal(*fa, *fb, alpha, cameraXf(cam), L, T, rw, rh, recStarted ? (float)playT : (float)fmod(now, 1000.0));
    } else {
      const Frame& f = alpha > 0.5f ? *fb : *fa;
      float lo, hi; fieldRange(f, view3, lo, hi);
      float r[4]; domainRect(f, w, h, r);
      R.drawSci(f, view3, lo, hi, r, w, h);
      if (lo != legend[0] || hi != legend[1] || legendMode != view3) { legend[0] = lo; legend[1] = hi; legendMode = view3; InvalidateRect(get(ID_LEGEND), nullptr, FALSE); }
    }
    R.present(w, h);
    SwapBuffers(viewDC);
    if (gated) { glFinish(); sim.previewReq = false; } // let the simulation queue work again
    if (recStarted && !recDir.empty()) {
      std::vector<uint8_t> rgb = R.readOut();
      char name[64]; sprintf_s(name, "\\f%04d.ppm", recK);
      std::ofstream o(recDir + name, std::ios::binary);
      o << "P6\n" << R.outW << " " << R.outH << "\n255\n"; o.write((const char*)rgb.data(), rgb.size());
      recK++; cam.yaw += recOrbit / recFps;
    }
    if (!shotPath.empty() && !shotDone && now - startWall > shotAfter * 1000) { shotDone = true; screenshot(); PostMessageW(hwnd, WM_CLOSE, 0, 0); }
  }

  // window capture: the controls from GDI, the 3D view from the GL target
  void screenshot() {
    RECT rc; GetClientRect(hwnd, &rc); const int W = rc.right, H = rc.bottom;
    HDC wdc = GetDC(hwnd), mdc = CreateCompatibleDC(wdc);
    BITMAPINFO bi = {}; bi.bmiHeader.biSize = sizeof bi.bmiHeader; bi.bmiHeader.biWidth = W; bi.bmiHeader.biHeight = -H; bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32;
    void* bits = nullptr; HBITMAP bmp = CreateDIBSection(wdc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    HGDIOBJ old = SelectObject(mdc, bmp);
    PrintWindow(hwnd, mdc, PW_CLIENTONLY | 2 /* PW_RENDERFULLCONTENT */);
    std::vector<uint8_t> view = R.readOut();
    RECT vr; GetClientRect(this->view, &vr);
    BITMAPINFO vb = {}; vb.bmiHeader.biSize = sizeof vb.bmiHeader; vb.bmiHeader.biWidth = R.outW; vb.bmiHeader.biHeight = -R.outH; vb.bmiHeader.biPlanes = 1; vb.bmiHeader.biBitCount = 24;
    std::vector<uint8_t> bgr(((R.outW * 3 + 3) & ~3) * (size_t)R.outH);
    for (int y = 0; y < R.outH; y++) for (int x = 0; x < R.outW; x++) for (int k = 0; k < 3; k++)
      bgr[(size_t)y * ((R.outW * 3 + 3) & ~3) + x * 3 + k] = view[((size_t)y * R.outW + x) * 3 + (2 - k)];
    SetStretchBltMode(mdc, HALFTONE);
    StretchDIBits(mdc, 0, 0, vr.right, vr.bottom, 0, 0, R.outW, R.outH, bgr.data(), &vb, DIB_RGB_COLORS, SRCCOPY);
    GdiFlush();
    std::vector<uint8_t> rgb((size_t)W * H * 3);
    const uint8_t* p = (const uint8_t*)bits;
    for (size_t i = 0; i < (size_t)W * H; i++) { rgb[i * 3] = p[i * 4 + 2]; rgb[i * 3 + 1] = p[i * 4 + 1]; rgb[i * 3 + 2] = p[i * 4]; }
    writePNG(shotPath, W, H, rgb);
    SelectObject(mdc, old); DeleteObject(bmp); DeleteDC(mdc); ReleaseDC(hwnd, wdc);
  }
};

static App* gApp = nullptr;

static LRESULT CALLBACK ViewProc(HWND h, UINT m, WPARAM w, LPARAM l) {
  if (gApp && gApp->view == h) return gApp->viewProc(m, w, l);
  return DefWindowProcW(h, m, w, l);
}
static LRESULT CALLBACK MainProc(HWND h, UINT m, WPARAM w, LPARAM l) {
  App* a = gApp;
  switch (m) {
    case WM_SIZE: if (a && a->view) a->layout(); return 0;
    case WM_COMMAND: if (a) a->onCommand(LOWORD(w), HIWORD(w)); return 0;
    case WM_HSCROLL: if (a && l) a->onScroll((HWND)l); return 0;
    case WM_CTLCOLORSTATIC: {
      HDC dc = (HDC)w; int id = GetDlgCtrlID((HWND)l);
      SetBkColor(dc, C_PANEL);
      SetTextColor(dc, (id == 1002 || id == 1007 || id == 1011 || id == 1012 || id == 1016 || id == ID_STATUS || (id >= ID_TILTV && id <= ID_SCALEV)) ? C_MUTE : C_TEXT);
      return (LRESULT)a->brPanel;
    }
    case WM_CTLCOLORLISTBOX: case WM_CTLCOLOREDIT: { HDC dc = (HDC)w; SetBkColor(dc, RGB(40, 43, 50)); SetTextColor(dc, C_TEXT); static HBRUSH br = CreateSolidBrush(RGB(40, 43, 50)); return (LRESULT)br; }
    case WM_CTLCOLORBTN: return (LRESULT)a->brPanel;
    case WM_DRAWITEM: if (a && w == ID_LEGEND) { a->drawLegend((DRAWITEMSTRUCT*)l); return TRUE; } break;
    case WM_ERASEBKGND: { RECT r; GetClientRect(h, &r); FillRect((HDC)w, &r, a ? a->brPanel : (HBRUSH)GetStockObject(BLACK_BRUSH)); return 1; }
    case WM_MOUSEWHEEL: if (a) return a->viewProc(m, w, l); break;
    case WM_GETMINMAXINFO: { auto* mm = (MINMAXINFO*)l; mm->ptMinTrackSize.x = 900; mm->ptMinTrackSize.y = 640; return 0; }
    case WM_CLOSE: DestroyWindow(h); return 0;
    case WM_DESTROY: PostQuitMessage(0); return 0;
  }
  return DefWindowProcW(h, m, w, l);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, LPWSTR, int show) {
  SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
  INITCOMMONCONTROLSEX icc = { sizeof icc, ICC_BAR_CLASSES | ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS }; InitCommonControlsEx(&icc);
  App app; gApp = &app; app.inst = inst;
  // command line: --scene N --grid N --backend auto|cpu|gpu --view N --screenshot file.png --after seconds --tilt deg
  int argc = 0; LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
  double optLength = 3; int optScene = SCENE_CORNER, optGrid = GRID_3D_DEFAULT, optBackend = 0, optView = 0; double optTilt = 0, optYaw = -1e9, optPitch = -1e9; int optLiquid2 = -1;
  for (int i = 1; i + 1 < argc; i++) {
    std::wstring k = argv[i], v = argv[i + 1];
    auto num = [&] { return _wtof(v.c_str()); };
    if (k == L"--scene") { optScene = (int)num(); for (int s = 0; s < NUM_SCENES; s++) if (widen(SCENE_KEYS[s]) == v) optScene = s; i++; }
    else if (k == L"--grid") { optGrid = (int)num(); i++; }
    else if (k == L"--backend") { optBackend = v == L"cpu" ? BK_CPU : v == L"gpu" ? BK_GPU : BK_AUTO; i++; }
    else if (k == L"--view") { optView = (int)num(); i++; }
    else if (k == L"--tilt") { optTilt = num(); i++; }
    else if (k == L"--yaw") { optYaw = num(); i++; }
    else if (k == L"--pitch") { optPitch = num(); i++; }
    else if (k == L"--liquid2") { optLiquid2 = (int)num(); i++; }
    else if (k == L"--screenshot") { std::wstring w = v; app.shotPath.assign(w.begin(), w.end()); i++; }
    else if (k == L"--after") { app.shotAfter = num(); i++; }
    else if (k == L"--record") { std::wstring w = v; app.recDir.assign(w.begin(), w.end()); i++; }
    else if (k == L"--from") { app.recFrom = num(); i++; }
    else if (k == L"--until") { app.recUntil = num(); i++; }
    else if (k == L"--fps") { app.recFps = num(); i++; }
    else if (k == L"--orbit") { app.recOrbit = num(); i++; }
    else if (k == L"--rscale") { app.recScale = num(); i++; }
    else if (k == L"--length") { optLength = num(); i++; }
  }
  LocalFree(argv);

  WNDCLASSEXW wc = { sizeof wc }; wc.lpfnWndProc = MainProc; wc.hInstance = inst; wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
  wc.lpszClassName = L"TPTankMain"; wc.hIcon = LoadIcon(inst, MAKEINTRESOURCE(1)); RegisterClassExW(&wc);
  WNDCLASSEXW vc = { sizeof vc }; vc.style = CS_OWNDC | CS_DBLCLKS; vc.lpfnWndProc = ViewProc; vc.hInstance = inst;
  vc.hCursor = LoadCursor(nullptr, IDC_CROSS); vc.lpszClassName = L"TPTankView"; RegisterClassExW(&vc);

  app.hwnd = CreateWindowExW(0, L"TPTankMain", L"Two-Phase Flow Tank — Navier–Stokes (native)", WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                             CW_USEDEFAULT, CW_USEDEFAULT, 1400, 860, nullptr, nullptr, inst, nullptr);
  app.dpi = GetDpiForWindow(app.hwnd) / 96.0f;
  SetWindowPos(app.hwnd, nullptr, 0, 0, app.S(1400), app.S(860), SWP_NOMOVE | SWP_NOZORDER);
  BOOL dark = TRUE; DwmSetWindowAttribute(app.hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof dark);
  app.view = CreateWindowExW(0, L"TPTankView", L"", WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS, 0, 0, 10, 10, app.hwnd, nullptr, inst, nullptr);
  app.createControls();
  SendMessageW(app.get(ID_SCENE), CB_SETCURSEL, optScene, 0);
  SendMessageW(app.get(ID_GRID), CB_SETCURSEL, std::max(0, std::min(NUM_GRIDS - 1, optGrid)), 0);
  { int li = 0; for (int k = 0; k < 5; k++) if (std::fabs(OFFLINE_LENGTHS[k] - optLength) < std::fabs(OFFLINE_LENGTHS[li] - optLength)) li = k;
    SendMessageW(app.get(ID_LENGTH), CB_SETCURSEL, li, 0); }
  SendMessageW(app.get(ID_BACKEND), CB_SETCURSEL, optBackend, 0);
  SendMessageW(app.get(ID_LIQUID2), CB_SETCURSEL, optLiquid2 + 1, 0);
  SendMessageW(app.get(ID_VIEW), CB_SETCURSEL, optView, 0); app.view3 = optView;
  app.layout();

  app.viewDC = GetDC(app.view);
  app.rc = createGLContext(app.viewDC, true);
  if (!app.rc) app.glErr = "OpenGL 4.3 is not available";
  else if (!app.R.init(app.glErr)) app.glErr = "renderer: " + app.glErr;
  app.glOk = app.glErr.empty();
  if (!app.glOk) MessageBoxW(app.hwnd, widen(app.glErr).c_str(), L"Two-phase flow tank", MB_ICONERROR);

  ShowWindow(app.hwnd, show); UpdateWindow(app.hwnd);
  app.sim.start();
  app.reset(); // sets the default camera for 2D or 3D; command-line angles override it
  if (optYaw > -1e8) app.cam.yaw = optYaw;
  if (optPitch > -1e8) app.cam.pitch = optPitch;
  if (optTilt != 0) { app.setPos(ID_TILT, (int)std::lround(optTilt * 2)); app.syncLabels(); app.sendControls(); }
  app.startWall = app.lastWall = wallMs();

  MSG msg; bool quit = false;
  while (!quit) {
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
      if (msg.message == WM_QUIT) { quit = true; break; }
      if (msg.message == WM_KEYDOWN && (msg.wParam == VK_SPACE || msg.wParam == 'R' || (msg.wParam >= '1' && msg.wParam <= '4')) && GetFocus() == app.view) {}
      TranslateMessage(&msg); DispatchMessageW(&msg);
    }
    if (!quit) app.tick();
  }
  app.sim.stop();
  wglMakeCurrent(nullptr, nullptr);
  if (app.rc) wglDeleteContext(app.rc);
  return 0;
}
