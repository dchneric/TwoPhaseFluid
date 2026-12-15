// Headless validation and benchmark driver (same tests as tests.html).
//   tests.exe [--gpu] [--mic] [--threads N] [test,test,...]
//   tests: hydro, laplace, wave, dam, scenes, profile, bench, compare
#include "cpu_solver.h"
#include "runner.h"
#ifdef TP_WITH_GPU
#include "gpu_solver.h"
#include "gpu_solver3d.h"
#include "gl_context.h"
#include <mmsystem.h>
#pragma comment(lib, "winmm.lib")
#endif
#include <cstdio>
#include <cstdarg>
#include <functional>
#include <map>

using namespace tp;

static bool gUseGpu = false;
static int gPrecond = PRECOND_MG;
static int gNu = 0;
static int gCs = 0;
static double gLastLog = 0;

static void logf(const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap); printf("\n"); fflush(stdout);
}

static std::unique_ptr<Solver> makeSolver(int nx, int ny, double W, int liquid) {
#ifdef TP_WITH_GPU
  if (gUseGpu) { auto s = std::make_unique<GpuSolver>(nx, ny, W, liquid); s->precond = gPrecond; return s; }
#endif
  auto s = std::make_unique<CpuSolver>(nx, ny, W, liquid); s->precond = gPrecond; if (gNu > 0) s->mg.nu = gNu; if (gCs > 0) s->mg.coarseSweeps = gCs; return s;
}
static std::unique_ptr<Solver> makeSim(int nx, int ny) { return makeSolver(nx, ny, 0.6, 0); }

static void setPhi(Solver& S, const std::function<double(double, double)>& f) {
  std::vector<double> phi(S.nc), u(S.nu, 0.0), v(S.nv, 0.0);
  for (int j = 0; j < S.ny; j++) for (int i = 0; i < S.nx; i++) phi[i + j * S.nx] = f((i + .5) * S.h, (j + .5) * S.h);
  S.load(phi, u, v, 40);
}

static void run(Solver& S, double T, const std::function<void(Solver&)>& cb = nullptr) {
  while (S.t < T - 1e-12) {
    double dt = std::min(S.stableDt(), T - S.t);
    S.step(dt);
    if (cb) cb(S);
    if (wallMs() - gLastLog > 4000) {
      gLastLog = wallMs();
      logf("  ... %dx%d t=%.4f/%.3f dt=%.3f ms steps=%lld pcg=%d umax=%.2f", S.nx, S.ny, S.t, T, dt * 1e3, S.stats.steps, S.stats.pcgIters, S.stats.umax);
    }
  }
}

static void hydro() {
  auto Sp = makeSim(96, 60); Solver& S = *Sp; const double d = 0.15;
  setPhi(S, [&](double, double y) { return y - d; });
  double t0 = wallMs(); run(S, 1.0); double ms = (wallMs() - t0) / S.stats.steps;
  HostFields F; S.download(F);
  double um = S.maxVelocityAll(), pb = F.p[S.nx / 2];
  double exact = S.rhoL * 9.81 * (d - 0.5 * S.h) + S.rhoG * 9.81 * (S.H - d);
  logf("[hydrostatic] 96x60, 1 s at rest: max |u| = %.2e m/s, p(bottom) = %.2f Pa vs exact %.2f Pa (err %.3f %%), %.2f ms/step, PCG %d",
       um, pb, exact, 100 * (pb - exact) / exact, ms, S.stats.pcgIters);
}

static void laplace(int nx, int ny) {
  auto Sp = makeSim(nx, ny); Solver& S = *Sp; S.g = 0; S.gy = 0; S.gx = 0;
  const double r = 0.05, cx = 0.3, cy = 0.1875;
  setPhi(S, [&](double x, double y) { return std::hypot(x - cx, y - cy) - r; });
  double t0 = wallMs(); run(S, 0.5); double ms = (wallMs() - t0) / S.stats.steps;
  HostFields F; S.download(F);
  int ci = (int)std::floor(cx / S.h), cj = (int)std::floor(cy / S.h);
  double dp = F.p[ci + cj * S.nx] - F.p[2 + 2 * S.nx], exact = S.sigma / r;
  logf("[Laplace %dx%d] static drop R=5 cm, g=0, t=0.5 s: dp = %.4f Pa vs sigma/R = %.4f Pa (err %.2f %%), spurious |u|max = %.2e m/s, %.2f ms/step",
       nx, ny, dp, exact, 100 * (dp - exact) / exact, S.maxVelocityAll(), ms);
}

static void wave(int nx, int ny) {
  auto Sp = makeSim(nx, ny); Solver& S = *Sp; const double d = 0.15, a = 0.004, k = PI / S.W;
  setPhi(S, [&](double x, double y) { return y - (d + a * std::cos(k * x)); });
  double Tth = 2 * PI / std::sqrt((S.g * k + S.sigma * k * k * k / S.rhoL) * std::tanh(k * d));
  std::vector<double> ts, es; HostFields F;
  auto eta = [&]() {
    S.download(F);
    for (int j = 0; j < S.ny - 1; j++) { double a0 = F.phi[j * S.nx], a1 = F.phi[(j + 1) * S.nx]; if (a0 < 0 && a1 >= 0) return (j + 0.5 + a0 / (a0 - a1)) * S.h - d; }
    return std::nan("");
  };
  double t0 = wallMs();
  run(S, 3.3 * Tth, [&](Solver&) { ts.push_back(S.t); es.push_back(eta()); });
  double ms = (wallMs() - t0) / S.stats.steps;
  std::vector<double> zc;
  for (size_t n = 1; n < es.size(); n++) if ((es[n - 1] > 0) != (es[n] > 0)) zc.push_back(ts[n - 1] + (ts[n] - ts[n - 1]) * es[n - 1] / (es[n - 1] - es[n]));
  double Tsim = zc.size() > 1 ? 2 * (zc.back() - zc[0]) / (zc.size() - 1) : std::nan("");
  double peak = 0; for (size_t n = es.size() * 3 / 4; n < es.size(); n++) peak = std::max(peak, std::fabs(es[n]));
  logf("[wave %dx%d] standing wave, depth 15 cm, a=4 mm: period %.4f s vs linear theory %.4f s (err %.2f %%), amplitude after 3.3 periods %.2f mm; %.2f ms/step",
       nx, ny, Tsim, Tth, 100 * (Tsim - Tth) / Tth, peak * 1000, ms);
}

static void dam(int nx, int ny) {
  auto Sp = makeSim(nx, ny); Solver& S = *Sp; const double a = 0.15;
  setPhi(S, [&](double x, double y) { double dx = x - a, dy = y - 2 * a; return dx > 0 && dy > 0 ? std::hypot(dx, dy) : std::max(dx, dy); });
  std::string rows; double nextT = 0.5; long long its = 0; HostFields F;
  double t0 = wallMs();
  run(S, 0.36, [&](Solver&) {
    its += S.stats.pcgIters;
    double T = S.t * std::sqrt(2 * 9.81 / a);
    if (T >= nextT) { S.download(F); char b[64]; snprintf(b, sizeof b, "%.2f:%.2f  ", T, hostFrontPosition(F, S.h, S.W) / a); rows += b; nextT += 0.5; }
  });
  double wall = wallMs() - t0;
  S.download(F);
  logf("[dam %dx%d] n^2=2, a=15 cm - front Z=x/a at T=t*sqrt(2g/a): %s", nx, ny, rows.c_str());
  logf("             %lld steps, %.2f ms/step, mean dt %.3f ms, mean PCG iters %.1f, max div %.1e 1/s, sim/wall %.3f",
       S.stats.steps, wall / S.stats.steps, S.t / S.stats.steps * 1000, (double)its / S.stats.steps, hostMaxDivergence(F, S.h), S.t * 1000 / wall);
}

static void scenes(int nx, int ny) {
  for (int sc = 0; sc < NUM_SCENES; sc++) {
    Runner R; R.reset(RunOptions{ nx, ny, sc, 0 }, makeSolver);
    Solver& S = *R.sim; double umax = 0, vol0 = S.volTarget; long long steps = 0; double t0 = wallMs(), pcg = 0;
    bool bad = false;
    while (S.t < 2.5) {
      double dt = R.stepOnce(2.5 - S.t + 1e-9);
      umax = std::max(umax, S.stats.umax); steps++; pcg += S.stats.pcgIters;
      if (wallMs() - gLastLog > 4000) { gLastLog = wallMs(); logf("  ... %s t=%.3f dt=%.3f ms uliq=%.2f pcg=%d capped=%d", SCENE_KEYS[sc], S.t, dt * 1e3, S.stats.umax, S.stats.pcgIters, S.stats.airCapped); }
      if (!std::isfinite(S.stats.umax) || S.stats.umax > 50) { logf("[scene %s] UNSTABLE at t=%.4f", SCENE_KEYS[sc], S.t); bad = true; break; }
    }
    if (bad) continue;
    double wall = wallMs() - t0;
    logf("[scene %s] %dx%d 2.5 s: %lld steps, %.2f ms/step (%.3fx real time), mean PCG %.1f, peak liquid speed %.2f m/s, liquid volume change %.3f %% (target change from top outflow %.3f %%)",
         SCENE_KEYS[sc], nx, ny, steps, wall / steps, 2.5 * 1000 / wall, pcg / steps, umax, 100 * (S.liquidArea() - vol0) / vol0, 100 * (S.volTarget - vol0) / vol0);
  }
}

// throughput of the dam-break scene on several grids
static void bench() {
  int grids[][2] = { {96, 60}, {128, 80}, {192, 120}, {256, 160}, {384, 240}, {512, 320} };
  for (auto& g : grids) {
    Runner R; R.reset(RunOptions{ g[0], g[1], SCENE_DAM, 0 }, makeSolver);
    Solver& S = *R.sim;
    // warm up, then measure ~3 s of wall time
    for (int k = 0; k < 5; k++) R.stepOnce(1);
    double t0 = wallMs(), simT0 = S.t, pcg = 0, pms = 0; long long n = 0;
    while (wallMs() - t0 < 3000 && S.t < 2.0) { R.stepOnce(1); n++; pcg += S.stats.pcgIters; pms += S.stats.msPressure; }
    double wall = wallMs() - t0;
    logf("[bench %s] %3dx%-3d %6.2f ms/step (pressure %5.2f ms, %.1f PCG it), mean dt %.3f ms -> %.3fx real time",
         S.name(), g[0], g[1], wall / n, pms / n, pcg / n, (S.t - simT0) / n * 1000, (S.t - simT0) * 1000 / wall);
  }
}

#ifdef TP_WITH_GPU
// GPU throughput, driven asynchronously like the app: chunks of steps that
// end exactly on 1/30 s frame times, snapshots collected when ready.
static void benchAsync(int nx, int ny, double simSeconds, bool verbose) {
  GpuSolver G(nx, ny, 0.6, 0);
  SceneInit si = makeScene(SCENE_DAM, nx, ny, G.h);
  G.load(si.phi, si.u, si.v, 40);
  const double frameDt = 1.0 / 30;
  double dtEst = 1e-3; int iters = 30, frame = 0, collected = 0;
  double t0 = wallMs(), gpuMs = 0, steps = 0, itSum = 0, itMax = 0, unconv = 0, umax = 0;
  GpuSnapshot sn;
  while (collected * frameDt < simSeconds - 1e-9) {
    while (G.pendingSnapshots() < 2 && frame * frameDt < simSeconds - 1e-9) {
      frame++;
      int n = (int)std::ceil(frameDt / dtEst * 1.15) + 1;
      G.advance(n, iters, frame * frameDt);
      G.requestSnapshot(frame * frameDt, frame);
    }
    if (G.pollSnapshot(sn, true)) {
      collected++;
      if (sn.chunkSteps > 0) dtEst = frameDt / sn.chunkSteps;
      if (sn.gpuMs > 0) gpuMs += sn.gpuMs;
      steps += sn.chunkSteps; itSum += sn.itSum; itMax = std::max(itMax, sn.itMax); unconv += sn.unconv;
      umax = std::max(umax, sn.umaxL);
      iters = (int)std::min(100.0, std::max(12.0, sn.itMax * 1.5 + 8 + (sn.unconv > 0 ? 15 : 0)));
      if (verbose && collected % 10 == 0)
        logf("  t=%.3f (target %.3f) dt=%.3f ms steps=%.0f itMax=%.0f unconv=%.0f umax=%.2f", sn.t, sn.target, sn.dt * 1e3, sn.chunkSteps, sn.itMax, sn.unconv, sn.umaxL);
    }
  }
  double wall = wallMs() - t0;
  logf("[gpu async %3dx%-3d] %.2f s simulated in %.2f s wall: %.3fx real time, %.0f steps, %.2f ms/step wall, %.2f ms/step GPU, mean PCG %.1f (max %.0f), unconverged steps %.0f, peak liquid speed %.2f m/s",
       nx, ny, simSeconds, wall / 1000, simSeconds * 1000 / wall, steps, wall / steps, gpuMs / steps, itSum / steps, itMax, unconv, umax);
}
#endif

static void profile(int nx, int ny) {
  Runner R; R.reset(RunOptions{ nx, ny, SCENE_DAM, 0 }, makeSolver);
  Solver& S = *R.sim;
  while (S.t < 0.15) R.stepOnce(1);
  double tot = 0, pr = 0, its = 0; int n = 40;
  CpuSolver* cs = dynamic_cast<CpuSolver*>(&S);
  if (cs) for (double& x : cs->prof) x = 0;
  for (int k = 0; k < n; k++) { R.stepOnce(1); tot += S.stats.msTotal; pr += S.stats.msPressure; its += S.stats.pcgIters; }
  logf("[profile %s %dx%d] ms/step: total %.2f, pressure solve %.2f, other %.2f; mean PCG iters %.1f",
       S.name(), nx, ny, tot / n, pr / n, (tot - pr) / n, its / n);
  if (cs) logf("      extend %.2f, advect %.2f, reinit+vol %.2f, curv+visc+forces %.2f, projection %.2f, aircap %.2f",
               cs->prof[0] / n, cs->prof[1] / n, cs->prof[2] / n, cs->prof[3] / n, cs->prof[4] / n, cs->prof[5] / n);
}

static void mgbench(int nx, int ny) {
  CpuSolver S(nx, ny, 0.6, 0);
  SceneInit si = makeScene(SCENE_DAM, nx, ny, S.h);
  S.load(si.phi, si.u, si.v, 40);
  while (S.t < 0.1) S.step(std::min(S.stableDt(), 1.0));
  S.buildPressureSystem(S.lastDt);
  std::vector<double> rr(S.nc), zz(S.nc);
  for (int c = 0; c < S.nc; c++) rr[c] = std::sin(c * 0.37);
  const int N = 200;
  double t0 = wallMs(); for (int k = 0; k < N; k++) S.mg.build(S.Ad.data(), S.Ax.data(), S.Ay.data()); double tb = (wallMs() - t0) / N;
  t0 = wallMs(); for (int k = 0; k < N; k++) S.mg.apply(rr.data(), zz.data()); double ta = (wallMs() - t0) / N;
  t0 = wallMs(); for (int k = 0; k < N; k++) S.applyA(rr.data(), zz.data()); double tA = (wallMs() - t0) / N;
  logf("[mgbench %dx%d] levels %d: build %.3f ms, V-cycle %.3f ms, applyA %.4f ms", nx, ny, (int)S.mg.L.size(), tb, ta, tA);
  auto& L0 = S.mg.L[0];
  t0 = wallMs(); for (int k = 0; k < N; k++) S.mg.jacobi(L0, L0.x.data(), L0.x2.data()); double tsw = (wallMs() - t0) / N;
  t0 = wallMs(); for (int k = 0; k < N; k++) S.mg.residual(L0); double tres = (wallMs() - t0) / N;
  logf("              level0 (%d cells): half-sweep %.4f ms (%.2f ns/cell), residual %.4f ms (%.2f ns/cell)", L0.n, tsw, tsw * 1e6 / (L0.n / 2), tres, tres * 1e6 / L0.n);
}

#ifdef TP_WITH_GPU
#include "tests3d.inc"
#endif

int main(int argc, char** argv) {
  std::string which = "hydro,laplace,wave,dam";
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--gpu") gUseGpu = true;
    else if (a == "--mic") gPrecond = PRECOND_MIC;
    else if (a == "--nu" && i + 1 < argc) gNu = atoi(argv[++i]);
    else if (a == "--cs" && i + 1 < argc) gCs = atoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) {
#ifdef _OPENMP
      omp_set_num_threads(atoi(argv[++i]));
#else
      ++i;
#endif
    } else which = a;
  }
#ifdef TP_WITH_GPU
  if (gUseGpu) {
    timeBeginPeriod(1);
    // opt out of Windows 11 power throttling (EcoQoS) for this background process
    PROCESS_POWER_THROTTLING_STATE st = {};
    st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
    st.StateMask = 0;
    BOOL ok = SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof st);
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    logf("power throttling opt-out: %s", ok ? "ok" : "failed");
  }
  if (gUseGpu && !createHiddenGLContext()) { logf("cannot create an OpenGL 4.3 context"); return 1; }
  if (gUseGpu) logf("GPU: %s", glRendererString());
#endif
  logf("backend: %s, %s, threads %d", gUseGpu ? "GPU" : "CPU", gPrecond == PRECOND_MG ? "multigrid-PCG" : "MIC(0)-PCG", numThreads());
  std::map<std::string, std::function<void()>> tests = {
    {"hydro", hydro},
    {"laplace", [] { laplace(96, 60); laplace(192, 120); }},
    {"wave", [] { wave(96, 60); wave(192, 120); }},
    {"dam", [] { dam(192, 120); }},
    {"scenes", [] { scenes(128, 80); }},
    {"scenes256", [] { scenes(256, 160); }},
    {"profile", [] { profile(128, 80); profile(192, 120); profile(256, 160); }},
    {"bench", bench},
    {"mgbench", [] { mgbench(128, 80); mgbench(256, 160); }},
#ifdef TP_WITH_GPU
    {"gpubench", [] { GpuSolver g(128, 80, 0.6, 0); SceneInit si = makeScene(SCENE_DAM, 128, 80, g.h); g.load(si.phi, si.u, si.v, 40); g.benchmark(); }},
    {"gpuasync", [] { benchAsync(128, 80, 1.0, true); }},
    {"hydro3", hydro3}, {"laplace3", [] { laplace3(64, 40, 16); laplace3(96, 60, 24); }}, {"wave3", [] { wave3(64, 40, 16); }}, {"dam3", [] { dam3(96, 60, 24); }},
    {"bench3", [] { bench3(64, 40, 16, 1.0, SCENE_DAM); bench3(96, 60, 24, 0.5, SCENE_DAM); bench3(128, 80, 32, 0.25, SCENE_DAM); }},
    {"mp", [] { hydroMP(64, 40, 16, 0); hydroMP(64, 40, 16, 2); laplaceMP(64, 40, 16, 0); laplaceMP(128, 80, 1, 0); hydroMP(128, 80, 1, 0); }},
    {"mpbench", [] { benchMP(128, 80, 1, 0, SCENE_SLOSH, 2.0); benchMP(64, 40, 16, 0, SCENE_DAM, 1.0); benchMP(64, 40, 16, 2, SCENE_DROP, 1.0); benchMP(64, 40, 16, 1, SCENE_BUBBLES, 1.0); }},
    {"rt", [] { rtMP(128, 80); rtMP(256, 160); }},
    {"rt512", [] { rtMP(512, 320); }},
    {"benchgrid", [] { // TP_GRID="nx,ny,nz,liquid2,scene,seconds" (liquid2 -1: one liquid)
      int nx = 64, ny = 40, nz = 16, l2 = -1, sc = SCENE_CORNER; double T = 0.1;
      if (const char* e = getenv("TP_GRID")) sscanf(e, "%d,%d,%d,%d,%d,%lf", &nx, &ny, &nz, &l2, &sc, &T);
      if (l2 < 0) bench3(nx, ny, nz, T, sc); else benchMP(nx, ny, nz, l2, sc, T); }},
    {"benchoff", [] { bench3(128, 80, 64, 0.1, SCENE_CORNER); benchMP(128, 80, 64, 2, SCENE_FINGERS, 0.1); bench3(160, 100, 80, 0.05, SCENE_CORNER); benchMP(160, 100, 80, 2, SCENE_FINGERS, 0.05); }},
    {"mpnew", [] { benchMP(48, 30, 24, 2, SCENE_FINGERS, 1.5); benchMP(48, 30, 24, 0, SCENE_PLUME, 1.5); benchMP(128, 80, 1, 2, SCENE_FINGERS, 1.5); }},
    {"mpdam", [] { benchMP(64, 40, 16, 0, SCENE_DAM, 1.0); }}, {"mpdrop", [] { benchMP(64, 40, 16, 2, SCENE_DROP, 1.0); benchMP(64, 40, 16, 1, SCENE_BUBBLES, 1.0); }}, {"bench3s", [] { bench3(64, 40, 16, 0.6, SCENE_DAM); bench3(96, 60, 24, 0.3, SCENE_DAM); }}, {"profile3", [] { GpuSolver3D g(96, 60, 24, 0.6, 0); g.load(makeScene3D(SCENE_DAM, 96, 60, 24, g.h)); g.advance(10, 20, 1e9); g.profileStep(16); }},
    {"gpuprofile", [] { for (int s : {128, 256, 512}) { GpuSolver g(s, s * 5 / 8, 0.6, 0); SceneInit si = makeScene(SCENE_DAM, g.nx, g.ny, g.h); g.load(si.phi, si.u, si.v, 40); g.advance(20, 20, 1e9); g.profileStep(16); } }},
    {"gpuasyncall", [] { int g[][2] = { {96, 60}, {128, 80}, {192, 120}, {256, 160}, {384, 240}, {512, 320} };
                         for (auto& x : g) benchAsync(x[0], x[1], 0.5, false); }},
#endif
  };
  size_t pos = 0;
  while (pos <= which.size()) {
    size_t e = which.find(',', pos); if (e == std::string::npos) e = which.size();
    std::string k = which.substr(pos, e - pos); pos = e + 1;
    if (k.empty()) continue;
    auto it = tests.find(k);
    if (it == tests.end()) { logf("unknown test %s", k.c_str()); continue; }
    try { it->second(); } catch (std::exception& ex) { logf("[%s] EXCEPTION %s", k.c_str(), ex.what()); }
  }
  logf("DONE");
  return 0;
}
