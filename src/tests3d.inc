// 3D validation tests and benchmarks (GPU), included by tests.cpp
static Scene3D field3(int nx, int ny, int nz, double h, const std::function<double(double, double, double)>& f) {
  Scene3D s; s.phi.resize((size_t)nx * ny * nz); s.u.assign((size_t)(nx + 1) * ny * nz, 0); s.v.assign((size_t)nx * (ny + 1) * nz, 0); s.w.assign((size_t)nx * ny * (nz + 1), 0);
  for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) s.phi[i + (size_t)nx * (j + (size_t)ny * k)] = f((i + .5) * h, (j + .5) * h, (k + .5) * h);
  return s;
}
static void run3(GpuSolver3D& S, double T, const std::function<void()>& cb = nullptr) {
  while (S.t < T - 1e-12) {
    double dt = std::min(S.stableDt(), T - S.t); S.step(dt); if (cb) cb();
    if (wallMs() - gLastLog > 4000) { gLastLog = wallMs(); logf("  ... %dx%dx%d t=%.4f/%.3f dt=%.3f ms pcg=%d umax=%.3f", S.nx, S.ny, S.nz, S.t, T, dt * 1e3, S.stats.pcgIters, S.stats.umax); }
  }
}
static double maxDiv3(const HostFields& G, int nx, int ny, int nz, double h) {
  double dmax = 0;
  for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    auto U = [&](int a, int b, int c) { return G.u[a + (size_t)(nx + 1) * (b + (size_t)ny * c)]; };
    auto V = [&](int a, int b, int c) { return G.v[a + (size_t)nx * (b + (size_t)(ny + 1) * c)]; };
    auto Wv = [&](int a, int b, int c) { return G.w[a + (size_t)nx * (b + (size_t)ny * c)]; };
    dmax = std::max(dmax, std::fabs(U(i + 1, j, k) - U(i, j, k) + V(i, j + 1, k) - V(i, j, k) + Wv(i, j, k + 1) - Wv(i, j, k)) / h);
  }
  return dmax;
}
static void hydro3() {
  GpuSolver3D S(64, 40, 16, 0.6, 0); const double d = 0.15;
  S.load(field3(S.nx, S.ny, S.nz, S.h, [&](double, double y, double) { return y - d; }));
  run3(S, 1.0);
  HostFields F; S.download(F);
  const double exact = S.rhoL * 9.81 * (d - 0.5 * S.h) + S.rhoG * 9.81 * (S.H - d);
  const double pb = F.p[S.nx / 2 + (size_t)S.nx * S.ny * (S.nz / 2)];
  logf("[3D hydrostatic] 64x40x16, 1 s at rest: max |u| = %.2e m/s, p(bottom) = %.2f Pa vs exact %.2f Pa (err %.3f %%), PCG %d",
       S.maxVelocityAll(), pb, exact, 100 * (pb - exact) / exact, S.stats.pcgIters);
}
static void laplace3(int nx, int ny, int nz) {
  GpuSolver3D S(nx, ny, nz, 0.6, 0); S.gx = 0; S.gy = 0;
  const double r = 0.05, cx = 0.3, cy = 0.1875, cz = S.D / 2;
  S.load(field3(nx, ny, nz, S.h, [&](double x, double y, double z) { return std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz)) - r; }));
  run3(S, 0.3);
  HostFields F; S.download(F);
  const int ci = (int)(cx / S.h), cj = (int)(cy / S.h), ck = (int)(cz / S.h);
  const double dp = F.p[ci + (size_t)nx * (cj + (size_t)ny * ck)] - F.p[2 + (size_t)nx * (2 + (size_t)ny * 2)], exact = 2 * S.sigma / r;
  logf("[3D Laplace %dx%dx%d] static drop R=5 cm, g=0, t=0.3 s: dp = %.4f Pa vs 2 sigma/R = %.4f Pa (err %.2f %%), spurious |u|max = %.2e m/s, volume drift %.3f %%",
       nx, ny, nz, dp, exact, 100 * (dp - exact) / exact, S.maxVelocityAll(), 100 * S.stats.volDrift);
}
static void wave3(int nx, int ny, int nz) {
  GpuSolver3D S(nx, ny, nz, 0.6, 0); const double d = 0.15, a = 0.004, k = PI / S.W;
  S.load(field3(nx, ny, nz, S.h, [&](double x, double y, double) { return y - (d + a * std::cos(k * x)); }));
  const double Tth = 2 * PI / std::sqrt((S.g * k + S.sigma * k * k * k / S.rhoL) * std::tanh(k * d));
  std::vector<double> ts, es; HostFields F;
  run3(S, 2.3 * Tth, [&] {
    S.download(F); const size_t k0 = (size_t)nx * ny * (nz / 2);
    double e = std::nan("");
    for (int j = 0; j < ny - 1; j++) { double a0 = F.phi[k0 + (size_t)nx * j], a1 = F.phi[k0 + (size_t)nx * (j + 1)]; if (a0 < 0 && a1 >= 0) { e = (j + 0.5 + a0 / (a0 - a1)) * S.h - d; break; } }
    ts.push_back(S.t); es.push_back(e);
  });
  std::vector<double> zc;
  for (size_t n = 1; n < es.size(); n++) if ((es[n - 1] > 0) != (es[n] > 0)) zc.push_back(ts[n - 1] + (ts[n] - ts[n - 1]) * es[n - 1] / (es[n - 1] - es[n]));
  const double Tsim = zc.size() > 1 ? 2 * (zc.back() - zc[0]) / (zc.size() - 1) : std::nan("");
  double peak = 0; for (size_t n = es.size() * 3 / 4; n < es.size(); n++) peak = std::max(peak, std::fabs(es[n]));
  logf("[3D wave %dx%dx%d] standing wave (uniform in z, no-slip front/back walls): period %.4f s vs inviscid linear theory %.4f s (err %.2f %%), amplitude after 2.3 periods %.2f mm",
       nx, ny, nz, Tsim, Tth, 100 * (Tsim - Tth) / Tth, peak * 1000);
}
static void dam3(int nx, int ny, int nz) {
  GpuSolver3D S(nx, ny, nz, 0.6, 0); const double a = 0.15;
  S.load(field3(nx, ny, nz, S.h, [&](double x, double y, double) { double dx = x - a, dy = y - 2 * a; return dx > 0 && dy > 0 ? std::hypot(dx, dy) : std::max(dx, dy); }));
  std::string rows; double nextT = 0.5; HostFields F;
  run3(S, 0.32, [&] {
    double T = S.t * std::sqrt(2 * 9.81 / a);
    if (T >= nextT) {
      S.download(F); const size_t k0 = (size_t)nx * ny * (nz / 2); double front = 0;
      for (int i = nx - 1; i >= 0; i--) if (F.phi[k0 + i] < 0) { front = i == nx - 1 ? S.W : (i + 0.5 + F.phi[k0 + i] / (F.phi[k0 + i] - F.phi[k0 + i + 1])) * S.h; break; }
      char b[64]; snprintf(b, sizeof b, "%.2f:%.2f  ", T, front / a); rows += b; nextT += 0.5;
    }
  });
  HostFields G; S.download(G);
  logf("[3D dam %dx%dx%d] full-depth column a=15 cm, front Z=x/a (mid-depth) at T: %s", nx, ny, nz, rows.c_str());
  logf("             %lld steps, max div %.1e 1/s, volume drift %.3f %%", S.stats.steps, maxDiv3(G, nx, ny, nz, S.h), 100 * S.stats.volDrift);
}
static void bench3(int nx, int ny, int nz, double simSeconds, int scene) {
  GpuSolver3D G(nx, ny, nz, 0.6, 0);
  G.load(makeScene3D(scene, nx, ny, nz, G.h));
  const double frameDt = 1.0 / 30; double dtEst = 1e-3; int iters = 30, frame = 0, collected = 0;
  double t0 = wallMs(), gpuMs = 0, steps = 0, itSum = 0, itMax = 0, unconv = 0, umax = 0;
  GpuSnapshot sn;
  while (collected * frameDt < simSeconds - 1e-9) {
    while (G.pendingSnapshots() < 3 && frame * frameDt < simSeconds - 1e-9) {
      frame++; G.advance((int)std::ceil(frameDt / dtEst * 1.15) + 1, iters, frame * frameDt); G.requestSnapshot(frame * frameDt, frame);
    }
    if (G.pollSnapshot(sn, true)) {
      collected++;
      if (sn.chunkSteps > 0) dtEst = frameDt / sn.chunkSteps;
      if (sn.gpuMs > 0) gpuMs += sn.gpuMs;
      steps += sn.chunkSteps; itSum += sn.itSum; itMax = std::max(itMax, sn.itMax); unconv += sn.unconv; umax = std::max(umax, sn.umaxL);
      iters = (int)std::min(100.0, std::max(12.0, sn.itMax * 1.5 + 8 + (sn.unconv > 0 ? 15 : 0)));
    }
  }
  const double wall = wallMs() - t0;
  logf("[3D gpu %3dx%dx%d %s] %.2f s in %.1f s wall: %.3fx real time, %.0f steps, %.2f ms/step GPU, mean PCG %.1f (max %.0f), unconverged %.0f, peak speed %.2f m/s, max div %.1e, vol drift %.3f %%",
       nx, ny, nz, SCENE_KEYS[scene], simSeconds, wall / 1000, simSeconds * 1000 / wall, steps, gpuMs / std::max(1.0, steps), itSum / std::max(1.0, steps),
       itMax, unconv, umax, maxDiv3(sn.f, nx, ny, nz, G.h), 100 * sn.volDrift);
}

// ------------------------------------------------------------------ three-phase (water + liquid 2 + air)
static Scene3D field3mp(int nx, int ny, int nz, double h, const std::function<double(double, double, double)>& f1, const std::function<double(double, double, double)>& f2) {
  Scene3D s = field3(nx, ny, nz, h, f1); Scene3D t = field3(nx, ny, nz, h, f2); s.phi2 = t.phi; return s;
}
static void hydroMP(int nx, int ny, int nz, int l2) {
  GpuSolver3D S(nx, ny, nz, 0.6, 0, l2);
  const bool heavy = S.rhoO > S.rhoL; const double a = 0.10, b = 0.05; // bottom layer / top layer
  S.load(field3mp(nx, ny, nz, S.h, [&](double, double y, double) { return heavy ? std::max(y - (a + b), b - y) : y - a; },
                                  [&](double, double y, double) { return heavy ? y - b : std::max(y - (a + b), a - y); }));
  run3(S, 1.0);
  HostFields F; S.download(F);
  const double rb = heavy ? S.rhoO : S.rhoL, rt = heavy ? S.rhoL : S.rhoO, hb = heavy ? b : a, ht = heavy ? a : b;
  const double exact = 9.81 * (rb * (hb - 0.5 * S.h) + rt * ht + S.rhoG * (S.H - a - b));
  const double pb = F.p[S.nx / 2 + (size_t)S.nx * S.ny * (S.nz / 2)];
  logf("[3-phase hydrostatic %dx%dx%d, %s] layers at rest 1 s: max |u| = %.2e m/s, p(bottom) = %.2f Pa vs exact %.2f Pa (err %.3f %%), volume drift water %.3f %% / liquid 2 %.3f %%",
       nx, ny, nz, LIQUIDS2[l2].key, S.maxVelocityAll(), pb, exact, 100 * (pb - exact) / exact, 100 * S.stats.volDrift, 100 * S.volDrift2);
}
static void laplaceMP(int nx, int ny, int nz, int l2) {
  GpuSolver3D S(nx, ny, nz, 0.6, 0, l2); S.gx = 0; S.gy = 0;
  const double r = 0.05, cx = 0.3, cy = 0.17, cz = S.D / 2;
  auto drop = [&](double x, double y, double z) { return nz == 1 ? std::hypot(x - cx, y - cy) - r : std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz)) - r; };
  S.load(field3mp(nx, ny, nz, S.h, [&](double x, double y, double z) { return std::max(y - 0.32, -drop(x, y, z)); }, drop));
  run3(S, 0.3);
  HostFields F; S.download(F);
  const int ci = (int)(cx / S.h), cj = (int)(cy / S.h), ck = nz == 1 ? 0 : (int)(cz / S.h);
  const double dp = F.p[ci + (size_t)nx * (cj + (size_t)ny * ck)] - F.p[2 + (size_t)nx * (cj + (size_t)ny * ck)];
  const double exact = (nz == 1 ? 1 : 2) * S.sigWO / r;
  logf("[3-phase Laplace %dx%dx%d, %s] liquid-2 drop R=5 cm in water, g=0: dp = %.4f Pa vs %s sigma_wo/R = %.4f Pa (err %.2f %%), spurious |u|max = %.2e m/s, volume drift %.3f %% / %.3f %%",
       nx, ny, nz, LIQUIDS2[l2].key, dp, nz == 1 ? "" : "2", exact, 100 * (dp - exact) / exact, S.maxVelocityAll(), 100 * S.stats.volDrift, 100 * S.volDrift2);
}
static void benchMP(int nx, int ny, int nz, int l2, int scene, double simSeconds) {
  GpuSolver3D G(nx, ny, nz, 0.6, 0, l2);
  G.load(makeScene3D(scene, nx, ny, nz, G.h, l2));
  const double v10 = G.volTarget, v20 = G.volTarget2;
  const double frameDt = 1.0 / 30; double dtEst = 1e-3; int iters = 60, frame = 0, collected = 0;
  double t0 = wallMs(), gpuMs = 0, steps = 0, itSum = 0, itMax = 0, unconv = 0, umax = 0;
  GpuSnapshot sn;
  while (collected * frameDt < simSeconds - 1e-9) {
    while (G.pendingSnapshots() < 3 && frame * frameDt < simSeconds - 1e-9) {
      frame++; G.advance((int)std::ceil(frameDt / dtEst * 1.15) + 1, iters, frame * frameDt); G.requestSnapshot(frame * frameDt, frame);
    }
    if (G.pollSnapshot(sn, true)) {
      collected++;
      if (sn.chunkSteps > 0) dtEst = frameDt / sn.chunkSteps;
      if (sn.gpuMs > 0) gpuMs += sn.gpuMs;
      steps += sn.chunkSteps; itSum += sn.itSum; itMax = std::max(itMax, sn.itMax); unconv += sn.unconv; umax = std::max(umax, sn.umaxL);
      iters = (int)std::min(100.0, std::max(12.0, sn.itMax * 1.5 + 8 + (sn.unconv > 0 ? 15 : 0)));
      if (!std::isfinite(sn.umaxL) || sn.umaxL > 50) { logf("  UNSTABLE at t=%.3f", sn.t); break; }
      if (getenv("TP_DIVLOG")) logf("    t=%.3f steps=%.0f itMax=%.0f unconv=%.0f div=%.2e drift=%.2e", sn.t, sn.chunkSteps, sn.itMax, sn.unconv, maxDiv3(sn.f, nx, ny, nz, G.h), sn.volDrift);
    }
  }
  const double wall = wallMs() - t0;
  const double V1 = G.liquidVolume(0), V2 = G.liquidVolume(1);
  logf("[3-phase %dx%dx%d %s %s] %.2f s in %.1f s wall (%.3fx RT), %.0f steps, %.1f ms/step GPU, mean PCG %.1f (max %.0f), unconv %.0f, peak %.2f m/s, max div %.1e; volume water %+.3f %%, liquid 2 %+.3f %% (targets incl. outflow %+.3f / %+.3f %%)",
       nx, ny, nz, SCENE_KEYS[scene], LIQUIDS2[l2].key, simSeconds, wall / 1000, simSeconds * 1000 / wall, steps, gpuMs / std::max(1.0, steps), itSum / std::max(1.0, steps),
       itMax, unconv, umax, maxDiv3(sn.f, nx, ny, nz, G.h), 100 * (V1 - v10) / v10, 100 * (V2 - v20) / v20, 100 * (G.volTarget - v10) / v10, 100 * (G.volTarget2 - v20) / v20);
}
