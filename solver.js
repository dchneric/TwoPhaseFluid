/*
 * Two-phase incompressible Navier–Stokes solver (2D, MAC grid).
 *
 *   rho(phi) (du/dt + u.grad u) = -grad p + div( mu(phi) (grad u + grad u^T) ) + rho g
 *   div u = 0
 *   [p] = sigma * kappa  across the interface (sharp, ghost-fluid method)
 *
 * Interface: level set phi (phi < 0 = liquid), MacCormack advection with the
 * liquid velocity extrapolated across the interface, PDE re-initialisation
 * with the second-order sub-cell fix (du Chéné, Min & Gibou 2008), global
 * volume correction. Pressure: variable-coefficient Poisson with the
 * ghost-fluid method (Kang, Fedkiw & Liu 2000), solved by MIC(0)-
 * preconditioned CG. Viscosity: full stress tensor, variable mu, explicit.
 *
 * The whole library is wrapped in one factory function so that it can be
 * shipped to a Web Worker via Function.prototype.toString().
 */
function createTwoPhaseLib() {
  'use strict';

  const LIQUIDS = {
    water:    { name: 'Water (20 °C)',    rhoL: 998.2, muL: 1.002e-3, sigma: 0.0728 },
    oil:      { name: 'Light oil',        rhoL: 870.0, muL: 0.030,    sigma: 0.032  },
    glycerol: { name: 'Glycerol (20 °C)', rhoL: 1261,  muL: 1.41,     sigma: 0.0634 },
  };
  const AIR = { rhoG: 1.204, muG: 1.81e-5 };

  // Bilinear interpolation on a w-wide array, sample position (gx, gy) in
  // index units, clamped to [0, mi] x [0, mj].
  function bil(f, w, mi, mj, gx, gy) {
    if (gx < 0) gx = 0; else if (gx > mi) gx = mi;
    if (gy < 0) gy = 0; else if (gy > mj) gy = mj;
    let i = gx | 0, j = gy | 0;
    if (i >= mi) i = mi - 1; if (j >= mj) j = mj - 1;
    const fx = gx - i, fy = gy - j, k = i + j * w;
    const a = f[k], b = f[k + 1], c = f[k + w], d = f[k + w + 1];
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
  }
  const BIL_MM = new Float64Array(2);
  function bilMM(f, w, mi, mj, gx, gy) {
    if (gx < 0) gx = 0; else if (gx > mi) gx = mi;
    if (gy < 0) gy = 0; else if (gy > mj) gy = mj;
    let i = gx | 0, j = gy | 0;
    if (i >= mi) i = mi - 1; if (j >= mj) j = mj - 1;
    const fx = gx - i, fy = gy - j, k = i + j * w;
    const a = f[k], b = f[k + 1], c = f[k + w], d = f[k + w + 1];
    let mn = a, mx = a;
    if (b < mn) mn = b; if (b > mx) mx = b;
    if (c < mn) mn = c; if (c > mx) mx = c;
    if (d < mn) mn = d; if (d > mx) mx = d;
    BIL_MM[0] = mn; BIL_MM[1] = mx;
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
  }

  // ---------------------------------------------------------------- solver
  class TwoPhaseSolver {
    constructor(cfg) {
      const nx = cfg.nx | 0, ny = cfg.ny | 0;
      this.nx = nx; this.ny = ny;
      this.W = cfg.W; this.h = cfg.W / nx; this.H = this.h * ny; this.invh = 1 / this.h;
      this.setLiquid(cfg.liquid || 'water');
      this.g = 9.81;
      this.gx = 0; this.gy = -this.g;
      this.cfl = cfg.cfl || 0.8;
      this.reinitIters = cfg.reinitIters || 3;
      this.surfaceTension = true;
      this.pcgTol = cfg.pcgTol || 1e-6; // m/s of residual net outflow per cell
      this._dt = 1e-3;
      this.mouse = null;
      this.t = 0;

      const nc = nx * ny, nu = (nx + 1) * ny, nv = nx * (ny + 1);
      this.nc = nc; this.nu = nu; this.nv = nv;
      const F = (n) => new Float64Array(n);
      const N = Math.max(nc, nu, nv);
      this.phi = F(nc); this.phiN = F(nc); this.phi0 = F(nc);
      this.u = F(nu); this.v = F(nv); this.u0 = F(nu); this.v0 = F(nv);
      this.uN = F(nu); this.vN = F(nv);
      this.uE = F(nu); this.vE = F(nv); this.kU = new Uint8Array(nu); this.kV = new Uint8Array(nv);
      this.kU2 = new Uint8Array(nu); this.kV2 = new Uint8Array(nv);
      this.au = this.u0; this.av = this.v0; // velocity used for characteristic tracing
      this.airCapFactor = 4;
      this.sFwd = F(N); this.sMn = F(N); this.sMx = F(N);
      this.p = F(nc); this.kappa = F(nc);
      this.betaU = F(nu); this.betaV = F(nv); this.cU = F(nu); this.cV = F(nv); this.betaTop = F(nx);
      this.Ad = F(nc); this.Ax = F(nc); this.Ay = F(nc); this.pc = F(nc);
      this.rhs = F(nc); this.r = F(nc); this.z = F(nc); this.s = F(nc); this.q = F(nc);
      this.tauXX = F(nc); this.tauYY = F(nc); this.tauXY = F((nx + 1) * (ny + 1));
      this.muC = F(nc);

      this.stats = { dt: 0, pcgIters: 0, pcgRes: 0, volDrift: 0, umax: 0, steps: 0, divMax: 0 };
      this.volTarget = 0;
    }

    setLiquid(key) {
      const L = LIQUIDS[key] || LIQUIDS.water;
      this.liquidKey = key;
      this.rhoL = L.rhoL; this.muL = L.muL; this.sigma = L.sigma;
      this.rhoG = AIR.rhoG; this.muG = AIR.muG;
    }

    // ------------------------------------------------------------ helpers
    epsH() { return 1.5 * this.h; }
    heavL(ph) { // smoothed indicator of liquid (phi<0)
      const e = this.epsH();
      if (ph < -e) return 1; if (ph > e) return 0;
      return 0.5 * (1 - ph / e - Math.sin(Math.PI * ph / e) / Math.PI);
    }
    delta(ph) {
      const e = this.epsH();
      if (ph <= -e || ph >= e) return 0;
      return 0.5 / e * (1 + Math.cos(Math.PI * ph / e));
    }

    // bilinear sample of a staggered field. kind 0 = cell, 1 = u-face, 2 = v-face
    sample(f, kind, x, y) {
      const ih = this.invh, nx = this.nx, ny = this.ny;
      let gx, gy, w, mi, mj;
      if (kind === 0) { gx = x * ih - 0.5; gy = y * ih - 0.5; w = nx; mi = nx - 1; mj = ny - 1; }
      else if (kind === 1) { gx = x * ih; gy = y * ih - 0.5; w = nx + 1; mi = nx; mj = ny - 1; }
      else { gx = x * ih - 0.5; gy = y * ih; w = nx; mi = nx - 1; mj = ny; }
      if (gx < 0) gx = 0; else if (gx > mi) gx = mi;
      if (gy < 0) gy = 0; else if (gy > mj) gy = mj;
      let i = gx | 0, j = gy | 0;
      if (i >= mi) i = mi - 1; if (j >= mj) j = mj - 1;
      const fx = gx - i, fy = gy - j, k = i + j * w;
      const a = f[k], b = f[k + 1], c = f[k + w], d = f[k + w + 1];
      return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
    }
    sampleMM(f, kind, x, y) {
      const ih = this.invh, nx = this.nx, ny = this.ny;
      let gx, gy, w, mi, mj;
      if (kind === 0) { gx = x * ih - 0.5; gy = y * ih - 0.5; w = nx; mi = nx - 1; mj = ny - 1; }
      else if (kind === 1) { gx = x * ih; gy = y * ih - 0.5; w = nx + 1; mi = nx; mj = ny - 1; }
      else { gx = x * ih - 0.5; gy = y * ih; w = nx; mi = nx - 1; mj = ny; }
      if (gx < 0) gx = 0; else if (gx > mi) gx = mi;
      if (gy < 0) gy = 0; else if (gy > mj) gy = mj;
      let i = gx | 0, j = gy | 0;
      if (i >= mi) i = mi - 1; if (j >= mj) j = mj - 1;
      const fx = gx - i, fy = gy - j, k = i + j * w;
      const a = f[k], b = f[k + 1], c = f[k + w], d = f[k + w + 1];
      let mn = a, mx = a;
      if (b < mn) mn = b; if (b > mx) mx = b;
      if (c < mn) mn = c; if (c > mx) mx = c;
      if (d < mn) mn = d; if (d > mx) mx = d;
      this._mn = mn; this._mx = mx;
      return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
    }
    // RK2 (midpoint) characteristic trace through the frozen field (u0,v0).
    // Works in grid units (positions measured in cells); dts = dt/h.
    traceG(X, Y, dts) {
      const u = this.au, v = this.av, nx = this.nx, ny = this.ny;
      const ax = bil(u, nx + 1, nx, ny - 1, X, Y - 0.5), ay = bil(v, nx, nx - 1, ny, X - 0.5, Y);
      const mx = X + 0.5 * dts * ax, my = Y + 0.5 * dts * ay;
      const bx = bil(u, nx + 1, nx, ny - 1, mx, my - 0.5), by = bil(v, nx, nx - 1, ny, mx - 0.5, my);
      this._tx = X + dts * bx; this._ty = Y + dts * by;
    }

    // MacCormack advection with Selle et al. min/max limiter (reverts to semi-Lagrangian)
    advect(f, kind, out, dt) {
      const nx = this.nx, ny = this.ny, dts = dt * this.invh;
      let ni, nj, ox, oy, mi, mj;
      if (kind === 0) { ni = nx; nj = ny; ox = 0.5; oy = 0.5; mi = nx - 1; mj = ny - 1; }
      else if (kind === 1) { ni = nx + 1; nj = ny; ox = 0; oy = 0.5; mi = nx; mj = ny - 1; }
      else { ni = nx; nj = ny + 1; ox = 0.5; oy = 0; mi = nx - 1; mj = ny; }
      const fwd = this.sFwd, mn = this.sMn, mx = this.sMx, MM = BIL_MM;
      for (let j = 0; j < nj; j++) {
        const Y = j + oy;
        for (let i = 0; i < ni; i++) {
          const k = i + j * ni;
          this.traceG(i + ox, Y, -dts);
          let val = bilMM(f, ni, mi, mj, this._tx - ox, this._ty - oy);
          let lo = MM[0], hi = MM[1];
          if (kind === 0 && this._ty > ny) { // came in through the open top: outside is air
            const da = (this._ty - ny) * this.h;
            if (val < da) val = da;
            if (val < lo) lo = val; if (val > hi) hi = val;
          }
          fwd[k] = val; mn[k] = lo; mx[k] = hi;
        }
      }
      // Velocity has a kink across the interface (the pressure gradient jumps
      // with the density); the MacCormack correction overshoots there, so
      // velocities within `band` of the interface use the first-order result.
      const phi = this.phi, band = 2 * this.h;
      for (let j = 0; j < nj; j++) {
        const Y = j + oy;
        for (let i = 0; i < ni; i++) {
          const k = i + j * ni;
          if (kind !== 0) {
            let pa, pb;
            if (kind === 1) { pa = phi[Math.max(i - 1, 0) + j * nx]; pb = phi[Math.min(i, nx - 1) + j * nx]; }
            else { pa = phi[i + Math.max(j - 1, 0) * nx]; pb = phi[i + Math.min(j, ny - 1) * nx]; }
            if (Math.abs(pa) < band || Math.abs(pb) < band || pa * pb <= 0) { out[k] = fwd[k]; continue; }
          }
          this.traceG(i + ox, Y, dts);
          const rev = bil(fwd, ni, mi, mj, this._tx - ox, this._ty - oy);
          let val = fwd[k] + 0.5 * (f[k] - rev);
          if (val < mn[k] || val > mx[k]) val = fwd[k];
          out[k] = val;
        }
      }
    }

    // ------------------------------------------------- level-set upkeep
    // Sub-cell root of the interface between grid values a (at s=0) and b (s=1),
    // quadratic with an ENO-limited second difference d2 (du Chéné, Min & Gibou 2008).
    static crossing(a, b, d2) {
      let s;
      if (Math.abs(d2) < 1e-10 * (Math.abs(a) + Math.abs(b))) s = a / (a - b);
      else {
        const A = 0.5 * d2, B = b - a - 0.5 * d2, C = a;
        const disc = B * B - 4 * A * C;
        if (disc < 0) s = a / (a - b);
        else {
          const sq = Math.sqrt(disc);
          const q = -0.5 * (B + (B >= 0 ? sq : -sq));
          const r1 = q / A, r2 = q !== 0 ? C / q : r1;
          if (r1 >= 0 && r1 <= 1) s = r1; else if (r2 >= 0 && r2 <= 1) s = r2; else s = a / (a - b);
        }
      }
      return s < 1e-6 ? 1e-6 : (s > 1 - 1e-6 ? 1 - 1e-6 : s);
    }

    // PDE re-initialisation  phi_t + sgn(phi0)(|grad phi| - 1) = 0  with the
    // second-order sub-cell fix: one-sided differences next to the interface
    // use the interface itself (phi = 0) at its sub-cell location, so the
    // zero level set does not move. Local pseudo-time steps.
    reinitialize(iters) {
      const nx = this.nx, ny = this.ny, h = this.h;
      const phi = this.phi, phi0 = this.phi0, tmp = this.phiN;
      if (!this.gxp) { const n = this.nc; this.gxp = new Float64Array(n); this.gxm = new Float64Array(n); this.gyp = new Float64Array(n); this.gym = new Float64Array(n); }
      const gxp = this.gxp, gxm = this.gxm, gyp = this.gyp, gym = this.gym;
      phi0.set(phi); gxp.fill(0); gxm.fill(0); gyp.fill(0); gym.fill(0);
      const mm = (x, y) => (x * y <= 0 ? 0 : (Math.abs(x) < Math.abs(y) ? x : y));
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx - 1; i++) {
        const c = i + j * nx, a = phi0[c], b = phi0[c + 1];
        if (a * b >= 0) continue;
        const dl = i > 0 ? phi0[c - 1] - 2 * a + b : a - 2 * b + (i + 2 < nx ? phi0[c + 2] : b);
        const dr = i + 2 < nx ? a - 2 * b + phi0[c + 2] : dl;
        const s = TwoPhaseSolver.crossing(a, b, mm(dl, dr));
        gxp[c] = s * h; gxm[c + 1] = (1 - s) * h;
      }
      for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx; i++) {
        const c = i + j * nx, a = phi0[c], b = phi0[c + nx];
        if (a * b >= 0) continue;
        const dl = j > 0 ? phi0[c - nx] - 2 * a + b : a - 2 * b + (j + 2 < ny ? phi0[c + 2 * nx] : b);
        const dr = j + 2 < ny ? a - 2 * b + phi0[c + 2 * nx] : dl;
        const s = TwoPhaseSolver.crossing(a, b, mm(dl, dr));
        gyp[c] = s * h; gym[c + nx] = (1 - s) * h;
      }
      const ih = 1 / h, ih2 = ih * ih;
      if (!this.dxx) { this.dxx = new Float64Array(this.nc); this.dyy = new Float64Array(this.nc); }
      const dxx = this.dxx, dyy = this.dyy;
      for (let it = 0; it < iters; it++) {
        // second differences for the ENO2 corrections (zero-gradient at walls)
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
          const c = i + j * nx, p = phi[c];
          dxx[c] = ((i < nx - 1 ? phi[c + 1] : p) - 2 * p + (i > 0 ? phi[c - 1] : p)) * ih2;
          dyy[c] = ((j < ny - 1 ? phi[c + nx] : p) - 2 * p + (j > 0 ? phi[c - nx] : p)) * ih2;
        }
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
          const c = i + j * nx, p = phi[c], p0 = phi0[c];
          if (p0 === 0) { tmp[c] = 0; continue; }
          let dmin = h;
          let a, b, cc, d;
          const xl = i > 0 ? dxx[c - 1] : dxx[c], xr = i < nx - 1 ? dxx[c + 1] : dxx[c];
          const yb = j > 0 ? dyy[c - nx] : dyy[c], yt = j < ny - 1 ? dyy[c + nx] : dyy[c];
          const mxl = mm(dxx[c], xl), mxr = mm(dxx[c], xr), myb = mm(dyy[c], yb), myt = mm(dyy[c], yt);
          if (gxm[c] > 0) { const g = gxm[c]; a = p / g + 0.5 * g * mxl; if (g < dmin) dmin = g; }
          else a = i > 0 ? (p - phi[c - 1]) * ih + 0.5 * h * mxl : 0;
          if (gxp[c] > 0) { const g = gxp[c]; b = -p / g - 0.5 * g * mxr; if (g < dmin) dmin = g; }
          else b = i < nx - 1 ? (phi[c + 1] - p) * ih - 0.5 * h * mxr : 0;
          if (gym[c] > 0) { const g = gym[c]; cc = p / g + 0.5 * g * myb; if (g < dmin) dmin = g; }
          else cc = j > 0 ? (p - phi[c - nx]) * ih + 0.5 * h * myb : 0;
          if (gyp[c] > 0) { const g = gyp[c]; d = -p / g - 0.5 * g * myt; if (g < dmin) dmin = g; }
          else d = j < ny - 1 ? (phi[c + nx] - p) * ih - 0.5 * h * myt : 0;
          let G;
          if (p0 > 0) {
            const ap = a > 0 ? a : 0, bm = b < 0 ? b : 0, cp = cc > 0 ? cc : 0, dm = d < 0 ? d : 0;
            G = Math.sqrt(Math.max(ap * ap, bm * bm) + Math.max(cp * cp, dm * dm)) - 1;
            tmp[c] = p - 0.45 * dmin * G;
          } else {
            const am = a < 0 ? a : 0, bp = b > 0 ? b : 0, cm = cc < 0 ? cc : 0, dp = d > 0 ? d : 0;
            G = Math.sqrt(Math.max(am * am, bp * bp) + Math.max(cm * cm, dp * dp)) - 1;
            tmp[c] = p + 0.45 * dmin * G;
          }
        }
        phi.set(tmp);
      }
    }

    liquidVolume() {
      const phi = this.phi; let A = 0, L = 0;
      for (let c = 0; c < this.nc; c++) { A += this.heavL(phi[c]); L += this.delta(phi[c]); }
      const h2 = this.h * this.h;
      return { A: A * h2, L: L * h2 };
    }
    correctVolume() {
      const { A, L } = this.liquidVolume();
      this.stats.volDrift = this.volTarget > 0 ? (A - this.volTarget) / this.volTarget : 0;
      if (L <= 0 || this.volTarget <= 0) return;
      const s = (A - this.volTarget) / L;
      const phi = this.phi;
      for (let c = 0; c < this.nc; c++) phi[c] += s;
    }

    computeCurvature() {
      const nx = this.nx, ny = this.ny, h = this.h, phi = this.phi, K = this.kappa;
      const i2h = 0.5 / h, ih2 = 1 / (h * h), i4h2 = 0.25 / (h * h), kmax = 1 / h;
      for (let j = 0; j < ny; j++) {
        const jm = j > 0 ? j - 1 : 0, jp = j < ny - 1 ? j + 1 : ny - 1;
        for (let i = 0; i < nx; i++) {
          const c = i + j * nx, p = phi[c];
          if (Math.abs(p) > 3 * h) { K[c] = 0; continue; }
          const im = i > 0 ? i - 1 : 0, ip = i < nx - 1 ? i + 1 : nx - 1;
          const pl = phi[im + j * nx], pr = phi[ip + j * nx], pb = phi[i + jm * nx], pt = phi[i + jp * nx];
          const px = (pr - pl) * i2h, py = (pt - pb) * i2h;
          const pxx = (pr - 2 * p + pl) * ih2, pyy = (pt - 2 * p + pb) * ih2;
          const pxy = (phi[ip + jp * nx] - phi[ip + jm * nx] - phi[im + jp * nx] + phi[im + jm * nx]) * i4h2;
          const g2 = px * px + py * py;
          let k = 0;
          if (g2 > 1e-10) k = (pxx * py * py - 2 * px * py * pxy + pyy * px * px) / (g2 * Math.sqrt(g2));
          // shift curvature from the cell centre to the interface (exact for circles)
          let den = 1 - p * k; if (den < 0.25) den = 0.25;
          k = k / den;
          if (k > kmax) k = kmax; else if (k < -kmax) k = -kmax;
          K[c] = k;
        }
      }
    }

    // --------------------------------------------------------- forces
    applyBodyForces(dt) {
      const nx = this.nx, ny = this.ny, u = this.u, v = this.v;
      const dux = this.gx * dt, dvy = this.gy * dt;
      for (let j = 0; j < ny; j++) for (let i = 1; i < nx; i++) u[i + j * (nx + 1)] += dux;
      for (let j = 1; j <= ny; j++) for (let i = 0; i < nx; i++) v[i + j * nx] += dvy;
      const m = this.mouse;
      if (m && m.active) {
        const h = this.h, r = m.r, r2 = r * r;
        // relaxation rate towards the paddle velocity (1/s)
        const rate = Math.min(1, dt * 60);
        const i0 = Math.max(0, Math.floor((m.x - r) / h) - 1), i1 = Math.min(nx, Math.ceil((m.x + r) / h) + 1);
        const j0 = Math.max(0, Math.floor((m.y - r) / h) - 1), j1 = Math.min(ny, Math.ceil((m.y + r) / h) + 1);
        for (let j = j0; j < Math.min(j1, ny); j++) for (let i = Math.max(i0, 1); i < Math.min(i1, nx); i++) {
          const dx = i * h - m.x, dy = (j + 0.5) * h - m.y, d2 = dx * dx + dy * dy;
          if (d2 < r2) { const w = (1 - d2 / r2); const k = i + j * (nx + 1); u[k] += rate * w * w * (m.vx - u[k]); }
        }
        for (let j = Math.max(j0, 1); j <= Math.min(j1, ny); j++) for (let i = i0; i < Math.min(i1, nx); i++) {
          const dx = (i + 0.5) * h - m.x, dy = j * h - m.y, d2 = dx * dx + dy * dy;
          if (d2 < r2) { const w = (1 - d2 / r2); const k = i + j * nx; v[k] += rate * w * w * (m.vy - v[k]); }
        }
      }
    }

    // explicit variable-viscosity stress divergence, no-slip walls, stress-free top
    applyViscosity(dt) {
      const nx = this.nx, ny = this.ny, h = this.h, ih = 1 / h;
      const u = this.u, v = this.v, phi = this.phi;
      const muL = this.muL, muG = this.muG, rhoL = this.rhoL, rhoG = this.rhoG;
      const muC = this.muC, txx = this.tauXX, tyy = this.tauYY, txy = this.tauXY;
      const nu1 = nx + 1;
      for (let c = 0; c < this.nc; c++) muC[c] = muG + (muL - muG) * this.heavL(phi[c]);
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + j * nx;
        txx[c] = 2 * muC[c] * (u[i + 1 + j * nu1] - u[i + j * nu1]) * ih;
        tyy[c] = 2 * muC[c] * (v[i + (j + 1) * nx] - v[i + j * nx]) * ih;
      }
      // nodes (i,j) at x = i h, y = j h
      for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) {
        const n = i + j * nu1;
        if (j === ny) { txy[n] = 0; continue; } // open top: stress-free
        const im = Math.max(i - 1, 0), ip = Math.min(i, nx - 1), jm = Math.max(j - 1, 0), jp = Math.min(j, ny - 1);
        const phN = 0.25 * (phi[im + jm * nx] + phi[ip + jm * nx] + phi[im + jp * nx] + phi[ip + jp * nx]);
        const mu = muG + (muL - muG) * this.heavL(phN);
        // du/dy at node (between u(i,j-1) and u(i,j)) with no-slip ghost at the bottom
        let dudy;
        if (j === 0) dudy = 2 * u[i] * ih;
        else dudy = (u[i + j * nu1] - u[i + (j - 1) * nu1]) * ih;
        let dvdx;
        if (i === 0) dvdx = 2 * v[j * nx] * ih;
        else if (i === nx) dvdx = -2 * v[nx - 1 + j * nx] * ih;
        else dvdx = (v[i + j * nx] - v[i - 1 + j * nx]) * ih;
        txy[n] = mu * (dudy + dvdx);
      }
      for (let j = 0; j < ny; j++) for (let i = 1; i < nx; i++) {
        const k = i + j * nu1, c = i + j * nx;
        const f = (txx[c] - txx[c - 1]) * ih + (txy[i + (j + 1) * nu1] - txy[i + j * nu1]) * ih;
        const rho = rhoG + (rhoL - rhoG) * this.heavL(0.5 * (phi[c] + phi[c - 1]));
        this.uN[k] = u[k] + dt * f / rho;
      }
      for (let j = 1; j < ny; j++) for (let i = 0; i < nx; i++) {
        const k = i + j * nx, c = k;
        const f = (txy[i + 1 + j * nu1] - txy[i + j * nu1]) * ih + (tyy[c] - tyy[c - nx]) * ih;
        const rho = rhoG + (rhoL - rhoG) * this.heavL(0.5 * (phi[c] + phi[c - nx]));
        this.vN[k] = v[k] + dt * f / rho;
      }
      for (let j = 0; j < ny; j++) for (let i = 1; i < nx; i++) { const k = i + j * nu1; u[k] = this.uN[k]; }
      for (let j = 1; j < ny; j++) for (let i = 0; i < nx; i++) { const k = i + j * nx; v[k] = this.vN[k]; }
    }

    enforceWalls() {
      const nx = this.nx, ny = this.ny, u = this.u, v = this.v;
      for (let j = 0; j < ny; j++) { u[j * (nx + 1)] = 0; u[nx + j * (nx + 1)] = 0; }
      for (let i = 0; i < nx; i++) v[i] = 0;
    }

    // ------------------------------------------------------ projection
    buildPressureSystem(dt) {
      const nx = this.nx, ny = this.ny, h = this.h, nu1 = nx + 1;
      const phi = this.phi, K = this.kappa, sig = this.surfaceTension ? this.sigma : 0;
      const rhoL = this.rhoL, rhoG = this.rhoG;
      const bU = this.betaU, bV = this.betaV, cU = this.cU, cV = this.cV, bT = this.betaTop;
      const face = (pL, pR, kL, kR) => {
        const lL = pL < 0, lR = pR < 0;
        if (lL === lR) { this._c = 0; return lL ? 1 / rhoL : 1 / rhoG; }
        let th = pL / (pL - pR); if (th < 0) th = 0; else if (th > 1) th = 1;
        const rhoE = th * (lL ? rhoL : rhoG) + (1 - th) * (lR ? rhoL : rhoG);
        const J = sig * ((1 - th) * kL + th * kR);
        this._c = lL ? J : -J;
        return 1 / rhoE;
      };
      for (let j = 0; j < ny; j++) {
        bU[j * nu1] = 0; cU[j * nu1] = 0; bU[nx + j * nu1] = 0; cU[nx + j * nu1] = 0;
        for (let i = 1; i < nx; i++) {
          const L = i - 1 + j * nx, R = L + 1, k = i + j * nu1;
          bU[k] = face(phi[L], phi[R], K[L], K[R]); cU[k] = this._c;
        }
      }
      for (let i = 0; i < nx; i++) {
        bV[i] = 0; cV[i] = 0;
        bV[i + ny * nx] = 0; cV[i + ny * nx] = 0;
        bT[i] = phi[i + (ny - 1) * nx] < 0 ? 1 / rhoL : 1 / rhoG;
      }
      for (let j = 1; j < ny; j++) for (let i = 0; i < nx; i++) {
        const B = i + (j - 1) * nx, T = B + nx, k = i + j * nx;
        bV[k] = face(phi[B], phi[T], K[B], K[T]); cV[k] = this._c;
      }
      const Ad = this.Ad, Ax = this.Ax, Ay = this.Ay, rhs = this.rhs, u = this.u, v = this.v;
      const s = h / dt;
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + j * nx;
        const kl = i + j * nu1, kr = kl + 1, kb = c, kt = c + nx;
        const bt = j === ny - 1 ? bT[i] : bV[kt];
        Ad[c] = bU[kl] + bU[kr] + bV[kb] + bt;
        Ax[c] = i < nx - 1 ? -bU[kr] : 0;
        Ay[c] = j < ny - 1 ? -bV[kt] : 0;
        const div = u[kr] - u[kl] + v[kt] - v[kb];
        rhs[c] = -s * div + bU[kr] * cU[kr] - bU[kl] * cU[kl] + (j < ny - 1 ? bV[kt] * cV[kt] : 0) - bV[kb] * cV[kb];
      }
    }

    // Note: Ax is 0 on the last column and Ay on the last row, so couplings that
    // wrap to the next/previous row vanish and only the array ends need guards.
    applyA(x, out) {
      const nx = this.nx, n = this.nc, Ad = this.Ad, Ax = this.Ax, Ay = this.Ay;
      for (let c = 0; c < nx; c++) {
        let t = Ad[c] * x[c] + Ay[c] * x[c + nx];
        if (c > 0) t += Ax[c - 1] * x[c - 1];
        t += Ax[c] * x[c + 1];
        out[c] = t;
      }
      const e = n - nx;
      for (let c = nx; c < e; c++)
        out[c] = Ad[c] * x[c] + Ax[c] * x[c + 1] + Ax[c - 1] * x[c - 1] + Ay[c] * x[c + nx] + Ay[c - nx] * x[c - nx];
      for (let c = e; c < n; c++) {
        let t = Ad[c] * x[c] + Ax[c - 1] * x[c - 1] + Ay[c - nx] * x[c - nx];
        if (c < n - 1) t += Ax[c] * x[c + 1];
        out[c] = t;
      }
    }
    buildPrecon() {
      const nx = this.nx, n = this.nc, Ad = this.Ad, Ax = this.Ax, Ay = this.Ay, pc = this.pc;
      const tau = 0.97, sg = 0.25;
      for (let c = 0; c < n; c++) {
        let e = Ad[c];
        if (c > 0) { const p = pc[c - 1], a = Ax[c - 1] * p; e -= a * a + tau * Ax[c - 1] * Ay[c - 1] * p * p; }
        if (c >= nx) { const p = pc[c - nx], a = Ay[c - nx] * p; e -= a * a + tau * Ay[c - nx] * Ax[c - nx] * p * p; }
        if (e < sg * Ad[c]) e = Ad[c];
        pc[c] = 1 / Math.sqrt(e);
      }
    }
    applyPrecon(r, z) {
      const nx = this.nx, n = this.nc, Ax = this.Ax, Ay = this.Ay, pc = this.pc, q = this.q;
      q[0] = r[0] * pc[0];
      for (let c = 1; c < nx; c++) q[c] = (r[c] - Ax[c - 1] * pc[c - 1] * q[c - 1]) * pc[c];
      for (let c = nx; c < n; c++)
        q[c] = (r[c] - Ax[c - 1] * pc[c - 1] * q[c - 1] - Ay[c - nx] * pc[c - nx] * q[c - nx]) * pc[c];
      z[n - 1] = q[n - 1] * pc[n - 1];
      for (let c = n - 2; c >= n - nx; c--) z[c] = (q[c] - Ax[c] * pc[c] * z[c + 1]) * pc[c];
      for (let c = n - nx - 1; c >= 0; c--)
        z[c] = (q[c] - pc[c] * (Ax[c] * z[c + 1] + Ay[c] * z[c + nx])) * pc[c];
    }
    solvePressure() {
      const n = this.nc, p = this.p, r = this.r, z = this.z, s = this.s, q = this.q, rhs = this.rhs;
      let bn = 0; for (let c = 0; c < n; c++) { const a = Math.abs(rhs[c]); if (a > bn) bn = a; }
      // The residual times dt/h is the remaining net outflow (m/s) of a cell,
      // independent of the density: converge it to 1 micron/s.
      const tol = Math.max(this.pcgTol * this.h / this._dt, 1e-14);
      this.applyA(p, q);
      let rn = 0;
      for (let c = 0; c < n; c++) { r[c] = rhs[c] - q[c]; const a = Math.abs(r[c]); if (a > rn) rn = a; }
      if (rn <= tol) { this.stats.pcgIters = 0; this.stats.pcgRes = rn / (bn || 1); return; }
      this.buildPrecon();
      this.applyPrecon(r, z);
      let sigma = 0;
      for (let c = 0; c < n; c++) { s[c] = z[c]; sigma += z[c] * r[c]; }
      const maxIt = 400;
      let it = 0;
      for (it = 1; it <= maxIt; it++) {
        this.applyA(s, q);
        let sq = 0; for (let c = 0; c < n; c++) sq += s[c] * q[c];
        const alpha = sigma / sq;
        rn = 0;
        for (let c = 0; c < n; c++) {
          p[c] += alpha * s[c]; r[c] -= alpha * q[c];
          const a = Math.abs(r[c]); if (a > rn) rn = a;
        }
        if (rn <= tol) break;
        this.applyPrecon(r, z);
        let sn = 0; for (let c = 0; c < n; c++) sn += z[c] * r[c];
        const beta = sn / sigma; sigma = sn;
        for (let c = 0; c < n; c++) s[c] = z[c] + beta * s[c];
      }
      this.stats.pcgIters = Math.min(it, maxIt);
      this.stats.pcgRes = rn / (bn || 1);
    }
    project(dt) {
      this._dt = dt;
      this.buildPressureSystem(dt);
      this.solvePressure();
      const nx = this.nx, ny = this.ny, nu1 = nx + 1, k0 = dt / this.h;
      const p = this.p, u = this.u, v = this.v, bU = this.betaU, bV = this.betaV, cU = this.cU, cV = this.cV;
      for (let j = 0; j < ny; j++) for (let i = 1; i < nx; i++) {
        const k = i + j * nu1, c = i + j * nx;
        u[k] -= k0 * bU[k] * (p[c] - p[c - 1] + cU[k]);
      }
      for (let j = 1; j < ny; j++) for (let i = 0; i < nx; i++) {
        const k = i + j * nx;
        v[k] -= k0 * bV[k] * (p[k] - p[k - nx] + cV[k]);
      }
      for (let i = 0; i < nx; i++) v[i + ny * nx] -= k0 * this.betaTop[i] * (0 - p[i + (ny - 1) * nx]);
      this.enforceWalls();
    }

    // Liquid velocity extended into the air by `layers` rings of neighbour
    // averaging. Used to move the interface: the interface travels with the
    // liquid, whose inertia is ~800x that of the air.
    extendLiquidVelocity(layers) {
      const nx = this.nx, ny = this.ny, nu1 = nx + 1, phi = this.phi;
      const u = this.u0, v = this.v0, uE = this.uE, vE = this.vE;
      let kU = this.kU, kV = this.kV, kU2 = this.kU2, kV2 = this.kV2;
      uE.set(u); vE.set(v);
      for (let j = 0; j < ny; j++) for (let i = 0; i <= nx; i++) {
        const l = i > 0 ? phi[i - 1 + j * nx] < 0 : false, r = i < nx ? phi[i + j * nx] < 0 : false;
        kU[i + j * nu1] = (l || r) ? 1 : 0;
      }
      for (let j = 0; j <= ny; j++) for (let i = 0; i < nx; i++) {
        const b = j > 0 ? phi[i + (j - 1) * nx] < 0 : false, t = j < ny ? phi[i + j * nx] < 0 : false;
        kV[i + j * nx] = (b || t) ? 1 : 0;
      }
      for (let it = 0; it < layers; it++) {
        kU2.set(kU); kV2.set(kV);
        for (let j = 0; j < ny; j++) for (let i = 1; i < nx; i++) {
          const k = i + j * nu1; if (kU[k]) continue;
          let s = 0, n = 0;
          if (kU[k - 1]) { s += uE[k - 1]; n++; } if (kU[k + 1]) { s += uE[k + 1]; n++; }
          if (j > 0 && kU[k - nu1]) { s += uE[k - nu1]; n++; } if (j < ny - 1 && kU[k + nu1]) { s += uE[k + nu1]; n++; }
          if (n) { uE[k] = s / n; kU2[k] = 1; }
        }
        for (let j = 1; j <= ny; j++) for (let i = 0; i < nx; i++) {
          const k = i + j * nx; if (kV[k]) continue;
          let s = 0, n = 0;
          if (i > 0 && kV[k - 1]) { s += vE[k - 1]; n++; } if (i < nx - 1 && kV[k + 1]) { s += vE[k + 1]; n++; }
          if (kV[k - nx]) { s += vE[k - nx]; n++; } if (j < ny && kV[k + nx]) { s += vE[k + nx]; n++; }
          if (n) { vE[k] = s / n; kV2[k] = 1; }
        }
        let t = kU; kU = kU2; kU2 = t; t = kV; kV = kV2; kV2 = t;
      }
    }

    // Cap the speed on faces with air on both sides at airCapFactor x the
    // liquid speed (stabilisation of unresolved, one-cell-thin air squeeze jets).
    capAirVelocity() {
      const nx = this.nx, ny = this.ny, nu1 = nx + 1, phi = this.phi, u = this.u, v = this.v;
      const cap = Math.max(this.airCapFactor * this.maxVelocityLiquid(), 1.0);
      let n = 0;
      for (let j = 0; j < ny; j++) for (let i = 1; i < nx; i++) {
        const k = i + j * nu1;
        if (u[k] > cap || u[k] < -cap) if (phi[i - 1 + j * nx] > 0 && phi[i + j * nx] > 0) { u[k] = u[k] > 0 ? cap : -cap; n++; }
      }
      for (let j = 1; j <= ny; j++) for (let i = 0; i < nx; i++) {
        const k = i + j * nx;
        if (v[k] > cap || v[k] < -cap) if (phi[k - nx] > 0 && (j === ny || phi[k] > 0)) { v[k] = v[k] > 0 ? cap : -cap; n++; }
      }
      this.stats.airCapped = n;
    }

    // ------------------------------------------------------ time step
    maxVelocity() {
      let m = 0; const u = this.u, v = this.v;
      for (let k = 0; k < this.nu; k++) { const a = Math.abs(u[k]); if (a > m) m = a; }
      for (let k = 0; k < this.nv; k++) { const a = Math.abs(v[k]); if (a > m) m = a; }
      return m;
    }
    // max speed over liquid cells and a band of 3 cells around the interface.
    // The air far from the interface carries negligible momentum and the
    // limited MacCormack scheme stays stable there at CFL > 1.
    maxVelocityLiquid() {
      const nx = this.nx, ny = this.ny, u = this.u, v = this.v, phi = this.phi;
      let m = 0;
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + j * nx;
        if (phi[c] > 0) continue;
        const a = Math.max(Math.abs(u[i + j * (nx + 1)]), Math.abs(u[i + 1 + j * (nx + 1)]), Math.abs(v[c]), Math.abs(v[c + nx]));
        if (a > m) m = a;
      }
      return m;
    }
    stableDt() {
      const h = this.h;
      const um = this.maxVelocityLiquid();
      this.stats.umax = um;
      let dt = 1 / 120;
      if (um > 1e-9) dt = Math.min(dt, this.cfl * h / um);
      // hard safety: never let anything move more than 3 cells per step
      const ua = this.maxVelocity();
      if (ua > 1e-9) dt = Math.min(dt, 3 * h / ua);
      const gmag = Math.hypot(this.gx, this.gy);
      if (gmag > 0) dt = Math.min(dt, Math.sqrt(h / gmag));
      if (this.surfaceTension && this.sigma > 0) // Brackbill capillary constraint
        dt = Math.min(dt, 0.8 * Math.sqrt(0.5 * (this.rhoL + this.rhoG) * h * h * h / (2 * Math.PI * this.sigma)));
      const nuMax = Math.max(this.muL / this.rhoL, this.muG / this.rhoG);
      dt = Math.min(dt, 0.15 * h * h / nuMax);
      return dt;
    }

    step(dt) {
      const nx = this.nx, ny = this.ny;
      this.u0.set(this.u); this.v0.set(this.v);
      // account for liquid leaving through the open top (inflow brings air)
      let flux = 0;
      for (let i = 0; i < nx; i++) { const vt = this.v[i + ny * nx]; if (vt > 0) flux += vt * this.heavL(this.phi[i + (ny - 1) * nx]); }
      this.volTarget -= flux * this.h * dt;

      // Liquid velocity extrapolated 4 cells into the air (Gibou et al. 2007).
      // It moves the interface and is the field whose momentum is advected, so a
      // face swept by the interface inherits liquid, not air, velocity. (Air
      // further away keeps its own velocity; the projection restores the air flow.)
      this.extendLiquidVelocity(4);
      this.au = this.uE; this.av = this.vE;
      this.advect(this.phi, 0, this.phiN, dt); this.phi.set(this.phiN);
      this.advect(this.uE, 1, this.u, dt);
      this.advect(this.vE, 2, this.v, dt);
      this.au = this.u0; this.av = this.v0;
      this.enforceWalls();
      this.reinitialize(this.reinitIters);
      this.correctVolume();
      this.computeCurvature();
      // viscosity acts on the advected (divergence-free) field; body forces are
      // added afterwards so that wall shear never acts on the unprojected g*dt
      if (this.muL > 0) this.applyViscosity(dt);
      this.applyBodyForces(dt);
      this.enforceWalls();
      this.project(dt);
      if (this.airCapFactor > 0) this.capAirVelocity();
      this.t += dt;
      this.stats.dt = dt;
      this.stats.steps++;
    }

    // ------------------------------------------------------ diagnostics
    maxDivergence() {
      const nx = this.nx, ny = this.ny, u = this.u, v = this.v; let m = 0;
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const d = Math.abs(u[i + 1 + j * (nx + 1)] - u[i + j * (nx + 1)] + v[i + (j + 1) * nx] - v[i + j * nx]) / this.h;
        if (d > m) m = d;
      }
      return m;
    }
    kineticEnergy() { // liquid kinetic energy per metre of tank depth (J/m)
      const nx = this.nx, ny = this.ny, u = this.u, v = this.v; let e = 0;
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + j * nx;
        const uc = 0.5 * (u[i + j * (nx + 1)] + u[i + 1 + j * (nx + 1)]);
        const vc = 0.5 * (v[c] + v[c + nx]);
        e += this.heavL(this.phi[c]) * (uc * uc + vc * vc);
      }
      return 0.5 * this.rhoL * e * this.h * this.h;
    }
    frontPosition() { // right-most liquid point on the bottom row
      const nx = this.nx, phi = this.phi;
      for (let i = nx - 1; i >= 0; i--) if (phi[i] < 0) {
        if (i === nx - 1) return this.W;
        const a = phi[i], b = phi[i + 1];
        return (i + 0.5 + a / (a - b)) * this.h;
      }
      return 0;
    }
    snapshot(withFields) {
      const nx = this.nx, ny = this.ny, nc = this.nc, u = this.u, v = this.v;
      const phi = new Float32Array(nc);
      for (let c = 0; c < nc; c++) phi[c] = this.phi[c];
      const out = { phi };
      if (withFields) {
        const speed = new Float32Array(nc), vort = new Float32Array(nc), pres = new Float32Array(nc);
        const uc = this.phiN, vc = this.phi0; // scratch (overwritten each step anyway)
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
          const c = i + j * nx;
          uc[c] = 0.5 * (u[i + j * (nx + 1)] + u[i + 1 + j * (nx + 1)]);
          vc[c] = 0.5 * (v[c] + v[c + nx]);
          speed[c] = Math.hypot(uc[c], vc[c]);
          pres[c] = this.p[c];
        }
        const i2h = 0.5 / this.h;
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
          const c = i + j * nx;
          const vr = vc[Math.min(i + 1, nx - 1) + j * nx], vl = vc[Math.max(i - 1, 0) + j * nx];
          const ut = uc[i + Math.min(j + 1, ny - 1) * nx], ub = uc[i + Math.max(j - 1, 0) * nx];
          vort[c] = (vr - vl) * i2h - (ut - ub) * i2h;
        }
        out.speed = speed; out.vort = vort; out.pres = pres;
      }
      return out;
    }
  }

  // ------------------------------------------------------------- scenes
  const sdBox = (x, y, x0, y0, x1, y1) => {
    const cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1), hx = 0.5 * (x1 - x0), hy = 0.5 * (y1 - y0);
    const dx = Math.abs(x - cx) - hx, dy = Math.abs(y - cy) - hy;
    const ox = Math.max(dx, 0), oy = Math.max(dy, 0);
    return Math.hypot(ox, oy) + Math.min(Math.max(dx, dy), 0);
  };
  const sdCircle = (x, y, cx, cy, r) => Math.hypot(x - cx, y - cy) - r;

  // all geometry in a tank of width 0.6 m (height follows grid aspect, 0.375 m for 8:5)
  const SCENES = {
    dam: {
      name: 'Dam break',
      liquid: [['box', -1, -1, 0.12, 0.24]], // a x 2a column (n^2 = 2), a = 12 cm
    },
    double: {
      name: 'Double dam break',
      liquid: [['box', -1, -1, 0.11, 0.24], ['box', 0.49, -1, 1.6, 0.24], ['box', -1, -1, 1.6, 0.02]],
    },
    drop: {
      name: 'Drop impact',
      liquid: [['box', -1, -1, 1.6, 0.10], ['circle', 0.30, 0.24, 0.032]],
      init: (S) => { // the drop starts moving downward at 1.5 m/s
        const nx = S.nx, h = S.h;
        for (let j = 1; j < S.ny; j++) for (let i = 0; i < nx; i++) {
          const x = (i + 0.5) * h, y = j * h;
          if (sdCircle(x, y, 0.30, 0.24, 0.032) < 2 * h) S.v[i + j * nx] = -1.5;
        }
      },
    },
    bubbles: {
      name: 'Rising air bubbles',
      liquid: [['box', -1, -1, 1.6, 0.31]],
      bubbles: [[0.17, 0.07, 0.035], [0.37, 0.05, 0.022], [0.47, 0.13, 0.014], [0.27, 0.17, 0.011], [0.08, 0.20, 0.008]],
    },
    slosh: {
      name: 'Resonant sloshing',
      liquid: [['box', -1, -1, 1.6, 0.12]],
      slosh: { amp: 0.012, ratio: 1.0 },
    },
    pool: {
      name: 'Still pool (stir it)',
      liquid: [['box', -1, -1, 1.6, 0.16]],
    },
  };

  function initScene(S, key) {
    const sc = SCENES[key] || SCENES.dam;
    const nx = S.nx, ny = S.ny, h = S.h;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const x = (i + 0.5) * h, y = (j + 0.5) * h;
      let d = 1e9;
      for (const g of sc.liquid) {
        const dd = g[0] === 'box' ? sdBox(x, y, g[1], g[2], g[3], g[4]) : sdCircle(x, y, g[1], g[2], g[3]);
        if (dd < d) d = dd;
      }
      if (sc.bubbles) for (const b of sc.bubbles) d = Math.max(d, -sdCircle(x, y, b[0], b[1], b[2]));
      S.phi[i + j * nx] = d;
    }
    S.u.fill(0); S.v.fill(0); S.p.fill(0);
    if (sc.init) sc.init(S);
    S.t = 0; S.stats.steps = 0;
    S.reinitialize(40);
    S.volTarget = S.liquidVolume().A;
    S.computeCurvature();
    return sc;
  }

  // ------------------------------------------------------------- runner
  // Drives the solver: picks stable time steps, lands exactly on output
  // times (for replay), applies tank motion (tilt + harmonic sloshing).
  class Runner {
    constructor(opts) {
      this.frameDt = 1 / 30;
      this.reset(opts);
    }
    reset(o) {
      this.opts = Object.assign({ nx: 192, ny: 120, liquid: 'water', scene: 'dam' }, o || {});
      const W = 0.6;
      this.sim = new TwoPhaseSolver({ nx: this.opts.nx, ny: this.opts.ny, W, liquid: this.opts.liquid });
      const sc = initScene(this.sim, this.opts.scene);
      this.tilt = 0;
      this.sloshAmp = sc.slosh ? sc.slosh.amp : 0;
      this.sloshRatio = sc.slosh ? sc.slosh.ratio : 1;
      this.sloshPhase = 0;
      this.nextOut = 0;
      this.frameIndex = 0;
      this.wallSimStart = null;
      this.lastPost = 0;
      this.stepMs = 0;
      this.pendingOut = true; // emit frame at t = 0
      this.speedCap = 1; // never run faster than real time
    }
    naturalFrequency() { // first sloshing mode, linear theory (rad/s)
      const S = this.sim; const d = S.volTarget / S.W; const L = S.W;
      return Math.sqrt(Math.PI * S.g / L * Math.tanh(Math.PI * d / L));
    }
    tankState() {
      const w = this.naturalFrequency() * this.sloshRatio;
      return { tilt: this.tilt, x: this.sloshAmp * Math.sin(this.sloshPhase), omega: w };
    }
    updateGravity() {
      const S = this.sim, th = this.tilt;
      const w = this.naturalFrequency() * this.sloshRatio;
      // tank displacement X = A sin(phase) => fictitious acceleration -X'' = A w^2 sin(phase)
      const ax = this.sloshAmp * w * w * Math.sin(this.sloshPhase);
      S.gx = -S.g * Math.sin(th) + ax;
      S.gy = -S.g * Math.cos(th);
    }
    makeFrame(record) {
      const S = this.sim;
      const snap = S.snapshot(true);
      return Object.assign(snap, {
        t: S.t, record, index: record ? this.frameIndex++ : -1,
        nx: S.nx, ny: S.ny, W: S.W, H: S.H, tank: this.tankState(),
        stats: Object.assign({}, S.stats, {
          t: S.t, stepMs: this.stepMs, ke: S.kineticEnergy(), front: S.frontPosition(),
          divMax: S.maxDivergence(), rhoL: S.rhoL, sigma: S.sigma, muL: S.muL,
          f1: this.naturalFrequency() / (2 * Math.PI),
        }),
      });
    }
    // advance for up to budgetMs of wall time; returns frames to display
    advance(budgetMs, now) {
      const frames = [];
      const S = this.sim;
      if (this.pendingOut) { frames.push(this.makeFrame(true)); this.nextOut = this.frameDt; this.pendingOut = false; }
      if (this.wallSimStart === null) this.wallSimStart = now - S.t * 1000;
      const t0 = performance.now();
      while (performance.now() - t0 < budgetMs) {
        // do not run ahead of real time
        const wallT = (performance.now() - this.wallSimStart) / 1000 * this.speedCap;
        if (S.t > wallT) break;
        this.updateGravity();
        let dt = S.stableDt();
        const remain = this.nextOut - S.t;
        let hit = false;
        if (dt >= remain - 1e-12) { dt = remain; hit = true; }
        else if (dt > 0.5 * remain) dt = 0.5 * remain;
        const ts = performance.now();
        S.step(dt);
        this.stepMs = 0.9 * this.stepMs + 0.1 * (performance.now() - ts);
        this.sloshPhase += this.naturalFrequency() * this.sloshRatio * dt;
        if (!isFinite(S.p[0])) throw new Error('Simulation diverged');
        if (hit) {
          S.t = this.nextOut; // remove round-off
          frames.push(this.makeFrame(true));
          this.nextOut += this.frameDt;
        }
      }
      // keep the real-time clock honest when the sim is slower than real time
      const wallT = (performance.now() - this.wallSimStart) / 1000 * this.speedCap;
      if (wallT > S.t + 0.05) this.wallSimStart = performance.now() - (S.t + 0.05) * 1000 / this.speedCap;
      if (!frames.length && performance.now() - this.lastPost > 40) frames.push(this.makeFrame(false));
      if (frames.length) this.lastPost = performance.now();
      return frames;
    }
    pauseClock() { this.wallSimStart = null; }
  }

  return { TwoPhaseSolver, Runner, SCENES, LIQUIDS, AIR, initScene };
}

if (typeof module !== 'undefined' && module.exports) module.exports = createTwoPhaseLib();
