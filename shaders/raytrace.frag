// Ported from index.html (WebGL2) to desktop GLSL.
#version 330 core
in vec2 vUv; out vec4 outColor;
uniform sampler2D uPhi; uniform vec2 uPhiTexel;
uniform vec3 uTank;               // inner W,H,D (m)
uniform mat3 uTankRot; uniform vec3 uTankPos;
uniform vec3 uCamPos; uniform mat3 uCam; uniform float uTanFov; uniform vec2 uRes;
uniform vec3 uAbsorb; uniform float uScatter; uniform vec3 uScatCol; uniform float uIor;
uniform float uMinStep; uniform float uTime; uniform vec2 uShift;

const vec3 KEY = normalize(vec3(-0.45, 0.85, 0.55));
const float WALLZ = -0.42;
const float GLASS = 0.006;

// Level set lookup. 2D: phi(x,y) extruded through the depth. 3D (PHI3D):
// a volume texture, blended between two frames for smooth replay.
#ifdef PHI3D
// RGB = level sets of liquid 1, liquid 2 and air (negative inside each)
uniform sampler3D uPhi3, uPhi3B; uniform float uMix3; uniform vec3 uPhi3Texel;
uniform vec3 uAbsorb2; uniform float uScatter2; uniform vec3 uScatCol2; uniform float uIor2;
vec3 lsW(vec3 p){
  vec3 q = vec3(p.x / uTank.x, p.y / uTank.y, p.z / uTank.z + 0.5);
  return mix(texture(uPhi3, q).rgb, texture(uPhi3B, q).rgb, uMix3);
}
float phiW(vec3 p){ vec3 l = lsW(p); return min(l.x, l.y); } // liquid (either)
int phaseW(vec3 l){ return (l.x <= l.y && l.x <= l.z) ? 0 : (l.y <= l.z ? 1 : 2); }
float comp(vec3 v, int i){ return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
// normal of the boundary of phase a against phase b (points from a into b)
vec3 nrmPair(vec3 p, int a, int b){
  vec3 e = uPhi3Texel * uTank;
  vec3 xp = lsW(p + vec3(e.x,0,0)), xm = lsW(p - vec3(e.x,0,0)), yp = lsW(p + vec3(0,e.y,0)), ym = lsW(p - vec3(0,e.y,0)), zp = lsW(p + vec3(0,0,e.z)), zm = lsW(p - vec3(0,0,e.z));
  vec3 g = vec3(comp(xp,a) - comp(xp,b) - comp(xm,a) + comp(xm,b), comp(yp,a) - comp(yp,b) - comp(ym,a) + comp(ym,b), comp(zp,a) - comp(zp,b) - comp(zm,a) + comp(zm,b)) / e;
  float l = length(g);
  return l > 1e-6 ? g / l : vec3(0.,1.,0.);
}
float iorP(int ph){ return ph == 0 ? uIor : (ph == 1 ? uIor2 : 1.0); }
#define STEPSCALE 1.0
#else
float phiAt(vec2 p){ return texture(uPhi, p / uTank.xy).r; }
float phiW(vec3 p){ return phiAt(p.xy); }
vec3 nrmW(vec3 p){
  vec2 e = 1.5 * uPhiTexel * uTank.xy;
  float dx = phiAt(p.xy+vec2(e.x,0.)) - phiAt(p.xy-vec2(e.x,0.));
  float dy = phiAt(p.xy+vec2(0.,e.y)) - phiAt(p.xy-vec2(0.,e.y));
  vec2 g = vec2(dx/e.x, dy/e.y); float l = length(g);
  return l > 1e-6 ? vec3(g/l, 0.) : vec3(0.,1.,0.);
}
#define STEPSCALE sxy
#endif
vec2 boxT(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax){
  vec3 r = mix(rd, vec3(1e-7), lessThan(abs(rd), vec3(1e-7)));
  vec3 inv = 1.0/r, t0 = (bmin-ro)*inv, t1 = (bmax-ro)*inv;
  vec3 a = min(t0,t1), b = max(t0,t1);
  return vec2(max(max(a.x,a.y),a.z), min(min(b.x,b.y),b.z));
}
vec3 boxN(vec3 p, vec3 bmin, vec3 bmax){
  vec3 dn = abs(p-bmin), dx = abs(p-bmax); float m = dn.x; vec3 n = vec3(-1,0,0);
  if (dx.x<m){m=dx.x;n=vec3(1,0,0);} if (dn.y<m){m=dn.y;n=vec3(0,-1,0);} if (dx.y<m){m=dx.y;n=vec3(0,1,0);}
  if (dn.z<m){m=dn.z;n=vec3(0,0,-1);} if (dx.z<m){m=dx.z;n=vec3(0,0,1);} return n;
}
// distance of a point on the box surface to the nearest box edge (glass edge look)
float edgeDist(vec3 p, vec3 n, vec3 bmin, vec3 bmax){
  vec3 d = min(p-bmin, bmax-p); vec3 a = abs(n);
  float e = 1e9;
  if (a.x < 0.5) e = min(e, d.x); if (a.y < 0.5) e = min(e, d.y); if (a.z < 0.5) e = min(e, d.z);
  return e;
}
float fresnel(float ci, float eta){ // eta = n1/n2
  ci = clamp(ci, 0., 1.);
  float s2 = eta*eta*(1.0-ci*ci); if (s2 >= 1.0) return 1.0;
  float ct = sqrt(1.0-s2);
  float rs = (eta*ci-ct)/(eta*ci+ct), rp = (ci-eta*ct)/(ci+eta*ct);
  return 0.5*(rs*rs+rp*rp);
}
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
float noise(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x), mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x), f.y); }

vec3 env(vec3 d){
  vec3 c = mix(vec3(0.035,0.038,0.045), vec3(0.20,0.215,0.235), smoothstep(-0.3, 0.9, d.y));
  // key softbox
  float k = dot(d, KEY);
  if (k > 0.0){
    vec3 U = normalize(cross(KEY, vec3(0,0,1))), V = cross(U, KEY);
    vec3 q = d/k - KEY; float a = abs(dot(q,U)), b = abs(dot(q,V));
    c += vec3(7.5,7.2,6.8) * smoothstep(0.42,0.36,a) * smoothstep(0.30,0.24,b);
  }
  // cool rim strip from the right/back
  vec3 R = normalize(vec3(0.9, 0.35, -0.3));
  float r = dot(d, R);
  if (r > 0.0){ vec3 U = normalize(cross(R, vec3(0,1,0))); vec3 q = d/r - R; float a = abs(dot(q,U)), b = abs(q.y);
    c += vec3(1.6,1.9,2.4) * smoothstep(0.06,0.03,a) * smoothstep(0.9,0.6,b); }
  return c;
}

// light transmitted from the key light to a room point through the tank (soft, water-tinted shadow)
vec3 tankShadow(vec3 pw){
  mat3 Rt = transpose(uTankRot);
  vec3 bmin = vec3(-GLASS, -0.012, -0.5*uTank.z-GLASS), bmax = vec3(uTank.x+GLASS, uTank.y, 0.5*uTank.z+GLASS);
  vec3 acc = vec3(0.0);
  for (int s=0; s<4; s++){
    vec2 o = vec2(float(s&1)-0.5, float(s>>1)-0.5) * 0.16;
    vec3 U = normalize(cross(KEY, vec3(0,0,1))), V = cross(U, KEY);
    vec3 L = normalize(KEY + o.x*U + o.y*V);
    vec3 ro = Rt*(pw - uTankPos), rd = Rt*L;
    vec2 t = boxT(ro, rd, bmin, bmax);
    vec3 tr = vec3(1.0);
    if (t.x < t.y && t.y > 0.0){
      float t0 = max(t.x, 0.0), len = t.y - t0, liq = 0.0;
#ifdef PHI3D
      float l1 = 0.0, l2 = 0.0;
      for (int i=0;i<6;i++){ vec3 q = ro + rd*(t0 + len*(float(i)+0.5)/6.0); if (q.y < uTank.y){ int ph = phaseW(lsW(q)); l1 += ph == 0 ? 1.0 : 0.0; l2 += ph == 1 ? 1.0 : 0.0; } }
      l1 /= 6.0; l2 /= 6.0; liq = l1 + l2;
      tr = vec3(0.86) * exp(-(uAbsorb*l1 + uAbsorb2*l2)*len) * mix(1.0, 0.72, liq);
#else
      for (int i=0;i<6;i++){ vec3 q = ro + rd*(t0 + len*(float(i)+0.5)/6.0); liq += (q.y < uTank.y && phiW(q) < 0.0) ? 1.0 : 0.0; }
      liq /= 6.0;
      tr = vec3(0.86) * exp(-uAbsorb*len*liq) * mix(1.0, 0.72, liq);
#endif
    }
    acc += tr;
  }
  return acc*0.25;
}

vec3 shadeRoom(vec3 ro, vec3 rd){
  float tf = rd.y < -1e-5 ? -ro.y/rd.y : 1e9;
  float tw = rd.z < -1e-5 ? (WALLZ-ro.z)/rd.z : 1e9;
  float t = min(tf, tw);
  if (t > 40.0) return env(rd);
  vec3 p = ro + rd*t, n, alb;
  if (tf < tw){
    n = vec3(0,1,0);
    float g = noise(p.xz*55.0)*0.5 + noise(p.xz*9.0)*0.5;
    alb = vec3(0.20,0.205,0.215) * (0.85 + 0.25*g);
  } else {
    n = vec3(0,0,1);
    vec2 uv = p.xy / 0.05; vec2 f = fract(uv), id = floor(uv);
    float grout = min(min(f.x,1.0-f.x), min(f.y,1.0-f.y));
    float gm = smoothstep(0.018, 0.04, grout);
    alb = mix(vec3(0.33,0.33,0.32), vec3(0.78,0.79,0.80)*(0.95+0.07*hash(id)), gm);
  }
  vec3 sh = tankShadow(p);
  float ndl = max(dot(n, KEY), 0.0);
  // contact darkening under the tank
  vec3 pl = transpose(uTankRot)*(p - uTankPos);
  float dxz = length(max(abs(vec2(pl.x - 0.5*uTank.x, pl.z)) - vec2(0.5*uTank.x, 0.5*uTank.z), 0.0));
  float ao = tf < tw ? mix(0.55, 1.0, smoothstep(0.0, 0.05, dxz)) : 1.0;
  float fade = exp(-0.12*t*t);
  vec3 c = alb * (vec3(0.22,0.23,0.25)*ao + vec3(1.35,1.3,1.22)*ndl*sh);
  if (tf < tw){ float F = 0.04 + 0.5*pow(1.0-max(-rd.y,0.0), 5.0); c = mix(c, env(reflect(rd,n)), F*0.6); }
  return mix(env(rd)*0.6, c, fade);
}
vec3 roomFromLocal(vec3 p, vec3 d){ return shadeRoom(uTankRot*p + uTankPos, uTankRot*d); }

#ifdef PHI3D
// media: -1 room, 0 liquid 1, 1 liquid 2, 2 air inside the tank
vec3 traceScene(vec3 roW, vec3 rdW){
  mat3 Rt = transpose(uTankRot);
  vec3 ro = Rt*(roW - uTankPos), rd = Rt*rdW;
  vec3 bmin = vec3(0.0, 0.0, -0.5*uTank.z), bmax = vec3(uTank.x, uTank.y, 0.5*uTank.z);
  vec3 col = vec3(0.0), thr = vec3(1.0);
  int med = -1;
  for (int ev = 0; ev < 12; ev++){
    if (dot(thr, vec3(1.0)) < 0.01) break;
    if (med < 0){
      vec2 tb = boxT(ro, rd, bmin, bmax);
      vec3 pw = uTankRot*ro + uTankPos, dw = uTankRot*rd;
      float tf = dw.y < -1e-5 ? -pw.y/dw.y : 1e9;
      if (tb.x > 1e-5 && tb.x < tb.y && tb.x < tf){
        vec3 p = ro + rd*tb.x; vec3 n = boxN(p, bmin, bmax);
        bool top = n.y > 0.5;
        if (!top){
          float ci = -dot(rd, n);
          float F = fresnel(ci, 1.0/1.5);
          float e = edgeDist(p, n, bmin, bmax);
          if (e < GLASS){ F = mix(0.6, F, e/GLASS); thr *= vec3(0.55,0.72,0.68); }
          col += thr * F * roomFromLocal(p, reflect(rd, n));
          thr *= (1.0 - F) * vec3(0.975, 0.99, 0.985);
        }
        int ph = top ? 2 : phaseW(lsW(p + rd*1e-3));
        if (ph != 2) rd = refract(rd, n, 1.0/iorP(ph));
        med = ph; ro = p + rd*1e-4;
      } else { col += thr * shadeRoom(pw, dw); break; }
      continue;
    }
    // march inside phase `med` until its level set turns positive
    float tExit = boxT(ro, rd, bmin, bmax).y;
    float t = 0.0, tPrev = 0.0, d = -comp(lsW(ro), med);
    bool hit = false;
    for (int i = 0; i < 96; i++){
      if (d < 0.0){ hit = true; break; }
      tPrev = t;
      t += max(d*0.9, uMinStep);
      if (t >= tExit){ t = tExit; d = -comp(lsW(ro+rd*t), med); hit = d < 0.0; break; }
      d = -comp(lsW(ro+rd*t), med);
    }
    if (hit){
      for (int k=0;k<7;k++){ float tm = 0.5*(tPrev+t); if (-comp(lsW(ro+rd*tm), med) < 0.0) t = tm; else tPrev = tm; }
    } else t = tExit;
    if (med != 2){ // Beer–Lambert absorption + single-scatter glow in the liquid
      vec3 ab = med == 0 ? uAbsorb : uAbsorb2; float sc = med == 0 ? uScatter : uScatter2; vec3 scc = med == 0 ? uScatCol : uScatCol2;
      vec3 sig = ab + vec3(sc);
      vec3 T = exp(-sig*t);
      col += thr * (1.0 - T) * (sc/sig) * scc;
      thr *= T;
    }
    vec3 p = ro + rd*t;
    if (hit){
      vec3 L = lsW(p + rd*1e-3);
      int nx = med == 0 ? (L.y < L.z ? 1 : 2) : (med == 1 ? (L.x < L.z ? 0 : 2) : (L.x < L.y ? 0 : 1)); // phase entered
      vec3 n = nrmPair(p, med, nx); // from med into nx
      float eta = iorP(med) / iorP(nx);
      float ci = clamp(dot(rd, n), 0.0, 1.0);
      float F = fresnel(ci, eta);
      vec3 tdir = refract(rd, -n, eta);
      bool tir = dot(tdir, tdir) < 0.5;
      if (med == 2){ // air -> liquid
        col += thr * F * roomFromLocal(p, reflect(rd, -n));
        thr *= 1.0 - F; rd = tdir; med = nx; ro = p + n*2e-4;
      } else if (nx == 2){ // liquid -> air
        if (F > 0.5 || tir){
          if (!tir) col += thr * (1.0 - F) * roomFromLocal(p, tdir);
          thr *= F; rd = reflect(rd, -n); ro = p - n*2e-4;
        } else {
          col += thr * F * (med == 0 ? uScatCol : uScatCol2) * 0.25;
          thr *= 1.0 - F; rd = tdir; med = 2; ro = p + n*2e-4;
        }
      } else { // liquid -> other liquid: weak reflection, refract
        if (tir){ rd = reflect(rd, -n); ro = p - n*2e-4; }
        else { col += thr * F * (med == 0 ? uScatCol : uScatCol2) * 0.5; thr *= 1.0 - F; rd = tdir; med = nx; ro = p + n*2e-4; }
      }
    } else { // leaving through the box
      vec3 n = boxN(p, bmin, bmax);
      bool top = n.y > 0.5;
      float e = edgeDist(p, n, bmin, bmax);
      if (med != 2 && !top){
        float eta = iorP(med);
        float F = fresnel(dot(rd, n), eta);
        vec3 tdir = refract(rd, -n, eta);
        if (dot(tdir,tdir) < 0.5){ rd = reflect(rd, n); ro = p - n*1e-4; continue; }
        thr *= 1.0 - F; rd = tdir;
      } else if (!top){
        thr *= 1.0 - fresnel(dot(rd,n), 1.0/1.5);
      }
      if (!top){ thr *= vec3(0.975, 0.99, 0.985); if (e < GLASS) thr *= vec3(0.55,0.72,0.68); }
      med = -1; ro = p + rd*1e-4;
    }
  }
  return col;
}
#else
vec3 traceScene(vec3 roW, vec3 rdW){
  mat3 Rt = transpose(uTankRot);
  vec3 ro = Rt*(roW - uTankPos), rd = Rt*rdW;
  vec3 bmin = vec3(0.0, 0.0, -0.5*uTank.z), bmax = vec3(uTank.x, uTank.y, 0.5*uTank.z);
  vec3 col = vec3(0.0), thr = vec3(1.0);
  int medium = 0; // 0 room air, 1 tank air, 2 liquid
  for (int ev = 0; ev < 10; ev++){
    if (dot(thr, vec3(1.0)) < 0.01) break;
    if (medium == 0){
      vec2 tb = boxT(ro, rd, bmin, bmax);
      vec3 pw = uTankRot*ro + uTankPos, dw = uTankRot*rd;
      float tf = dw.y < -1e-5 ? -pw.y/dw.y : 1e9;
      if (tb.x > 1e-5 && tb.x < tb.y && tb.x < tf){
        vec3 p = ro + rd*tb.x; vec3 n = boxN(p, bmin, bmax);
        bool top = n.y > 0.5;
        if (!top){
          float ci = -dot(rd, n);
          float F = fresnel(ci, 1.0/1.5);
          float e = edgeDist(p, n, bmin, bmax);
          if (e < GLASS){ F = mix(0.6, F, e/GLASS); thr *= vec3(0.55,0.72,0.68); }
          col += thr * F * roomFromLocal(p, reflect(rd, n));
          thr *= (1.0 - F) * vec3(0.975, 0.99, 0.985);
        }
        if (!top && phiW(p) < 0.0){ rd = refract(rd, n, 1.0/uIor); medium = 2; }
        else medium = 1;
        ro = p + rd*1e-4;
      } else { col += thr * shadeRoom(pw, dw); break; }
    } else {
      bool liquid = medium == 2;
      float tExit = boxT(ro, rd, bmin, bmax).y;
      float sxy = max(length(rd.xy), 1e-3);
      float t = 0.0, tPrev = 0.0, d = phiW(ro) * (liquid ? -1.0 : 1.0);
      bool hit = false;
      for (int i = 0; i < 80; i++){
        if (d < 0.0){ hit = true; break; }
        tPrev = t;
        t += max(d*0.9, uMinStep) / STEPSCALE;
        if (t >= tExit){ t = tExit; d = phiW(ro+rd*t) * (liquid ? -1.0 : 1.0); hit = d < 0.0; break; }
        d = phiW(ro+rd*t) * (liquid ? -1.0 : 1.0);
      }
      if (hit){
        for (int k=0;k<7;k++){ float tm = 0.5*(tPrev+t); if (phiW(ro+rd*tm)*(liquid?-1.0:1.0) < 0.0) t = tm; else tPrev = tm; }
      } else t = tExit;
      if (liquid){ // Beer–Lambert absorption + single-scatter glow
        vec3 sig = uAbsorb + vec3(uScatter);
        vec3 T = exp(-sig*t);
        col += thr * (1.0 - T) * (uScatter/sig) * uScatCol;
        thr *= T;
      }
      vec3 p = ro + rd*t;
      if (hit){
        vec3 n = nrmW(p); // points from liquid into air
        if (!liquid){ // air -> liquid
          float ci = -dot(rd, n);
          float F = fresnel(ci, 1.0/uIor);
          col += thr * F * roomFromLocal(p, reflect(rd, n));
          thr *= 1.0 - F;
          rd = refract(rd, n, 1.0/uIor); medium = 2; ro = p - n*2e-4;
        } else { // liquid -> air
          float ci = dot(rd, n);
          float F = fresnel(ci, uIor);
          vec3 tdir = refract(rd, -n, uIor);
          if (F > 0.5 || dot(tdir,tdir) < 0.5){
            if (F < 1.0) col += thr * (1.0 - F) * roomFromLocal(p, tdir);
            thr *= F; rd = reflect(rd, n); ro = p - n*2e-4;
          } else {
            col += thr * F * uScatCol * 0.25;
            thr *= 1.0 - F; rd = tdir; medium = 1; ro = p + n*2e-4;
          }
        }
      } else { // leaving through the box
        vec3 n = boxN(p, bmin, bmax);
        bool top = n.y > 0.5;
        float e = edgeDist(p, n, bmin, bmax);
        if (liquid && !top){
          float ci = dot(rd, n);
          float F = fresnel(ci, uIor);
          vec3 tdir = refract(rd, -n, uIor);
          if (dot(tdir,tdir) < 0.5){ rd = reflect(rd, n); ro = p - n*1e-4; continue; }
          thr *= 1.0 - F; rd = tdir;
        } else if (!top){
          thr *= 1.0 - fresnel(dot(rd,n), 1.0/1.5);
        }
        if (!top){ thr *= vec3(0.975, 0.99, 0.985); if (e < GLASS) thr *= vec3(0.55,0.72,0.68); }
        medium = 0; ro = p + rd*1e-4;
      }
    }
  }
  return col;
}

#endif
vec3 aces(vec3 x){ return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0.0, 1.0); }
void main(){
  vec2 uv = (gl_FragCoord.xy / uRes)*2.0 - 1.0;
  uv += uShift;
  vec3 rd = normalize(uCam * vec3(uv.x*uTanFov*uRes.x/uRes.y, uv.y*uTanFov, -1.0));
  vec3 c = traceScene(uCamPos, rd);
  c = aces(c*0.95);
  float vig = 1.0 - 0.28*dot(vUv-0.5, vUv-0.5)*2.0;
  c *= vig;
  c = pow(c, vec3(1.0/2.2));
  c += (hash(gl_FragCoord.xy + uTime) - 0.5)/255.0;
  outColor = vec4(c, 1.0);
}
