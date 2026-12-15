// AVX2/FMA kernels for the conjugate-gradient vector operations (double).
#pragma once
#include <immintrin.h>
#include <cmath>

namespace tp { namespace simd {

inline double hsum(__m256d v) {
  __m128d lo = _mm256_castpd256_pd128(v), hi = _mm256_extractf128_pd(v, 1);
  lo = _mm_add_pd(lo, hi);
  return _mm_cvtsd_f64(_mm_add_sd(lo, _mm_unpackhi_pd(lo, lo)));
}
inline double hmax(__m256d v) {
  __m128d lo = _mm256_castpd256_pd128(v), hi = _mm256_extractf128_pd(v, 1);
  lo = _mm_max_pd(lo, hi);
  return _mm_cvtsd_f64(_mm_max_sd(lo, _mm_unpackhi_pd(lo, lo)));
}
inline __m256d vabs(__m256d v) { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), v); }

// sum a[i] b[i], i in [s, e)
inline double dot(const double* a, const double* b, int s, int e) {
  __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
  int i = s;
  for (; i + 8 <= e; i += 8) {
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
    acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
  }
  double r = hsum(_mm256_add_pd(acc0, acc1));
  for (; i < e; i++) r += a[i] * b[i];
  return r;
}
// p += alpha s; r -= alpha q; return max |r|
inline double updatePR(double* p, double* r, const double* s, const double* q, double alpha, int st, int e) {
  const __m256d va = _mm256_set1_pd(alpha);
  __m256d mx = _mm256_setzero_pd();
  int i = st;
  for (; i + 4 <= e; i += 4) {
    _mm256_storeu_pd(p + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(s + i), _mm256_loadu_pd(p + i)));
    __m256d rv = _mm256_fnmadd_pd(va, _mm256_loadu_pd(q + i), _mm256_loadu_pd(r + i));
    _mm256_storeu_pd(r + i, rv);
    mx = _mm256_max_pd(mx, vabs(rv));
  }
  double m = hmax(mx);
  for (; i < e; i++) { p[i] += alpha * s[i]; r[i] -= alpha * q[i]; m = std::fmax(m, std::fabs(r[i])); }
  return m;
}
// s = z + beta s
inline void updateS(double* s, const double* z, double beta, int st, int e) {
  const __m256d vb = _mm256_set1_pd(beta);
  int i = st;
  for (; i + 4 <= e; i += 4) _mm256_storeu_pd(s + i, _mm256_fmadd_pd(vb, _mm256_loadu_pd(s + i), _mm256_loadu_pd(z + i)));
  for (; i < e; i++) s[i] = z[i] + beta * s[i];
}
// out = A x on cells [st, e) with valid neighbour indices (interior rows)
inline void stencil(const double* Ad, const double* Ax, const double* Ay, const double* x, double* out, int st, int e, int nx) {
  int i = st;
  for (; i + 4 <= e; i += 4) {
    __m256d t = _mm256_mul_pd(_mm256_loadu_pd(Ad + i), _mm256_loadu_pd(x + i));
    t = _mm256_fmadd_pd(_mm256_loadu_pd(Ax + i), _mm256_loadu_pd(x + i + 1), t);
    t = _mm256_fmadd_pd(_mm256_loadu_pd(Ax + i - 1), _mm256_loadu_pd(x + i - 1), t);
    t = _mm256_fmadd_pd(_mm256_loadu_pd(Ay + i), _mm256_loadu_pd(x + i + nx), t);
    t = _mm256_fmadd_pd(_mm256_loadu_pd(Ay + i - nx), _mm256_loadu_pd(x + i - nx), t);
    _mm256_storeu_pd(out + i, t);
  }
  for (; i < e; i++) out[i] = Ad[i] * x[i] + Ax[i] * x[i + 1] + Ax[i - 1] * x[i - 1] + Ay[i] * x[i + nx] + Ay[i - nx] * x[i - nx];
}
// r = b - out, return max |r|
inline double subMax(const double* b, const double* q, double* r, int st, int e) {
  __m256d mx = _mm256_setzero_pd();
  int i = st;
  for (; i + 4 <= e; i += 4) {
    __m256d rv = _mm256_sub_pd(_mm256_loadu_pd(b + i), _mm256_loadu_pd(q + i));
    _mm256_storeu_pd(r + i, rv);
    mx = _mm256_max_pd(mx, vabs(rv));
  }
  double m = hmax(mx);
  for (; i < e; i++) { r[i] = b[i] - q[i]; m = std::fmax(m, std::fabs(r[i])); }
  return m;
}

}} // namespace tp::simd
