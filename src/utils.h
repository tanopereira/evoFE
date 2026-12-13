#ifndef EVOFE_UTILS_H
#define EVOFE_UTILS_H

#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace evofe {

// Branchless SIMD-vectorizable IEEE-754 + 5th-degree minimax polynomial expf (relative error < 2e-7, NaN-safe)
static inline float fast_expf(float x) noexcept {
  const bool valid = (x >= -87.3f);
  const float xc = valid ? ((x < 88.0f) ? x : 88.0f) : -87.3f;
  const float z = xc * 1.4426950408889634f;
  const float k = std::rint(z);
  const float f = (xc - k * 0.693145751953125f) - k * 1.428606765330187e-6f;
  const float p = 1.0f + f * (1.0f + f * (0.5000009f + f * (0.1666680f + f * (0.0416520f + f * 0.0083298f))));
  const int32_t ki = static_cast<int32_t>(k) + 127;
  const uint32_t bits = static_cast<uint32_t>(ki) << 23;
  float scale;
  std::memcpy(&scale, &bits, sizeof(float));
  return valid ? (p * scale) : 0.0f;
}

// Order-preserving bijection from finite IEEE-754 double to sortable uint64_t (-0.0 normalized to +0.0)
inline uint64_t double_to_sortable_u64(double v) noexcept {
  if (v == 0.0) v = 0.0;
  uint64_t u;
  std::memcpy(&u, &v, sizeof(uint64_t));
  const uint64_t mask = (static_cast<uint64_t>(-static_cast<int64_t>(u >> 63))) | (1ULL << 63);
  return u ^ mask;
}

// Exact inverse of double_to_sortable_u64
inline double sortable_u64_to_double(uint64_t key) noexcept {
  const uint64_t inv_mask = ((key >> 63) - 1ULL) | (1ULL << 63);
  const uint64_t u = key ^ inv_mask;
  double v;
  std::memcpy(&v, &u, sizeof(double));
  return v;
}

// Fast O(N) LSD radix sort on uint64_t keys with paired uint8_t payload (ascending by key).
// Uses stack-resident 8 KB L1 histograms and skips constant-byte passes automatically.
inline void sort_u64_u8_asc(uint64_t* __restrict__ keys, uint8_t* __restrict__ vals, int n) {
  if (n <= 1) return;
  if (n < 512) {
    struct KV {
      uint64_t k;
      uint8_t v;
    };
    KV buf[512];
    for (int i = 0; i < n; ++i) {
      buf[i] = { keys[i], vals[i] };
    }
    std::sort(buf, buf + n, [](const KV& a, const KV& b) noexcept { return a.k < b.k; });
    for (int i = 0; i < n; ++i) {
      keys[i] = buf[i].k;
      vals[i] = buf[i].v;
    }
    return;
  }

  uint32_t hist[8][256];
  std::memset(hist, 0, sizeof(hist));
  for (int i = 0; i < n; ++i) {
    const uint64_t k = keys[i];
    hist[0][k & 0xFFu]++;
    hist[1][(k >> 8) & 0xFFu]++;
    hist[2][(k >> 16) & 0xFFu]++;
    hist[3][(k >> 24) & 0xFFu]++;
    hist[4][(k >> 32) & 0xFFu]++;
    hist[5][(k >> 40) & 0xFFu]++;
    hist[6][(k >> 48) & 0xFFu]++;
    hist[7][(k >> 56) & 0xFFu]++;
  }

  std::vector<uint64_t> tmp_k(static_cast<size_t>(n));
  std::vector<uint8_t> tmp_v(static_cast<size_t>(n));
  uint64_t* src_k = keys;
  uint8_t* src_v = vals;
  uint64_t* dst_k = tmp_k.data();
  uint8_t* dst_v = tmp_v.data();
  const uint32_t un = static_cast<uint32_t>(n);

  for (int pass = 0; pass < 8; ++pass) {
    uint32_t* h = hist[pass];
    bool trivial = false;
    uint32_t acc = 0;
    for (int b = 0; b < 256; ++b) {
      const uint32_t cnt = h[b];
      if (cnt == un) {
        trivial = true;
        break;
      }
      h[b] = acc;
      acc += cnt;
    }
    if (trivial) continue;

    const int shift = pass * 8;
    for (int i = 0; i < n; ++i) {
      const uint64_t k = src_k[i];
      const uint32_t pos = h[(k >> shift) & 0xFFu]++;
      dst_k[pos] = k;
      dst_v[pos] = src_v[i];
    }
    std::swap(src_k, dst_k);
    std::swap(src_v, dst_v);
  }

  if (src_k != keys) {
    std::memcpy(keys, src_k, static_cast<size_t>(n) * sizeof(uint64_t));
    std::memcpy(vals, src_v, static_cast<size_t>(n) * sizeof(uint8_t));
  }
}

// Active OpenMP max thread count (1 when OpenMP is disabled)
inline int active_omp_threads() {
#if defined(_OPENMP)
  return std::max(1, omp_get_max_threads());
#else
  return 1;
#endif
}

// Clamp requested OpenMP thread count to [1, omp_get_max_threads()]
inline int clamp_omp_threads(int threads) {
  int n_threads = (threads > 0) ? threads : 1;
  return std::min(n_threads, active_omp_threads());
}

// 1D Brent minimization on interval [a, b]
template <typename Func>
inline double brent_minimize(Func&& f, double a, double b, double tol = 1e-5, int max_iter = 100) {
  const double golden = 0.5 * (3.0 - std::sqrt(5.0)); // 0.381966011250105
  double x = a + golden * (b - a);
  double w = x;
  double v = w;
  double d = 0.0;
  double e = 0.0;
  double fx = f(x);
  double fw = fx;
  double fv = fw;

  for (int iter = 0; iter < max_iter; ++iter) {
    double m = 0.5 * (a + b);
    double tol1 = tol * std::abs(x) + 1e-10;
    double tol2 = 2.0 * tol1;

    if (std::abs(x - m) <= tol2 - 0.5 * (b - a)) {
      break;
    }

    double p = 0.0, q = 0.0, r = 0.0;
    if (std::abs(e) > tol1) {
      r = (x - w) * (fx - fv);
      q = (x - v) * (fx - fw);
      p = (x - v) * q - (x - w) * r;
      q = 2.0 * (q - r);
      if (q > 0.0) p = -p;
      q = std::abs(q);
      double etemp = e;
      e = d;
      if (std::abs(p) >= std::abs(0.5 * q * etemp) || p <= q * (a - x) || p >= q * (b - x)) {
        e = (x >= m) ? a - x : b - x;
        d = golden * e;
      } else {
        d = p / q;
        double u = x + d;
        if (u - a < tol2 || b - u < tol2) {
          d = (m - x >= 0.0) ? tol1 : -tol1;
        }
      }
    } else {
      e = (x >= m) ? a - x : b - x;
      d = golden * e;
    }

    double u = (std::abs(d) >= tol1) ? x + d : x + ((d >= 0.0) ? tol1 : -tol1);
    double fu = f(u);

    if (fu <= fx) {
      if (u >= x) a = x; else b = x;
      v = w; fv = fw;
      w = x; fw = fx;
      x = u; fx = fu;
    } else {
      if (u < x) a = u; else b = u;
      if (fu <= fw || w == x) {
        v = w; fv = fw;
        w = u; fw = fu;
      } else if (fu <= fv || v == x || v == w) {
        v = u; fv = fu;
      }
    }
  }
  return x;
}

} // namespace evofe

#endif // EVOFE_UTILS_H
