#ifndef EVOFE_PACMAP_CORE_H
#define EVOFE_PACMAP_CORE_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace evofe {
namespace pacmap {

// Fast deterministic RNG helper for mid-near and further pair sampling
static inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Order- and batch-invariant deterministic per-row seed derived from coordinate bit patterns
static inline uint64_t hash_row_seed(const double* row, int P, int seed) {
  uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(seed)) + 0x9e3779b97f4a7c15ULL;
  for (int p = 0; p < P; ++p) {
    double val = (row[p] == 0.0) ? 0.0 : row[p]; // canonicalize -0.0 -> +0.0
    uint64_t bits = 0;
    std::memcpy(&bits, &val, sizeof(uint64_t));
    h ^= bits + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    splitmix64(h);
  }
  return h;
}

// Squared Euclidean distance between two contiguous row-major vectors of length P
static inline double vec_sqdist(const double* a, const double* b, int P) {
  double acc = 0.0;
  for (int p = 0; p < P; ++p) {
    double diff = a[p] - b[p];
    acc += diff * diff;
  }
  return acc;
}

struct PacmapPairs {
  std::vector<int> nb_u;
  std::vector<int> nb_v;
  std::vector<int> mn_u;
  std::vector<int> mn_v;
  std::vector<int> fp_u;
  std::vector<int> fp_v;
  std::vector<double> sigma;
};

// Select PaCMAP Near (locally scaled), Mid-Near (2nd closest of 6), and Further pairs.
// Accepts column-major X_coords (N x P), 1-based knn_idx (N x k_avail), knn_dist (N x k_avail).
// Works seamlessly whether knn_idx includes self at col 0 or omits self (e.g. quitefastmst::knn_euclid).
inline PacmapPairs select_pacmap_pairs_impl(
  const double* X_colmajor,
  int N,
  int P,
  const int* knn_idx_colmajor,
  const double* knn_dist_colmajor,
  int k_avail,
  int n_nb,
  int n_mn,
  int n_fp,
  int seed
) {
  PacmapPairs out;
  out.sigma.assign(static_cast<size_t>(N), 1.0);
  if (N <= 1 || k_avail <= 0) {
    return out;
  }

  // Convert X_coords once to row-major for cache-contiguous mid-near distance sweeps
  std::vector<double> X_rm(static_cast<size_t>(N) * static_cast<size_t>(P));
  for (int p = 0; p < P; ++p) {
    const double* col = X_colmajor + static_cast<size_t>(p) * static_cast<size_t>(N);
    for (int i = 0; i < N; ++i) {
      X_rm[static_cast<size_t>(i) * static_cast<size_t>(P) + static_cast<size_t>(p)] = col[i];
    }
  }

  // 1. Local neighborhood scale sigma_i = mean of 4th..6th non-self NN distances (0-based non-self ranks 3..5)
  for (int i = 0; i < N; ++i) {
    double s_46 = 0.0;
    int cnt_46 = 0;
    double s_all = 0.0;
    int cnt_all = 0;
    int non_self_rank = 0;
    for (int c = 0; c < k_avail; ++c) {
      const size_t off = static_cast<size_t>(c) * static_cast<size_t>(N) + static_cast<size_t>(i);
      const int j = knn_idx_colmajor[off] - 1;
      if (j < 0 || j >= N || j == i) continue;
      const double d = knn_dist_colmajor[off];
      if (std::isfinite(d) && d > 0.0) {
        s_all += d;
        cnt_all++;
        if (non_self_rank >= 3 && non_self_rank <= 5) {
          s_46 += d;
          cnt_46++;
        }
      }
      non_self_rank++;
    }
    double sig = (cnt_46 > 0) ? (s_46 / static_cast<double>(cnt_46))
                              : ((cnt_all > 0) ? (s_all / static_cast<double>(cnt_all)) : 1.0);
    if (!std::isfinite(sig) || sig < 1e-8) sig = 1e-8;
    out.sigma[static_cast<size_t>(i)] = sig;
  }

  // 2. Near pairs: pick top n_nb locally-scaled neighbors per point
  const int eff_nb = std::min(n_nb, std::max(1, std::min(k_avail, N - 1)));
  out.nb_u.reserve(static_cast<size_t>(N) * static_cast<size_t>(eff_nb));
  out.nb_v.reserve(static_cast<size_t>(N) * static_cast<size_t>(eff_nb));

  std::vector<std::pair<double, int>> cands;
  cands.reserve(static_cast<size_t>(k_avail));
  std::vector<std::vector<int>> nb_lookup(static_cast<size_t>(N));

  for (int i = 0; i < N; ++i) {
    cands.clear();
    const double sig_i = out.sigma[static_cast<size_t>(i)];
    for (int c = 0; c < k_avail; ++c) {
      const size_t off = static_cast<size_t>(c) * static_cast<size_t>(N) + static_cast<size_t>(i);
      const int j = knn_idx_colmajor[off] - 1;
      if (j < 0 || j >= N || j == i) continue;
      const double d = knn_dist_colmajor[off];
      if (!std::isfinite(d)) continue;
      const double scaled = (d * d) / (sig_i * out.sigma[static_cast<size_t>(j)]);
      cands.emplace_back(scaled, j);
    }
    const int take = std::min(eff_nb, static_cast<int>(cands.size()));
    if (take > 0) {
      std::partial_sort(cands.begin(), cands.begin() + take, cands.end());
      auto& excl = nb_lookup[static_cast<size_t>(i)];
      excl.reserve(static_cast<size_t>(take));
      for (int m = 0; m < take; ++m) {
        out.nb_u.push_back(i);
        out.nb_v.push_back(cands[static_cast<size_t>(m)].second);
        excl.push_back(cands[static_cast<size_t>(m)].second);
      }
    }
  }

  // 3. Mid-Near pairs: sample min(6, N - 1) points & pick 2nd closest
  uint64_t rng_state = static_cast<uint64_t>(static_cast<uint32_t>(seed)) + 123456789ULL;
  out.mn_u.reserve(static_cast<size_t>(N) * static_cast<size_t>(std::max(0, n_mn)));
  out.mn_v.reserve(static_cast<size_t>(N) * static_cast<size_t>(std::max(0, n_mn)));

  if (n_mn > 0 && N >= 4) {
    const int sample_target = std::min(6, N - 1);
    std::pair<double, int> sample6[6];
    for (int i = 0; i < N; ++i) {
      const double* xi = X_rm.data() + static_cast<size_t>(i) * static_cast<size_t>(P);
      for (int m = 0; m < n_mn; ++m) {
        int picked = 0;
        int tries = 0;
        while (picked < sample_target && tries < 60) {
          const int cand = static_cast<int>(splitmix64(rng_state) % static_cast<uint64_t>(N));
          tries++;
          if (cand == i) continue;
          bool dup = false;
          for (int q = 0; q < picked; ++q) {
            if (sample6[q].second == cand) { dup = true; break; }
          }
          if (dup) continue;
          const double* xc = X_rm.data() + static_cast<size_t>(cand) * static_cast<size_t>(P);
          sample6[picked] = std::make_pair(vec_sqdist(xi, xc, P), cand);
          picked++;
        }
        if (picked >= 2) {
          std::sort(sample6, sample6 + picked);
          out.mn_u.push_back(i);
          out.mn_v.push_back(sample6[1].second);
        }
      }
    }
  }

  // 4. Further pairs: sample n_fp random non-neighbors per point
  out.fp_u.reserve(static_cast<size_t>(N) * static_cast<size_t>(std::max(0, n_fp)));
  out.fp_v.reserve(static_cast<size_t>(N) * static_cast<size_t>(std::max(0, n_fp)));

  if (n_fp > 0 && N >= 4) {
    for (int i = 0; i < N; ++i) {
      int added = 0;
      int tries = 0;
      const auto& excl = nb_lookup[static_cast<size_t>(i)];
      while (added < n_fp && tries < n_fp * 8) {
        const int cand = static_cast<int>(splitmix64(rng_state) % static_cast<uint64_t>(N));
        tries++;
        if (cand == i) continue;
        bool is_nb = false;
        for (int v : excl) {
          if (v == cand) { is_nb = true; break; }
        }
        if (is_nb) continue;
        out.fp_u.push_back(i);
        out.fp_v.push_back(cand);
        added++;
      }
    }
  }

  return out;
}

// 3-Phase PaCMAP Adam optimizer supporting arbitrary embedding dimension D >= 2.
// Operates in-place on row-major Y (size N * D). Zero inner-loop allocations.
inline void pacmap_optimize_impl(
  std::vector<double>& Y,
  int N,
  int D,
  const int* nb_u,
  const int* nb_v,
  int n_nb,
  const int* mn_u,
  const int* mn_v,
  int n_mn,
  const int* fp_u,
  const int* fp_v,
  int n_fp,
  int n_p1 = 100,
  int n_p2 = 100,
  int n_p3 = 250,
  double lr = 1.0,
  double beta1 = 0.9,
  double beta2 = 0.999,
  double eps = 1e-7
) {
  const size_t ND = static_cast<size_t>(N) * static_cast<size_t>(D);
  if (ND == 0) return;

  std::vector<double> grad(ND, 0.0);
  std::vector<double> m_adam(ND, 0.0);
  std::vector<double> v_adam(ND, 0.0);

  const int total_iters = n_p1 + n_p2 + n_p3;
  double b1_pow = 1.0;
  double b2_pow = 1.0;
  const double one_m_b1 = 1.0 - beta1;
  const double one_m_b2 = 1.0 - beta2;

  for (int it = 0; it < total_iters; ++it) {
    double w_nb = 1.0;
    double w_mn = 0.0;
    double w_fp = 1.0;

    if (it < n_p1) {
      const double frac = (n_p1 > 0) ? (static_cast<double>(it) / static_cast<double>(n_p1)) : 1.0;
      w_nb = 2.0;
      w_mn = 1000.0 * (1.0 - frac) + 3.0 * frac;
      w_fp = 1.0;
    } else if (it < n_p1 + n_p2) {
      w_nb = 3.0;
      w_mn = 3.0;
      w_fp = 1.0;
    } else {
      w_nb = 1.0;
      w_mn = 0.0;
      w_fp = 1.0;
    }

    std::fill(grad.begin(), grad.end(), 0.0);

    // Near pair attractive gradients: d/dy_i [ w_nb * d_tilde / (10 + d_tilde) ]
    if (w_nb > 0.0) {
      const double c_nb = 20.0 * w_nb;
      for (int k = 0; k < n_nb; ++k) {
        const size_t oi = static_cast<size_t>(nb_u[k]) * static_cast<size_t>(D);
        const size_t oj = static_cast<size_t>(nb_v[k]) * static_cast<size_t>(D);
        double d_tilde = 1.0;
        for (int d = 0; d < D; ++d) {
          const double diff = Y[oi + d] - Y[oj + d];
          d_tilde += diff * diff;
        }
        const double denom = 10.0 + d_tilde;
        const double mult = c_nb / (denom * denom);
        for (int d = 0; d < D; ++d) {
          const double g = mult * (Y[oi + d] - Y[oj + d]);
          grad[oi + d] += g;
          grad[oj + d] -= g;
        }
      }
    }

    // Mid-near pair attractive gradients: d/dy_i [ w_mn * d_tilde / (10000 + d_tilde) ]
    if (w_mn > 0.0) {
      const double c_mn = 20000.0 * w_mn;
      for (int k = 0; k < n_mn; ++k) {
        const size_t oi = static_cast<size_t>(mn_u[k]) * static_cast<size_t>(D);
        const size_t oj = static_cast<size_t>(mn_v[k]) * static_cast<size_t>(D);
        double d_tilde = 1.0;
        for (int d = 0; d < D; ++d) {
          const double diff = Y[oi + d] - Y[oj + d];
          d_tilde += diff * diff;
        }
        const double denom = 10000.0 + d_tilde;
        const double mult = c_mn / (denom * denom);
        for (int d = 0; d < D; ++d) {
          const double g = mult * (Y[oi + d] - Y[oj + d]);
          grad[oi + d] += g;
          grad[oj + d] -= g;
        }
      }
    }

    // Further pair repulsive gradients: d/dy_i [ w_fp / (1 + d_tilde) ]
    if (w_fp > 0.0) {
      const double c_fp = -2.0 * w_fp;
      for (int k = 0; k < n_fp; ++k) {
        const size_t oi = static_cast<size_t>(fp_u[k]) * static_cast<size_t>(D);
        const size_t oj = static_cast<size_t>(fp_v[k]) * static_cast<size_t>(D);
        double d_tilde = 1.0;
        for (int d = 0; d < D; ++d) {
          const double diff = Y[oi + d] - Y[oj + d];
          d_tilde += diff * diff;
        }
        const double denom = 1.0 + d_tilde;
        const double mult = c_fp / (denom * denom);
        for (int d = 0; d < D; ++d) {
          const double g = mult * (Y[oi + d] - Y[oj + d]);
          grad[oi + d] += g;
          grad[oj + d] -= g;
        }
      }
    }

    // Adam update
    b1_pow *= beta1;
    b2_pow *= beta2;
    const double lr_t = lr * std::sqrt(1.0 - b2_pow) / (1.0 - b1_pow);

    for (size_t idx = 0; idx < ND; ++idx) {
      const double g = grad[idx];
      m_adam[idx] = beta1 * m_adam[idx] + one_m_b1 * g;
      v_adam[idx] = beta2 * v_adam[idx] + one_m_b2 * (g * g);
      Y[idx] -= lr_t * m_adam[idx] / (std::sqrt(v_adam[idx]) + eps);
    }
  }
}

// Fixed-basis inductive PaCMAP transform: optimizes each unseen query point q
// independently against frozen training embedding Y_train using the 3-phase PaCMAP
// Adam schedule. Deterministic, order/batch-invariant, zero per-row allocations,
// and OpenMP-parallelized across query rows.
inline std::vector<double> pacmap_transform_impl(
  const double* Y_train_colmajor,
  int N_train,
  int D,
  const double* sigma_train,
  const double* X_train_colmajor,
  const double* X_new_colmajor,
  int N_new,
  int P,
  const int* knn_idx_colmajor,
  const double* knn_dist_colmajor,
  int k_avail,
  int n_nb,
  int n_mn,
  int n_fp,
  int n_p1 = 100,
  int n_p2 = 100,
  int n_p3 = 250,
  double lr = 1.0,
  double beta1 = 0.9,
  double beta2 = 0.999,
  double eps = 1e-7,
  int seed = 42,
  int threads = 1
) {
  std::vector<double> Y_out(static_cast<size_t>(N_new) * static_cast<size_t>(D), 0.0);
  if (N_new <= 0 || N_train <= 0 || D <= 0 || k_avail <= 0) {
    return Y_out;
  }

  // Convert Y_train and X_train_coords once to row-major for cache-contiguous per-query reads
  std::vector<double> Y_tr_rm(static_cast<size_t>(N_train) * static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    const double* col = Y_train_colmajor + static_cast<size_t>(d) * static_cast<size_t>(N_train);
    for (int i = 0; i < N_train; ++i) {
      Y_tr_rm[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d)] = col[i];
    }
  }

  std::vector<double> X_tr_rm(static_cast<size_t>(N_train) * static_cast<size_t>(P));
  for (int p = 0; p < P; ++p) {
    const double* col = X_train_colmajor + static_cast<size_t>(p) * static_cast<size_t>(N_train);
    for (int i = 0; i < N_train; ++i) {
      X_tr_rm[static_cast<size_t>(i) * static_cast<size_t>(P) + static_cast<size_t>(p)] = col[i];
    }
  }

  const int eff_nb = std::min(n_nb, std::max(1, std::min(k_avail, N_train)));
  const int total_iters = n_p1 + n_p2 + n_p3;
  const double one_m_b1 = 1.0 - beta1;
  const double one_m_b2 = 1.0 - beta2;
  const int sample_target = std::min(6, N_train);
  const int eff_threads = (threads > 1 && N_new >= 32) ? threads : 1;

#ifdef _OPENMP
  #pragma omp parallel num_threads(eff_threads) if(eff_threads > 1)
#endif
  {
    // Pre-allocated per-thread workspace (zero heap allocations inside query loop)
    std::vector<double> xq_buf(static_cast<size_t>(P));
    std::vector<std::pair<double, int>> cands;
    cands.reserve(static_cast<size_t>(k_avail));
    std::vector<int> nb_j;
    nb_j.reserve(static_cast<size_t>(eff_nb));
    std::vector<double> nb_d;
    nb_d.reserve(static_cast<size_t>(eff_nb));
    std::vector<int> mn_j;
    mn_j.reserve(static_cast<size_t>(std::max(0, n_mn)));
    std::vector<int> fp_j;
    fp_j.reserve(static_cast<size_t>(std::max(0, n_fp)));

    std::vector<double> yq(static_cast<size_t>(D));
    std::vector<double> yq_init(static_cast<size_t>(D));
    std::vector<double> grad(static_cast<size_t>(D));
    std::vector<double> m_adam(static_cast<size_t>(D));
    std::vector<double> v_adam(static_cast<size_t>(D));
    std::pair<double, int> sample6[6];

#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (int q = 0; q < N_new; ++q) {
      double* y_dest = Y_out.data() + static_cast<size_t>(q) * static_cast<size_t>(D);

      // 1. Check exact match to a training point & compute local scale sigma_q
      int exact_j = -1;
      double s_46 = 0.0;
      int cnt_46 = 0;
      double s_all = 0.0;
      int cnt_all = 0;
      int rank = 0;

      for (int c = 0; c < k_avail; ++c) {
        const size_t off = static_cast<size_t>(c) * static_cast<size_t>(N_new) + static_cast<size_t>(q);
        const int j = knn_idx_colmajor[off] - 1;
        if (j < 0 || j >= N_train) continue;
        const double d = knn_dist_colmajor[off];
        if (!std::isfinite(d)) continue;
        if (d <= 1e-12 && exact_j < 0) {
          exact_j = j;
        }
        if (d > 0.0) {
          s_all += d;
          cnt_all++;
          if (rank >= 3 && rank <= 5) {
            s_46 += d;
            cnt_46++;
          }
        }
        rank++;
      }

      if (exact_j >= 0) {
        const double* y_src = Y_tr_rm.data() + static_cast<size_t>(exact_j) * static_cast<size_t>(D);
        std::memcpy(y_dest, y_src, static_cast<size_t>(D) * sizeof(double));
        continue;
      }

      double sigma_q = (cnt_46 > 0) ? (s_46 / static_cast<double>(cnt_46))
                                    : ((cnt_all > 0) ? (s_all / static_cast<double>(cnt_all)) : 1.0);
      if (!std::isfinite(sigma_q) || sigma_q < 1e-8) sigma_q = 1e-8;

      // 2. Select near pairs (scaled distance to training neighbors)
      cands.clear();
      for (int c = 0; c < k_avail; ++c) {
        const size_t off = static_cast<size_t>(c) * static_cast<size_t>(N_new) + static_cast<size_t>(q);
        const int j = knn_idx_colmajor[off] - 1;
        if (j < 0 || j >= N_train) continue;
        const double d = knn_dist_colmajor[off];
        if (!std::isfinite(d)) continue;
        const double sig_j = (sigma_train[j] > 1e-8) ? sigma_train[j] : 1e-8;
        const double scaled = (d * d) / (sigma_q * sig_j);
        cands.emplace_back(scaled, c);
      }

      const int take = std::min(eff_nb, static_cast<int>(cands.size()));
      if (take <= 0) {
        std::fill(y_dest, y_dest + D, 0.0);
        continue;
      }

      std::partial_sort(cands.begin(), cands.begin() + take, cands.end());
      nb_j.clear();
      nb_d.clear();
      for (int m = 0; m < take; ++m) {
        const int c = cands[static_cast<size_t>(m)].second;
        const size_t off = static_cast<size_t>(c) * static_cast<size_t>(N_new) + static_cast<size_t>(q);
        nb_j.push_back(knn_idx_colmajor[off] - 1);
        nb_d.push_back(knn_dist_colmajor[off]);
      }

      // 3. Initialize y_q as inverse-distance-weighted mean of near training embeddings
      std::fill(yq_init.begin(), yq_init.end(), 0.0);
      double w_sum = 0.0;
      for (int m = 0; m < take; ++m) {
        const double w = 1.0 / (nb_d[static_cast<size_t>(m)] + 1e-6);
        w_sum += w;
        const double* y_nb = Y_tr_rm.data() + static_cast<size_t>(nb_j[static_cast<size_t>(m)]) * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d) {
          yq_init[static_cast<size_t>(d)] += w * y_nb[d];
        }
      }
      if (w_sum > 0.0) {
        const double inv_w = 1.0 / w_sum;
        for (int d = 0; d < D; ++d) yq_init[static_cast<size_t>(d)] *= inv_w;
      }
      yq = yq_init;

      // Extract contiguous query coordinates and derive order-invariant deterministic seed
      for (int p = 0; p < P; ++p) {
        xq_buf[static_cast<size_t>(p)] =
          X_new_colmajor[static_cast<size_t>(p) * static_cast<size_t>(N_new) + static_cast<size_t>(q)];
      }
      uint64_t rng_state = hash_row_seed(xq_buf.data(), P, seed);

      // 4. Sample mid-near training points (2nd closest of 6)
      mn_j.clear();
      if (n_mn > 0 && N_train >= 4) {
        for (int m = 0; m < n_mn; ++m) {
          int picked = 0;
          int tries = 0;
          while (picked < sample_target && tries < 60) {
            const int cand = static_cast<int>(splitmix64(rng_state) % static_cast<uint64_t>(N_train));
            tries++;
            bool dup = false;
            for (int r = 0; r < picked; ++r) {
              if (sample6[r].second == cand) { dup = true; break; }
            }
            if (dup) continue;
            const double* xc = X_tr_rm.data() + static_cast<size_t>(cand) * static_cast<size_t>(P);
            sample6[picked] = std::make_pair(vec_sqdist(xq_buf.data(), xc, P), cand);
            picked++;
          }
          if (picked >= 2) {
            std::sort(sample6, sample6 + picked);
            mn_j.push_back(sample6[1].second);
          }
        }
      }

      // 5. Sample further training points (non-neighbors)
      fp_j.clear();
      if (n_fp > 0 && N_train >= 4) {
        int added = 0;
        int tries = 0;
        while (added < n_fp && tries < n_fp * 8) {
          const int cand = static_cast<int>(splitmix64(rng_state) % static_cast<uint64_t>(N_train));
          tries++;
          bool is_nb = false;
          for (int v : nb_j) {
            if (v == cand) { is_nb = true; break; }
          }
          if (is_nb) continue;
          fp_j.push_back(cand);
          added++;
        }
      }

      // 6. Fixed-basis 3-phase Adam optimizing only y_q against frozen Y_train
      std::fill(m_adam.begin(), m_adam.end(), 0.0);
      std::fill(v_adam.begin(), v_adam.end(), 0.0);
      double b1_pow = 1.0;
      double b2_pow = 1.0;

      const int n_nb_q = static_cast<int>(nb_j.size());
      const int n_mn_q = static_cast<int>(mn_j.size());
      const int n_fp_q = static_cast<int>(fp_j.size());

      for (int it = 0; it < total_iters; ++it) {
        double w_nb = 1.0;
        double w_mn = 0.0;
        double w_fp = 1.0;

        if (it < n_p1) {
          const double frac = (n_p1 > 0) ? (static_cast<double>(it) / static_cast<double>(n_p1)) : 1.0;
          w_nb = 2.0;
          w_mn = 1000.0 * (1.0 - frac) + 3.0 * frac;
          w_fp = 1.0;
        } else if (it < n_p1 + n_p2) {
          w_nb = 3.0;
          w_mn = 3.0;
          w_fp = 1.0;
        } else {
          w_nb = 1.0;
          w_mn = 0.0;
          w_fp = 1.0;
        }

        std::fill(grad.begin(), grad.end(), 0.0);

        if (w_nb > 0.0) {
          const double c_nb = 20.0 * w_nb;
          for (int k = 0; k < n_nb_q; ++k) {
            const double* y_nb = Y_tr_rm.data() + static_cast<size_t>(nb_j[static_cast<size_t>(k)]) * static_cast<size_t>(D);
            double d_tilde = 1.0;
            for (int d = 0; d < D; ++d) {
              const double diff = yq[static_cast<size_t>(d)] - y_nb[d];
              d_tilde += diff * diff;
            }
            const double denom = 10.0 + d_tilde;
            const double mult = c_nb / (denom * denom);
            for (int d = 0; d < D; ++d) {
              grad[static_cast<size_t>(d)] += mult * (yq[static_cast<size_t>(d)] - y_nb[d]);
            }
          }
        }

        if (w_mn > 0.0) {
          const double c_mn = 20000.0 * w_mn;
          for (int k = 0; k < n_mn_q; ++k) {
            const double* y_mn = Y_tr_rm.data() + static_cast<size_t>(mn_j[static_cast<size_t>(k)]) * static_cast<size_t>(D);
            double d_tilde = 1.0;
            for (int d = 0; d < D; ++d) {
              const double diff = yq[static_cast<size_t>(d)] - y_mn[d];
              d_tilde += diff * diff;
            }
            const double denom = 10000.0 + d_tilde;
            const double mult = c_mn / (denom * denom);
            for (int d = 0; d < D; ++d) {
              grad[static_cast<size_t>(d)] += mult * (yq[static_cast<size_t>(d)] - y_mn[d]);
            }
          }
        }

        if (w_fp > 0.0) {
          const double c_fp = -2.0 * w_fp;
          for (int k = 0; k < n_fp_q; ++k) {
            const double* y_fp = Y_tr_rm.data() + static_cast<size_t>(fp_j[static_cast<size_t>(k)]) * static_cast<size_t>(D);
            double d_tilde = 1.0;
            for (int d = 0; d < D; ++d) {
              const double diff = yq[static_cast<size_t>(d)] - y_fp[d];
              d_tilde += diff * diff;
            }
            const double denom = 1.0 + d_tilde;
            const double mult = c_fp / (denom * denom);
            for (int d = 0; d < D; ++d) {
              grad[static_cast<size_t>(d)] += mult * (yq[static_cast<size_t>(d)] - y_fp[d]);
            }
          }
        }

        b1_pow *= beta1;
        b2_pow *= beta2;
        const double lr_t = lr * std::sqrt(1.0 - b2_pow) / (1.0 - b1_pow);
        for (int d = 0; d < D; ++d) {
          const double g = grad[static_cast<size_t>(d)];
          m_adam[static_cast<size_t>(d)] = beta1 * m_adam[static_cast<size_t>(d)] + one_m_b1 * g;
          v_adam[static_cast<size_t>(d)] = beta2 * v_adam[static_cast<size_t>(d)] + one_m_b2 * (g * g);
          yq[static_cast<size_t>(d)] -= lr_t * m_adam[static_cast<size_t>(d)] /
                                        (std::sqrt(v_adam[static_cast<size_t>(d)]) + eps);
        }
      }

      bool all_fin = true;
      for (int d = 0; d < D; ++d) {
        if (!std::isfinite(yq[static_cast<size_t>(d)])) {
          all_fin = false;
          break;
        }
      }
      const double* y_final = all_fin ? yq.data() : yq_init.data();
      std::memcpy(y_dest, y_final, static_cast<size_t>(D) * sizeof(double));
    }
  }

  return Y_out;
}

} // namespace pacmap
} // namespace evofe

#endif // EVOFE_PACMAP_CORE_H
