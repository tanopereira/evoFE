#ifndef EVOFE_RESIDUAL_PROPOSER_H
#define EVOFE_RESIDUAL_PROPOSER_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>
#include "utils.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace evofe {

enum ResidualOpId {
  OP_LOG = 0,
  OP_SIGNED_LOG = 1,
  OP_SQRT = 2,
  OP_RECIPROCAL = 3,
  OP_SQUARE = 4,
  OP_POWER2 = 5,
  OP_MULTIPLY = 6,
  OP_SUBTRACT = 7,
  OP_ADD = 8,
  OP_DIVIDE = 9,
  OP_NORM_DIFF = 10,
  OP_LOG_RATIO = 11,
  OP_CAT_ENCODE = 12,
  OP_GROUPBY_MEAN = 13,
  OP_GROUPBY_DIFF = 14,
  OP_CAT_PAIR_ENCODE = 15,
  OP_NUM_CAT_PAIR = 16
};

inline const char* residual_op_name(int op_id) noexcept {
  switch (op_id) {
    case OP_LOG: return "log";
    case OP_SIGNED_LOG: return "signed_log";
    case OP_SQRT: return "sqrt";
    case OP_RECIPROCAL: return "reciprocal";
    case OP_SQUARE: return "square";
    case OP_POWER2: return "power2";
    case OP_MULTIPLY: return "multiply";
    case OP_SUBTRACT: return "subtract";
    case OP_ADD: return "add";
    case OP_DIVIDE: return "divide";
    case OP_NORM_DIFF: return "normalized_difference";
    case OP_LOG_RATIO: return "log_ratio";
    case OP_CAT_ENCODE: return "cat_encode";
    case OP_GROUPBY_MEAN: return "groupby_mean";
    case OP_GROUPBY_DIFF: return "groupby_diff";
    case OP_CAT_PAIR_ENCODE: return "cat_pair_encode";
    case OP_NUM_CAT_PAIR: return "num_cat_pair_encode";
    default: return "";
  }
}

struct ResidualProposal {
  int op_id = -1;
  int col1 = -1;
  int col2 = -1;
  bool col1_is_cat = false;
  bool col2_is_cat = false;
  double score = 0.0;
};

struct ShiftMomentAcc {
  double ref = 0.0;
  double s1 = 0.0;
  double s2 = 0.0;
  double sr = 0.0;

  inline void init(double v, double r) noexcept {
    ref = v;
    s1 = 0.0;
    s2 = 0.0;
    sr = 0.0;
    // t == 0 contributes d = 0, so s1 = s2 = sr = 0; only keep ref = v.
    (void)r;
  }

  inline void add(double v, double r) noexcept {
    const double d = v - ref;
    s1 += d;
    s2 += d * d;
    sr += d * r;
  }

  inline double excess_r2(int m, double inv_m, double r2_noise) const noexcept {
    const double var_z = s2 - (s1 * s1) * inv_m;
    if (!(var_z > 1e-12 * static_cast<double>(m)) || !std::isfinite(var_z)) {
      return 0.0;
    }
    const double r2 = (sr * sr) / (var_z * static_cast<double>(m));
    if (!std::isfinite(r2) || r2 <= r2_noise) {
      return 0.0;
    }
    return std::min(1.0, r2) - r2_noise;
  }
};

inline double clamp_safe_val(double v) noexcept {
  if (!std::isfinite(v)) return 0.0;
  return std::clamp(v, -1e12, 1e12);
}

// Deterministic fused C++/OpenMP residual-guided proposal scorer.
// Scores unary numeric transforms, pairwise numeric interactions, categorical residual
// variance explained (unbiased shrunk eta^2), and (cat x num) groupby mean/diff transforms
// by their marginal excess R^2 over parent raw features.
inline void score_residual_proposals_impl(
    const double* resid_ptr,
    int n,
    const std::vector<const double*>& num_ptrs,
    const std::vector<const int*>& cat_ptrs,
    const std::vector<int>& cat_cards,
    int top_k,
    double min_score,
    int threads,
    std::vector<ResidualProposal>& out_proposals,
    int& out_n_valid) {

  out_proposals.clear();
  out_n_valid = 0;
  if (n < 30 || top_k <= 0) return;

  // 1. Collect finite residual indices and standardize r_z (zero mean, unit variance)
  std::vector<int> valid_rows;
  valid_rows.reserve(static_cast<size_t>(n));
  double sum_r = 0.0;
  for (int i = 0; i < n; ++i) {
    const double rv = resid_ptr[i];
    if (std::isfinite(rv)) {
      valid_rows.push_back(i);
      sum_r += rv;
    }
  }
  const int m = static_cast<int>(valid_rows.size());
  out_n_valid = m;
  if (m < 30) return;

  const double inv_m = 1.0 / static_cast<double>(m);
  const double mean_r = sum_r * inv_m;
  double m2_r = 0.0;
  for (int t = 0; t < m; ++t) {
    const double d = resid_ptr[valid_rows[t]] - mean_r;
    m2_r += d * d;
  }
  const double sd_r = std::sqrt(m2_r * inv_m);
  if (!(sd_r > 1e-12) || !std::isfinite(sd_r)) return;

  const double inv_sd_r = 1.0 / sd_r;
  std::vector<double> r_z(static_cast<size_t>(m));
  for (int t = 0; t < m; ++t) {
    r_z[t] = (resid_ptr[valid_rows[t]] - mean_r) * inv_sd_r;
  }
  const double r2_noise = inv_m;
  const int n_threads = clamp_omp_threads(threads);

  const int p_num = static_cast<int>(num_ptrs.size());
  const int p_cat = static_cast<int>(cat_ptrs.size());

  // 2. Single-pass sanitize + precompute raw/log buffers and unary marginal residual gains
  std::vector<double> X_raw(static_cast<size_t>(p_num) * static_cast<size_t>(m), 0.0);
  std::vector<double> X_log(static_cast<size_t>(p_num) * static_cast<size_t>(m), 0.0);
  std::vector<double> num_mean(static_cast<size_t>(p_num), 0.0);
  std::vector<double> base_r2(static_cast<size_t>(p_num), 0.0);
  std::vector<uint8_t> num_valid(static_cast<size_t>(p_num), 0u);
  std::vector<ResidualProposal> unary_best(static_cast<size_t>(p_num));

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && p_num >= 4 && static_cast<size_t>(p_num) * static_cast<size_t>(m) >= 32768u)
#endif
  for (int j = 0; j < p_num; ++j) {
    const double* col_j = num_ptrs[j];
    double fin_sum = 0.0;
    int n_fin = 0;
    for (int t = 0; t < m; ++t) {
      const double v = col_j[valid_rows[t]];
      if (std::isfinite(v)) {
        fin_sum += std::clamp(v, -1e12, 1e12);
        ++n_fin;
      }
    }
    if (n_fin < 10) continue;
    const double mu_j = fin_sum / static_cast<double>(n_fin);
    num_mean[j] = mu_j;

    double* x_out = X_raw.data() + static_cast<size_t>(j) * static_cast<size_t>(m);
    double* l_out = X_log.data() + static_cast<size_t>(j) * static_cast<size_t>(m);

    ShiftMomentAcc acc_raw, acc_log, acc_slog, acc_sqrt, acc_rec, acc_sq, acc_pow2;
    for (int t = 0; t < m; ++t) {
      const double raw_v = col_j[valid_rows[t]];
      const double x = std::isfinite(raw_v) ? std::clamp(raw_v, -1e12, 1e12) : mu_j;
      const double ax = std::fabs(x);
      const double lx = std::log1p(ax);
      const double slx = (x >= 0.0) ? lx : -lx;
      const double sqx = std::sqrt(ax);
      const double rcx = (ax > 1e-12) ? clamp_safe_val(1.0 / x) : 0.0;
      const double x2 = clamp_safe_val(x * x);
      const double sp2 = clamp_safe_val(x * ax);
      const double rz = r_z[t];

      x_out[t] = x;
      l_out[t] = lx;

      if (t == 0) {
        acc_raw.init(x, rz);
        acc_log.init(lx, rz);
        acc_slog.init(slx, rz);
        acc_sqrt.init(sqx, rz);
        acc_rec.init(rcx, rz);
        acc_sq.init(x2, rz);
        acc_pow2.init(sp2, rz);
      } else {
        acc_raw.add(x, rz);
        acc_log.add(lx, rz);
        acc_slog.add(slx, rz);
        acc_sqrt.add(sqx, rz);
        acc_rec.add(rcx, rz);
        acc_sq.add(x2, rz);
        acc_pow2.add(sp2, rz);
      }
    }

    const double var_raw = acc_raw.s2 - (acc_raw.s1 * acc_raw.s1) * inv_m;
    if (!(var_raw > 1e-12 * static_cast<double>(m)) || !std::isfinite(var_raw)) {
      continue;
    }
    num_valid[j] = 1u;
    const double br2 = acc_raw.excess_r2(m, inv_m, r2_noise);
    base_r2[j] = br2;

    const double u_scores[6] = {
      acc_log.excess_r2(m, inv_m, r2_noise),
      acc_slog.excess_r2(m, inv_m, r2_noise),
      acc_sqrt.excess_r2(m, inv_m, r2_noise),
      acc_rec.excess_r2(m, inv_m, r2_noise),
      acc_sq.excess_r2(m, inv_m, r2_noise),
      acc_pow2.excess_r2(m, inv_m, r2_noise)
    };
    const int u_ops[6] = {
      OP_LOG, OP_SIGNED_LOG, OP_SQRT, OP_RECIPROCAL, OP_SQUARE, OP_POWER2
    };
    double best_gain = 0.0;
    int best_op = -1;
    const double req_base = br2 * 1.05;
    for (int u = 0; u < 6; ++u) {
      const double gain = u_scores[u] - req_base;
      if (gain > best_gain) {
        best_gain = gain;
        best_op = u_ops[u];
      }
    }
    if (best_op >= 0 && best_gain >= min_score) {
      unary_best[j] = ResidualProposal{best_op, j, -1, false, false, best_gain};
    }
  }

  // 3. Deterministic OpenMP pairwise numeric interaction scorer
  std::vector<std::pair<int, int>> num_pairs;
  if (p_num >= 2) {
    num_pairs.reserve(static_cast<size_t>(p_num * (p_num - 1) / 2));
    for (int a = 0; a < p_num; ++a) {
      if (!num_valid[a]) continue;
      for (int b = a + 1; b < p_num; ++b) {
        if (!num_valid[b]) continue;
        num_pairs.emplace_back(a, b);
      }
    }
  }

  const int n_pairs = static_cast<int>(num_pairs.size());
  std::vector<ResidualProposal> pair_best(static_cast<size_t>(n_pairs));

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && n_pairs >= 8 && static_cast<size_t>(n_pairs) * static_cast<size_t>(m) >= 65536u)
#endif
  for (int idx = 0; idx < n_pairs; ++idx) {
    const int a = num_pairs[idx].first;
    const int b = num_pairs[idx].second;
    const double* xa = X_raw.data() + static_cast<size_t>(a) * static_cast<size_t>(m);
    const double* xb = X_raw.data() + static_cast<size_t>(b) * static_cast<size_t>(m);
    const double* la = X_log.data() + static_cast<size_t>(a) * static_cast<size_t>(m);
    const double* lb = X_log.data() + static_cast<size_t>(b) * static_cast<size_t>(m);
    const double* rz_ptr = r_z.data();

    ShiftMomentAcc acc_mul, acc_sub, acc_add, acc_dab, acc_dba, acc_nd, acc_lr;
    for (int t = 0; t < m; ++t) {
      const double va = xa[t];
      const double vb = xb[t];
      const double ava = std::fabs(va);
      const double avb = std::fabs(vb);
      const double rz = rz_ptr[t];

      const double v_mul = clamp_safe_val(va * vb);
      const double v_sub = va - vb;
      const double v_add = va + vb;
      const double v_dab = (avb > 1e-12) ? clamp_safe_val(va / vb) : 0.0;
      const double v_dba = (ava > 1e-12) ? clamp_safe_val(vb / va) : 0.0;
      const double v_nd  = (va - vb) / (ava + avb + 1e-8);
      const double v_lr  = la[t] - lb[t];

      if (t == 0) {
        acc_mul.init(v_mul, rz);
        acc_sub.init(v_sub, rz);
        acc_add.init(v_add, rz);
        acc_dab.init(v_dab, rz);
        acc_dba.init(v_dba, rz);
        acc_nd.init(v_nd, rz);
        acc_lr.init(v_lr, rz);
      } else {
        acc_mul.add(v_mul, rz);
        acc_sub.add(v_sub, rz);
        acc_add.add(v_add, rz);
        acc_dab.add(v_dab, rz);
        acc_dba.add(v_dba, rz);
        acc_nd.add(v_nd, rz);
        acc_lr.add(v_lr, rz);
      }
    }

    const double parent_ref = std::max(base_r2[a], base_r2[b]) * 1.05;
    const double p_scores[7] = {
      acc_mul.excess_r2(m, inv_m, r2_noise),
      acc_sub.excess_r2(m, inv_m, r2_noise),
      acc_add.excess_r2(m, inv_m, r2_noise),
      acc_dab.excess_r2(m, inv_m, r2_noise),
      acc_dba.excess_r2(m, inv_m, r2_noise),
      acc_nd.excess_r2(m, inv_m, r2_noise),
      acc_lr.excess_r2(m, inv_m, r2_noise)
    };
    const int p_ops[7] = {
      OP_MULTIPLY, OP_SUBTRACT, OP_ADD, OP_DIVIDE, OP_DIVIDE, OP_NORM_DIFF, OP_LOG_RATIO
    };
    const int p_c1[7] = {a, a, a, a, b, a, a};
    const int p_c2[7] = {b, b, b, b, a, b, b};

    double best_gain = 0.0;
    int best_k = -1;
    for (int k = 0; k < 7; ++k) {
      const double gain = p_scores[k] - parent_ref;
      if (gain > best_gain) {
        best_gain = gain;
        best_k = k;
      }
    }
    if (best_k >= 0 && best_gain >= min_score) {
      pair_best[idx] = ResidualProposal{p_ops[best_k], p_c1[best_k], p_c2[best_k], false, false, best_gain};
    }
  }

  // 4. Categorical residual excess eta^2 (unbiased shrinkage) and (cat x num) groupby ops
  std::vector<int> C_code;
  std::vector<double> cat_eta2(static_cast<size_t>(p_cat), 0.0);
  std::vector<uint8_t> cat_valid(static_cast<size_t>(p_cat), 0u);
  std::vector<std::vector<int>> cat_counts(static_cast<size_t>(p_cat));
  std::vector<ResidualProposal> cat_best(static_cast<size_t>(p_cat));

  if (p_cat > 0) {
    C_code.assign(static_cast<size_t>(p_cat) * static_cast<size_t>(m), 0);
    int max_card_seen = 0;
    for (int c = 0; c < p_cat; ++c) {
      const int K = (c < static_cast<int>(cat_cards.size())) ? cat_cards[c] : 0;
      if (K < 2 || K > 4096) continue;
      if (K > max_card_seen) max_card_seen = K;
      const int* col_c = cat_ptrs[c];
      int* c_out = C_code.data() + static_cast<size_t>(c) * static_cast<size_t>(m);
      cat_counts[c].assign(static_cast<size_t>(K + 1), 0);
      std::vector<double> sum_r_g(static_cast<size_t>(K + 1), 0.0);
      int non_empty_groups = 0;
      for (int t = 0; t < m; ++t) {
        const int g = col_c[valid_rows[t]];
        if (g >= 1 && g <= K) {
          c_out[t] = g;
          if (cat_counts[c][g] == 0) ++non_empty_groups;
          cat_counts[c][g] += 1;
          sum_r_g[g] += r_z[t];
        } else {
          c_out[t] = 0;
        }
      }
      if (non_empty_groups < 2) continue;
      cat_valid[c] = 1u;

      double eta2_num = 0.0;
      for (int g = 1; g <= K; ++g) {
        const int ng = cat_counts[c][g];
        if (ng >= 2) {
          const double s2 = sum_r_g[g] * sum_r_g[g];
          const double excess = s2 - static_cast<double>(ng);
          if (excess > 0.0) {
            eta2_num += excess / (static_cast<double>(ng) + 10.0);
          }
        }
      }
      const double eta2 = std::min(1.0, eta2_num * inv_m);
      cat_eta2[c] = eta2;
      if (eta2 >= min_score) {
        cat_best[c] = ResidualProposal{OP_CAT_ENCODE, c, -1, true, false, eta2};
      }
    }

    // 5. Mixed (cat x num) groupby_mean & groupby_diff scorer with pre-allocated per-thread scratch
    const int p_cat_gb = std::min(p_cat, 8);
    const int p_num_gb = std::min(p_num, 12);
    std::vector<std::pair<int, int>> gb_pairs;
    for (int c = 0; c < p_cat_gb; ++c) {
      if (!cat_valid[c]) continue;
      for (int j = 0; j < p_num_gb; ++j) {
        if (!num_valid[j]) continue;
        gb_pairs.emplace_back(c, j);
      }
    }
    const int n_gb = static_cast<int>(gb_pairs.size());
    if (n_gb > 0 && max_card_seen >= 2) {
      std::vector<ResidualProposal> gb_best(static_cast<size_t>(n_gb));

#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) if (n_threads > 1 && n_gb >= 8 && static_cast<size_t>(n_gb) * static_cast<size_t>(m) >= 65536u)
#endif
      {
        std::vector<double> sum_x(static_cast<size_t>(max_card_seen + 1), 0.0);
        std::vector<double> mean_x(static_cast<size_t>(max_card_seen + 1), 0.0);

#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int idx = 0; idx < n_gb; ++idx) {
          const int c = gb_pairs[idx].first;
          const int j = gb_pairs[idx].second;
          const int K = cat_cards[c];
          const int* gc = C_code.data() + static_cast<size_t>(c) * static_cast<size_t>(m);
          const double* xj = X_raw.data() + static_cast<size_t>(j) * static_cast<size_t>(m);
          const double* rz_ptr = r_z.data();
          const int* cnt_c = cat_counts[c].data();
          const double mu_j = num_mean[j];

          std::fill(sum_x.begin(), sum_x.begin() + (K + 1), 0.0);
          for (int t = 0; t < m; ++t) {
            const int g = gc[t];
            if (g > 0) sum_x[g] += xj[t];
          }
          mean_x[0] = mu_j;
          for (int g = 1; g <= K; ++g) {
            mean_x[g] = (cnt_c[g] > 0) ? (sum_x[g] / static_cast<double>(cnt_c[g])) : mu_j;
          }

          ShiftMomentAcc acc_gmean, acc_gdiff;
          for (int t = 0; t < m; ++t) {
            const double gm = mean_x[gc[t]];
            const double gd = xj[t] - gm;
            const double rz = rz_ptr[t];
            if (t == 0) {
              acc_gmean.init(gm, rz);
              acc_gdiff.init(gd, rz);
            } else {
              acc_gmean.add(gm, rz);
              acc_gdiff.add(gd, rz);
            }
          }

          const double parent_ref = std::max(base_r2[j], cat_eta2[c]) * 1.05;
          const double gain_mean = acc_gmean.excess_r2(m, inv_m, r2_noise) - parent_ref;
          const double gain_diff = acc_gdiff.excess_r2(m, inv_m, r2_noise) - parent_ref;
          if (gain_diff >= gain_mean && gain_diff >= min_score) {
            gb_best[idx] = ResidualProposal{OP_GROUPBY_DIFF, c, j, true, false, gain_diff};
          } else if (gain_mean >= min_score) {
            gb_best[idx] = ResidualProposal{OP_GROUPBY_MEAN, c, j, true, false, gain_mean};
          }
        }
      }

      for (const auto& prop : gb_best) {
        if (prop.op_id >= 0) out_proposals.push_back(prop);
      }
    }

    // 6. Higher-order Cat x Cat and Discretized-Num x Cat pair residual eta^2 (generation-stamped flat hash table)
    constexpr uint32_t HT_SIZE = 8192u;
    constexpr uint32_t HT_MASK = HT_SIZE - 1u;

    std::vector<std::pair<int, int>> cat_pairs;
    for (int c1 = 0; c1 < p_cat_gb; ++c1) {
      if (!cat_valid[c1]) continue;
      for (int c2 = c1 + 1; c2 < p_cat_gb; ++c2) {
        if (!cat_valid[c2]) continue;
        cat_pairs.emplace_back(c1, c2);
      }
    }
    const int n_cp = static_cast<int>(cat_pairs.size());
    if (n_cp > 0) {
      std::vector<ResidualProposal> cp_best(static_cast<size_t>(n_cp));
#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) if (n_threads > 1 && n_cp >= 4 && static_cast<size_t>(n_cp) * static_cast<size_t>(m) >= 65536u)
#endif
      {
        std::vector<uint32_t> ht_stamp(HT_SIZE, 0u);
        std::vector<uint32_t> ht_key(HT_SIZE, 0u);
        std::vector<double> ht_sum(HT_SIZE, 0.0);
        std::vector<int> ht_cnt(HT_SIZE, 0);
        std::vector<uint32_t> used_slots;
        used_slots.reserve(512u);
        uint32_t cur_stamp = 0u;

#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int idx = 0; idx < n_cp; ++idx) {
          const int c1 = cat_pairs[idx].first;
          const int c2 = cat_pairs[idx].second;
          const int* g1_ptr = C_code.data() + static_cast<size_t>(c1) * static_cast<size_t>(m);
          const int* g2_ptr = C_code.data() + static_cast<size_t>(c2) * static_cast<size_t>(m);
          const double* rz_ptr = r_z.data();

          ++cur_stamp;
          if (cur_stamp == 0u) {
            std::fill(ht_stamp.begin(), ht_stamp.end(), 0u);
            cur_stamp = 1u;
          }
          used_slots.clear();

          for (int t = 0; t < m; ++t) {
            const int g1 = g1_ptr[t];
            const int g2 = g2_ptr[t];
            if (g1 <= 0 || g2 <= 0) continue;
            const uint32_t key = (static_cast<uint32_t>(g1) << 16) | static_cast<uint32_t>(g2 & 0xFFFF);
            uint32_t h = (key * 2654435761u) & HT_MASK;
            for (uint32_t probe = 0; probe < 32u; ++probe) {
              const uint32_t slot = (h + probe) & HT_MASK;
              if (ht_stamp[slot] != cur_stamp) {
                ht_stamp[slot] = cur_stamp;
                ht_key[slot] = key;
                ht_sum[slot] = rz_ptr[t];
                ht_cnt[slot] = 1;
                used_slots.push_back(slot);
                break;
              }
              if (ht_key[slot] == key) {
                ht_sum[slot] += rz_ptr[t];
                ht_cnt[slot] += 1;
                break;
              }
            }
          }

          double eta2_num = 0.0;
          for (uint32_t slot : used_slots) {
            const int ng = ht_cnt[slot];
            if (ng >= 2) {
              const double s2 = ht_sum[slot] * ht_sum[slot];
              const double excess = s2 - static_cast<double>(ng);
              if (excess > 0.0) eta2_num += excess / (static_cast<double>(ng) + 10.0);
            }
          }
          const double eta2_pair = std::min(1.0, eta2_num * inv_m);
          const double gain = eta2_pair - std::max(cat_eta2[c1], cat_eta2[c2]) * 1.05;
          if (gain >= min_score) {
            cp_best[idx] = ResidualProposal{OP_CAT_PAIR_ENCODE, c1, c2, true, true, gain};
          }
        }
      }
      for (const auto& prop : cp_best) {
        if (prop.op_id >= 0) out_proposals.push_back(prop);
      }
    }

    // Discretized-Num (8 octile bins) x Cat pair residual eta^2
    if (n_gb > 0) {
      std::vector<uint8_t> num_bins(static_cast<size_t>(p_num_gb) * static_cast<size_t>(m), 0u);
      std::vector<double> tmp_sort(static_cast<size_t>(m));
      for (int j = 0; j < p_num_gb; ++j) {
        if (!num_valid[j]) continue;
        const double* xj = X_raw.data() + static_cast<size_t>(j) * static_cast<size_t>(m);
        std::copy(xj, xj + m, tmp_sort.begin());
        double cuts[7];
        for (int q = 1; q <= 7; ++q) {
          int pos = (q * (m - 1)) / 8;
          std::nth_element(tmp_sort.begin(), tmp_sort.begin() + pos, tmp_sort.end());
          cuts[q - 1] = tmp_sort[pos];
        }
        uint8_t* b_out = num_bins.data() + static_cast<size_t>(j) * static_cast<size_t>(m);
        for (int t = 0; t < m; ++t) {
          const double v = xj[t];
          uint8_t b = 1u;
          for (int q = 0; q < 7; ++q) {
            if (v > cuts[q]) ++b;
          }
          b_out[t] = b;
        }
      }

      std::vector<ResidualProposal> nc_best(static_cast<size_t>(n_gb));
#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) if (n_threads > 1 && n_gb >= 8 && static_cast<size_t>(n_gb) * static_cast<size_t>(m) >= 65536u)
#endif
      {
        std::vector<uint32_t> ht_stamp(HT_SIZE, 0u);
        std::vector<uint32_t> ht_key(HT_SIZE, 0u);
        std::vector<double> ht_sum(HT_SIZE, 0.0);
        std::vector<int> ht_cnt(HT_SIZE, 0);
        std::vector<uint32_t> used_slots;
        used_slots.reserve(512u);
        uint32_t cur_stamp = 0u;

#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int idx = 0; idx < n_gb; ++idx) {
          const int c = gb_pairs[idx].first;
          const int j = gb_pairs[idx].second;
          const int* gc = C_code.data() + static_cast<size_t>(c) * static_cast<size_t>(m);
          const uint8_t* bj = num_bins.data() + static_cast<size_t>(j) * static_cast<size_t>(m);
          const double* rz_ptr = r_z.data();

          ++cur_stamp;
          if (cur_stamp == 0u) {
            std::fill(ht_stamp.begin(), ht_stamp.end(), 0u);
            cur_stamp = 1u;
          }
          used_slots.clear();

          for (int t = 0; t < m; ++t) {
            const int g = gc[t];
            if (g <= 0) continue;
            const uint32_t key = (static_cast<uint32_t>(g) << 4) | static_cast<uint32_t>(bj[t]);
            uint32_t h = (key * 2654435761u) & HT_MASK;
            for (uint32_t probe = 0; probe < 32u; ++probe) {
              const uint32_t slot = (h + probe) & HT_MASK;
              if (ht_stamp[slot] != cur_stamp) {
                ht_stamp[slot] = cur_stamp;
                ht_key[slot] = key;
                ht_sum[slot] = rz_ptr[t];
                ht_cnt[slot] = 1;
                used_slots.push_back(slot);
                break;
              }
              if (ht_key[slot] == key) {
                ht_sum[slot] += rz_ptr[t];
                ht_cnt[slot] += 1;
                break;
              }
            }
          }

          double eta2_num = 0.0;
          for (uint32_t slot : used_slots) {
            const int ng = ht_cnt[slot];
            if (ng >= 2) {
              const double s2 = ht_sum[slot] * ht_sum[slot];
              const double excess = s2 - static_cast<double>(ng);
              if (excess > 0.0) eta2_num += excess / (static_cast<double>(ng) + 10.0);
            }
          }
          const double eta2_nc = std::min(1.0, eta2_num * inv_m);
          const double gain = eta2_nc - std::max(cat_eta2[c], base_r2[j]) * 1.05;
          if (gain >= min_score) {
            nc_best[idx] = ResidualProposal{OP_NUM_CAT_PAIR, c, j, true, false, gain};
          }
        }
      }
      for (const auto& prop : nc_best) {
        if (prop.op_id >= 0) out_proposals.push_back(prop);
      }
    }
  }

  for (const auto& prop : unary_best) {
    if (prop.op_id >= 0) out_proposals.push_back(prop);
  }
  for (const auto& prop : pair_best) {
    if (prop.op_id >= 0) out_proposals.push_back(prop);
  }
  for (const auto& prop : cat_best) {
    if (prop.op_id >= 0) out_proposals.push_back(prop);
  }

  if (out_proposals.empty()) return;

  // Deterministic ordering: descending score, deterministic tie-breakers
  std::sort(out_proposals.begin(), out_proposals.end(), [](const ResidualProposal& a, const ResidualProposal& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.op_id != b.op_id) return a.op_id < b.op_id;
    if (a.col1_is_cat != b.col1_is_cat) return !a.col1_is_cat && b.col1_is_cat;
    if (a.col1 != b.col1) return a.col1 < b.col1;
    return a.col2 < b.col2;
  });

  if (static_cast<int>(out_proposals.size()) > top_k) {
    out_proposals.resize(static_cast<size_t>(top_k));
  }
}

} // namespace evofe

#endif // EVOFE_RESIDUAL_PROPOSER_H
