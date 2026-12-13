#ifndef EVOFE_METRICS_CALIBRATION_H
#define EVOFE_METRICS_CALIBRATION_H

#include <R_ext/Arith.h>
#include <cmath>
#include <algorithm>
#include <limits>
#include <type_traits>
#include <vector>
#include <cstdint>
#include "utils.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace evofe {

static constexpr double MIN_LOG_PROB = -34.538776394910684; // std::log(1e-15)

// Shared O(N) Quadratic Weighted Kappa concordance from summary moments
inline double compute_qwk_concordance(
    double sum_err2, double sum_y, double sum_p,
    double sum_y2, double sum_p2, int N) noexcept {
  if (N <= 0) return 0.0;
  const double invN = 1.0 / static_cast<double>(N);
  const double num = sum_err2 * invN;
  const double my = sum_y * invN;
  const double mp = sum_p * invN;
  const double den = sum_y2 * invN + sum_p2 * invN - 2.0 * my * mp;
  if (!std::isfinite(den) || den <= 1e-15) {
    return (std::isfinite(num) && num <= 1e-15) ? 1.0 : 0.0;
  }
  return 1.0 - num / den;
}

// Tie-aware Mann-Whitney U ROC-AUC on ascending-sorted (key, y_bin) arrays
inline double compute_auc_from_sorted_asc(const uint64_t* __restrict__ keys,
                                          const uint8_t* __restrict__ y_bin,
                                          int n_valid,
                                          int n_pos) noexcept {
  const int n_neg = n_valid - n_pos;
  if (n_valid <= 0 || n_pos <= 0 || n_neg <= 0) return 0.5;
  double pos_rank_sum = 0.0;
  int i = 0;
  while (i < n_valid) {
    const uint64_t ki = keys[i];
    int pos_in_grp = static_cast<int>(y_bin[i]);
    int j = i + 1;
    while (j < n_valid && keys[j] == ki) {
      pos_in_grp += static_cast<int>(y_bin[j]);
      ++j;
    }
    if (pos_in_grp > 0) {
      const double avg_rank = 0.5 * static_cast<double>((i + 1) + j);
      pos_rank_sum += avg_rank * static_cast<double>(pos_in_grp);
    }
    i = j;
  }
  const double np = static_cast<double>(n_pos);
  const double nn = static_cast<double>(n_neg);
  const double u = pos_rank_sum - 0.5 * np * (np + 1.0);
  return u / (np * nn);
}

// Exact group-tied Average Precision (PR-AUC) on ascending-sorted (key, y_bin) arrays (iterated descending)
inline double compute_aucpr_from_sorted_asc(const uint64_t* __restrict__ keys,
                                            const uint8_t* __restrict__ y_bin,
                                            int n_valid,
                                            int n_pos) noexcept {
  if (n_valid <= 0 || n_pos <= 0) return 0.0;
  if (n_pos == n_valid) return 1.0;

  double ap_sum = 0.0;
  double cum_tp = 0.0;
  int rank_seen = 0;
  int idx = n_valid - 1;
  while (idx >= 0) {
    double prev_p = sortable_u64_to_double(keys[idx]);
    int delta_tp = static_cast<int>(y_bin[idx]);
    int j = idx - 1;
    while (j >= 0) {
      const double cur_p = sortable_u64_to_double(keys[j]);
      if (std::abs(prev_p - cur_p) > 1e-12) break;
      delta_tp += static_cast<int>(y_bin[j]);
      prev_p = cur_p;
      --j;
    }
    rank_seen += (idx - j);
    cum_tp += static_cast<double>(delta_tp);
    if (delta_tp > 0) {
      ap_sum += static_cast<double>(delta_tp) * (cum_tp / static_cast<double>(rank_seen));
    }
    idx = j;
  }
  return ap_sum / static_cast<double>(n_pos);
}

template <typename LabelType>
inline bool decode_mc_zero_label(LabelType raw, int c, int& out_k) noexcept {
  if constexpr (std::is_integral_v<LabelType>) {
    if (raw == std::numeric_limits<LabelType>::min() || raw < 0 || raw >= static_cast<LabelType>(c)) {
      return false;
    }
    out_k = static_cast<int>(raw);
    return true;
  } else {
    const double yv = static_cast<double>(raw);
    if (!std::isfinite(yv)) return false;
    const int k = static_cast<int>(yv);
    if (k < 0 || k >= c) return false;
    out_k = k;
    return true;
  }
}

// One-vs-Rest Multiclass Macro ROC-AUC (shared between R metrics and NN early-stopping validation)
template <typename LabelType>
inline double compute_multiclass_auc_ovr_impl(
    const LabelType* __restrict__ y_true_0_ptr,
    const double* __restrict__ y_pred_colmajor_ptr,
    size_t col_stride,
    int n,
    int c,
    bool strict_pred_finite = true,
    int threads = 1) {
  if (n <= 0 || c <= 0) return 0.0;

  std::vector<int> valid_rows;
  std::vector<int> k_valid;
  valid_rows.reserve(static_cast<size_t>(n));
  k_valid.reserve(static_cast<size_t>(n));
  std::vector<int> class_counts(static_cast<size_t>(c), 0);

  for (int i = 0; i < n; ++i) {
    int k = 0;
    if (decode_mc_zero_label(y_true_0_ptr[i], c, k)) {
      valid_rows.push_back(i);
      k_valid.push_back(k);
      class_counts[k]++;
    }
  }
  const int n_valid = static_cast<int>(valid_rows.size());
  if (n_valid <= 0) return 0.0;
  const bool all_valid = (n_valid == n);

  std::vector<double> aucs(static_cast<size_t>(c), 0.5);
  int any_bad_col = 0;
  const int n_threads = std::min(c, evofe::clamp_omp_threads(threads));

#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) reduction(|:any_bad_col) if (n_threads > 1 && static_cast<size_t>(n_valid) * static_cast<size_t>(c) >= 16384u)
#endif
  {
    std::vector<uint64_t> keys(static_cast<size_t>(n_valid));
    std::vector<uint8_t> y_bin(static_cast<size_t>(n_valid));

#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (int cls = 0; cls < c; ++cls) {
      const double* __restrict__ col_ptr = y_pred_colmajor_ptr + static_cast<size_t>(cls) * col_stride;
      bool bad_col = false;
      if (all_valid) {
        for (int i = 0; i < n_valid; ++i) {
          const double pv = col_ptr[i];
          if (!std::isfinite(pv)) {
            if (strict_pred_finite) {
              bad_col = true;
              break;
            }
            keys[i] = double_to_sortable_u64(-1e300);
          } else {
            keys[i] = double_to_sortable_u64(pv);
          }
          y_bin[i] = (k_valid[i] == cls) ? 1u : 0u;
        }
      } else {
        for (int idx = 0; idx < n_valid; ++idx) {
          const double pv = col_ptr[valid_rows[idx]];
          if (!std::isfinite(pv)) {
            if (strict_pred_finite) {
              bad_col = true;
              break;
            }
            keys[idx] = double_to_sortable_u64(-1e300);
          } else {
            keys[idx] = double_to_sortable_u64(pv);
          }
          y_bin[idx] = (k_valid[idx] == cls) ? 1u : 0u;
        }
      }

      if (bad_col) {
        any_bad_col = 1;
        aucs[cls] = 0.0;
        continue;
      }
      const int n_pos = class_counts[cls];
      const int n_neg = n_valid - n_pos;
      if (n_pos == 0 || n_neg == 0) {
        aucs[cls] = 0.5;
        continue;
      }
      sort_u64_u8_asc(keys.data(), y_bin.data(), n_valid);
      aucs[cls] = compute_auc_from_sorted_asc(keys.data(), y_bin.data(), n_valid, n_pos);
    }
  }

  if (strict_pred_finite && any_bad_col) return 0.0;
  double sum_auc = 0.0;
  for (int cls = 0; cls < c; ++cls) sum_auc += aucs[cls];
  return sum_auc / static_cast<double>(c);
}

// Safeguarded 1D Newton-Raphson update on inverse temperature beta = 1 / T in [0.1, 1000.0].
// Returns true when convergence tolerances are satisfied.
inline bool step_newton_beta(double g, double hess_sum, double inv_n,
                             double& beta, double& beta_lo, double& beta_hi) noexcept {
  if (std::abs(g) * inv_n < 1e-7) return true;

  if (g > 0.0) {
    beta_hi = std::min(beta_hi, beta);
  } else {
    beta_lo = std::max(beta_lo, beta);
  }

  double cand;
  if (hess_sum > 1e-12) {
    double step = std::clamp(g / hess_sum, -3.0 * beta, 0.75 * beta);
    cand = beta - step;
  } else {
    cand = -1.0;
  }

  if (cand <= beta_lo || cand >= beta_hi) {
    if (g < 0.0 && beta_hi == 1000.0) {
      cand = std::min(beta_hi, beta * 4.0);
    } else if (g > 0.0 && beta_lo == 0.1) {
      cand = std::max(beta_lo, beta * 0.25);
    } else {
      cand = std::sqrt(beta_lo * beta_hi);
    }
  }

  cand = std::clamp(cand, 0.1, 1000.0);
  if (std::abs(cand - beta) <= 1e-5 * beta || (beta_hi - beta_lo) <= 1e-5 * beta) {
    beta = cand;
    return true;
  }
  beta = cand;
  return false;
}

// Binary Temperature-Scaled Refinement
// Uses safeguarded Newton-Raphson on inverse temperature beta = 1 / T in [0.1, 1000.0],
// skipping NA targets and rejecting non-finite predictions on valid target rows.
inline double compute_ts_refinement_binary_impl(
    const double* __restrict__ y_true_ptr,
    const double* __restrict__ y_pred_ptr,
    int n,
    double alpha = 1.0,
    bool is_logits = false,
    int threads = 1,
    double* out_beta = nullptr) {

  if (out_beta) *out_beta = 1.0;
  if (n <= 0) return 0.0;

  int n_threads = evofe::clamp_omp_threads(threads);

  // Outer Calculation 1: Filter valid y_true, verify finite y_pred, count class frequencies
  int n_valid = 0;
  int N1 = 0;
  for (int i = 0; i < n; ++i) {
    const double yt = y_true_ptr[i];
    if (!std::isfinite(yt)) continue;
    if (!std::isfinite(y_pred_ptr[i])) {
      return std::numeric_limits<double>::infinity();
    }
    n_valid++;
    if (yt > 0.5) N1++;
  }
  if (n_valid <= 0) return 0.0;
  const int N0 = n_valid - N1;
  const bool all_valid = (n_valid == n);

  // Outer Calculation 2: Precompute smoothed label scalar weights (safe when alpha == 0 or single-class)
  const double alpha_safe = (std::isfinite(alpha) && alpha >= 0.0) ? alpha : 1.0;
  const double den1 = static_cast<double>(N1) + 2.0 * alpha_safe;
  const double den0 = static_cast<double>(N0) + 2.0 * alpha_safe;
  const double w1 = (den1 > 0.0) ? ((static_cast<double>(N1) + alpha_safe) / den1) : 1.0;
  const double w0 = (den0 > 0.0) ? (alpha_safe / den0) : 0.0;
  const double inv_n = 1.0 / static_cast<double>(n_valid);

  // Outer Calculation 3: Precompute sanitized FP32 logits z[idx] and hoisted linear sum sum_i(w_i * z_i)
  std::vector<uint8_t> y_bin(static_cast<size_t>(n_valid));
  std::vector<float> z(static_cast<size_t>(n_valid));
  double sum_wz = 0.0;

  if (all_valid) {
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:sum_wz) schedule(static) if (n_threads > 1 && n_valid >= 32768)
#endif
    for (int i = 0; i < n_valid; ++i) {
      const uint8_t yb = (y_true_ptr[i] > 0.5) ? 1u : 0u;
      y_bin[i] = yb;
      double val;
      if (is_logits) {
        val = y_pred_ptr[i];
      } else {
        const double p = std::clamp(y_pred_ptr[i], 1e-15, 1.0 - 1e-15);
        val = std::log(p / (1.0 - p));
      }
      val = std::clamp(val, -35.0, 35.0);
      z[i] = static_cast<float>(val);
      sum_wz += ((yb == 1u) ? w1 : w0) * val;
    }
  } else {
    int idx = 0;
    for (int i = 0; i < n; ++i) {
      const double yt = y_true_ptr[i];
      if (!std::isfinite(yt)) continue;
      const uint8_t yb = (yt > 0.5) ? 1u : 0u;
      y_bin[idx] = yb;
      double val;
      if (is_logits) {
        val = y_pred_ptr[i];
      } else {
        const double p = std::clamp(y_pred_ptr[i], 1e-15, 1.0 - 1e-15);
        val = std::log(p / (1.0 - p));
      }
      val = std::clamp(val, -35.0, 35.0);
      z[idx] = static_cast<float>(val);
      sum_wz += ((yb == 1u) ? w1 : w0) * val;
      idx++;
    }
  }

  // Safeguarded Newton-Raphson on inverse temperature beta = 1 / T in [0.1, 1000.0]
  double beta = 1.0;
  double beta_lo = 0.1;
  double beta_hi = 1000.0;

  for (int iter = 0; iter < 12; ++iter) {
    const float beta_f = static_cast<float>(beta);
    double grad_sum = 0.0;
    double hess_sum = 0.0;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:grad_sum, hess_sum) schedule(static) if (n_threads > 1 && n_valid >= 32768)
#endif
    for (int i = 0; i < n_valid; ++i) {
      const float zi = z[i];
      const float u = std::clamp(beta_f * zi, -35.0f, 35.0f);
      const float eu = evofe::fast_expf(-std::abs(u));
      const float denom = 1.0f + eu;
      const float p = (u >= 0.0f) ? (1.0f / denom) : (eu / denom);
      const float pq = eu / (denom * denom);
      grad_sum += static_cast<double>(p * zi);
      hess_sum += static_cast<double>(pq * zi * zi);
    }

    if (step_newton_beta(grad_sum - sum_wz, hess_sum, inv_n, beta, beta_lo, beta_hi)) {
      break;
    }
  }

  if (out_beta) *out_beta = beta;
  const double inv_best_temp = beta;
  double unsmoothed_loss = 0.0;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:unsmoothed_loss) schedule(static) if (n_threads > 1 && n_valid >= 32768)
#endif
  for (int i = 0; i < n_valid; ++i) {
    double p_T = 1.0 / (1.0 + std::exp(-static_cast<double>(z[i]) * inv_best_temp));
    p_T = std::clamp(p_T, 1e-15, 1.0 - 1e-15);
    unsmoothed_loss -= std::log((y_bin[i] == 1u) ? p_T : (1.0 - p_T));
  }

  return unsmoothed_loss * inv_n;
}

// Multiclass Temperature-Scaled Refinement
// Skips NA targets (both NA_INTEGER and NA_REAL) and rejects non-finite predictions on valid target rows.
template <typename LabelType>
inline double compute_ts_refinement_multiclass_impl(
    const LabelType* __restrict__ y_true_0_ptr,
    const double* __restrict__ y_pred_colmajor_ptr,
    int n,
    int c,
    double alpha = 1.0,
    bool is_logits = false,
    int threads = 1,
    double* out_beta = nullptr) {

  if (out_beta) *out_beta = 1.0;
  if (n <= 0 || c <= 0) return 0.0;

  int n_threads = evofe::clamp_omp_threads(threads);

  // Outer Calculation 1: Decode valid target rows & count class frequencies
  std::vector<int> N_vec(static_cast<size_t>(c), 0);
  std::vector<int> valid_rows;
  std::vector<int> k_valid;
  valid_rows.reserve(static_cast<size_t>(n));
  k_valid.reserve(static_cast<size_t>(n));

  for (int i = 0; i < n; ++i) {
    int y = 0;
    if (decode_mc_zero_label(y_true_0_ptr[i], c, y)) {
      valid_rows.push_back(i);
      k_valid.push_back(y);
      N_vec[y]++;
    }
  }
  const int n_valid = static_cast<int>(valid_rows.size());
  if (n_valid <= 0) return 0.0;

  // Outer Calculation 2: Precompute compact C x C smoothed target lookup table S (using n_valid)
  const double alpha_safe = (std::isfinite(alpha) && alpha >= 0.0) ? alpha : 1.0;
  std::vector<double> S(static_cast<size_t>(c) * static_cast<size_t>(c), 0.0);
  for (int k = 0; k < c; ++k) {
    const int N_k = N_vec[k];
    const double den_k = static_cast<double>(N_k) + 2.0 * alpha_safe;
    const double true_target = (den_k > 0.0) ? ((static_cast<double>(N_k) + alpha_safe) / den_k) : 1.0;
    const double leftover_mass = (den_k > 0.0) ? (alpha_safe / den_k) : 0.0;
    const int denom = n_valid - N_k;
    const double mass_per_item = (denom == 0) ? 0.0 : (leftover_mass / static_cast<double>(denom));

    for (int j = 0; j < c; ++j) {
      if (j == k) {
        S[k * c + j] = true_target;
      } else {
        S[k * c + j] = static_cast<double>(N_vec[j]) * mass_per_item;
      }
    }
  }

  // Outer Calculation 3: Single-pass validation, FP64 row-max centering into FP32 Z [n_valid x C],
  // and hoisted target dot-product sum_sz.
  std::vector<float> Z(static_cast<size_t>(n_valid) * static_cast<size_t>(c));
  double sum_sz = 0.0;
  int has_nonfinite = 0;
  const size_t total_nc = static_cast<size_t>(n_valid) * static_cast<size_t>(c);

#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) reduction(+:sum_sz) reduction(|:has_nonfinite) if (n_threads > 1 && total_nc >= 32768u)
#endif
  {
    double row_buf_s[64];
    std::vector<double> row_buf_v;
    double* __restrict__ row_buf = row_buf_s;
    if (c > 64) {
      row_buf_v.resize(static_cast<size_t>(c));
      row_buf = row_buf_v.data();
    }

#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (int idx = 0; idx < n_valid; ++idx) {
      const int r = valid_rows[idx];
      float* __restrict__ z_row = &Z[static_cast<size_t>(idx) * c];
      const int k = k_valid[idx];
      const double* __restrict__ s_row = &S[k * c];

      double row_max = -35.0;
      bool row_bad = false;
      for (int j = 0; j < c; ++j) {
        const double raw = y_pred_colmajor_ptr[static_cast<size_t>(j) * n + r];
        if (!std::isfinite(raw)) {
          row_bad = true;
          break;
        }
        double val = is_logits ? raw : std::log(std::clamp(raw, 1e-15, 1.0 - 1e-15));
        val = std::clamp(val, -35.0, 35.0);
        row_buf[j] = val;
        if (j == 0 || val > row_max) row_max = val;
      }

      if (row_bad) {
        has_nonfinite = 1;
        continue;
      }

      double dot = 0.0;
      for (int j = 0; j < c; ++j) {
        const double z_centered = row_buf[j] - row_max;
        z_row[j] = static_cast<float>(z_centered);
        dot += s_row[j] * z_centered;
      }
      sum_sz += dot;
    }
  }

  if (has_nonfinite) {
    return std::numeric_limits<double>::infinity();
  }

  const double inv_n = 1.0 / static_cast<double>(n_valid);

  double beta = 1.0;
  double beta_lo = 0.1;
  double beta_hi = 1000.0;

  for (int iter = 0; iter < 12; ++iter) {
    const float beta_f = static_cast<float>(beta);
    double grad_sum = 0.0;
    double hess_sum = 0.0;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:grad_sum, hess_sum) schedule(static) if (n_threads > 1 && total_nc >= 32768u)
#endif
    for (int idx = 0; idx < n_valid; ++idx) {
      const float* __restrict__ z_row = &Z[static_cast<size_t>(idx) * c];
      float sum_exp = 0.0f;
      float sum_ez = 0.0f;
      float sum_ez2 = 0.0f;
      for (int j = 0; j < c; ++j) {
        const float zj = z_row[j];
        const float e = evofe::fast_expf(zj * beta_f);
        sum_exp += e;
        sum_ez += e * zj;
        sum_ez2 += e * zj * zj;
      }

      const float inv_se = 1.0f / sum_exp;
      const double ez_bar = static_cast<double>(sum_ez * inv_se);
      const double ez2_bar = static_cast<double>(sum_ez2 * inv_se);
      grad_sum += ez_bar;
      hess_sum += std::max(0.0, ez2_bar - ez_bar * ez_bar);
    }

    if (step_newton_beta(grad_sum - sum_sz, hess_sum, inv_n, beta, beta_lo, beta_hi)) {
      break;
    }
  }

  if (out_beta) *out_beta = beta;
  const double inv_best_temp = beta;
  double unsmoothed_loss = 0.0;

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:unsmoothed_loss) schedule(static) if (n_threads > 1 && total_nc >= 32768u)
#endif
  for (int idx = 0; idx < n_valid; ++idx) {
    const float* __restrict__ z_row = &Z[static_cast<size_t>(idx) * c];
    const int k = k_valid[idx];

    double sum_exp = 0.0;
    for (int j = 0; j < c; ++j) {
      sum_exp += std::exp(static_cast<double>(z_row[j]) * inv_best_temp);
    }
    const double log_sum_exp = std::log(sum_exp);
    const double log_p_true = std::clamp((static_cast<double>(z_row[k]) * inv_best_temp) - log_sum_exp, MIN_LOG_PROB, 0.0);
    unsmoothed_loss -= log_p_true;
  }

  return unsmoothed_loss * inv_n;
}

// Calibrated RMSE: RMSE after optimal linear post-calibration (a + b * y_pred), b > 0
inline double compute_calibrated_rmse_impl(
    const double* __restrict__ y_true_ptr,
    const double* __restrict__ y_pred_ptr,
    int n,
    double* out_a = nullptr,
    double* out_b = nullptr) {
  if (out_a) *out_a = 0.0;
  if (out_b) *out_b = 1.0;
  if (n <= 0) return 0.0;

  double sum_yt = 0.0;
  double sum_yp = 0.0;
  int n_valid_y = 0;
  int count = 0;
  int na_pred_on_valid_y = 0;

  for (int i = 0; i < n; ++i) {
    const double yt = y_true_ptr[i];
    if (!std::isfinite(yt)) continue;
    n_valid_y++;
    const double yp = y_pred_ptr[i];
    if (std::isfinite(yp)) {
      sum_yt += yt;
      sum_yp += yp;
      count++;
    } else if (!R_IsNA(yp)) {
      // NaN / +Inf / -Inf prediction on a valid target row -> infinite error
      return std::numeric_limits<double>::infinity();
    } else {
      na_pred_on_valid_y++;
    }
  }

  if (n_valid_y == 0) return (n <= 1) ? 0.0 : std::numeric_limits<double>::infinity();
  if (na_pred_on_valid_y > 0 && (count <= 2 || count * 2 <= n_valid_y)) {
    return std::numeric_limits<double>::infinity();
  }
  if (count <= 1) return 0.0;

  const double mean_yt = sum_yt / static_cast<double>(count);
  const double mean_yp = sum_yp / static_cast<double>(count);

  double var_yt = 0.0;
  double var_yp = 0.0;
  double cov = 0.0;

  for (int i = 0; i < n; ++i) {
    const double yt = y_true_ptr[i];
    const double yp = y_pred_ptr[i];
    if (std::isfinite(yt) && std::isfinite(yp)) {
      const double dyt = yt - mean_yt;
      const double dyp = yp - mean_yp;
      var_yt += dyt * dyt;
      var_yp += dyp * dyp;
      cov += dyt * dyp;
    }
  }

  const double sd_true = std::sqrt(var_yt / static_cast<double>(count));
  if (sd_true < 1e-9 || !std::isfinite(sd_true)) return 0.0;

  const double sd_pred = std::sqrt(var_yp / static_cast<double>(count));
  if (sd_pred < 1e-9 || !std::isfinite(sd_pred)) {
    double sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
      const double yt = y_true_ptr[i];
      const double yp = y_pred_ptr[i];
      if (std::isfinite(yt) && std::isfinite(yp)) {
        const double d = yt - mean_yp;
        sum_sq += d * d;
      }
    }
    return std::sqrt(sum_sq / static_cast<double>(count));
  }

  const double denom = std::sqrt(var_yt * var_yp);
  if (denom < 1e-12 || !std::isfinite(denom)) {
    double sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
      const double yt = y_true_ptr[i];
      const double yp = y_pred_ptr[i];
      if (std::isfinite(yt) && std::isfinite(yp)) {
        const double d = yt - yp;
        sum_sq += d * d;
      }
    }
    return std::sqrt(sum_sq / static_cast<double>(count));
  }

  const double r = cov / denom;
  const double b = cov / var_yp;
  if (std::isfinite(b) && b > 0.0 && std::isfinite(mean_yt - b * mean_yp)) {
    if (out_b) *out_b = b;
    if (out_a) *out_a = mean_yt - b * mean_yp;
    const double r2 = std::clamp(r * r, 0.0, 1.0);
    return sd_true * std::sqrt(1.0 - r2);
  }
  if (std::isfinite(mean_yt - mean_yp)) {
    if (out_b) *out_b = 1.0;
    if (out_a) *out_a = mean_yt - mean_yp;
    return std::sqrt(std::max(0.0, (var_yt + var_yp - 2.0 * cov) / static_cast<double>(count)));
  }
  double sum_sq = 0.0;
  for (int i = 0; i < n; ++i) {
    const double yt = y_true_ptr[i];
    const double yp = y_pred_ptr[i];
    if (std::isfinite(yt) && std::isfinite(yp)) {
      const double d = yt - yp;
      sum_sq += d * d;
    }
  }
  return std::sqrt(sum_sq / static_cast<double>(count));
}

// Calibrated MAE: MAE after optimal L1 linear calibration a + b * y_pred
inline double compute_calibrated_mae_impl(
    const double* __restrict__ y_true_ptr,
    const double* __restrict__ y_pred_ptr,
    int n,
    double* out_a = nullptr,
    double* out_b = nullptr) {
  if (out_a) *out_a = 0.0;
  if (out_b) *out_b = 1.0;
  if (n <= 0) return 0.0;

  std::vector<double> yt;
  std::vector<double> yp;
  yt.reserve(static_cast<size_t>(n));
  yp.reserve(static_cast<size_t>(n));

  int n_valid_y = 0;
  int na_pred_on_valid_y = 0;
  for (int i = 0; i < n; ++i) {
    const double t_val = y_true_ptr[i];
    if (!std::isfinite(t_val)) continue;
    n_valid_y++;
    const double p_val = y_pred_ptr[i];
    if (std::isfinite(p_val)) {
      yt.push_back(t_val);
      yp.push_back(p_val);
    } else if (!R_IsNA(p_val)) {
      return std::numeric_limits<double>::infinity();
    } else {
      na_pred_on_valid_y++;
    }
  }

  const int valid_n = static_cast<int>(yt.size());
  if (n_valid_y == 0) return (n <= 1) ? 0.0 : std::numeric_limits<double>::infinity();
  if (na_pred_on_valid_y > 0 && (valid_n <= 2 || valid_n * 2 <= n_valid_y)) {
    return std::numeric_limits<double>::infinity();
  }
  if (valid_n <= 1) return 0.0;

  double sum_yt = 0.0;
  double sum_yp = 0.0;
  for (int i = 0; i < valid_n; ++i) {
    sum_yt += yt[i];
    sum_yp += yp[i];
  }
  const double mean_yt = sum_yt / valid_n;
  const double mean_yp = sum_yp / valid_n;

  double var_yp = 0.0;
  double cov = 0.0;
  for (int i = 0; i < valid_n; ++i) {
    const double dyt = yt[i] - mean_yt;
    const double dyp = yp[i] - mean_yp;
    var_yp += dyp * dyp;
    cov += dyt * dyp;
  }

  // Constant prediction case: optimal L1 fit is constant median(y_true) (a = a_star, b = 0)
  if (var_yp < 1e-9 || !std::isfinite(var_yp)) {
    std::vector<double> tmp = yt;
    const int mid = valid_n / 2;
    std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
    double a_star = tmp[mid];
    if (valid_n % 2 == 0) {
      auto max_lower = std::max_element(tmp.begin(), tmp.begin() + mid);
      a_star = 0.5 * (*max_lower + tmp[mid]);
    }
    if (out_a) *out_a = a_star;
    if (out_b) *out_b = 0.0;
    double sum_ae = 0.0;
    for (int i = 0; i < valid_n; ++i) {
      sum_ae += std::abs(yt[i] - a_star);
    }
    return sum_ae / valid_n;
  }

  double b_ols = cov / var_yp;
  if (!std::isfinite(b_ols)) b_ols = 1.0;

  std::vector<double> res(static_cast<size_t>(valid_n));
  double last_a_star = 0.0;

  auto eval_b = [&](double b) -> double {
    for (int i = 0; i < valid_n; ++i) {
      res[i] = yt[i] - b * yp[i];
    }
    const int mid = valid_n / 2;
    std::nth_element(res.begin(), res.begin() + mid, res.end());
    double a_star = res[mid];
    if (valid_n % 2 == 0) {
      auto max_lower = std::max_element(res.begin(), res.begin() + mid);
      a_star = 0.5 * (*max_lower + res[mid]);
    }
    last_a_star = a_star;
    double sum_ae = 0.0;
    for (int i = 0; i < valid_n; ++i) {
      sum_ae += std::abs(res[i] - a_star);
    }
    return sum_ae / valid_n;
  };

  const double b_low = 0.0;
  const double b_high = std::max(0.0, b_ols) + 4.0 * std::max(1.0, std::abs(b_ols));

  const double best_b = brent_minimize(eval_b, b_low, b_high, 1e-5);
  const double min_mae = eval_b(best_b);
  const double best_a = last_a_star;

  double raw_ae = 0.0;
  for (int i = 0; i < valid_n; ++i) {
    raw_ae += std::abs(yt[i] - yp[i]);
  }
  const double raw_mae = raw_ae / valid_n;

  if (min_mae < raw_mae && std::isfinite(best_b) && best_b > 0.0 && std::isfinite(best_a)) {
    if (out_a) *out_a = best_a;
    if (out_b) *out_b = best_b;
    return min_mae;
  }

  return raw_mae;
}

} // namespace evofe

#endif // EVOFE_METRICS_CALIBRATION_H
