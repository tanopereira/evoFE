#ifndef EVOFE_TRANSFORMERS_FUSED_H
#define EVOFE_TRANSFORMERS_FUSED_H

#include <cmath>
#include <vector>
#include <limits>
#include <algorithm>
#include "utils.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace evofe {

// Two-pass division-free mean and sum-of-squared-deviations helper
inline void compute_mean_and_m2(const double* y, int m, double& out_mean, double& out_m2) noexcept {
  if (m <= 0) {
    out_mean = 0.0;
    out_m2 = 0.0;
    return;
  }
  double sum = 0.0;
  for (int i = 0; i < m; ++i) {
    sum += y[i];
  }
  double mean = sum / static_cast<double>(m);
  double m2 = 0.0;
  for (int i = 0; i < m; ++i) {
    double d = y[i] - mean;
    m2 += d * d;
  }
  out_mean = mean;
  out_m2 = m2;
}

// Row-wise minimum across k columns of length n
inline void fused_row_min_impl(
    const std::vector<const double*>& ptrs,
    int k,
    int n,
    double* out_ptr,
    int threads = 1) {

  int n_threads = clamp_omp_threads(threads);
  const double* const* col_ptrs = ptrs.data();

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && static_cast<size_t>(n) * static_cast<size_t>(k) >= 32768u)
#endif
  for (int i = 0; i < n; ++i) {
    double m = std::numeric_limits<double>::infinity();
    bool any_valid = false;
    for (int j = 0; j < k; ++j) {
      double val = col_ptrs[j][i];
      if (std::isfinite(val)) {
        if (val < m) m = val;
        any_valid = true;
      }
    }
    out_ptr[i] = any_valid ? m : std::numeric_limits<double>::quiet_NaN();
  }
}

// Row-wise maximum across k columns of length n
inline void fused_row_max_impl(
    const std::vector<const double*>& ptrs,
    int k,
    int n,
    double* out_ptr,
    int threads = 1) {

  int n_threads = clamp_omp_threads(threads);
  const double* const* col_ptrs = ptrs.data();

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && static_cast<size_t>(n) * static_cast<size_t>(k) >= 32768u)
#endif
  for (int i = 0; i < n; ++i) {
    double m = -std::numeric_limits<double>::infinity();
    bool any_valid = false;
    for (int j = 0; j < k; ++j) {
      double val = col_ptrs[j][i];
      if (std::isfinite(val)) {
        if (val > m) m = val;
        any_valid = true;
      }
    }
    out_ptr[i] = any_valid ? m : std::numeric_limits<double>::quiet_NaN();
  }
}

// Row-wise sample standard deviation across k columns of length n (non-finite -> 0.0, matching row_sd)
inline void fused_row_sd_impl(
    const std::vector<const double*>& ptrs,
    int k,
    int n,
    double* out_ptr,
    int threads = 1) {

  if (n <= 0) return;
  if (k < 2) {
    std::fill(out_ptr, out_ptr + n, 0.0);
    return;
  }

  int n_threads = clamp_omp_threads(threads);
  const double* const* col_ptrs = ptrs.data();
  const double inv_k = 1.0 / static_cast<double>(k);
  const double inv_km1 = 1.0 / static_cast<double>(k - 1);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && static_cast<size_t>(n) * static_cast<size_t>(k) >= 32768u)
#endif
  for (int i = 0; i < n; ++i) {
    double r0 = col_ptrs[0][i];
    double ref = std::isfinite(r0) ? r0 : 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    for (int j = 1; j < k; ++j) {
      double v = col_ptrs[j][i];
      double cv = std::isfinite(v) ? v : 0.0;
      double d = cv - ref;
      s1 += d;
      s2 += d * d;
    }
    double var = (s2 - (s1 * s1) * inv_k) * inv_km1;
    double sd = (var > 0.0 && std::isfinite(var)) ? std::sqrt(var) : 0.0;
    out_ptr[i] = std::isfinite(sd) ? sd : 0.0;
  }
}

// Row-wise exact/near-zero count across k columns of length n
inline void fused_row_zero_count_impl(
    const std::vector<const double*>& ptrs,
    int k,
    int n,
    double* out_ptr,
    int threads = 1) {

  if (n <= 0) return;
  int n_threads = clamp_omp_threads(threads);
  const double* const* col_ptrs = ptrs.data();

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && static_cast<size_t>(n) * static_cast<size_t>(k) >= 32768u)
#endif
  for (int i = 0; i < n; ++i) {
    int cnt = 0;
    for (int j = 0; j < k; ++j) {
      double val = col_ptrs[j][i];
      if (std::isfinite(val) && std::fabs(val) <= 1e-12) {
        ++cnt;
      }
    }
    out_ptr[i] = static_cast<double>(cnt);
  }
}

// Row-wise sample skewness across k >= 3 columns of length n (clamped to [-10, 10])
inline void fused_row_skew_impl(
    const std::vector<const double*>& ptrs,
    int k,
    int n,
    double* out_ptr,
    int threads = 1) {

  if (n <= 0) return;
  if (k < 3) {
    std::fill(out_ptr, out_ptr + n, 0.0);
    return;
  }

  int n_threads = clamp_omp_threads(threads);
  const double* const* col_ptrs = ptrs.data();

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && static_cast<size_t>(n) * static_cast<size_t>(k) >= 32768u)
#endif
  for (int i = 0; i < n; ++i) {
    double sum = 0.0;
    int m = 0;
    for (int j = 0; j < k; ++j) {
      double v = col_ptrs[j][i];
      if (std::isfinite(v)) {
        sum += v;
        ++m;
      }
    }
    if (m < 3) {
      out_ptr[i] = 0.0;
      continue;
    }
    const double inv_m = 1.0 / static_cast<double>(m);
    const double mu = sum * inv_m;
    double m2 = 0.0;
    double m3 = 0.0;
    for (int j = 0; j < k; ++j) {
      double v = col_ptrs[j][i];
      if (std::isfinite(v)) {
        double d = v - mu;
        double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
      }
    }
    m2 *= inv_m;
    m3 *= inv_m;
    if (m2 > 1e-12 && std::isfinite(m2) && std::isfinite(m3)) {
      double sk = m3 / (m2 * std::sqrt(m2));
      out_ptr[i] = std::isfinite(sk) ? std::clamp(sk, -10.0, 10.0) : 0.0;
    } else {
      out_ptr[i] = 0.0;
    }
  }
}

// Geometric mean across k columns of length n: exp( (1/k) * sum(log(max(val, eps))) )
inline void fused_geometric_mean_impl(
    const std::vector<const double*>& ptrs,
    int k,
    int n,
    double eps,
    double* out_ptr,
    int threads = 1) {

  int n_threads = clamp_omp_threads(threads);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && static_cast<size_t>(n) * static_cast<size_t>(k) >= 32768u)
#endif
  for (int i = 0; i < n; ++i) {
    double sum_log = 0.0;
    int count = 0;
    for (int j = 0; j < k; ++j) {
      double val = ptrs[j][i];
      if (std::isfinite(val)) {
        double pos_val = std::clamp(val, eps, 1e15);
        sum_log += std::log(pos_val);
        count++;
      }
    }
    out_ptr[i] = (count > 0) ? std::exp(sum_log / count) : std::numeric_limits<double>::quiet_NaN();
  }
}

// Harmonic mean across k columns of length n: k / sum(1 / max(val, eps))
inline void fused_harmonic_mean_impl(
    const std::vector<const double*>& ptrs,
    int k,
    int n,
    double eps,
    double* out_ptr,
    int threads = 1) {

  int n_threads = clamp_omp_threads(threads);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && static_cast<size_t>(n) * static_cast<size_t>(k) >= 32768u)
#endif
  for (int i = 0; i < n; ++i) {
    double sum_recip = 0.0;
    int count = 0;
    for (int j = 0; j < k; ++j) {
      double val = ptrs[j][i];
      if (std::isfinite(val)) {
        double pos_val = std::clamp(val, eps, 1e15);
        sum_recip += 1.0 / pos_val;
        count++;
      }
    }
    out_ptr[i] = (count > 0 && sum_recip > 0.0) ? (static_cast<double>(count) / sum_recip) : std::numeric_limits<double>::quiet_NaN();
  }
}

// Single-pass Pythagorean imbalance across k columns of length n: AM - HM
inline void fused_pythagorean_imbalance_impl(
    const std::vector<const double*>& ptrs,
    int k,
    int n,
    double eps,
    double* out_ptr,
    int threads = 1) {

  int n_threads = clamp_omp_threads(threads);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && static_cast<size_t>(n) * static_cast<size_t>(k) >= 32768u)
#endif
  for (int i = 0; i < n; ++i) {
    double sum_arith = 0.0;
    double sum_recip = 0.0;
    int count = 0;
    for (int j = 0; j < k; ++j) {
      double val = ptrs[j][i];
      if (std::isfinite(val)) {
        double pos_val = std::clamp(val, eps, 1e15);
        sum_arith += pos_val;
        sum_recip += 1.0 / pos_val;
        count++;
      }
    }
    if (count > 0 && sum_recip > 0.0) {
      double am = sum_arith / count;
      double hm = static_cast<double>(count) / sum_recip;
      out_ptr[i] = am - hm;
    } else {
      out_ptr[i] = std::numeric_limits<double>::quiet_NaN();
    }
  }
}

// Relative rating: primary (ptrs[0]) minus mean of other columns (ptrs[1..k-1])
inline void fused_relative_rating_impl(
    const std::vector<const double*>& ptrs,
    int k,
    int n,
    double* out_ptr,
    int threads = 1) {

  int n_threads = clamp_omp_threads(threads);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && static_cast<size_t>(n) * static_cast<size_t>(k) >= 32768u)
#endif
  for (int i = 0; i < n; ++i) {
    double primary = ptrs[0][i];
    if (!std::isfinite(primary)) {
      out_ptr[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    double sum_other = 0.0;
    int count_other = 0;
    for (int j = 1; j < k; ++j) {
      double val = ptrs[j][i];
      if (std::isfinite(val)) {
        sum_other += val;
        count_other++;
      }
    }
    out_ptr[i] = (count_other > 0) ? (primary - (sum_other / count_other)) : 0.0;
  }
}

// Evaluate Yeo-Johnson scalar transform given precomputed log(|x| + 1)
inline double eval_yj_from_log1p(
    double x,
    double log_abs_xp1,
    double lambda,
    bool pos_is_log,
    double inv_lambda,
    double two_m_lam,
    bool neg_is_log,
    double inv_two_m_lam) {
  if (x >= 0.0) {
    return pos_is_log ? log_abs_xp1 : (std::expm1(lambda * log_abs_xp1) * inv_lambda);
  } else {
    return neg_is_log ? (-log_abs_xp1) : (-std::expm1(two_m_lam * log_abs_xp1) * inv_two_m_lam);
  }
}

// Fit Yeo-Johnson power transformation via 1D Brent MLE with hoisted log invariants
inline void fit_yeo_johnson_impl(
    const double* x,
    int n,
    double& out_lambda,
    double& out_mean,
    double& out_sd) {
  out_lambda = 1.0;
  out_mean = 0.0;
  out_sd = 1.0;
  if (n <= 0) return;

  constexpr int kMaxFitSamples = 20000;
  const int stride = (n > kMaxFitSamples) ? (n / kMaxFitSamples) : 1;
  const int reserve_n = (stride > 1) ? (n / stride + 1) : n;

  std::vector<double> sub_x;
  std::vector<double> sub_log_xp1;
  sub_x.reserve(reserve_n);
  sub_log_xp1.reserve(reserve_n);

  double sum_signed_log = 0.0;
  double x_min = std::numeric_limits<double>::infinity();
  double x_max = -std::numeric_limits<double>::infinity();

  for (int i = 0; i < n; i += stride) {
    double val = x[i];
    if (std::isfinite(val)) {
      double cval = std::clamp(val, -1e15, 1e15);
      double lxp1 = std::log1p(std::abs(cval));
      sub_x.push_back(cval);
      sub_log_xp1.push_back(lxp1);
      sum_signed_log += (cval >= 0.0) ? lxp1 : -lxp1;
      if (cval < x_min) x_min = cval;
      if (cval > x_max) x_max = cval;
    }
  }

  const int m = static_cast<int>(sub_x.size());
  if (m < 2 || (x_max - x_min) <= 1e-12) {
    out_mean = (m > 0) ? sub_x[0] : 0.0;
    return;
  }

  const double mean_signed_log = sum_signed_log / static_cast<double>(m);
  std::vector<double> y_buf(m);

  auto eval_yj_vec = [&](double lam, double& w_mean, double& w_m2) {
    const bool pos_is_log = (std::abs(lam) <= 1e-6);
    const double inv_lam = pos_is_log ? 1.0 : (1.0 / lam);
    const double two_m_lam = 2.0 - lam;
    const bool neg_is_log = (std::abs(two_m_lam) <= 1e-6);
    const double inv_two_m_lam = neg_is_log ? 1.0 : (1.0 / two_m_lam);
    for (int i = 0; i < m; ++i) {
      y_buf[i] = eval_yj_from_log1p(
          sub_x[i], sub_log_xp1[i], lam,
          pos_is_log, inv_lam, two_m_lam, neg_is_log, inv_two_m_lam);
    }
    compute_mean_and_m2(y_buf.data(), m, w_mean, w_m2);
  };

  auto nll_fn = [&](double lam) -> double {
    double w_mean = 0.0, w_m2 = 0.0;
    eval_yj_vec(lam, w_mean, w_m2);
    double var = w_m2 / static_cast<double>(m);
    if (var <= 1e-30 || !std::isfinite(var)) return 1e30;
    return 0.5 * std::log(var) - (lam - 1.0) * mean_signed_log;
  };

  out_lambda = brent_minimize(nll_fn, -2.0, 2.0, 1e-5, 50);

  double w_mean = 0.0, w_m2 = 0.0;
  eval_yj_vec(out_lambda, w_mean, w_m2);
  out_mean = std::isfinite(w_mean) ? w_mean : 0.0;
  double sd_val = std::sqrt(w_m2 / static_cast<double>(m - 1));
  out_sd = (std::isfinite(sd_val) && sd_val > 1e-12) ? sd_val : 1.0;
}

// Single-pass fused Yeo-Johnson transform + standardization
inline void apply_yeo_johnson_impl(
    const double* x,
    int n,
    double lambda,
    double mean,
    double sd,
    double* out_ptr,
    int threads = 1) {
  int n_threads = clamp_omp_threads(threads);

  const double inv_sd = (std::isfinite(sd) && sd > 1e-12) ? (1.0 / sd) : 1.0;
  const bool pos_is_linear = (std::abs(lambda - 1.0) <= 1e-12);
  const bool pos_is_log = (std::abs(lambda) <= 1e-6);
  const double inv_lam = pos_is_log ? 1.0 : (1.0 / lambda);
  const double two_m_lam = 2.0 - lambda;
  const bool neg_is_log = (std::abs(two_m_lam) <= 1e-6);
  const double inv_two_m_lam = neg_is_log ? 1.0 : (1.0 / two_m_lam);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && n >= 32768)
#endif
  for (int i = 0; i < n; ++i) {
    double val = x[i];
    if (!std::isfinite(val)) {
      out_ptr[i] = 0.0;
      continue;
    }
    double cval = std::clamp(val, -1e15, 1e15);
    double y;
    if (pos_is_linear) {
      y = cval;
    } else {
      double lxp1 = std::log1p(std::abs(cval));
      y = eval_yj_from_log1p(
          cval, lxp1, lambda,
          pos_is_log, inv_lam, two_m_lam, neg_is_log, inv_two_m_lam);
    }
    out_ptr[i] = (y - mean) * inv_sd;
  }
}

// Fit shifted Box-Cox power transformation via 1D Brent MLE with hoisted log invariants
inline void fit_box_cox_impl(
    const double* x,
    int n,
    double& out_lambda,
    double& out_shift,
    double& out_mean,
    double& out_sd) {
  out_lambda = 1.0;
  out_shift = 0.0;
  out_mean = 0.0;
  out_sd = 1.0;
  if (n <= 0) return;

  double x_min = std::numeric_limits<double>::infinity();
  double x_max = -std::numeric_limits<double>::infinity();
  int finite_count = 0;
  for (int i = 0; i < n; ++i) {
    double val = x[i];
    if (std::isfinite(val)) {
      double cval = std::clamp(val, -1e15, 1e15);
      if (cval < x_min) x_min = cval;
      if (cval > x_max) x_max = cval;
      finite_count++;
    }
  }

  if (finite_count < 2 || (x_max - x_min) <= 1e-12) {
    out_mean = (finite_count > 0) ? x_min : 0.0;
    return;
  }

  if (x_min <= 0.0) {
    double margin = std::max(1e-4, 0.05 * (x_max - x_min));
    out_shift = -x_min + margin;
  } else {
    out_shift = 0.0;
  }

  constexpr int kMaxFitSamples = 20000;
  const int stride = (n > kMaxFitSamples) ? (n / kMaxFitSamples) : 1;
  const int reserve_n = (stride > 1) ? (n / stride + 1) : n;

  std::vector<double> sub_log_u;
  sub_log_u.reserve(reserve_n);
  double sum_log_u = 0.0;

  for (int i = 0; i < n; i += stride) {
    double val = x[i];
    if (std::isfinite(val)) {
      double cval = std::clamp(val, -1e15, 1e15);
      double u = std::clamp(cval + out_shift, 1e-6, 1e15);
      double lu = std::log(u);
      sub_log_u.push_back(lu);
      sum_log_u += lu;
    }
  }

  const int m = static_cast<int>(sub_log_u.size());
  if (m < 2) {
    out_mean = x_min + out_shift;
    return;
  }

  const double mean_log_u = sum_log_u / static_cast<double>(m);
  std::vector<double> y_buf(m);

  auto eval_bc_vec = [&](double lam, double& w_mean, double& w_m2) {
    const bool is_log = (std::abs(lam) <= 1e-6);
    const double inv_lam = is_log ? 1.0 : (1.0 / lam);
    for (int i = 0; i < m; ++i) {
      double lu = sub_log_u[i];
      y_buf[i] = is_log ? lu : (std::expm1(lam * lu) * inv_lam);
    }
    compute_mean_and_m2(y_buf.data(), m, w_mean, w_m2);
  };

  auto nll_fn = [&](double lam) -> double {
    double w_mean = 0.0, w_m2 = 0.0;
    eval_bc_vec(lam, w_mean, w_m2);
    double var = w_m2 / static_cast<double>(m);
    if (var <= 1e-30 || !std::isfinite(var)) return 1e30;
    return 0.5 * std::log(var) - (lam - 1.0) * mean_log_u;
  };

  out_lambda = brent_minimize(nll_fn, -2.0, 2.0, 1e-5, 50);

  double w_mean = 0.0, w_m2 = 0.0;
  eval_bc_vec(out_lambda, w_mean, w_m2);
  out_mean = std::isfinite(w_mean) ? w_mean : 0.0;
  double sd_val = std::sqrt(w_m2 / static_cast<double>(m - 1));
  out_sd = (std::isfinite(sd_val) && sd_val > 1e-12) ? sd_val : 1.0;
}

// Single-pass fused shifted Box-Cox transform + standardization
inline void apply_box_cox_impl(
    const double* x,
    int n,
    double lambda,
    double shift,
    double mean,
    double sd,
    double* out_ptr,
    int threads = 1) {
  int n_threads = clamp_omp_threads(threads);

  const double inv_sd = (std::isfinite(sd) && sd > 1e-12) ? (1.0 / sd) : 1.0;
  const bool is_log = (std::abs(lambda) <= 1e-6);
  const double inv_lam = is_log ? 1.0 : (1.0 / lambda);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && n >= 32768)
#endif
  for (int i = 0; i < n; ++i) {
    double val = x[i];
    if (!std::isfinite(val)) {
      out_ptr[i] = 0.0;
      continue;
    }
    double cval = std::clamp(val, -1e15, 1e15);
    double u = std::clamp(cval + shift, 1e-6, 1e15);
    double lu = std::log(u);
    double y = is_log ? lu : (std::expm1(lambda * lu) * inv_lam);
    out_ptr[i] = (y - mean) * inv_sd;
  }
}

} // namespace evofe

#endif // EVOFE_TRANSFORMERS_FUSED_H
