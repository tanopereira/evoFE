#include <Rcpp.h>
#include "metrics_calibration.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace Rcpp;

namespace {

// Decode an R binary target SEXP into {-1 (NA), 0, 1, >=2} matching encode_binary_target() in R/utils.R
// Returns true when all non-NA values are directly 0/1 (fast in-place path possible).
struct BinaryTargetView {
  enum Kind { FACTOR2, INT01, LGL01, REAL01, CUSTOM_VEC };
  Kind kind = CUSTOM_VEC;
  const int* i_ptr = nullptr;
  const double* d_ptr = nullptr;
  std::vector<int> buf;
  int n = 0;

  void init(SEXP y_sexp) {
    n = Rf_length(y_sexp);
    if (n <= 0) {
      kind = CUSTOM_VEC;
      return;
    }
    if (Rf_isFactor(y_sexp)) {
      const int* p = INTEGER_RO(y_sexp);
      SEXP lv = Rf_getAttrib(y_sexp, R_LevelsSymbol);
      const int n_lv = Rf_isNull(lv) ? 0 : Rf_length(lv);
      if (n_lv <= 2) {
        kind = FACTOR2;
        i_ptr = p;
        return;
      }
      buf.resize(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        buf[i] = (p[i] == NA_INTEGER) ? -1 : (p[i] - 1);
      }
      kind = CUSTOM_VEC;
      return;
    }
    const int stype = TYPEOF(y_sexp);
    if (stype == LGLSXP) {
      kind = LGL01;
      i_ptr = LOGICAL_RO(y_sexp);
      return;
    }
    if (stype == INTSXP) {
      const int* p = INTEGER_RO(y_sexp);
      bool all_01 = true;
      for (int i = 0; i < n; ++i) {
        const int v = p[i];
        if (v != NA_INTEGER && v != 0 && v != 1) {
          all_01 = false;
          break;
        }
      }
      if (all_01) {
        kind = INT01;
        i_ptr = p;
        return;
      }
      std::vector<int> uniq;
      uniq.reserve(4);
      for (int i = 0; i < n; ++i) {
        const int v = p[i];
        if (v == NA_INTEGER) continue;
        if (std::find(uniq.begin(), uniq.end(), v) == uniq.end()) {
          uniq.push_back(v);
        }
      }
      std::sort(uniq.begin(), uniq.end());
      buf.resize(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        const int v = p[i];
        if (v == NA_INTEGER) {
          buf[i] = -1;
        } else {
          buf[i] = static_cast<int>(std::lower_bound(uniq.begin(), uniq.end(), v) - uniq.begin());
        }
      }
      kind = CUSTOM_VEC;
      return;
    }
    if (stype == REALSXP) {
      const double* p = REAL_RO(y_sexp);
      bool all_01 = true;
      for (int i = 0; i < n; ++i) {
        const double v = p[i];
        if (!ISNAN(v) && v != 0.0 && v != 1.0) {
          all_01 = false;
          break;
        }
      }
      if (all_01) {
        kind = REAL01;
        d_ptr = p;
        return;
      }
      std::vector<double> uniq;
      uniq.reserve(4);
      for (int i = 0; i < n; ++i) {
        const double v = p[i];
        if (ISNAN(v)) continue;
        if (std::find(uniq.begin(), uniq.end(), v) == uniq.end()) {
          uniq.push_back(v);
        }
      }
      std::sort(uniq.begin(), uniq.end());
      buf.resize(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        const double v = p[i];
        if (ISNAN(v)) {
          buf[i] = -1;
        } else {
          buf[i] = static_cast<int>(std::lower_bound(uniq.begin(), uniq.end(), v) - uniq.begin());
        }
      }
      kind = CUSTOM_VEC;
      return;
    }
    Rcpp::stop("Unsupported y_true SEXP type in binary metric kernel.");
  }

  inline int get(int i) const noexcept {
    switch (kind) {
      case REAL01: {
        const double v = d_ptr[i];
        return ISNAN(v) ? -1 : ((v == 1.0) ? 1 : 0);
      }
      case INT01: {
        const int v = i_ptr[i];
        return (v == NA_INTEGER) ? -1 : v;
      }
      case FACTOR2: {
        const int v = i_ptr[i];
        return (v == NA_INTEGER) ? -1 : (v - 1);
      }
      case LGL01: {
        const int v = i_ptr[i];
        return (v == NA_LOGICAL) ? -1 : ((v != 0) ? 1 : 0);
      }
      case CUSTOM_VEC:
      default:
        return buf[i];
    }
  }
};

// Decode multiclass target SEXP to 0-based [0, nc - 1] with NA_INTEGER preserved
inline void decode_multiclass_zero_sexp(SEXP y_sexp, int nc, std::vector<int>& out) {
  const int n = Rf_length(y_sexp);
  out.resize(static_cast<size_t>(n));
  if (n <= 0) return;

  if (Rf_isFactor(y_sexp)) {
    const int* p = INTEGER_RO(y_sexp);
    for (int i = 0; i < n; ++i) {
      const int v = p[i];
      out[i] = (v == NA_INTEGER) ? NA_INTEGER : std::clamp(v - 1, 0, nc - 1);
    }
    return;
  }

  const int stype = TYPEOF(y_sexp);
  if (stype == INTSXP || stype == LGLSXP) {
    const int* p = (stype == INTSXP) ? INTEGER_RO(y_sexp) : LOGICAL_RO(y_sexp);
    bool any_fin = false;
    int min_v = std::numeric_limits<int>::max();
    int max_v = std::numeric_limits<int>::min();
    for (int i = 0; i < n; ++i) {
      const int v = p[i];
      if (v != NA_INTEGER) {
        any_fin = true;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
      }
    }
    const int shift = (any_fin && min_v >= 1 && max_v == nc) ? 1 : 0;
    for (int i = 0; i < n; ++i) {
      const int v = p[i];
      out[i] = (v == NA_INTEGER) ? NA_INTEGER : std::clamp(v - shift, 0, nc - 1);
    }
    return;
  }

  if (stype == REALSXP) {
    const double* p = REAL_RO(y_sexp);
    bool any_fin = false;
    int min_v = std::numeric_limits<int>::max();
    int max_v = std::numeric_limits<int>::min();
    for (int i = 0; i < n; ++i) {
      const double dv = p[i];
      if (std::isfinite(dv) && dv > -2147483648.0 && dv < 2147483648.0) {
        const int iv = static_cast<int>(dv);
        out[i] = iv;
        any_fin = true;
        if (iv < min_v) min_v = iv;
        if (iv > max_v) max_v = iv;
      } else {
        out[i] = NA_INTEGER;
      }
    }
    const int shift = (any_fin && min_v >= 1 && max_v == nc) ? 1 : 0;
    for (int i = 0; i < n; ++i) {
      if (out[i] != NA_INTEGER) {
        out[i] = std::clamp(out[i] - shift, 0, nc - 1);
      }
    }
    return;
  }

  Rcpp::stop("Unsupported y_true SEXP type in multiclass metric kernel.");
}

inline double eval_binary_conf_metric(const std::string& metric,
                                      double tp, double tn, double fp, double fn,
                                      int n_valid) noexcept {
  if (metric == "f1") {
    const double den = 2.0 * tp + fp + fn;
    return (den > 0.0) ? ((2.0 * tp) / den) : 0.0;
  }
  if (metric == "mcc") {
    const double den = std::sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
    return (std::isfinite(den) && den > 0.0) ? ((tp * tn - fp * fn) / den) : 0.0;
  }
  if (metric == "balanced_accuracy") {
    const double tpr = (tp + fn > 0.0) ? (tp / (tp + fn)) : 0.0;
    const double tnr = (tn + fp > 0.0) ? (tn / (tn + fp)) : 0.0;
    return 0.5 * (tpr + tnr);
  }
  if (metric == "accuracy") {
    return (n_valid > 0) ? ((tp + tn) / static_cast<double>(n_valid)) : 0.0;
  }
  if (metric == "qwk") {
    const double sum_err2 = fp + fn;
    const double sum_y = tp + fn;
    const double sum_p = tp + fp;
    return evofe::compute_qwk_concordance(sum_err2, sum_y, sum_p, sum_y, sum_p, n_valid);
  }
  return 0.0;
}

} // anonymous namespace

//' Fast C++ Temperature-Scaled Refinement for Binary Classification
//' @keywords internal
// [[Rcpp::export]]
double rcpp_compute_ts_refinement_binary(NumericVector y_true, NumericVector y_pred,
                                         double alpha = 1.0, bool is_logits = false,
                                         int threads = 1) {
  if (y_pred.size() != y_true.size()) Rcpp::stop("y_pred and y_true must have the same length.");
  int n = y_true.size();
  if (n == 0) return 0.0;
  return evofe::compute_ts_refinement_binary_impl(
      y_true.begin(), y_pred.begin(), n, alpha, is_logits, threads);
}

//' Fast C++ Temperature-Scaled Refinement for Multiclass Classification
//' @keywords internal
// [[Rcpp::export]]
double rcpp_compute_ts_refinement_multiclass(IntegerVector y_true, NumericMatrix y_pred,
                                             int num_class, double alpha = 1.0,
                                             bool is_logits = false, int threads = 1) {
  if (num_class <= 0) Rcpp::stop("num_class must be positive.");
  if (y_pred.nrow() != y_true.size() || y_pred.ncol() < num_class) Rcpp::stop("y_pred dimensions must match y_true length and num_class.");
  int n = y_true.size();
  if (n == 0) return 0.0;
  return evofe::compute_ts_refinement_multiclass_impl(
      y_true.begin(), y_pred.begin(), n, num_class, alpha, is_logits, threads);
}

//' Fast C++ Calibrated RMSE
//' @keywords internal
// [[Rcpp::export]]
double rcpp_compute_calibrated_rmse(NumericVector y_true, NumericVector y_pred) {
  if (y_pred.size() != y_true.size()) Rcpp::stop("y_pred and y_true must have the same length.");
  int n = y_true.size();
  if (n == 0) return 0.0;
  return evofe::compute_calibrated_rmse_impl(y_true.begin(), y_pred.begin(), n);
}

//' Fast C++ Calibrated MAE
//' @keywords internal
// [[Rcpp::export]]
double rcpp_compute_calibrated_mae(NumericVector y_true, NumericVector y_pred) {
  if (y_pred.size() != y_true.size()) Rcpp::stop("y_pred and y_true must have the same length.");
  int n = y_true.size();
  if (n == 0) return 0.0;
  return evofe::compute_calibrated_mae_impl(y_true.begin(), y_pred.begin(), n);
}

//' Fast C++ Post-Hoc Calibrator Parameter Fitting
//' @keywords internal
//' @noRd
// [[Rcpp::export]]
List rcpp_fit_post_calibrator(SEXP y_true, SEXP y_pred, std::string task, std::string metric,
                              int num_class = 0, double alpha = 1.0, bool is_logits = false,
                              int threads = 1) {
  if (metric == "ts_refinement" && task == "classification") {
    NumericVector yt(y_true);
    NumericVector yp(y_pred);
    int n = yt.size();
    double beta = 1.0;
    if (n > 0 && yp.size() == n) {
      evofe::compute_ts_refinement_binary_impl(yt.begin(), yp.begin(), n, alpha, is_logits, threads, &beta);
    }
    return List::create(_["type"] = "ts_binary", _["beta"] = beta);
  } else if (metric == "ts_refinement" && task == "multiclass") {
    IntegerVector yt(y_true);
    NumericMatrix yp(y_pred);
    int n = yt.size();
    double beta = 1.0;
    if (n > 0 && num_class > 0 && yp.nrow() == n && yp.ncol() >= num_class) {
      evofe::compute_ts_refinement_multiclass_impl(yt.begin(), yp.begin(), n, num_class, alpha, is_logits, threads, &beta);
    }
    return List::create(_["type"] = "ts_multiclass", _["beta"] = beta);
  } else if (metric == "cal_rmse" && task == "regression") {
    NumericVector yt(y_true);
    NumericVector yp(y_pred);
    int n = yt.size();
    double a = 0.0, b = 1.0;
    if (n > 1 && yp.size() == n) {
      evofe::compute_calibrated_rmse_impl(yt.begin(), yp.begin(), n, &a, &b);
    }
    return List::create(_["type"] = "linear", _["a"] = a, _["b"] = b);
  } else if (metric == "cal_mae" && task == "regression") {
    NumericVector yt(y_true);
    NumericVector yp(y_pred);
    int n = yt.size();
    double a = 0.0, b = 1.0;
    if (n > 1 && yp.size() == n) {
      evofe::compute_calibrated_mae_impl(yt.begin(), yp.begin(), n, &a, &b);
    }
    return List::create(_["type"] = "linear", _["a"] = a, _["b"] = b);
  }
  return R_NilValue;
}

//' Fast C++ Binary Classification Metric Kernel (Zero R Temporary Allocations)
//' @keywords internal
//' @noRd
// [[Rcpp::export]]
double rcpp_compute_binary_metric(SEXP y_true, NumericVector y_pred,
                                  std::string metric, double threshold = 0.5,
                                  int threads = 1) {
  const int n = Rf_length(y_true);
  if (y_pred.size() != n || n <= 0) return 0.0;

  BinaryTargetView yv;
  yv.init(y_true);
  const double* __restrict__ yp = y_pred.begin();
  const int n_threads = evofe::clamp_omp_threads(threads);

  if (metric == "logloss") {
    double ll_sum = 0.0;
    int n_valid = 0;
    int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:ll_sum, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 32768)
#endif
    for (int i = 0; i < n; ++i) {
      const int yt = yv.get(i);
      if (yt < 0) continue;
      const double pv = yp[i];
      if (!std::isfinite(pv)) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      const double p = std::clamp(pv, 1e-15, 1.0 - 1e-15);
      if (yt == 1) {
        ll_sum -= std::log(p);
      } else if (yt == 0) {
        ll_sum -= std::log(1.0 - p);
      } else {
        const double yd = static_cast<double>(yt);
        ll_sum -= (yd * std::log(p) + (1.0 - yd) * std::log(1.0 - p));
      }
    }
    if (has_bad || n_valid <= 0) return 0.0;
    return std::exp(-(ll_sum / static_cast<double>(n_valid)));
  }

  if (metric == "auc") {
    std::vector<uint64_t> keys;
    std::vector<uint8_t> y_bin;
    keys.reserve(static_cast<size_t>(n));
    y_bin.reserve(static_cast<size_t>(n));
    int n_pos = 0;
    int n_neg = 0;
    for (int i = 0; i < n; ++i) {
      const int yt = yv.get(i);
      if (yt < 0) continue;
      const double pv = yp[i];
      if (!std::isfinite(pv)) return 0.0;
      keys.push_back(evofe::double_to_sortable_u64(pv));
      const uint8_t is_pos = (yt == 1) ? 1u : 0u;
      y_bin.push_back(is_pos);
      if (yt == 1) n_pos++;
      else if (yt == 0) n_neg++;
    }
    const int n_valid = static_cast<int>(keys.size());
    if (n_valid <= 0) return 0.0;
    if (n_pos == 0 || n_neg == 0) return 0.5;
    evofe::sort_u64_u8_asc(keys.data(), y_bin.data(), n_valid);
    if (n_pos + n_neg == n_valid) {
      return evofe::compute_auc_from_sorted_asc(keys.data(), y_bin.data(), n_valid, n_pos);
    }
    // General fallback if >2 distinct levels appeared in non-0/1 vector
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
        pos_rank_sum += 0.5 * static_cast<double>((i + 1) + j) * static_cast<double>(pos_in_grp);
      }
      i = j;
    }
    const double u = pos_rank_sum - 0.5 * static_cast<double>(n_pos) * static_cast<double>(n_pos + 1);
    return u / (static_cast<double>(n_pos) * static_cast<double>(n_neg));
  }

  if (metric == "aucpr") {
    std::vector<uint64_t> keys;
    std::vector<uint8_t> y_bin;
    keys.reserve(static_cast<size_t>(n));
    y_bin.reserve(static_cast<size_t>(n));
    int n_pos = 0;
    for (int i = 0; i < n; ++i) {
      const int yt = yv.get(i);
      if (yt < 0) continue;
      const double pv = yp[i];
      if (!std::isfinite(pv)) return 0.0;
      keys.push_back(evofe::double_to_sortable_u64(pv));
      const uint8_t is_pos = (yt == 1) ? 1u : 0u;
      y_bin.push_back(is_pos);
      n_pos += static_cast<int>(is_pos);
    }
    const int n_valid = static_cast<int>(keys.size());
    if (n_valid <= 0) return 0.0;
    if (n_pos == 0) return 0.0;
    if (n_pos == n_valid) return 1.0;
    evofe::sort_u64_u8_asc(keys.data(), y_bin.data(), n_valid);
    return evofe::compute_aucpr_from_sorted_asc(keys.data(), y_bin.data(), n_valid, n_pos);
  }

  // Confusion-matrix binary metrics: f1, mcc, balanced_accuracy, accuracy, qwk
  long long tp_i = 0, tn_i = 0, fp_i = 0, fn_i = 0;
  int n_valid = 0;
  int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:tp_i, tn_i, fp_i, fn_i, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
  for (int i = 0; i < n; ++i) {
    const int yt = yv.get(i);
    if (yt < 0) continue;
    const double pv = yp[i];
    if (!std::isfinite(pv)) {
      has_bad = 1;
      continue;
    }
    n_valid++;
    const int pred1 = (pv >= threshold) ? 1 : 0;
    if (yt == 1) {
      if (pred1) tp_i++; else fn_i++;
    } else if (yt == 0 || metric == "accuracy" || metric == "qwk") {
      if (pred1) fp_i++; else tn_i++;
    }
  }
  if (has_bad || n_valid <= 0) return 0.0;

  return eval_binary_conf_metric(
      metric,
      static_cast<double>(tp_i),
      static_cast<double>(tn_i),
      static_cast<double>(fp_i),
      static_cast<double>(fn_i),
      n_valid);
}

//' Fast C++ Optimal Binary Decision Threshold Search
//' @keywords internal
//' @noRd
// [[Rcpp::export]]
List rcpp_optimize_threshold(SEXP y_true, NumericVector y_pred, std::string metric) {
  const int n = Rf_length(y_true);
  if (y_pred.size() != n || n <= 0) {
    return List::create(_["threshold"] = 0.5, _["best_score"] = 0.0, _["default_score"] = 0.0);
  }

  BinaryTargetView yv;
  yv.init(y_true);
  const double* __restrict__ yp = y_pred.begin();

  // Filter keep = !is.na(yt) & is.finite(yp) and compute default_score at threshold = 0.5 in one pass
  std::vector<uint64_t> keys_desc;
  std::vector<uint8_t> y_bin;
  keys_desc.reserve(static_cast<size_t>(n));
  y_bin.reserve(static_cast<size_t>(n));

  long long tp_def = 0, tn_def = 0, fp_def = 0, fn_def = 0;
  int total_pos = 0;

  for (int i = 0; i < n; ++i) {
    const int yt = yv.get(i);
    if (yt < 0) continue;
    const double pv = yp[i];
    if (!std::isfinite(pv)) continue;
    const uint8_t yb = (yt == 1) ? 1u : 0u;
    // Invert sortable key so ascending radix sort orders probabilities descending
    keys_desc.push_back(~evofe::double_to_sortable_u64(pv));
    y_bin.push_back(yb);
    total_pos += static_cast<int>(yb);
    const bool p1 = (pv >= 0.5);
    if (yb == 1u) {
      if (p1) tp_def++; else fn_def++;
    } else if (yt == 0 || metric == "accuracy" || metric == "qwk") {
      if (p1) fp_def++; else tn_def++;
    }
  }

  const int n_keep = static_cast<int>(keys_desc.size());
  const double def_score = (n_keep > 0)
      ? eval_binary_conf_metric(metric,
                                static_cast<double>(tp_def),
                                static_cast<double>(tn_def),
                                static_cast<double>(fp_def),
                                static_cast<double>(fn_def),
                                n_keep)
      : 0.0;

  const int total_neg = n_keep - total_pos;
  if (n_keep < 4 || total_pos == 0 || total_neg == 0) {
    return List::create(_["threshold"] = 0.5, _["best_score"] = def_score, _["default_score"] = def_score);
  }

  evofe::sort_u64_u8_asc(keys_desc.data(), y_bin.data(), n_keep);

  const double d_n = static_cast<double>(n_keep);
  const double d_pos = static_cast<double>(total_pos);
  const double d_neg = static_cast<double>(total_neg);
  const double p_y1 = d_pos / d_n;

  const int m_code = (metric == "f1") ? 0
                   : (metric == "mcc") ? 1
                   : (metric == "balanced_accuracy") ? 2
                   : (metric == "accuracy") ? 3 : 4;

  double cum_tp = 0.0;
  double best_score = -std::numeric_limits<double>::infinity();
  int best_idx = -1;

  for (int i = 0; i < n_keep; ++i) {
    cum_tp += static_cast<double>(y_bin[i]);
    const bool is_distinct = (i + 1 == n_keep) || (keys_desc[i] != keys_desc[i + 1]);
    if (!is_distinct) continue;

    const double p_i = evofe::sortable_u64_to_double(~keys_desc[i]);
    if (p_i < 0.02 || p_i > 0.98) continue;

    const double k_pred = static_cast<double>(i + 1);
    const double fp = k_pred - cum_tp;
    const double fn = d_pos - cum_tp;
    const double tn = d_neg - fp;

    double sc = 0.0;
    if (m_code == 0) {
      const double den = 2.0 * cum_tp + fp + fn;
      sc = (den > 0.0) ? ((2.0 * cum_tp) / den) : 0.0;
    } else if (m_code == 1) {
      const double den = std::sqrt((cum_tp + fp) * (cum_tp + fn) * (tn + fp) * (tn + fn));
      sc = (den > 0.0) ? ((cum_tp * tn - fp * fn) / den) : 0.0;
    } else if (m_code == 2) {
      sc = 0.5 * (cum_tp / d_pos + tn / d_neg);
    } else if (m_code == 3) {
      sc = (cum_tp + tn) / d_n;
    } else {
      const double p_obs_err = (fp + fn) / d_n;
      const double p_p1 = k_pred / d_n;
      const double p_exp_err = p_y1 * (1.0 - p_p1) + (1.0 - p_y1) * p_p1;
      sc = (p_exp_err > 1e-15) ? (1.0 - p_obs_err / p_exp_err) : 0.0;
    }

    if (sc > best_score) {
      best_score = sc;
      best_idx = i;
    }
  }

  if (best_idx < 0 || !std::isfinite(best_score) || best_score <= def_score + 1e-12) {
    return List::create(_["threshold"] = 0.5, _["best_score"] = def_score, _["default_score"] = def_score);
  }

  const double p_best = evofe::sortable_u64_to_double(~keys_desc[best_idx]);
  double tau_star = p_best;
  if (best_idx + 1 < n_keep) {
    const double p_next = evofe::sortable_u64_to_double(~keys_desc[best_idx + 1]);
    tau_star = 0.5 * (p_best + p_next);
  }
  tau_star = std::clamp(tau_star, 0.02, 0.98);

  return List::create(_["threshold"] = tau_star, _["best_score"] = best_score, _["default_score"] = def_score);
}

//' Fast C++ Multiclass Classification Metric Kernel (Zero R Temporary Allocations)
//' @keywords internal
//' @noRd
// [[Rcpp::export]]
double rcpp_compute_multiclass_metric(SEXP y_true, NumericMatrix y_pred,
                                      int num_class, std::string metric,
                                      int threads = 1) {
  const int n = Rf_length(y_true);
  if (num_class <= 0 || n <= 0 || y_pred.nrow() != n || y_pred.ncol() < num_class) {
    return 0.0;
  }

  std::vector<int> yt_0;
  decode_multiclass_zero_sexp(y_true, num_class, yt_0);
  const double* __restrict__ p_mat = y_pred.begin();
  const size_t stride = static_cast<size_t>(n);
  const int n_threads = evofe::clamp_omp_threads(threads);

  if (metric == "auc") {
    return evofe::compute_multiclass_auc_ovr_impl(
        yt_0.data(), p_mat, stride, n, num_class, true, n_threads);
  }

  if (metric == "logloss") {
    double ll_sum = 0.0;
    int n_valid = 0;
    int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:ll_sum, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 32768)
#endif
    for (int i = 0; i < n; ++i) {
      const int k = yt_0[i];
      if (k == NA_INTEGER) continue;
      bool row_ok = true;
      for (int c = 0; c < num_class; ++c) {
        if (!std::isfinite(p_mat[static_cast<size_t>(c) * stride + i])) {
          row_ok = false;
          break;
        }
      }
      if (!row_ok) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      const double prob = std::clamp(p_mat[static_cast<size_t>(k) * stride + i], 1e-15, 1.0 - 1e-15);
      ll_sum -= std::log(prob);
    }
    if (has_bad || n_valid <= 0) return 0.0;
    return std::exp(-(ll_sum / static_cast<double>(n_valid)));
  }

  if (metric == "accuracy") {
    long long correct = 0;
    int n_valid = 0;
    int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:correct, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 32768)
#endif
    for (int i = 0; i < n; ++i) {
      const int k = yt_0[i];
      if (k == NA_INTEGER) continue;
      double max_p = p_mat[i];
      if (!std::isfinite(max_p)) {
        has_bad = 1;
        continue;
      }
      int best_c = 0;
      bool row_ok = true;
      for (int c = 1; c < num_class; ++c) {
        const double pc = p_mat[static_cast<size_t>(c) * stride + i];
        if (!std::isfinite(pc)) {
          row_ok = false;
          break;
        }
        if (pc > max_p) {
          max_p = pc;
          best_c = c;
        }
      }
      if (!row_ok) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      if (best_c == k) correct++;
    }
    if (has_bad || n_valid <= 0) return 0.0;
    return static_cast<double>(correct) / static_cast<double>(n_valid);
  }

  if (metric == "macro_f1") {
    std::vector<long long> tp(static_cast<size_t>(num_class), 0);
    std::vector<long long> fp(static_cast<size_t>(num_class), 0);
    std::vector<long long> fn(static_cast<size_t>(num_class), 0);
    int n_valid = 0;
    int has_bad = 0;

#if defined(_OPENMP)
    if (n_threads > 1 && n >= 32768) {
#pragma omp parallel num_threads(n_threads) reduction(+:n_valid) reduction(|:has_bad)
      {
        std::vector<long long> l_tp(static_cast<size_t>(num_class), 0);
        std::vector<long long> l_fp(static_cast<size_t>(num_class), 0);
        std::vector<long long> l_fn(static_cast<size_t>(num_class), 0);
#pragma omp for schedule(static) nowait
        for (int i = 0; i < n; ++i) {
          const int k = yt_0[i];
          if (k == NA_INTEGER) continue;
          double max_p = p_mat[i];
          if (!std::isfinite(max_p)) {
            has_bad = 1;
            continue;
          }
          int best_c = 0;
          bool row_ok = true;
          for (int c = 1; c < num_class; ++c) {
            const double pc = p_mat[static_cast<size_t>(c) * stride + i];
            if (!std::isfinite(pc)) {
              row_ok = false;
              break;
            }
            if (pc > max_p) {
              max_p = pc;
              best_c = c;
            }
          }
          if (!row_ok) {
            has_bad = 1;
            continue;
          }
          n_valid++;
          if (best_c == k) {
            l_tp[k]++;
          } else {
            l_fp[best_c]++;
            l_fn[k]++;
          }
        }
#pragma omp critical
        {
          for (int c = 0; c < num_class; ++c) {
            tp[c] += l_tp[c];
            fp[c] += l_fp[c];
            fn[c] += l_fn[c];
          }
        }
      }
    } else
#endif
    {
      for (int i = 0; i < n; ++i) {
        const int k = yt_0[i];
        if (k == NA_INTEGER) continue;
        double max_p = p_mat[i];
        if (!std::isfinite(max_p)) return 0.0;
        int best_c = 0;
        for (int c = 1; c < num_class; ++c) {
          const double pc = p_mat[static_cast<size_t>(c) * stride + i];
          if (!std::isfinite(pc)) return 0.0;
          if (pc > max_p) {
            max_p = pc;
            best_c = c;
          }
        }
        n_valid++;
        if (best_c == k) {
          tp[k]++;
        } else {
          fp[best_c]++;
          fn[k]++;
        }
      }
    }

    if (has_bad || n_valid <= 0) return 0.0;
    double f1_sum = 0.0;
    int active = 0;
    for (int c = 0; c < num_class; ++c) {
      const double den = static_cast<double>(2 * tp[c] + fp[c] + fn[c]);
      if (den > 0.0) {
        f1_sum += (2.0 * static_cast<double>(tp[c])) / den;
        active++;
      }
    }
    return (active > 0) ? (f1_sum / static_cast<double>(active)) : 1.0;
  }

  if (metric == "qwk") {
    double sum_err2 = 0.0, sum_y = 0.0, sum_p = 0.0, sum_y2 = 0.0, sum_p2 = 0.0;
    int n_valid = 0;
    int has_bad = 0;
    const double max_c = static_cast<double>(num_class - 1);
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:sum_err2, sum_y, sum_p, sum_y2, sum_p2, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 32768)
#endif
    for (int i = 0; i < n; ++i) {
      const int k = yt_0[i];
      if (k == NA_INTEGER) continue;
      double row_sum = 0.0;
      double exp_cls = 0.0;
      bool row_ok = true;
      for (int c = 0; c < num_class; ++c) {
        const double pc = p_mat[static_cast<size_t>(c) * stride + i];
        if (!std::isfinite(pc)) {
          row_ok = false;
          break;
        }
        row_sum += pc;
        exp_cls += static_cast<double>(c) * pc;
      }
      if (!row_ok) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      const double exp_norm = (row_sum > 1e-12) ? (exp_cls / row_sum) : exp_cls;
      const double pi = std::clamp(std::nearbyint(exp_norm), 0.0, max_c);
      const double yi = static_cast<double>(k);
      const double d = yi - pi;
      sum_err2 += d * d;
      sum_y += yi;
      sum_p += pi;
      sum_y2 += yi * yi;
      sum_p2 += pi * pi;
    }
    if (has_bad || n_valid <= 0) return 0.0;
    return evofe::compute_qwk_concordance(sum_err2, sum_y, sum_p, sum_y2, sum_p2, n_valid);
  }

  return 0.0;
}

//' Fast C++ Regression Metric Kernel (Zero R Temporary Allocations)
//' @keywords internal
//' @noRd
// [[Rcpp::export]]
double rcpp_compute_regression_metric(NumericVector y_true, NumericVector y_pred,
                                      std::string metric, int threads = 1) {
  const int n = y_true.size();
  const bool is_gain = (metric == "r2" || metric == "qwk");
  if (y_pred.size() != n) {
    return is_gain ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
  }
  if (n <= 0) {
    return is_gain ? 0.0 : std::numeric_limits<double>::infinity();
  }

  const double* __restrict__ yt = y_true.begin();
  const double* __restrict__ yp = y_pred.begin();
  const int n_threads = evofe::clamp_omp_threads(threads);

  if (metric == "rmse") {
    double sum_sq = 0.0;
    int n_valid = 0;
    int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:sum_sq, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
    for (int i = 0; i < n; ++i) {
      const double t = yt[i];
      if (!std::isfinite(t)) continue;
      const double p = yp[i];
      if (!std::isfinite(p)) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      const double d = t - p;
      sum_sq += d * d;
    }
    if (has_bad || n_valid <= 0) return std::numeric_limits<double>::infinity();
    return std::sqrt(sum_sq / static_cast<double>(n_valid));
  }

  if (metric == "mae") {
    double sum_ae = 0.0;
    int n_valid = 0;
    int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:sum_ae, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
    for (int i = 0; i < n; ++i) {
      const double t = yt[i];
      if (!std::isfinite(t)) continue;
      const double p = yp[i];
      if (!std::isfinite(p)) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      sum_ae += std::abs(t - p);
    }
    if (has_bad || n_valid <= 0) return std::numeric_limits<double>::infinity();
    return sum_ae / static_cast<double>(n_valid);
  }

  if (metric == "rmsle") {
    double sum_sle = 0.0;
    int n_valid = 0;
    int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:sum_sle, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 32768)
#endif
    for (int i = 0; i < n; ++i) {
      const double t = yt[i];
      if (!std::isfinite(t)) continue;
      const double p = yp[i];
      if (!std::isfinite(p)) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      const double d = std::log1p(std::max(0.0, t)) - std::log1p(std::max(0.0, p));
      sum_sle += d * d;
    }
    if (has_bad || n_valid <= 0) return std::numeric_limits<double>::infinity();
    return std::sqrt(sum_sle / static_cast<double>(n_valid));
  }

  if (metric == "r2") {
    double sum_y = 0.0;
    int n_valid = 0;
    int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:sum_y, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
    for (int i = 0; i < n; ++i) {
      const double t = yt[i];
      if (!std::isfinite(t)) continue;
      if (!std::isfinite(yp[i])) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      sum_y += t;
    }
    if (has_bad) return -std::numeric_limits<double>::infinity();
    if (n_valid < 2) return 0.0;
    const double mean_y = sum_y / static_cast<double>(n_valid);

    double ss_res = 0.0;
    double ss_tot = 0.0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:ss_res, ss_tot) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
    for (int i = 0; i < n; ++i) {
      const double t = yt[i];
      if (!std::isfinite(t)) continue;
      const double dr = t - yp[i];
      const double dy = t - mean_y;
      ss_res += dr * dr;
      ss_tot += dy * dy;
    }
    if (!std::isfinite(ss_tot) || ss_tot <= 1e-15) {
      return (std::isfinite(ss_res) && ss_res <= 1e-15) ? 1.0 : 0.0;
    }
    return 1.0 - ss_res / ss_tot;
  }

  if (metric == "mape") {
    double sum_ape = 0.0;
    int n_valid = 0;
    int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:sum_ape, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
    for (int i = 0; i < n; ++i) {
      const double t = yt[i];
      if (!std::isfinite(t)) continue;
      const double p = yp[i];
      if (!std::isfinite(p)) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      sum_ape += std::abs(t - p) / std::max(std::abs(t), 1e-8);
    }
    if (has_bad || n_valid <= 0) return std::numeric_limits<double>::infinity();
    return sum_ape / static_cast<double>(n_valid);
  }

  if (metric == "smape") {
    double sum_smape = 0.0;
    int n_valid = 0;
    int has_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:sum_smape, n_valid) reduction(|:has_bad) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
    for (int i = 0; i < n; ++i) {
      const double t = yt[i];
      if (!std::isfinite(t)) continue;
      const double p = yp[i];
      if (!std::isfinite(p)) {
        has_bad = 1;
        continue;
      }
      n_valid++;
      const double den = std::abs(t) + std::abs(p);
      if (den > 1e-12) {
        sum_smape += (2.0 * std::abs(t - p)) / den;
      }
    }
    if (has_bad || n_valid <= 0) return std::numeric_limits<double>::infinity();
    return sum_smape / static_cast<double>(n_valid);
  }

  if (metric == "qwk") {
    double min_y = std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    int n_valid = 0;
    for (int i = 0; i < n; ++i) {
      const double t = yt[i];
      if (!std::isfinite(t)) continue;
      if (!std::isfinite(yp[i])) return -std::numeric_limits<double>::infinity();
      n_valid++;
      const double yr = std::nearbyint(t);
      if (yr < min_y) min_y = yr;
      if (yr > max_y) max_y = yr;
    }
    if (n_valid <= 0) return 0.0;

    double sum_err2 = 0.0, sum_y = 0.0, sum_p = 0.0, sum_y2 = 0.0, sum_p2 = 0.0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:sum_err2, sum_y, sum_p, sum_y2, sum_p2) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
    for (int i = 0; i < n; ++i) {
      const double t = yt[i];
      if (!std::isfinite(t)) continue;
      const double yi = std::nearbyint(t);
      const double pi = std::clamp(std::nearbyint(yp[i]), min_y, max_y);
      const double d = yi - pi;
      sum_err2 += d * d;
      sum_y += yi;
      sum_p += pi;
      sum_y2 += yi * yi;
      sum_p2 += pi * pi;
    }
    return evofe::compute_qwk_concordance(sum_err2, sum_y, sum_p, sum_y2, sum_p2, n_valid);
  }

  return std::numeric_limits<double>::infinity();
}

//' Fast C++ Post-Hoc Calibrator Application
//' @keywords internal
//' @noRd
// [[Rcpp::export]]
SEXP rcpp_apply_post_calibrator(SEXP preds, List calibrator, int threads = 1) {
  if (Rf_isNull(preds) || !calibrator.containsElementNamed("type")) {
    return preds;
  }
  const std::string ctype = as<std::string>(calibrator["type"]);
  const int n_threads = evofe::clamp_omp_threads(threads);

  if (ctype == "ts_multiclass") {
    if (!Rf_isMatrix(preds) || !calibrator.containsElementNamed("beta")) return preds;
    const double beta = as<double>(calibrator["beta"]);
    if (!std::isfinite(beta) || beta <= 0.0) return preds;

    NumericMatrix p_in(preds);
    const int nr = p_in.nrow();
    const int nc = p_in.ncol();
    NumericMatrix out(no_init(nr, nc));
    out.attr("dimnames") = p_in.attr("dimnames");
    if (nr <= 0 || nc <= 0) return out;

    const double* __restrict__ src = p_in.begin();
    double* __restrict__ dst = out.begin();
    const size_t stride = static_cast<size_t>(nr);
    const size_t total = stride * static_cast<size_t>(nc);

#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) if (n_threads > 1 && total >= 16384u)
#endif
    {
      double z_stack[64];
      std::vector<double> z_vec;
      double* __restrict__ z_row = z_stack;
      if (nc > 64) {
        z_vec.resize(static_cast<size_t>(nc));
        z_row = z_vec.data();
      }

#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int i = 0; i < nr; ++i) {
        double row_max = -35.0;
        for (int c = 0; c < nc; ++c) {
          const double raw = src[static_cast<size_t>(c) * stride + i];
          double z = 0.0;
          if (std::isfinite(raw)) {
            const double p = std::clamp(raw, 1e-15, 1.0 - 1e-15);
            z = std::clamp(std::log(p), -35.0, 35.0);
          }
          z_row[c] = z;
          if (c == 0 || z > row_max) row_max = z;
        }
        double sum_exp = 0.0;
        for (int c = 0; c < nc; ++c) {
          const double e = std::exp(beta * (z_row[c] - row_max));
          z_row[c] = e;
          sum_exp += e;
        }
        const double inv_sum = (sum_exp > 0.0 && std::isfinite(sum_exp))
                                   ? (1.0 / sum_exp)
                                   : (1.0 / static_cast<double>(nc));
        for (int c = 0; c < nc; ++c) {
          dst[static_cast<size_t>(c) * stride + i] = z_row[c] * inv_sum;
        }
      }
    }
    return out;
  }

  if (ctype == "ts_binary") {
    if (!calibrator.containsElementNamed("beta")) return preds;
    const double beta = as<double>(calibrator["beta"]);
    if (!std::isfinite(beta) || beta <= 0.0) return preds;

    NumericVector p_in(preds);
    const int n = p_in.size();
    NumericVector out(no_init(n));
    const double* __restrict__ src = p_in.begin();
    double* __restrict__ dst = out.begin();

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && n >= 32768)
#endif
    for (int i = 0; i < n; ++i) {
      const double raw = src[i];
      double z = 0.0;
      if (!ISNAN(raw)) {
        const double p = std::clamp(raw, 1e-15, 1.0 - 1e-15);
        z = std::clamp(std::log(p / (1.0 - p)), -35.0, 35.0);
        if (!std::isfinite(z)) z = 0.0;
      }
      const double cal_p = 1.0 / (1.0 + std::exp(-beta * z));
      dst[i] = std::clamp(cal_p, 1e-15, 1.0 - 1e-15);
    }
    return out;
  }

  if (ctype == "threshold_shift") {
    if (!calibrator.containsElementNamed("threshold")) return preds;
    const double tau = as<double>(calibrator["threshold"]);
    if (!std::isfinite(tau) || tau <= 0.0 || tau >= 1.0 || std::abs(tau - 0.5) < 1e-6) {
      return preds;
    }

    NumericVector p_in(preds);
    const int n = p_in.size();
    NumericVector out(no_init(n));
    const double* __restrict__ src = p_in.begin();
    double* __restrict__ dst = out.begin();
    const double inv_tau = 1.0 / tau;
    const double inv_1m_tau = 1.0 / (1.0 - tau);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
    for (int i = 0; i < n; ++i) {
      const double raw = src[i];
      if (ISNAN(raw)) {
        dst[i] = raw;
      } else {
        const double p = std::clamp(raw, 1e-15, 1.0 - 1e-15);
        const double odds_p = p * inv_tau;
        const double odds_neg = (1.0 - p) * inv_1m_tau;
        dst[i] = std::clamp(odds_p / (odds_p + odds_neg), 1e-15, 1.0 - 1e-15);
      }
    }
    return out;
  }

  if (ctype == "linear") {
    if (!calibrator.containsElementNamed("a") || !calibrator.containsElementNamed("b")) return preds;
    const double a = as<double>(calibrator["a"]);
    const double b = as<double>(calibrator["b"]);
    if (!std::isfinite(a) || !std::isfinite(b)) return preds;

    NumericVector p_in(preds);
    const int n = p_in.size();
    NumericVector out(no_init(n));
    const double* __restrict__ src = p_in.begin();
    double* __restrict__ dst = out.begin();

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && n >= 65536)
#endif
    for (int i = 0; i < n; ++i) {
      dst[i] = a + b * src[i];
    }
    return out;
  }

  return preds;
}
