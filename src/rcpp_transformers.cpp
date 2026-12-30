#include <Rcpp.h>
#include <RcppEigen.h>
#include <cstring>
#include <string>
#include <vector>
#include "nn_common.h"
#include "transformers_fused.h"
#include "residual_proposer.h"

// [[Rcpp::depends(RcppEigen)]]

using namespace Rcpp;

namespace {

// Retain coerced NumericVector handles so raw double* pointers remain GC-safe for the full call.
struct ColumnView {
  int n = 0;
  int k = 0;
  std::vector<NumericVector> owners;
  std::vector<const double*> ptrs;
};

inline ColumnView extract_pointers(List cols) {
  ColumnView view;
  view.k = cols.size();
  if (view.k == 0) return view;
  view.owners.reserve(view.k);
  view.ptrs.resize(view.k);
  NumericVector col0 = cols[0];
  view.n = col0.size();
  view.owners.push_back(col0);
  view.ptrs[0] = view.owners[0].begin();
  for (int j = 1; j < view.k; ++j) {
    NumericVector c_j = cols[j];
    if (c_j.size() != view.n) {
      stop("All input columns must have identical length.");
    }
    view.owners.push_back(c_j);
    view.ptrs[j] = view.owners[j].begin();
  }
  return view;
}

} // anonymous namespace

//' Fast C++ Row-wise Minimum
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_fused_row_min(List cols, int threads = 1) {
  ColumnView view = extract_pointers(cols);
  if (view.n == 0 || view.k == 0) return NumericVector(0);
  NumericVector out(no_init(view.n));
  evofe::fused_row_min_impl(view.ptrs, view.k, view.n, out.begin(), threads);
  return out;
}

//' Fast C++ Row-wise Maximum
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_fused_row_max(List cols, int threads = 1) {
  ColumnView view = extract_pointers(cols);
  if (view.n == 0 || view.k == 0) return NumericVector(0);
  NumericVector out(no_init(view.n));
  evofe::fused_row_max_impl(view.ptrs, view.k, view.n, out.begin(), threads);
  return out;
}

//' Fast C++ Row-wise Sample Standard Deviation
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_fused_row_sd(List cols, int threads = 1) {
  ColumnView view = extract_pointers(cols);
  if (view.n == 0 || view.k == 0) return NumericVector(0);
  NumericVector out(no_init(view.n));
  evofe::fused_row_sd_impl(view.ptrs, view.k, view.n, out.begin(), threads);
  return out;
}

//' Fast C++ Row-wise Zero Count
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_fused_row_zero_count(List cols, int threads = 1) {
  ColumnView view = extract_pointers(cols);
  if (view.n == 0 || view.k == 0) return NumericVector(0);
  NumericVector out(no_init(view.n));
  evofe::fused_row_zero_count_impl(view.ptrs, view.k, view.n, out.begin(), threads);
  return out;
}

//' Fast C++ Row-wise Skewness
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_fused_row_skew(List cols, int threads = 1) {
  ColumnView view = extract_pointers(cols);
  if (view.n == 0 || view.k == 0) return NumericVector(0);
  NumericVector out(no_init(view.n));
  evofe::fused_row_skew_impl(view.ptrs, view.k, view.n, out.begin(), threads);
  return out;
}

//' Fast C++ Geometric Mean
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_fused_geometric_mean(List cols, double eps = 1e-6, int threads = 1) {
  ColumnView view = extract_pointers(cols);
  if (view.n == 0 || view.k == 0) return NumericVector(0);
  NumericVector out(no_init(view.n));
  evofe::fused_geometric_mean_impl(view.ptrs, view.k, view.n, eps, out.begin(), threads);
  return out;
}

//' Fast C++ Harmonic Mean
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_fused_harmonic_mean(List cols, double eps = 1e-6, int threads = 1) {
  ColumnView view = extract_pointers(cols);
  if (view.n == 0 || view.k == 0) return NumericVector(0);
  NumericVector out(no_init(view.n));
  evofe::fused_harmonic_mean_impl(view.ptrs, view.k, view.n, eps, out.begin(), threads);
  return out;
}

//' Fast C++ Pythagorean Imbalance (AM - HM)
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_fused_pythagorean_imbalance(List cols, double eps = 1e-6, int threads = 1) {
  ColumnView view = extract_pointers(cols);
  if (view.n == 0 || view.k == 0) return NumericVector(0);
  NumericVector out(no_init(view.n));
  evofe::fused_pythagorean_imbalance_impl(view.ptrs, view.k, view.n, eps, out.begin(), threads);
  return out;
}

//' Fast C++ Relative Rating (Primary vs Mean of Others)
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_fused_relative_rating(List cols, int threads = 1) {
  ColumnView view = extract_pointers(cols);
  if (view.n == 0 || view.k == 0) return NumericVector(0);
  NumericVector out(no_init(view.n));
  evofe::fused_relative_rating_impl(view.ptrs, view.k, view.n, out.begin(), threads);
  return out;
}

//' Fast C++ Yeo-Johnson Power Transformation Fit
//' @keywords internal
// [[Rcpp::export]]
List rcpp_fit_yeo_johnson(NumericVector x) {
  double lambda = 1.0, mean = 0.0, sd = 1.0;
  evofe::fit_yeo_johnson_impl(x.begin(), x.size(), lambda, mean, sd);
  return List::create(
    Named("lambda") = lambda,
    Named("mean") = mean,
    Named("sd") = sd
  );
}

//' Fast C++ Yeo-Johnson Power Transformation Apply
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_apply_yeo_johnson(NumericVector x, double lambda, double mean, double sd, int threads = 1) {
  int n = x.size();
  if (n == 0) return NumericVector(0);
  NumericVector out(no_init(n));
  evofe::apply_yeo_johnson_impl(x.begin(), n, lambda, mean, sd, out.begin(), threads);
  return out;
}

//' Fast C++ Shifted Box-Cox Power Transformation Fit
//' @keywords internal
// [[Rcpp::export]]
List rcpp_fit_box_cox(NumericVector x) {
  double lambda = 1.0, shift = 0.0, mean = 0.0, sd = 1.0;
  evofe::fit_box_cox_impl(x.begin(), x.size(), lambda, shift, mean, sd);
  return List::create(
    Named("lambda") = lambda,
    Named("shift") = shift,
    Named("mean") = mean,
    Named("sd") = sd
  );
}

//' Fast C++ Shifted Box-Cox Power Transformation Apply
//' @keywords internal
// [[Rcpp::export]]
NumericVector rcpp_apply_box_cox(NumericVector x, double lambda, double shift, double mean, double sd, int threads = 1) {
  int n = x.size();
  if (n == 0) return NumericVector(0);
  NumericVector out(no_init(n));
  evofe::apply_box_cox_impl(x.begin(), n, lambda, shift, mean, sd, out.begin(), threads);
  return out;
}

//' Fast C++ Single-Pass Numeric Vector Sanitizer (Zero-Copy When Already Clean)
//' @keywords internal
// [[Rcpp::export]]
SEXP rcpp_sanitize_numeric_vec(SEXP x) {
  if (TYPEOF(x) != REALSXP) return x;
  R_xlen_t n = Rf_xlength(x);
  if (n == 0) return x;
  const double MAX_FLOAT = 3.402823e38;
  const double* ptr = REAL_RO(x);

  // Fast scan to first non-finite (non-NA) or out-of-range value
  R_xlen_t first_bad = -1;
  for (R_xlen_t i = 0; i < n; ++i) {
    double v = ptr[i];
    if (!R_IsNA(v) && (!std::isfinite(v) || std::abs(v) > MAX_FLOAT)) {
      first_bad = i;
      break;
    }
  }
  if (first_bad < 0) {
    return x; // Already 100% clean: zero allocation, zero copy
  }

  SEXP out = (MAYBE_REFERENCED(x) || ALTREP(x)) ? PROTECT(Rf_duplicate(x)) : x;
  double* out_ptr = REAL(out);
  for (R_xlen_t i = first_bad; i < n; ++i) {
    double v = out_ptr[i];
    if (!std::isfinite(v) || std::abs(v) > MAX_FLOAT) {
      out_ptr[i] = NA_REAL;
    }
  }
  if (out != x) UNPROTECT(1);
  return out;
}

//' Fast C++ Single-Pass Feature Matrix Converter & Sanitizer
//' @keywords internal
// [[Rcpp::export]]
SEXP rcpp_sanitize_feature_matrix(SEXP x, int threads = 1) {
  if (Rf_isNull(x)) return R_NilValue;
  const double MAX_FLOAT = 3.402823e38;
  int n_threads = evofe::clamp_omp_threads(threads);

  // Case 1: Input is already a matrix (double, integer, or logical)
  if (Rf_isMatrix(x)) {
    int type = TYPEOF(x);
    if (type != REALSXP && type != INTSXP && type != LGLSXP) {
      return R_NilValue; // Fallback to R for character/complex matrices
    }
    SEXP dims = Rf_getAttrib(x, R_DimSymbol);
    int n = INTEGER(dims)[0];
    int p = INTEGER(dims)[1];
    size_t total = static_cast<size_t>(n) * static_cast<size_t>(p);

    size_t copy_prefix = 0;
    const double* real_ro_ptr = nullptr;
    if (type == REALSXP && !Rf_isObject(x)) {
      // Allow zero-copy on standard REALSXP and contiguous R 4.x ALTREP wrappers (e.g. colnames<-)
      const void* dp = (total == 0) ? nullptr : DATAPTR_OR_NULL(x);
      if (total == 0 || dp != nullptr) {
        const double* src = static_cast<const double*>(dp);
        real_ro_ptr = src;
        size_t first_bad = total;
        bool all_clean = false;
        if (n_threads > 1 && total >= 65536) {
          long long bad_found = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) reduction(+:bad_found) schedule(static)
#endif
          for (size_t i = 0; i < total; ++i) {
            double v = src[i];
            if (!(std::isfinite(v) && std::abs(v) <= MAX_FLOAT) && !R_IsNA(v)) {
              bad_found = 1;
            }
          }
          all_clean = (bad_found == 0);
          first_bad = 0;
        } else {
          for (size_t i = 0; i < total; ++i) {
            double v = src[i];
            if (!(std::isfinite(v) && std::abs(v) <= MAX_FLOAT) && !R_IsNA(v)) {
              first_bad = i;
              break;
            }
          }
          all_clean = (first_bad == total);
        }
        if (all_clean) {
          SEXP sym_sanitized = Rf_install("sanitized");
          if (!Rf_isNull(Rf_getAttrib(x, sym_sanitized))) {
            return x;
          }
          int n_prot = 0;
          SEXP out_clean = x;
          if (MAYBE_REFERENCED(x) || ALTREP(x)) {
            out_clean = PROTECT(R_tryWrap(x));
            n_prot++;
            if (out_clean == x) {
              out_clean = PROTECT(Rf_duplicate(x));
              n_prot++;
            }
          }
          SEXP lgl_true = PROTECT(Rf_ScalarLogical(1));
          n_prot++;
          Rf_setAttrib(out_clean, sym_sanitized, lgl_true);
          UNPROTECT(n_prot);
          return out_clean;
        }
        copy_prefix = first_bad;
      }
    }

    NumericMatrix out(no_init(n, p));
    double* dst = out.begin();

    if (type == REALSXP) {
      const double* src = (real_ro_ptr != nullptr) ? real_ro_ptr : REAL_RO(x);
      if (copy_prefix > 0) {
        std::memcpy(dst, src, copy_prefix * sizeof(double));
      }
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && (total - copy_prefix) >= 32768u)
#endif
      for (size_t i = copy_prefix; i < total; ++i) {
        double v = src[i];
        dst[i] = (std::isfinite(v) && std::abs(v) <= MAX_FLOAT) ? v : NA_REAL;
      }
    } else {
      const int* src = (type == LGLSXP) ? LOGICAL_RO(x) : INTEGER_RO(x);
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && total >= 32768u)
#endif
      for (size_t i = 0; i < total; ++i) {
        int v = src[i];
        dst[i] = (v == NA_INTEGER) ? NA_REAL : static_cast<double>(v);
      }
    }

    SEXP dn = Rf_getAttrib(x, R_DimNamesSymbol);
    if (!Rf_isNull(dn)) {
      Rf_setAttrib(out, R_DimNamesSymbol, dn);
    }
    SEXP sym_cat_schema = Rf_install("cat_schema");
    SEXP cat_schema = Rf_getAttrib(x, sym_cat_schema);
    if (!Rf_isNull(cat_schema)) {
      Rf_setAttrib(out, sym_cat_schema, cat_schema);
    }
    SEXP sym_sanitized = Rf_install("sanitized");
    SEXP lgl_true = PROTECT(Rf_ScalarLogical(1));
    Rf_setAttrib(out, sym_sanitized, lgl_true);
    UNPROTECT(1);
    return out;
  }

  // Case 2: Input is a data.frame / data.table (VECSXP)
  if (TYPEOF(x) == VECSXP) {
    int p = Rf_length(x);
    int n = 0;
    if (p > 0) {
      n = Rf_length(VECTOR_ELT(x, 0));
    } else {
      SEXP rn = Rf_getAttrib(x, R_RowNamesSymbol);
      if (!Rf_isNull(rn)) {
        n = (Rf_length(rn) == 2 && TYPEOF(rn) == INTSXP && INTEGER(rn)[0] == NA_INTEGER)
              ? std::abs(INTEGER(rn)[1])
              : Rf_length(rn);
      }
    }

    std::vector<const double*> dbl_ptrs(p, nullptr);
    std::vector<const int*> int_ptrs(p, nullptr);
    std::vector<int> cat_cols;
    std::vector<SEXP> cat_levels;
    for (int j = 0; j < p; ++j) {
      SEXP col = VECTOR_ELT(x, j);
      if (Rf_length(col) != n || (Rf_isObject(col) && !Rf_isFactor(col) && !Rf_inherits(col, "POSIXct") && !Rf_inherits(col, "Date"))) {
        // Fallback to R data.matrix if column is a custom S3/S4 object other than factor/Date/POSIXct
        return R_NilValue;
      }
      int ct = TYPEOF(col);
      if (Rf_isFactor(col)) {
        if (ct != INTSXP) return R_NilValue;
        SEXP lvls = Rf_getAttrib(col, R_LevelsSymbol);
        if (!Rf_isString(lvls)) return R_NilValue;
        cat_cols.push_back(j + 1); // 1-based column index
        cat_levels.push_back(lvls);
        int_ptrs[j] = INTEGER_RO(col);
      } else if (ct == REALSXP) {
        dbl_ptrs[j] = REAL_RO(col);
      } else if (ct == INTSXP) {
        int_ptrs[j] = INTEGER_RO(col);
      } else if (ct == LGLSXP) {
        // Logical stays numeric {0, 1, NA_REAL}; never treat as categorical
        int_ptrs[j] = LOGICAL_RO(col);
      } else {
        return R_NilValue; // Character (STRSXP) or list column: R aligns character->factor first
      }
    }

    NumericMatrix out(no_init(n, p));
    double* dst_base = out.begin();
    size_t total = static_cast<size_t>(n) * static_cast<size_t>(p);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && total >= 32768u && p >= 2)
#endif
    for (int j = 0; j < p; ++j) {
      double* col_dst = dst_base + static_cast<size_t>(j) * static_cast<size_t>(n);
      if (dbl_ptrs[j] != nullptr) {
        const double* src = dbl_ptrs[j];
        for (int i = 0; i < n; ++i) {
          double v = src[i];
          col_dst[i] = (std::isfinite(v) && std::abs(v) <= MAX_FLOAT) ? v : NA_REAL;
        }
      } else {
        const int* src = int_ptrs[j];
        for (int i = 0; i < n; ++i) {
          int v = src[i];
          col_dst[i] = (v == NA_INTEGER) ? NA_REAL : static_cast<double>(v);
        }
      }
    }

    SEXP col_names = Rf_getAttrib(x, R_NamesSymbol);
    if (!Rf_isNull(col_names)) {
      SEXP dn = PROTECT(Rf_allocVector(VECSXP, 2));
      SET_VECTOR_ELT(dn, 0, R_NilValue);
      SET_VECTOR_ELT(dn, 1, col_names);
      Rf_setAttrib(out, R_DimNamesSymbol, dn);
      UNPROTECT(1);
    }
    if (!cat_cols.empty()) {
      int n_cat = static_cast<int>(cat_cols.size());
      IntegerVector cs_cols = wrap(cat_cols);
      CharacterVector cs_names(n_cat);
      List cs_levels(n_cat);
      IntegerVector cs_cards(n_cat);
      bool has_col_names = (!Rf_isNull(col_names) && TYPEOF(col_names) == STRSXP && Rf_length(col_names) == p);
      for (int k = 0; k < n_cat; ++k) {
        int j = cat_cols[k] - 1;
        if (has_col_names) {
          SET_STRING_ELT(cs_names, k, STRING_ELT(col_names, j));
        } else {
          cs_names[k] = "V" + std::to_string(j + 1);
        }
        SEXP lvls = cat_levels[k];
        SET_VECTOR_ELT(cs_levels, k, lvls);
        cs_cards[k] = Rf_length(lvls);
      }
      cs_levels.attr("names") = cs_names;
      List cat_schema = List::create(
        _["cols"] = cs_cols,
        _["names"] = cs_names,
        _["levels"] = cs_levels,
        _["cardinalities"] = cs_cards
      );
      SEXP sym_cat_schema = Rf_install("cat_schema");
      Rf_setAttrib(out, sym_cat_schema, cat_schema);
    }
    SEXP sym_sanitized = Rf_install("sanitized");
    SEXP lgl_true = PROTECT(Rf_ScalarLogical(1));
    Rf_setAttrib(out, sym_sanitized, lgl_true);
    UNPROTECT(1);
    return out;
  }

  return R_NilValue;
}

//' Fast C++ Single-Pass Matrix NA Mean Imputation & Sample SD
//'
//' Computes column finite means and post-imputation sample SDs in a single pass.
//' Zero-copy: returns `x` directly in `$mat` when no elements require imputation.
//' @keywords internal
// [[Rcpp::export]]
List rcpp_impute_and_col_stats(NumericMatrix x,
                               Nullable<NumericVector> means = R_NilValue,
                               bool compute_sd = true,
                               int threads = 1) {
  int N = x.nrow();
  int p = x.ncol();
  NumericVector col_means(p, 0.0);
  NumericVector col_sds(p, 1.0);

  if (N == 0 || p == 0) {
    return List::create(
      Named("mat") = RObject(x),
      Named("col_means") = col_means,
      Named("col_sds") = col_sds
    );
  }

  bool has_means = means.isNotNull();
  if (has_means) {
    NumericVector m_in(means);
    if (m_in.size() != p) {
      stop("means length must match ncol(x).");
    }
    for (int j = 0; j < p; ++j) {
      double mv = m_in[j];
      col_means[j] = std::isfinite(mv) ? mv : 0.0;
    }
  }

  int n_threads = evofe::clamp_omp_threads(threads);

  const double* src_base = x.begin();
  double* means_ptr = col_means.begin();
  double* sds_ptr = col_sds.begin();
  std::vector<unsigned char> col_needs_impute(p, 0);
  size_t total = static_cast<size_t>(N) * static_cast<size_t>(p);

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && p >= 2 && total >= 32768u)
#endif
  for (int j = 0; j < p; ++j) {
    const double* src_col = src_base + static_cast<size_t>(j) * static_cast<size_t>(N);
    if (!has_means) {
      if (compute_sd) {
        evofe::nn::FiniteColumnStats st = evofe::nn::compute_finite_column_stats(src_col, N);
        means_ptr[j] = st.mean;
        sds_ptr[j] = st.sd;
        col_needs_impute[j] = (st.n_finite < N) ? 1 : 0;
      } else {
        double sum = 0.0;
        int n_fin = 0;
        for (int i = 0; i < N; ++i) {
          double v = src_col[i];
          if (std::isfinite(v)) {
            sum += v;
            n_fin++;
          }
        }
        double mean = (n_fin > 0) ? (sum / n_fin) : 0.0;
        if (!std::isfinite(mean)) mean = 0.0;
        means_ptr[j] = mean;
        sds_ptr[j] = 1.0;
        col_needs_impute[j] = (n_fin < N) ? 1 : 0;
      }
    } else {
      double ext_m = means_ptr[j];
      if (!compute_sd) {
        unsigned char bad = 0;
        for (int i = 0; i < N; ++i) {
          if (!std::isfinite(src_col[i])) {
            bad = 1;
            break;
          }
        }
        col_needs_impute[j] = bad;
        sds_ptr[j] = 1.0;
      } else {
        double sum_imp = 0.0;
        unsigned char bad = 0;
        for (int i = 0; i < N; ++i) {
          double v = src_col[i];
          if (std::isfinite(v)) {
            sum_imp += v;
          } else {
            sum_imp += ext_m;
            bad = 1;
          }
        }
        col_needs_impute[j] = bad;
        double imp_mean = sum_imp / N;
        double sum_sq = 0.0;
        for (int i = 0; i < N; ++i) {
          double v = src_col[i];
          double iv = std::isfinite(v) ? v : ext_m;
          double diff = iv - imp_mean;
          sum_sq += diff * diff;
        }
        double sd = (N > 1) ? std::sqrt(sum_sq / static_cast<double>(N - 1)) : 1.0;
        if (!std::isfinite(sd) || sd <= 0.0) sd = 1.0;
        sds_ptr[j] = sd;
      }
    }
  }

  bool any_impute = false;
  for (int j = 0; j < p; ++j) {
    if (col_needs_impute[j]) {
      any_impute = true;
      break;
    }
  }

  if (!any_impute) {
    return List::create(
      Named("mat") = RObject(x),
      Named("col_means") = col_means,
      Named("col_sds") = col_sds
    );
  }

  // MAYBE_REFERENCED safe: allocate new matrix whenever any element requires imputation
  NumericMatrix out(no_init(N, p));
  double* dst_base = out.begin();

#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1 && p >= 2 && total >= 32768u)
#endif
  for (int j = 0; j < p; ++j) {
    const double* src_col = src_base + static_cast<size_t>(j) * static_cast<size_t>(N);
    double* dst_col = dst_base + static_cast<size_t>(j) * static_cast<size_t>(N);
    if (!col_needs_impute[j]) {
      std::memcpy(dst_col, src_col, static_cast<size_t>(N) * sizeof(double));
    } else {
      double m = means_ptr[j];
      for (int i = 0; i < N; ++i) {
        double v = src_col[i];
        dst_col[i] = std::isfinite(v) ? v : m;
      }
    }
  }

  SEXP dn = Rf_getAttrib(x, R_DimNamesSymbol);
  if (!Rf_isNull(dn)) {
    Rf_setAttrib(out, R_DimNamesSymbol, dn);
  }
  SEXP san = Rf_getAttrib(x, Rf_install("sanitized"));
  if (!Rf_isNull(san)) {
    Rf_setAttrib(out, Rf_install("sanitized"), san);
  }
  SEXP cat_schema = Rf_getAttrib(x, Rf_install("cat_schema"));
  if (!Rf_isNull(cat_schema)) {
    Rf_setAttrib(out, Rf_install("cat_schema"), cat_schema);
  }

  return List::create(
    Named("mat") = out,
    Named("col_means") = col_means,
    Named("col_sds") = col_sds
  );
}

namespace {

template <typename T>
inline bool is_valid_elem(T val) noexcept;

template <>
inline bool is_valid_elem<double>(double val) noexcept {
  return std::isfinite(val);
}

template <>
inline bool is_valid_elem<int>(int val) noexcept {
  return val != NA_INTEGER;
}

template <typename T>
inline double compute_pair_abs_cor(const double* nc, const T* ev, int n, int step,
                                   bool nc_all_finite, double pre_mx, double pre_sxx) {
  double sum_x = 0.0, sum_y = 0.0;
  int cnt = 0;
  int total_steps = 0;
  for (int i = 0; i < n; i += step) {
    total_steps++;
    double x = nc[i];
    T y_raw = ev[i];
    if (std::isfinite(x) && is_valid_elem(y_raw)) {
      sum_x += x;
      sum_y += static_cast<double>(y_raw);
      cnt++;
    }
  }
  if (cnt <= 2) return (step > 1) ? 1.0 : 0.0;

  double my = sum_y / cnt;
  double sxx = 0.0, syy = 0.0, sxy = 0.0;

  if (nc_all_finite && cnt == total_steps && pre_sxx > 0.0) {
    double mx = pre_mx;
    sxx = pre_sxx;
    for (int i = 0; i < n; i += step) {
      double dx = nc[i] - mx;
      double dy = static_cast<double>(ev[i]) - my;
      syy += dy * dy;
      sxy += dx * dy;
    }
  } else {
    double mx = sum_x / cnt;
    for (int i = 0; i < n; i += step) {
      double x = nc[i];
      T y_raw = ev[i];
      if (std::isfinite(x) && is_valid_elem(y_raw)) {
        double dx = x - mx;
        double dy = static_cast<double>(y_raw) - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
      }
    }
  }
  if (sxx <= 0.0 || syy <= 0.0) return (step > 1) ? 1.0 : 0.0;
  return std::abs(sxy) / std::sqrt(sxx * syy);
}

template <typename T>
inline double compute_pair_abs_cor_packed_sub(const double* nc_dx, int m_sub, double pre_sxx,
                                              const T* ev, int step) {
  double sum_y = 0.0;
  bool all_y_valid = true;
  for (int k = 0; k < m_sub; ++k) {
    T y_raw = ev[k * step];
    if (is_valid_elem(y_raw)) {
      sum_y += static_cast<double>(y_raw);
    } else {
      all_y_valid = false;
      break;
    }
  }
  if (all_y_valid) {
    if (m_sub <= 2 || pre_sxx <= 0.0) return 1.0;
    double my = sum_y / static_cast<double>(m_sub);
    double syy = 0.0, sxy = 0.0;
    for (int k = 0; k < m_sub; ++k) {
      double dy = static_cast<double>(ev[k * step]) - my;
      syy += dy * dy;
      sxy += nc_dx[k] * dy;
    }
    if (syy <= 0.0) return 1.0;
    return std::abs(sxy) / std::sqrt(pre_sxx * syy);
  }

  double sum_dx = 0.0;
  sum_y = 0.0;
  int cnt = 0;
  for (int k = 0; k < m_sub; ++k) {
    T y_raw = ev[k * step];
    if (is_valid_elem(y_raw)) {
      sum_dx += nc_dx[k];
      sum_y += static_cast<double>(y_raw);
      cnt++;
    }
  }
  if (cnt <= 2) return 1.0;
  double mdx = sum_dx / static_cast<double>(cnt);
  double my = sum_y / static_cast<double>(cnt);
  double sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (int k = 0; k < m_sub; ++k) {
    T y_raw = ev[k * step];
    if (is_valid_elem(y_raw)) {
      double dx = nc_dx[k] - mdx;
      double dy = static_cast<double>(y_raw) - my;
      sxx += dx * dx;
      syy += dy * dy;
      sxy += dx * dy;
    }
  }
  if (sxx <= 0.0 || syy <= 0.0) return 1.0;
  return std::abs(sxy) / std::sqrt(sxx * syy);
}

} // anonymous namespace

//' Fast C++ Gene Constant & Redundancy Validator
//' Returns: 0 = valid, 1 = constant column, 2 = redundant column (cor >= threshold)
//' @keywords internal
// [[Rcpp::export]]
int rcpp_validate_numeric_gene(NumericVector new_col, SEXP train_data, CharacterVector exclude_cols,
                               double cor_threshold = 0.99, int max_cor_rows = 8192) {
  int n = new_col.size();
  if (n <= 1) return 1;
  const double* nc = new_col.begin();

  // 1. Single-pass division-free constant & finite sum check (SIMD-friendly, zero per-row division)
  double first_val = NA_REAL;
  bool has_first = false;
  bool has_distinct = false;
  int n_finite = 0;
  double sum_nc = 0.0;

  for (int i = 0; i < n; ++i) {
    double v = nc[i];
    if (std::isfinite(v)) {
      n_finite++;
      sum_nc += v;
      if (!has_first) {
        first_val = v;
        has_first = true;
      } else if (!has_distinct && v != first_val) {
        has_distinct = true;
      }
    }
  }

  if (!has_distinct) return 1; // Constant column (0 or 1 unique non-NA value)
  if (n_finite <= 2 || cor_threshold >= 1.0 || TYPEOF(train_data) != VECSXP) return 0;

  double mean_nc = sum_nc / static_cast<double>(n_finite);
  if (!std::isfinite(mean_nc)) return 0;

  // 2. Pairwise correlation check against existing numeric columns in train_data
  SEXP col_names = Rf_getAttrib(train_data, R_NamesSymbol);
  int n_cols = Rf_length(train_data);
  int n_excl = exclude_cols.size();
  int step = (max_cor_rows > 0 && n > max_cor_rows) ? (n / max_cor_rows) : 1;

  bool nc_all_finite = (n_finite == n);
  double var_nc = -1.0; // Computed lazily only if full-N correlation is needed
  auto ensure_full_var_nc = [&]() -> double {
    if (var_nc >= 0.0) return var_nc;
    double sxx = 0.0;
    if (nc_all_finite) {
      for (int i = 0; i < n; ++i) {
        double d = nc[i] - mean_nc;
        sxx += d * d;
      }
    } else {
      for (int i = 0; i < n; ++i) {
        double v = nc[i];
        if (std::isfinite(v)) {
          double d = v - mean_nc;
          sxx += d * d;
        }
      }
    }
    var_nc = std::isfinite(sxx) ? sxx : 0.0;
    return var_nc;
  };

  std::vector<double> packed_nc_dx;
  double stride_mx = mean_nc;
  double stride_sxx = 0.0;
  bool use_packed_sub = false;

  if (step > 1 && nc_all_finite) {
    int m_sub = (n - 1) / step + 1;
    packed_nc_dx.resize(m_sub);
    double sum_s = 0.0;
    for (int k = 0; k < m_sub; ++k) {
      double v = nc[k * step];
      packed_nc_dx[k] = v;
      sum_s += v;
    }
    stride_mx = sum_s / static_cast<double>(m_sub);
    for (int k = 0; k < m_sub; ++k) {
      double d = packed_nc_dx[k] - stride_mx;
      packed_nc_dx[k] = d;
      stride_sxx += d * d;
    }
    if (stride_sxx > 0.0 && std::isfinite(stride_sxx)) {
      use_packed_sub = true;
    } else {
      step = 1;
    }
  }

  if (step == 1) {
    if (ensure_full_var_nc() <= 0.0) return 0;
  }

  for (int j = 0; j < n_cols; ++j) {
    if (!Rf_isNull(col_names)) {
      const char* nm = CHAR(STRING_ELT(col_names, j));
      bool excluded = false;
      for (int e = 0; e < n_excl; ++e) {
        if (std::strcmp(nm, CHAR(exclude_cols[e])) == 0) {
          excluded = true;
          break;
        }
      }
      if (excluded) continue;
    }

    SEXP col = VECTOR_ELT(train_data, j);
    if (Rf_length(col) != n || Rf_isObject(col)) continue;
    int ct = TYPEOF(col);
    if (ct == REALSXP) {
      const double* ev = REAL_RO(col);
      double r = use_packed_sub
        ? compute_pair_abs_cor_packed_sub(packed_nc_dx.data(), static_cast<int>(packed_nc_dx.size()), stride_sxx, ev, step)
        : compute_pair_abs_cor(nc, ev, n, step, nc_all_finite, (step == 1) ? mean_nc : stride_mx, (step == 1) ? ensure_full_var_nc() : stride_sxx);
      if (step > 1 && r >= cor_threshold - 0.02) {
        double full_sxx = ensure_full_var_nc();
        if (full_sxx <= 0.0) return 0;
        r = compute_pair_abs_cor(nc, ev, n, 1, nc_all_finite, mean_nc, full_sxx);
      }
      if (std::isfinite(r) && r >= cor_threshold) return 2;
    } else if (ct == INTSXP) {
      const int* ev = INTEGER_RO(col);
      double r = use_packed_sub
        ? compute_pair_abs_cor_packed_sub(packed_nc_dx.data(), static_cast<int>(packed_nc_dx.size()), stride_sxx, ev, step)
        : compute_pair_abs_cor(nc, ev, n, step, nc_all_finite, (step == 1) ? mean_nc : stride_mx, (step == 1) ? ensure_full_var_nc() : stride_sxx);
      if (step > 1 && r >= cor_threshold - 0.02) {
        double full_sxx = ensure_full_var_nc();
        if (full_sxx <= 0.0) return 0;
        r = compute_pair_abs_cor(nc, ev, n, 1, nc_all_finite, mean_nc, full_sxx);
      }
      if (std::isfinite(r) && r >= cor_threshold) return 2;
    }
  }

  return 0;
}

//' Fast C++ Residual-Guided Feature & Interaction Proposal Scorer
//' @keywords internal
// [[Rcpp::export]]
List rcpp_score_residual_proposals(
    NumericVector resid,
    List num_cols,
    List cat_cols,
    IntegerVector cat_cardinalities,
    int top_k = 24,
    double min_score = 1e-4,
    int threads = 1) {

  const int n = resid.size();
  const int p_num = num_cols.size();
  const int p_cat = cat_cols.size();

  std::vector<NumericVector> num_owners;
  num_owners.reserve(p_num);
  std::vector<const double*> num_ptrs;
  num_ptrs.reserve(p_num);
  for (int j = 0; j < p_num; ++j) {
    NumericVector cj = num_cols[j];
    if (cj.size() != n) {
      stop("All numeric columns must match length of 'resid'.");
    }
    num_owners.push_back(cj);
    num_ptrs.push_back(num_owners.back().begin());
  }

  std::vector<IntegerVector> cat_owners;
  cat_owners.reserve(p_cat);
  std::vector<const int*> cat_ptrs;
  cat_ptrs.reserve(p_cat);
  std::vector<int> cat_cards;
  cat_cards.reserve(p_cat);
  for (int c = 0; c < p_cat; ++c) {
    IntegerVector cc = cat_cols[c];
    if (cc.size() != n) {
      stop("All categorical columns must match length of 'resid'.");
    }
    cat_owners.push_back(cc);
    cat_ptrs.push_back(cat_owners.back().begin());
    int kc = (c < cat_cardinalities.size()) ? cat_cardinalities[c] : 0;
    cat_cards.push_back(kc);
  }

  std::vector<evofe::ResidualProposal> proposals;
  int n_valid = 0;
  evofe::score_residual_proposals_impl(
      resid.begin(), n, num_ptrs, cat_ptrs, cat_cards,
      top_k, min_score, threads, proposals, n_valid);

  const int k_out = static_cast<int>(proposals.size());
  CharacterVector op_out(k_out);
  IntegerVector col1_out(k_out);
  IntegerVector col2_out(k_out);
  LogicalVector col1_cat_out(k_out);
  LogicalVector col2_cat_out(k_out);
  NumericVector score_out(k_out);

  for (int i = 0; i < k_out; ++i) {
    op_out[i] = evofe::residual_op_name(proposals[i].op_id);
    col1_out[i] = proposals[i].col1 + 1;
    col2_out[i] = (proposals[i].col2 >= 0) ? (proposals[i].col2 + 1) : 0;
    col1_cat_out[i] = proposals[i].col1_is_cat;
    col2_cat_out[i] = proposals[i].col2_is_cat;
    score_out[i] = proposals[i].score;
  }

  return List::create(
      Named("op") = op_out,
      Named("col1") = col1_out,
      Named("col2") = col2_out,
      Named("col1_is_cat") = col1_cat_out,
      Named("col2_is_cat") = col2_cat_out,
      Named("score") = score_out,
      Named("n_valid") = n_valid);
}

