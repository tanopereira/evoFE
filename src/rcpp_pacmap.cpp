#include <Rcpp.h>
#include <vector>
#include "pacmap_core.h"

using namespace Rcpp;

//' Select PaCMAP Near, Mid-Near, and Further Pairs in C++
//' @keywords internal
// [[Rcpp::export]]
List rcpp_pacmap_select_pairs(
  NumericMatrix X_coords,
  IntegerMatrix knn_idx,
  NumericMatrix knn_dist,
  int n_nb,
  int n_mn,
  int n_fp,
  int seed = 42
) {
  const int N = X_coords.nrow();
  const int P = X_coords.ncol();
  const int k_avail = knn_idx.ncol();
  if (knn_idx.nrow() != N || knn_dist.nrow() != N || knn_dist.ncol() != k_avail) {
    stop("knn_idx and knn_dist dimensions must match X_coords nrow and each other.");
  }

  evofe::pacmap::PacmapPairs res = evofe::pacmap::select_pacmap_pairs_impl(
    REAL(X_coords),
    N,
    P,
    INTEGER(knn_idx),
    REAL(knn_dist),
    k_avail,
    n_nb,
    n_mn,
    n_fp,
    seed
  );

  const int n_nb_pairs = static_cast<int>(res.nb_u.size());
  IntegerMatrix nb_mat(n_nb_pairs, 2);
  int* nb_ptr = INTEGER(nb_mat);
  for (int k = 0; k < n_nb_pairs; ++k) {
    nb_ptr[k] = res.nb_u[static_cast<size_t>(k)];
    nb_ptr[k + n_nb_pairs] = res.nb_v[static_cast<size_t>(k)];
  }

  const int n_mn_pairs = static_cast<int>(res.mn_u.size());
  IntegerMatrix mn_mat(n_mn_pairs, 2);
  int* mn_ptr = INTEGER(mn_mat);
  for (int k = 0; k < n_mn_pairs; ++k) {
    mn_ptr[k] = res.mn_u[static_cast<size_t>(k)];
    mn_ptr[k + n_mn_pairs] = res.mn_v[static_cast<size_t>(k)];
  }

  const int n_fp_pairs = static_cast<int>(res.fp_u.size());
  IntegerMatrix fp_mat(n_fp_pairs, 2);
  int* fp_ptr = INTEGER(fp_mat);
  for (int k = 0; k < n_fp_pairs; ++k) {
    fp_ptr[k] = res.fp_u[static_cast<size_t>(k)];
    fp_ptr[k + n_fp_pairs] = res.fp_v[static_cast<size_t>(k)];
  }

  NumericVector sigma_vec(res.sigma.begin(), res.sigma.end());

  return List::create(
    Named("pair_nb") = nb_mat,
    Named("pair_mn") = mn_mat,
    Named("pair_fp") = fp_mat,
    Named("sigma") = sigma_vec
  );
}

//' 3-Phase PaCMAP Adam Optimizer in C++
//' @keywords internal
// [[Rcpp::export]]
NumericMatrix rcpp_pacmap_optimize(
  NumericMatrix Y_init,
  IntegerMatrix pair_nb,
  IntegerMatrix pair_mn,
  IntegerMatrix pair_fp,
  int n_p1 = 100,
  int n_p2 = 100,
  int n_p3 = 250,
  double lr = 1.0,
  double beta1 = 0.9,
  double beta2 = 0.999,
  double eps = 1e-7
) {
  const int N = Y_init.nrow();
  const int D = Y_init.ncol();
  const size_t ND = static_cast<size_t>(N) * static_cast<size_t>(D);
  const double* y_in = REAL(Y_init);

  std::vector<double> Y(ND, 0.0);
  for (int d = 0; d < D; ++d) {
    const double* col = y_in + static_cast<size_t>(d) * static_cast<size_t>(N);
    for (int i = 0; i < N; ++i) {
      Y[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d)] = col[i];
    }
  }

  const int n_nb = pair_nb.nrow();
  const int n_mn = pair_mn.nrow();
  const int n_fp = pair_fp.nrow();
  if ((n_nb > 0 && pair_nb.ncol() != 2) ||
      (n_mn > 0 && pair_mn.ncol() != 2) ||
      (n_fp > 0 && pair_fp.ncol() != 2)) {
    stop("Pair matrices must have 2 columns.");
  }
  const int* nb_ptr = INTEGER(pair_nb);
  const int* mn_ptr = INTEGER(pair_mn);
  const int* fp_ptr = INTEGER(pair_fp);

  evofe::pacmap::pacmap_optimize_impl(
    Y, N, D,
    nb_ptr, nb_ptr + n_nb, n_nb,
    mn_ptr, mn_ptr + n_mn, n_mn,
    fp_ptr, fp_ptr + n_fp, n_fp,
    n_p1, n_p2, n_p3, lr, beta1, beta2, eps
  );

  NumericMatrix out(N, D);
  double* out_ptr = REAL(out);
  for (int d = 0; d < D; ++d) {
    double* col = out_ptr + static_cast<size_t>(d) * static_cast<size_t>(N);
    for (int i = 0; i < N; ++i) {
      col[i] = Y[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d)];
    }
  }
  return out;
}

//' Fixed-Basis Inductive PaCMAP Transform in C++ (OpenMP-parallelized)
//' @keywords internal
// [[Rcpp::export]]
NumericMatrix rcpp_pacmap_transform(
  NumericMatrix Y_train,
  NumericVector sigma_train,
  NumericMatrix X_train_coords,
  NumericMatrix X_new_coords,
  IntegerMatrix knn_idx,
  NumericMatrix knn_dist,
  int n_nb,
  int n_mn,
  int n_fp,
  int n_p1 = 100,
  int n_p2 = 100,
  int n_p3 = 250,
  double lr = 1.0,
  int seed = 42,
  int threads = 1
) {
  const int N_train = Y_train.nrow();
  const int D = Y_train.ncol();
  const int N_new = X_new_coords.nrow();
  const int P = X_new_coords.ncol();
  const int k_avail = knn_idx.ncol();
  if (sigma_train.size() != N_train || X_train_coords.nrow() != N_train ||
      X_train_coords.ncol() != P || knn_idx.nrow() != N_new ||
      knn_dist.nrow() != N_new || knn_dist.ncol() != k_avail) {
    stop("Dimension mismatch in rcpp_pacmap_transform inputs.");
  }

  std::vector<double> Y_out = evofe::pacmap::pacmap_transform_impl(
    REAL(Y_train),
    N_train,
    D,
    REAL(sigma_train),
    REAL(X_train_coords),
    REAL(X_new_coords),
    N_new,
    P,
    INTEGER(knn_idx),
    REAL(knn_dist),
    k_avail,
    n_nb,
    n_mn,
    n_fp,
    n_p1,
    n_p2,
    n_p3,
    lr,
    0.9,
    0.999,
    1e-7,
    seed,
    threads
  );

  NumericMatrix out(N_new, D);
  double* out_ptr = REAL(out);
  for (int d = 0; d < D; ++d) {
    double* col = out_ptr + static_cast<size_t>(d) * static_cast<size_t>(N_new);
    for (int q = 0; q < N_new; ++q) {
      col[q] = Y_out[static_cast<size_t>(q) * static_cast<size_t>(D) + static_cast<size_t>(d)];
    }
  }
  return out;
}
