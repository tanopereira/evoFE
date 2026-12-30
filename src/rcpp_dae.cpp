#include <Rcpp.h>
#include <RcppEigen.h>
#include <vector>
#include "dae_core.h"

// [[Rcpp::depends(RcppEigen)]]

using namespace Rcpp;

namespace {

inline NumericMatrix eigen_f32_to_rmat(const Eigen::MatrixXf& M) {
  NumericMatrix out(M.rows(), M.cols());
  double* dst = out.begin();
  const float* src = M.data();
  const int sz = static_cast<int>(M.size());
  for (int i = 0; i < sz; ++i) dst[i] = static_cast<double>(src[i]);
  return out;
}

inline Eigen::MatrixXf rmat_to_eigen_f32(const NumericMatrix& M) {
  Eigen::MatrixXf out(M.nrow(), M.ncol());
  float* dst = out.data();
  const double* src = M.begin();
  const int sz = static_cast<int>(out.size());
  for (int i = 0; i < sz; ++i) dst[i] = static_cast<float>(src[i]);
  return out;
}

} // anonymous namespace

//' Fast C++17 Swap-Noise Denoising Autoencoder Fit (Transductive Unsupervised Representation)
//' @keywords internal
// [[Rcpp::export]]
List rcpp_dae_fit(NumericMatrix x,
                  int latent_dim = 4,
                  int hidden_dim = 64,
                  int n_epochs = 25,
                  int batch_size = 256,
                  double swap_prob = 0.15,
                  double lr = 0.005,
                  double weight_decay = 1e-4,
                  int seed = 42,
                  int threads = 1) {
  const int N = x.nrow();
  const int D = x.ncol();
  if (N < 4 || D < 1) {
    return List::create(Named("valid") = false);
  }

  evofe::dae::DAEModel model;
  evofe::dae::fit_dae_impl(
      x.begin(), N, D,
      latent_dim, hidden_dim, n_epochs, batch_size,
      swap_prob, lr, weight_decay, seed, threads, model);

  return List::create(
      Named("valid") = true,
      Named("in_dim") = model.in_dim,
      Named("hidden_dim") = model.hidden_dim,
      Named("latent_dim") = model.latent_dim,
      Named("mu") = NumericVector(model.mu.begin(), model.mu.end()),
      Named("inv_std") = NumericVector(model.inv_std.begin(), model.inv_std.end()),
      Named("W1") = eigen_f32_to_rmat(model.W1),
      Named("b1") = eigen_f32_to_rmat(model.b1),
      Named("W2") = eigen_f32_to_rmat(model.W2),
      Named("b2") = eigen_f32_to_rmat(model.b2),
      Named("W3") = eigen_f32_to_rmat(model.W3),
      Named("b3") = eigen_f32_to_rmat(model.b3),
      Named("W4") = eigen_f32_to_rmat(model.W4),
      Named("b4") = eigen_f32_to_rmat(model.b4),
      Named("final_loss") = model.final_loss);
}

//' Fast C++17 Swap-Noise Denoising Autoencoder Transform (Latents + Reconstruction Anomaly Score)
//' @keywords internal
// [[Rcpp::export]]
NumericMatrix rcpp_dae_transform(List model_state,
                                 NumericMatrix x_new,
                                 bool include_recon_error = true,
                                 int threads = 1) {
  const int N = x_new.nrow();
  const int D = x_new.ncol();
  if (N == 0 || D == 0 || !as<bool>(model_state["valid"])) {
    return NumericMatrix(N, 0);
  }

  evofe::dae::DAEModel model;
  model.in_dim = as<int>(model_state["in_dim"]);
  model.hidden_dim = as<int>(model_state["hidden_dim"]);
  model.latent_dim = as<int>(model_state["latent_dim"]);
  if (D != model.in_dim) {
    stop("Input matrix column count does not match fitted DAE model.");
  }

  NumericVector mu_v = model_state["mu"];
  NumericVector is_v = model_state["inv_std"];
  model.mu.assign(mu_v.begin(), mu_v.end());
  model.inv_std.assign(is_v.begin(), is_v.end());
  model.W1 = rmat_to_eigen_f32(as<NumericMatrix>(model_state["W1"]));
  model.b1 = rmat_to_eigen_f32(as<NumericMatrix>(model_state["b1"]));
  model.W2 = rmat_to_eigen_f32(as<NumericMatrix>(model_state["W2"]));
  model.b2 = rmat_to_eigen_f32(as<NumericMatrix>(model_state["b2"]));
  if (include_recon_error) {
    model.W3 = rmat_to_eigen_f32(as<NumericMatrix>(model_state["W3"]));
    model.b3 = rmat_to_eigen_f32(as<NumericMatrix>(model_state["b3"]));
    model.W4 = rmat_to_eigen_f32(as<NumericMatrix>(model_state["W4"]));
    model.b4 = rmat_to_eigen_f32(as<NumericMatrix>(model_state["b4"]));
  }

  const int n_out = model.latent_dim + (include_recon_error ? 1 : 0);
  NumericMatrix out(N, n_out);
  evofe::dae::transform_dae_impl(model, x_new.begin(), N, D, include_recon_error, threads, out.begin());
  return out;
}
