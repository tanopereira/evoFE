#ifndef EVOFE_DAE_CORE_H
#define EVOFE_DAE_CORE_H

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#include "nn_common.h"

namespace evofe {
namespace dae {

struct FastRng64 {
  uint64_t state;
  explicit FastRng64(uint64_t seed) noexcept : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
  inline uint64_t next_u64() noexcept {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
  }
  inline float next_f32() noexcept {
    return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
  }
  inline int next_int(int bound) noexcept {
    return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
  }
  inline float next_normal() noexcept {
    float u1 = std::max(1e-7f, next_f32());
    float u2 = next_f32();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530717958647692f * u2);
  }
};

struct DAEModel {
  int in_dim = 0;
  int hidden_dim = 0;
  int latent_dim = 0;
  std::vector<double> mu;
  std::vector<double> inv_std;
  Eigen::MatrixXf W1, b1; // (D x H), (1 x H)
  Eigen::MatrixXf W2, b2; // (H x C), (1 x C)
  Eigen::MatrixXf W3, b3; // (C x H), (1 x H)
  Eigen::MatrixXf W4, b4; // (H x D), (1 x D)
  double final_loss = 0.0;
};

// Single-pass fused standardize + SmoothClip6 into FP32 ColMajor matrix (N x D)
inline void standardize_smoothclip_f32(const double* x_colmajor, int N, int D,
                                       const std::vector<double>& mu,
                                       const std::vector<double>& inv_std,
                                       Eigen::MatrixXf& out,
                                       int threads = 1) {
  out.resize(N, D);
  const int n_th = evofe::clamp_omp_threads(threads);
#if defined(_OPENMP)
#pragma omp parallel for num_threads(n_th) schedule(static) if (n_th > 1 && D >= 4 && static_cast<size_t>(N) * static_cast<size_t>(D) >= 32768u)
#endif
  for (int j = 0; j < D; ++j) {
    const double* src = x_colmajor + static_cast<size_t>(j) * static_cast<size_t>(N);
    float* dst = out.data() + static_cast<size_t>(j) * static_cast<size_t>(N);
    const double m = mu[j];
    const double is = inv_std[j];
    for (int i = 0; i < N; ++i) {
      double v = src[i];
      if (!std::isfinite(v)) {
        dst[i] = 0.0f;
      } else {
        double z = (v - m) * is;
        double u = z * (1.0 / 6.0);
        double sc = z / std::sqrt(1.0 + u * u);
        dst[i] = std::isfinite(sc) ? static_cast<float>(sc) : 0.0f;
      }
    }
  }
}

inline void fit_dae_impl(const double* x_colmajor, int N, int D,
                         int latent_dim, int hidden_dim,
                         int n_epochs, int batch_size,
                         double swap_prob, double lr, double weight_decay,
                         int seed, int threads,
                         DAEModel& model) {
  model.in_dim = D;
  model.latent_dim = std::max(1, std::min(latent_dim, std::max(2, D)));
  model.hidden_dim = std::max(8, hidden_dim);
  model.mu.assign(static_cast<size_t>(D), 0.0);
  model.inv_std.assign(static_cast<size_t>(D), 1.0);

  if (N < 4 || D < 1) return;

  const int n_th = evofe::clamp_omp_threads(threads);
#if defined(_OPENMP)
  omp_set_num_threads(n_th);
#endif

  // 1. Compute finite column statistics once
  for (int j = 0; j < D; ++j) {
    auto st = evofe::nn::compute_finite_column_stats(
        x_colmajor + static_cast<size_t>(j) * static_cast<size_t>(N), N);
    model.mu[j] = st.mean;
    model.inv_std[j] = st.inv_std;
  }

  // 2. Single-pass fused standardization & SmoothClip6 (zero re-sanitization inside epoch loop)
  Eigen::MatrixXf X_clean;
  standardize_smoothclip_f32(x_colmajor, N, D, model.mu, model.inv_std, X_clean, n_th);

  const int H = model.hidden_dim;
  const int C = model.latent_dim;
  const int eff_bs = std::max(16, std::min(batch_size, N));
  const int n_batches = std::max(1, (N + eff_bs - 1) / eff_bs);
  const int total_steps = std::max(1, n_epochs * n_batches);

  // 3. Initialize AdamW parameters (He/Xavier scaled)
  FastRng64 rng(static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL);
  evofe::nn::AdamParam pW1, pb1, pW2, pb2, pW3, pb3, pW4, pb4;
  pW1.init(D, H); pb1.init(1, H);
  pW2.init(H, C); pb2.init(1, C);
  pW3.init(C, H); pb3.init(1, H);
  pW4.init(H, D); pb4.init(1, D);

  auto init_mat = [&](Eigen::MatrixXf& M, float scale) {
    float* ptr = M.data();
    const int sz = static_cast<int>(M.size());
    for (int i = 0; i < sz; ++i) ptr[i] = rng.next_normal() * scale;
  };
  init_mat(pW1.val, std::sqrt(2.0f / static_cast<float>(D)));
  init_mat(pW2.val, std::sqrt(2.0f / static_cast<float>(H)));
  init_mat(pW3.val, std::sqrt(2.0f / static_cast<float>(C)));
  init_mat(pW4.val, std::sqrt(1.0f / static_cast<float>(H)));

  // 4. Pre-allocate all batch workspaces ONCE outside epoch loop (zero inner-loop allocations)
  Eigen::MatrixXf Xb_cor(eff_bs, D), Xb_tgt(eff_bs, D), W_loss(eff_bs, D);
  Eigen::MatrixXf H1_pre(eff_bs, H), H1(eff_bs, H);
  Eigen::MatrixXf Z_pre(eff_bs, C), Z(eff_bs, C);
  Eigen::MatrixXf H3_pre(eff_bs, H), H3(eff_bs, H);
  Eigen::MatrixXf X_hat(eff_bs, D);

  Eigen::MatrixXf dOut(eff_bs, D), dH3(eff_bs, H), dZ(eff_bs, C), dH1(eff_bs, H);
  Eigen::MatrixXf gW1(D, H), gb1(1, H);
  Eigen::MatrixXf gW2(H, C), gb2(1, C);
  Eigen::MatrixXf gW3(C, H), gb3(1, H);
  Eigen::MatrixXf gW4(H, D), gb4(1, D);

  std::vector<int> perm(static_cast<size_t>(N));
  std::iota(perm.begin(), perm.end(), 0);

  const float p_swap = static_cast<float>(std::clamp(swap_prob, 0.0, 0.5));
  const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
  double b1_pow = 1.0, b2_pow = 1.0;
  int global_step = 0;
  double last_epoch_loss = 0.0;

  for (int ep = 0; ep < n_epochs; ++ep) {
    // Fisher-Yates shuffle
    for (int i = N - 1; i > 0; --i) {
      int r = rng.next_int(i + 1);
      std::swap(perm[i], perm[r]);
    }

    double ep_loss_sum = 0.0;
    int ep_rows = 0;

    for (int b = 0; b < n_batches; ++b) {
      const int start = b * eff_bs;
      const int B = std::min(eff_bs, N - start);
      if (B <= 0) continue;

      // Gather clean target & apply column-wise empirical swap-noise corruption
      for (int j = 0; j < D; ++j) {
        const float* x_col = X_clean.data() + static_cast<size_t>(j) * static_cast<size_t>(N);
        float* tgt_col = Xb_tgt.data() + static_cast<size_t>(j) * static_cast<size_t>(eff_bs);
        float* cor_col = Xb_cor.data() + static_cast<size_t>(j) * static_cast<size_t>(eff_bs);
        float* wl_col  = W_loss.data() + static_cast<size_t>(j) * static_cast<size_t>(eff_bs);
        for (int r = 0; r < B; ++r) {
          const int row_id = perm[start + r];
          const float clean_v = x_col[row_id];
          tgt_col[r] = clean_v;
          if (p_swap > 0.0f && rng.next_f32() < p_swap) {
            const int donor = rng.next_int(N);
            cor_col[r] = x_col[donor];
            wl_col[r] = 2.0f; // 2x weight on corrupted cells (ELECTRA/DAE hybrid)
          } else {
            cor_col[r] = clean_v;
            wl_col[r] = 0.5f;
          }
        }
      }

      // Forward pass using raw-pointer ColMajor GEMM (handles trailing B <= eff_bs cleanly)
      evofe::nn::gemm_f32_raw(false, false, B, H, D,
                              Xb_cor.data(), eff_bs, pW1.val.data(), D, H1_pre.data(), eff_bs);
      evofe::nn::apply_activation_with_bias(H1_pre.topRows(B), pb1.val, H1.topRows(B), evofe::nn::ActType::Mish);

      evofe::nn::gemm_f32_raw(false, false, B, C, H,
                              H1.data(), eff_bs, pW2.val.data(), H, Z_pre.data(), eff_bs);
      evofe::nn::apply_activation_with_bias(Z_pre.topRows(B), pb2.val, Z.topRows(B), evofe::nn::ActType::Mish);

      evofe::nn::gemm_f32_raw(false, false, B, H, C,
                              Z.data(), eff_bs, pW3.val.data(), C, H3_pre.data(), eff_bs);
      evofe::nn::apply_activation_with_bias(H3_pre.topRows(B), pb3.val, H3.topRows(B), evofe::nn::ActType::Mish);

      evofe::nn::gemm_f32_raw(false, false, B, D, H,
                              H3.data(), eff_bs, pW4.val.data(), H, X_hat.data(), eff_bs);

      // Weighted reconstruction MSE + output bias gradient
      const float inv_BD = 1.0f / static_cast<float>(B * D);
      double batch_mse = 0.0;
      for (int j = 0; j < D; ++j) {
        const float b4j = pb4.val(0, j);
        const float* xh = X_hat.data() + static_cast<size_t>(j) * static_cast<size_t>(eff_bs);
        const float* xt = Xb_tgt.data() + static_cast<size_t>(j) * static_cast<size_t>(eff_bs);
        const float* wl = W_loss.data() + static_cast<size_t>(j) * static_cast<size_t>(eff_bs);
        float* dout_col = dOut.data() + static_cast<size_t>(j) * static_cast<size_t>(eff_bs);
        float g_b4 = 0.0f;
        for (int r = 0; r < B; ++r) {
          const float diff = (xh[r] + b4j) - xt[r];
          const float g = 2.0f * wl[r] * diff * inv_BD;
          dout_col[r] = g;
          g_b4 += g;
          batch_mse += static_cast<double>(diff * diff);
        }
        gb4(0, j) = g_b4;
      }
      ep_loss_sum += batch_mse / static_cast<double>(D);
      ep_rows += B;

      // Backward pass through Decoder 2 -> Decoder 1 -> Bottleneck -> Encoder 1
      evofe::nn::gemm_f32_raw(true, false, H, D, B,
                              H3.data(), eff_bs, dOut.data(), eff_bs, gW4.data(), H);
      evofe::nn::gemm_f32_raw(false, true, B, H, D,
                              dOut.data(), eff_bs, pW4.val.data(), H, dH3.data(), eff_bs);
      evofe::nn::apply_activation_grad_and_accum_bias(
          H3_pre.topRows(B), pb3.val, dH3.topRows(B), gb3, evofe::nn::ActType::Mish);

      evofe::nn::gemm_f32_raw(true, false, C, H, B,
                              Z.data(), eff_bs, dH3.data(), eff_bs, gW3.data(), C);
      evofe::nn::gemm_f32_raw(false, true, B, C, H,
                              dH3.data(), eff_bs, pW3.val.data(), C, dZ.data(), eff_bs);
      evofe::nn::apply_activation_grad_and_accum_bias(
          Z_pre.topRows(B), pb2.val, dZ.topRows(B), gb2, evofe::nn::ActType::Mish);

      evofe::nn::gemm_f32_raw(true, false, H, C, B,
                              H1.data(), eff_bs, dZ.data(), eff_bs, gW2.data(), H);
      evofe::nn::gemm_f32_raw(false, true, B, H, C,
                              dZ.data(), eff_bs, pW2.val.data(), H, dH1.data(), eff_bs);
      evofe::nn::apply_activation_grad_and_accum_bias(
          H1_pre.topRows(B), pb1.val, dH1.topRows(B), gb1, evofe::nn::ActType::Mish);

      evofe::nn::gemm_f32_raw(true, false, D, H, B,
                              Xb_cor.data(), eff_bs, dH1.data(), eff_bs, gW1.data(), D);

      evofe::nn::clip_and_sanitize_grad(gW1, 5.0f);
      evofe::nn::clip_and_sanitize_grad(gW2, 5.0f);
      evofe::nn::clip_and_sanitize_grad(gW3, 5.0f);
      evofe::nn::clip_and_sanitize_grad(gW4, 5.0f);

      ++global_step;
      const double progress = static_cast<double>(global_step) / static_cast<double>(total_steps);
      const double cur_lr = lr * evofe::nn::cosine_warmup_schedule(progress, 0.1, 0.05);
      b1_pow *= beta1;
      b2_pow *= beta2;
      const double b1_corr = 1.0 - b1_pow;
      const double b2_corr = 1.0 - b2_pow;

      pW1.update_serial(gW1, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, weight_decay);
      pb1.update_serial(gb1, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
      pW2.update_serial(gW2, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, weight_decay);
      pb2.update_serial(gb2, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
      pW3.update_serial(gW3, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, weight_decay);
      pb3.update_serial(gb3, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
      pW4.update_serial(gW4, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, weight_decay);
      pb4.update_serial(gb4, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
    }

    last_epoch_loss = (ep_rows > 0) ? (ep_loss_sum / static_cast<double>(ep_rows)) : 0.0;
  }

  model.W1 = std::move(pW1.val); model.b1 = std::move(pb1.val);
  model.W2 = std::move(pW2.val); model.b2 = std::move(pb2.val);
  model.W3 = std::move(pW3.val); model.b3 = std::move(pb3.val);
  model.W4 = std::move(pW4.val); model.b4 = std::move(pb4.val);
  model.final_loss = last_epoch_loss;
}

// Forward pass on new data: returns N x (C + include_recon_error) where last col is log1p(recon_mse)
inline void transform_dae_impl(const DAEModel& model,
                               const double* x_colmajor, int N, int D,
                               bool include_recon_error,
                               int threads,
                               double* out_colmajor) {
  if (N <= 0 || D != model.in_dim) return;
  const int H = model.hidden_dim;
  const int C = model.latent_dim;
  const int n_out_cols = C + (include_recon_error ? 1 : 0);
  const int n_th = evofe::clamp_omp_threads(threads);
#if defined(_OPENMP)
  omp_set_num_threads(n_th);
#endif

  Eigen::MatrixXf X_sc;
  standardize_smoothclip_f32(x_colmajor, N, D, model.mu, model.inv_std, X_sc, n_th);

  // Process in cache-friendly chunks to bound peak memory on 500k+ rows
  const int chunk_sz = std::min(N, 4096);
  Eigen::MatrixXf Xc(chunk_sz, D);
  Eigen::MatrixXf H1_pre(chunk_sz, H), H1(chunk_sz, H);
  Eigen::MatrixXf Z_pre(chunk_sz, C), Z(chunk_sz, C);
  Eigen::MatrixXf H3_pre, H3, X_hat;
  if (include_recon_error) {
    H3_pre.resize(chunk_sz, H);
    H3.resize(chunk_sz, H);
    X_hat.resize(chunk_sz, D);
  }

  for (int start = 0; start < N; start += chunk_sz) {
    const int B = std::min(chunk_sz, N - start);
    for (int j = 0; j < D; ++j) {
      const float* src = X_sc.data() + static_cast<size_t>(j) * static_cast<size_t>(N) + start;
      float* dst = Xc.data() + static_cast<size_t>(j) * static_cast<size_t>(chunk_sz);
      std::memcpy(dst, src, static_cast<size_t>(B) * sizeof(float));
    }

    evofe::nn::gemm_f32_raw(false, false, B, H, D,
                            Xc.data(), chunk_sz, model.W1.data(), D, H1_pre.data(), chunk_sz);
    evofe::nn::apply_activation_with_bias(H1_pre.topRows(B), model.b1, H1.topRows(B), evofe::nn::ActType::Mish);

    evofe::nn::gemm_f32_raw(false, false, B, C, H,
                            H1.data(), chunk_sz, model.W2.data(), H, Z_pre.data(), chunk_sz);
    evofe::nn::apply_activation_with_bias(Z_pre.topRows(B), model.b2, Z.topRows(B), evofe::nn::ActType::Mish);

    for (int c = 0; c < C; ++c) {
      const float* zc = Z.data() + static_cast<size_t>(c) * static_cast<size_t>(chunk_sz);
      double* out_c = out_colmajor + static_cast<size_t>(c) * static_cast<size_t>(N) + start;
      for (int r = 0; r < B; ++r) {
        const float v = zc[r];
        out_c[r] = std::isfinite(v) ? static_cast<double>(v) : 0.0;
      }
    }

    if (include_recon_error && n_out_cols > C) {
      evofe::nn::gemm_f32_raw(false, false, B, H, C,
                              Z.data(), chunk_sz, model.W3.data(), C, H3_pre.data(), chunk_sz);
      evofe::nn::apply_activation_with_bias(H3_pre.topRows(B), model.b3, H3.topRows(B), evofe::nn::ActType::Mish);

      evofe::nn::gemm_f32_raw(false, false, B, D, H,
                              H3.data(), chunk_sz, model.W4.data(), H, X_hat.data(), chunk_sz);

      double* err_out = out_colmajor + static_cast<size_t>(C) * static_cast<size_t>(N) + start;
      std::fill(err_out, err_out + B, 0.0);
      for (int j = 0; j < D; ++j) {
        const float b4j = model.b4(0, j);
        const float* xh = X_hat.data() + static_cast<size_t>(j) * static_cast<size_t>(chunk_sz);
        const float* xc = Xc.data() + static_cast<size_t>(j) * static_cast<size_t>(chunk_sz);
        for (int r = 0; r < B; ++r) {
          const double d = static_cast<double>((xh[r] + b4j) - xc[r]);
          err_out[r] += d * d;
        }
      }
      const double inv_D = 1.0 / static_cast<double>(D);
      for (int r = 0; r < B; ++r) {
        const double mse = err_out[r] * inv_D;
        err_out[r] = std::isfinite(mse) && mse > 0.0 ? std::log1p(mse) : 0.0;
      }
    }
  }
}

} // namespace dae
} // namespace evofe

#endif // EVOFE_DAE_CORE_H
