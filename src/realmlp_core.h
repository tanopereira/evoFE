#ifndef EVOFE_REALMLP_CORE_H
#define EVOFE_REALMLP_CORE_H

#include <Rcpp.h>
#include <RcppEigen.h>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "nn_common.h"
#include "realmlp_workspace.h"

namespace realmlp {

using evofe::nn::fast_expf;
using evofe::nn::gemm_f32;
using evofe::nn::gemm_f32_raw;
using evofe::nn::coslog_schedule;
using evofe::nn::flat_cos_schedule;
using evofe::nn::AdamParam;
using evofe::nn::ActType;
using evofe::nn::apply_activation_with_bias;
using evofe::nn::apply_parametric_act_fwd;
using evofe::nn::apply_parametric_act_bwd_accum;
using evofe::nn::clip_and_sanitize_grad;
using evofe::nn::fuse_standardize_matrix_f32;
using evofe::nn::fuse_robust_smooth_clip_f32;
using evofe::nn::smooth_clip_3_f32;

// PBLD (Periodic Bias Linear DenseNet) feature embedder
// Stores omega (k_freq x n_features), b_phase (k_freq x n_features), and beta_proj (d_proj x n_features)
// so each feature j's parameters sit in one contiguous column without false sharing across OpenMP threads.
class PBLDEmbedder {
public:
  int n_features;
  int k_freq; // default 16
  int d_proj; // default 4
  double sigma; // default 0.1

  AdamParam omega;
  AdamParam b_phase;
  std::vector<AdamParam> W_proj;
  AdamParam beta_proj;

  PBLDEmbedder() : n_features(0), k_freq(16), d_proj(4), sigma(0.1) {}

  void init(int n_feat, std::mt19937& rng, int k = 16, int d = 4, double sig = 0.1) {
    n_features = n_feat;
    k_freq = k;
    d_proj = d;
    sigma = sig;

    omega.init(k_freq, n_features);
    b_phase.init(k_freq, n_features);
    W_proj.resize(n_features);
    beta_proj.init(d_proj, n_features);

    std::normal_distribution<double> dist_omega(0.0, sigma);
    std::uniform_real_distribution<double> dist_phase(-M_PI, M_PI);
    double w_bound = 1.0 / std::sqrt(static_cast<double>(k_freq));
    std::uniform_real_distribution<double> dist_w(-w_bound, w_bound);

    for (int j = 0; j < n_features; ++j) {
      for (int f = 0; f < k_freq; ++f) {
        omega.val(f, j) = static_cast<float>(dist_omega(rng));
        b_phase.val(f, j) = static_cast<float>(dist_phase(rng));
      }
      W_proj[j].init(k_freq, d_proj);
      for (int r = 0; r < k_freq; ++r) {
        for (int c = 0; c < d_proj; ++c) {
          W_proj[j].val(r, c) = static_cast<float>(dist_w(rng));
        }
      }
      for (int c = 0; c < d_proj; ++c) {
        beta_proj.val(c, j) = 0.0f;
      }
    }
  }

  int total_out_dim() const {
    return n_features * (1 + d_proj);
  }

  // Forward pass through PBLD — writes into pre-allocated E, cache_Z, cache_Theta
  // Fused single-pass SIMD vector loops with batched Apple Accelerate vForce (vvcosf)
  void forward(const Eigen::Ref<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>& x, Eigen::MatrixXf& E,
               std::vector<Eigen::MatrixXf>& cache_Z,
               std::vector<Eigen::MatrixXf>& cache_Theta,
               bool save_cache) const {
    (void)save_cache;
    int B = static_cast<int>(x.rows());
    constexpr float TWO_PI_F = static_cast<float>(2.0 * M_PI);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_features >= 2 && static_cast<size_t>(B) * static_cast<size_t>(n_features) * static_cast<size_t>(k_freq) >= 16384u)
#endif
    for (int j = 0; j < n_features; ++j) {
      int out_col_start = j * (1 + d_proj);
      const float* __restrict__ x_col = x.col(j).data();
      std::memcpy(E.col(out_col_start).data(), x_col, static_cast<size_t>(B) * sizeof(float));

      const float* __restrict__ om_col = omega.val.col(j).data();
      const float* __restrict__ bp_col = b_phase.val.col(j).data();
      // 1. Theta = 2*pi * x_j * omega_j + b_j and Z = cos(Theta)
      for (int k = 0; k < k_freq; ++k) {
        const float two_pi_om = TWO_PI_F * om_col[k];
        const float b_ph = bp_col[k];
        float* __restrict__ th_col = cache_Theta[j].col(k).data();
        for (int i = 0; i < B; ++i) {
          th_col[i] = two_pi_om * x_col[i] + b_ph;
        }
      }
      if (B == cache_Theta[j].rows()) {
        evofe::nn::vcos_f32(B * k_freq, cache_Theta[j].data(), cache_Z[j].data());
      } else {
        for (int k = 0; k < k_freq; ++k) {
          evofe::nn::vcos_f32(B, cache_Theta[j].col(k).data(), cache_Z[j].col(k).data());
        }
      }

      // 2. Register-fused U = Z * W_j + beta_j (streams cache_Z once when d_proj == 4)
      const float* __restrict__ bt_col = beta_proj.val.col(j).data();
      if (d_proj == 4) {
        float* __restrict__ out0 = E.col(out_col_start + 1).data();
        float* __restrict__ out1 = E.col(out_col_start + 2).data();
        float* __restrict__ out2 = E.col(out_col_start + 3).data();
        float* __restrict__ out3 = E.col(out_col_start + 4).data();
        const float b0 = bt_col[0], b1 = bt_col[1], b2 = bt_col[2], b3 = bt_col[3];
        for (int i = 0; i < B; ++i) {
          out0[i] = b0;
          out1[i] = b1;
          out2[i] = b2;
          out3[i] = b3;
        }
        const Eigen::MatrixXf& Wj = W_proj[j].val;
        for (int k = 0; k < k_freq; ++k) {
          const float w0 = Wj(k, 0), w1 = Wj(k, 1), w2 = Wj(k, 2), w3 = Wj(k, 3);
          const float* __restrict__ z_col = cache_Z[j].col(k).data();
          for (int i = 0; i < B; ++i) {
            const float z = z_col[i];
            out0[i] += w0 * z;
            out1[i] += w1 * z;
            out2[i] += w2 * z;
            out3[i] += w3 * z;
          }
        }
      } else {
        for (int c = 0; c < d_proj; ++c) {
          float b_val = bt_col[c];
          float* __restrict__ out_col = E.col(out_col_start + 1 + c).data();
          for (int i = 0; i < B; ++i) {
            out_col[i] = b_val;
          }
          for (int k = 0; k < k_freq; ++k) {
            float w_val = W_proj[j].val(k, c);
            const float* __restrict__ z_col = cache_Z[j].col(k).data();
            for (int i = 0; i < B; ++i) {
              out_col[i] += w_val * z_col[i];
            }
          }
        }
      }
    }
  }

  // Forward pass without caching (writing into pre-allocated E and thread_Z_buf)
  void forward_nocache(const Eigen::Ref<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>& x,
                       Eigen::MatrixXf& E,
                       std::vector<Eigen::MatrixXf>& thread_Z_buf) const {
    int B = static_cast<int>(x.rows());
    int out_dim = total_out_dim();
    if (E.rows() < B || E.cols() < out_dim) {
      E.resize(B, out_dim);
    }
    const bool use_omp = (n_features >= 2 &&
        static_cast<size_t>(B) * static_cast<size_t>(n_features) * static_cast<size_t>(k_freq) >= 16384u);
    int max_t = 1;
#if defined(_OPENMP)
    if (use_omp) max_t = std::max(1, omp_get_max_threads());
#endif
    if (static_cast<int>(thread_Z_buf.size()) < max_t) {
      thread_Z_buf.resize(max_t);
    }
    for (int t = 0; t < max_t; ++t) {
      if (thread_Z_buf[t].rows() < B || thread_Z_buf[t].cols() < k_freq) {
        thread_Z_buf[t].resize(B, std::max(1, k_freq));
      }
    }

    constexpr float TWO_PI_F = static_cast<float>(2.0 * M_PI);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (use_omp)
#endif
    for (int j = 0; j < n_features; ++j) {
#if defined(_OPENMP)
      int tid = use_omp ? omp_get_thread_num() : 0;
#else
      int tid = 0;
#endif
      int out_col_start = j * (1 + d_proj);
      const float* __restrict__ x_col = x.col(j).data();
      std::memcpy(E.col(out_col_start).data(), x_col, static_cast<size_t>(B) * sizeof(float));

      auto& Z_buf = thread_Z_buf[tid];
      const float* __restrict__ om_col = omega.val.col(j).data();
      const float* __restrict__ bp_col = b_phase.val.col(j).data();
      for (int k = 0; k < k_freq; ++k) {
        const float two_pi_om = TWO_PI_F * om_col[k];
        const float b_ph = bp_col[k];
        float* __restrict__ z_col = Z_buf.col(k).data();
        for (int i = 0; i < B; ++i) {
          z_col[i] = two_pi_om * x_col[i] + b_ph;
        }
      }
      if (B == Z_buf.rows()) {
        evofe::nn::vcos_f32(B * k_freq, Z_buf.data(), Z_buf.data());
      } else {
        for (int k = 0; k < k_freq; ++k) {
          evofe::nn::vcos_f32(B, Z_buf.col(k).data(), Z_buf.col(k).data());
        }
      }

      // Register-fused U = Z * W_j + beta_j
      const float* __restrict__ bt_col = beta_proj.val.col(j).data();
      if (d_proj == 4) {
        float* __restrict__ out0 = E.col(out_col_start + 1).data();
        float* __restrict__ out1 = E.col(out_col_start + 2).data();
        float* __restrict__ out2 = E.col(out_col_start + 3).data();
        float* __restrict__ out3 = E.col(out_col_start + 4).data();
        const float b0 = bt_col[0], b1 = bt_col[1], b2 = bt_col[2], b3 = bt_col[3];
        for (int i = 0; i < B; ++i) {
          out0[i] = b0;
          out1[i] = b1;
          out2[i] = b2;
          out3[i] = b3;
        }
        const Eigen::MatrixXf& Wj = W_proj[j].val;
        for (int k = 0; k < k_freq; ++k) {
          const float w0 = Wj(k, 0), w1 = Wj(k, 1), w2 = Wj(k, 2), w3 = Wj(k, 3);
          const float* __restrict__ z_col = Z_buf.col(k).data();
          for (int i = 0; i < B; ++i) {
            const float z = z_col[i];
            out0[i] += w0 * z;
            out1[i] += w1 * z;
            out2[i] += w2 * z;
            out3[i] += w3 * z;
          }
        }
      } else {
        for (int c = 0; c < d_proj; ++c) {
          float b_val = bt_col[c];
          float* __restrict__ out_col = E.col(out_col_start + 1 + c).data();
          for (int i = 0; i < B; ++i) {
            out_col[i] = b_val;
          }
          for (int k = 0; k < k_freq; ++k) {
            float w_val = W_proj[j].val(k, c);
            const float* __restrict__ z_col = Z_buf.col(k).data();
            for (int i = 0; i < B; ++i) {
              out_col[i] += w_val * z_col[i];
            }
          }
        }
      }
    }
  }

  // Forward pass without caching (allocates temporary buffer when workspace not provided)
  Eigen::MatrixXf forward_nocache(const Eigen::Ref<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>& x) const {
    int B = static_cast<int>(x.rows());
    int out_dim = total_out_dim();
    Eigen::MatrixXf E(B, out_dim);
    std::vector<Eigen::MatrixXf> local_Z_buf;
    forward_nocache(x, E, local_Z_buf);
    return E;
  }

  // Backward pass through PBLD and Adam parameter update (zero inner-loop heap allocations)
  void backward_and_update(const Eigen::Ref<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>& x,
                           const Eigen::Ref<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>& grad_E,
                           const std::vector<Eigen::MatrixXf>& cache_Z,
                           const std::vector<Eigen::MatrixXf>& cache_Theta,
                           std::vector<Eigen::MatrixXf>& grad_W_tls,
                           std::vector<Eigen::MatrixXf>& grad_Z_tls,
                           std::vector<Eigen::MatrixXf>& grad_Th_tls,
                           double lr, double beta1, double beta2, double eps,
                           double b1_corr, double b2_corr,
                           double wd_step = 0.0) {
    int B = static_cast<int>(x.rows());

    // PyTabKit PBLD learning-rate multipliers: 0.1 * lr for omega/b_phase/beta_proj, 0.25 * lr for W_proj
    float alpha_embed = static_cast<float>((0.1 * lr) * std::sqrt(b2_corr) / b1_corr);
    float eps_scaled = static_cast<float>(eps * std::sqrt(b2_corr));
    float b1_f = static_cast<float>(beta1);
    float one_m_b1 = static_cast<float>(1.0 - beta1);
    float b2_f = static_cast<float>(beta2);
    float one_m_b2 = static_cast<float>(1.0 - beta2);
    constexpr float TWO_PI_F = static_cast<float>(2.0 * M_PI);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_features >= 2 && static_cast<size_t>(B) * static_cast<size_t>(n_features) * static_cast<size_t>(k_freq) >= 16384u)
#endif
    for (int j = 0; j < n_features; ++j) {
#if defined(_OPENMP)
      int tid = omp_get_thread_num();
#else
      int tid = 0;
#endif
      auto& grad_W = grad_W_tls[tid];
      auto& grad_Th = grad_Th_tls[tid];

      int out_col_start = j * (1 + d_proj);

      // 1. grad_beta = sum(grad_U) and update beta_proj in contiguous column j
      float* __restrict__ bt_val = beta_proj.val.col(j).data();
      float* __restrict__ bt_m = beta_proj.m.col(j).data();
      float* __restrict__ bt_v = beta_proj.v.col(j).data();

      if (d_proj == 4) {
        const float* __restrict__ u0 = grad_E.col(out_col_start + 1).data();
        const float* __restrict__ u1 = grad_E.col(out_col_start + 2).data();
        const float* __restrict__ u2 = grad_E.col(out_col_start + 3).data();
        const float* __restrict__ u3 = grad_E.col(out_col_start + 4).data();

        float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
        for (int i = 0; i < B; ++i) {
          sb0 += u0[i];
          sb1 += u1[i];
          sb2 += u2[i];
          sb3 += u3[i];
        }
        evofe::nn::adam_scalar_step(bt_val[0], bt_m[0], bt_v[0], sb0, alpha_embed, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2);
        evofe::nn::adam_scalar_step(bt_val[1], bt_m[1], bt_v[1], sb1, alpha_embed, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2);
        evofe::nn::adam_scalar_step(bt_val[2], bt_m[2], bt_v[2], sb2, alpha_embed, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2);
        evofe::nn::adam_scalar_step(bt_val[3], bt_m[3], bt_v[3], sb3, alpha_embed, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2);

        // 2. Single-pass grad_W = cache_Z[j]^T * grad_U
        for (int k = 0; k < k_freq; ++k) {
          const float* __restrict__ z_col = cache_Z[j].col(k).data();
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          for (int i = 0; i < B; ++i) {
            const float z = z_col[i];
            d0 += z * u0[i];
            d1 += z * u1[i];
            d2 += z * u2[i];
            d3 += z * u3[i];
          }
          grad_W(k, 0) = d0;
          grad_W(k, 1) = d1;
          grad_W(k, 2) = d2;
          grad_W(k, 3) = d3;
        }

        // 3. Fused sin(Theta) + grad_Z + grad_Th + b_phase + omega update (using pre-update W_proj)
        if (B == cache_Theta[j].rows()) {
          evofe::nn::vsin_f32(B * k_freq, cache_Theta[j].data(), grad_Th.data());
        } else {
          for (int k = 0; k < k_freq; ++k) {
            evofe::nn::vsin_f32(B, cache_Theta[j].col(k).data(), grad_Th.col(k).data());
          }
        }

        const float* __restrict__ x_col = x.col(j).data();
        float* __restrict__ bp_val = b_phase.val.col(j).data();
        float* __restrict__ bp_m = b_phase.m.col(j).data();
        float* __restrict__ bp_v = b_phase.v.col(j).data();
        float* __restrict__ om_val = omega.val.col(j).data();
        float* __restrict__ om_m = omega.m.col(j).data();
        float* __restrict__ om_v = omega.v.col(j).data();
        const Eigen::MatrixXf& Wj = W_proj[j].val;

        for (int k = 0; k < k_freq; ++k) {
          const float w0 = Wj(k, 0), w1 = Wj(k, 1), w2 = Wj(k, 2), w3 = Wj(k, 3);
          const float* __restrict__ sin_col = grad_Th.col(k).data();
          float sum_b = 0.0f;
          float dot_om = 0.0f;
          for (int i = 0; i < B; ++i) {
            const float gz = w0 * u0[i] + w1 * u1[i] + w2 * u2[i] + w3 * u3[i];
            const float gth = -gz * sin_col[i];
            sum_b += gth;
            dot_om += x_col[i] * gth;
          }
          evofe::nn::adam_scalar_step(
              bp_val[k], bp_m[k], bp_v[k],
              sum_b, alpha_embed, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2);
          evofe::nn::adam_scalar_step(
              om_val[k], om_m[k], om_v[k],
              TWO_PI_F * dot_om, alpha_embed, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2);
        }

        W_proj[j].update_serial_wd_step(grad_W, 0.25 * lr, beta1, beta2, eps, b1_corr, b2_corr, wd_step);
      } else {
        auto& grad_Z = grad_Z_tls[tid];
        for (int c = 0; c < d_proj; ++c) {
          const float* u_col = grad_E.col(out_col_start + 1 + c).data();
          float sum = 0.0f;
          for (int i = 0; i < B; ++i) sum += u_col[i];
          evofe::nn::adam_scalar_step(
              bt_val[c], bt_m[c], bt_v[c],
              sum, alpha_embed, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2);
        }

        for (int c = 0; c < d_proj; ++c) {
          const float* u_col = grad_E.col(out_col_start + 1 + c).data();
          for (int k = 0; k < k_freq; ++k) {
            const float* z_col = cache_Z[j].col(k).data();
            float dot = 0.0f;
            for (int i = 0; i < B; ++i) {
              dot += z_col[i] * u_col[i];
            }
            grad_W(k, c) = dot;
          }
        }

        for (int k = 0; k < k_freq; ++k) {
          float* gz_col = grad_Z.col(k).data();
          for (int i = 0; i < B; ++i) gz_col[i] = 0.0f;
          for (int c = 0; c < d_proj; ++c) {
            float w_val = W_proj[j].val(k, c);
            const float* u_col = grad_E.col(out_col_start + 1 + c).data();
            for (int i = 0; i < B; ++i) {
              gz_col[i] += w_val * u_col[i];
            }
          }
        }

        W_proj[j].update_serial_wd_step(grad_W, 0.25 * lr, beta1, beta2, eps, b1_corr, b2_corr, wd_step);

        if (B == cache_Theta[j].rows()) {
          evofe::nn::vsin_f32(B * k_freq, cache_Theta[j].data(), grad_Th.data());
        } else {
          for (int k = 0; k < k_freq; ++k) {
            evofe::nn::vsin_f32(B, cache_Theta[j].col(k).data(), grad_Th.col(k).data());
          }
        }
        float* bp_val = b_phase.val.col(j).data();
        float* bp_m = b_phase.m.col(j).data();
        float* bp_v = b_phase.v.col(j).data();
        for (int k = 0; k < k_freq; ++k) {
          const float* gz_col = grad_Z.col(k).data();
          float* gth_col = grad_Th.col(k).data();
          float sum_b = 0.0f;
          for (int i = 0; i < B; ++i) {
            float gth = -gz_col[i] * gth_col[i];
            gth_col[i] = gth;
            sum_b += gth;
          }
          evofe::nn::adam_scalar_step(
              bp_val[k], bp_m[k], bp_v[k],
              sum_b, alpha_embed, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2);
        }

        const float* x_col = x.col(j).data();
        float* om_val = omega.val.col(j).data();
        float* om_m = omega.m.col(j).data();
        float* om_v = omega.v.col(j).data();
        for (int k = 0; k < k_freq; ++k) {
          const float* gth_col = grad_Th.col(k).data();
          float dot = 0.0f;
          for (int i = 0; i < B; ++i) {
            dot += x_col[i] * gth_col[i];
          }
          float g_om = TWO_PI_F * dot;
          evofe::nn::adam_scalar_step(
              om_val[k], om_m[k], om_v[k],
              g_om, alpha_embed, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2);
        }
      }
    }
  }
};

// Pre-allocated workspace for training (FP32, eliminates inner-loop allocations)
struct TrainWorkspace {
  // PBLD caches
  std::vector<Eigen::MatrixXf> cache_Z;
  std::vector<Eigen::MatrixXf> cache_Theta;

  // Thread-local PBLD backward buffers to eliminate inner-loop heap allocations
  std::vector<Eigen::MatrixXf> grad_W_tls;
  std::vector<Eigen::MatrixXf> grad_Z_tls;
  std::vector<Eigen::MatrixXf> grad_Th_tls;

  // PBLD output
  Eigen::MatrixXf E;
  // MLP forward caches
  Eigen::MatrixXf H0, A1, H1, A2, H2, A3, H3, Out;
  // MLP backward
  Eigen::MatrixXf grad_out, P;
  Eigen::MatrixXf grad_W4, grad_b4, delta3;
  Eigen::MatrixXf grad_W3, grad_b3, grad_act_a3, delta2;
  Eigen::MatrixXf grad_W2, grad_b2, grad_act_a2, delta1;
  Eigen::MatrixXf grad_W1, grad_b1, grad_act_a1, delta0;
  Eigen::MatrixXf grad_scale, delta_E;
  std::vector<uint8_t> drop_mask1, drop_mask2, drop_mask3;

  // Shuffled dataset (avoid per-batch row copies)
  Eigen::MatrixXf X_shuf, Y_shuf;

  void allocate(int max_B, int D, int out_dim, int hidden_dim, int embed_dim, int n_features, int k_freq, int d_proj, int N, int max_threads = 1) {
    // PBLD caches
    cache_Z.resize(n_features);
    cache_Theta.resize(n_features);
    for (int j = 0; j < n_features; ++j) {
      cache_Z[j].resize(max_B, k_freq);
      cache_Theta[j].resize(max_B, k_freq);
    }

    // Thread-local backward buffers
    grad_W_tls.resize(max_threads);
    grad_Z_tls.resize(max_threads);
    grad_Th_tls.resize(max_threads);
    for (int t = 0; t < max_threads; ++t) {
      grad_W_tls[t].resize(k_freq, d_proj);
      grad_Z_tls[t].resize(max_B, k_freq);
      grad_Th_tls[t].resize(max_B, k_freq);
    }

    // Batch data — not needed when using shuffled dataset views
    E.resize(max_B, embed_dim);

    // MLP forward
    H0.resize(max_B, embed_dim);
    A1.resize(max_B, hidden_dim);
    H1.resize(max_B, hidden_dim);
    A2.resize(max_B, hidden_dim);
    H2.resize(max_B, hidden_dim);
    A3.resize(max_B, hidden_dim);
    H3.resize(max_B, hidden_dim);
    Out.resize(max_B, out_dim);

    // Loss/gradient
    grad_out.resize(max_B, out_dim);
    P.resize(max_B, out_dim);

    // MLP backward
    grad_W4.resize(hidden_dim, out_dim);
    grad_b4.resize(1, out_dim);
    delta3.resize(max_B, hidden_dim);
    grad_W3.resize(hidden_dim, hidden_dim);
    grad_b3.resize(1, hidden_dim);
    grad_act_a3.resize(1, hidden_dim);
    delta2.resize(max_B, hidden_dim);
    grad_W2.resize(hidden_dim, hidden_dim);
    grad_b2.resize(1, hidden_dim);
    grad_act_a2.resize(1, hidden_dim);
    delta1.resize(max_B, hidden_dim);
    grad_W1.resize(embed_dim, hidden_dim);
    grad_b1.resize(1, hidden_dim);
    grad_act_a1.resize(1, hidden_dim);
    delta0.resize(max_B, embed_dim);
    grad_scale.resize(1, embed_dim);
    delta_E.resize(max_B, embed_dim);
    const size_t mask_sz = static_cast<size_t>(max_B) * static_cast<size_t>(hidden_dim);
    drop_mask1.assign(mask_sz, 1u);
    drop_mask2.assign(mask_sz, 1u);
    drop_mask3.assign(mask_sz, 1u);

    // Shuffled dataset
    X_shuf.resize(N, D);
    Y_shuf.resize(N, out_dim);
  }
};

// Complete RealMLP Model (FP32 GEMM/Activation Core + FP64 Standardization/Output)
class RealMLPModel {
public:
  std::string task;
  int n_features;
  int output_dim;
  int hidden_dim;
  bool is_classification;
  bool smooth_clip;

  double y_mean;
  double y_std;

  Eigen::VectorXd x_mean;
  Eigen::VectorXd x_std;

  PBLDEmbedder embedder;
  AdamParam front_scale;
  AdamParam W1, b1, act_a1;
  AdamParam W2, b2, act_a2;
  AdamParam W3, b3, act_a3;
  AdamParam W4, b4;

  RealMLPModel() : task("regression"), n_features(0), output_dim(1), hidden_dim(256),
                   is_classification(false), smooth_clip(true), y_mean(0.0), y_std(1.0) {}

  void init(int n_feat, int out_dim, const std::string& t_name, int seed = 42, int h_dim = 256) {
    task = t_name;
    is_classification = (task == "classification" || task == "multiclass");
    smooth_clip = true;
    n_features = n_feat;
    output_dim = out_dim;
    hidden_dim = h_dim;

    x_mean = Eigen::VectorXd::Zero(n_features);
    x_std = Eigen::VectorXd::Ones(n_features);

    std::mt19937 rng(static_cast<unsigned int>(seed));
    embedder.init(n_features, rng, 16, 4, 0.1);

    int in_dim = embedder.total_out_dim();

    front_scale.init(1, in_dim);
    front_scale.val.setOnes();

    auto init_linear = [&](AdamParam& W, AdamParam& b, int fan_in, int fan_out, bool zero_init = false) {
      W.init(fan_in, fan_out);
      b.init(1, fan_out);
      if (zero_init) {
        W.val.setZero();
        b.val.setZero();
      } else {
        std::normal_distribution<double> dist(0.0, 1.0);
        for (int r = 0; r < fan_in; ++r) {
          for (int c = 0; c < fan_out; ++c) {
            W.val(r, c) = static_cast<float>(dist(rng));
          }
        }
        b.val.setZero();
      }
    };

    init_linear(W1, b1, in_dim, hidden_dim, false);
    init_linear(W2, b2, hidden_dim, hidden_dim, false);
    init_linear(W3, b3, hidden_dim, hidden_dim, false);
    init_linear(W4, b4, hidden_dim, output_dim, true);

    act_a1.init(1, hidden_dim); act_a1.val.setOnes();
    act_a2.init(1, hidden_dim); act_a2.val.setOnes();
    act_a3.init(1, hidden_dim); act_a3.val.setOnes();
  }

  ActType act_type() const noexcept {
    return is_classification ? ActType::SELU : ActType::Mish;
  }

  // Shared downstream MLP pass from pre-activation A1 -> Out (parametric activation + optional training dropout)
  void forward_from_a1(const Eigen::MatrixXf& A1, int cur_B,
                       Eigen::MatrixXf& H1, Eigen::MatrixXf& A2, Eigen::MatrixXf& H2,
                       Eigen::MatrixXf& A3, Eigen::MatrixXf& H3,
                       Eigen::MatrixXf& Out,
                       float p_drop = 0.0f,
                       uint32_t drop_seed = 0u,
                       uint8_t* mask1 = nullptr,
                       uint8_t* mask2 = nullptr,
                       uint8_t* mask3 = nullptr) const {
    float inv_sqrt_hidden = 1.0f / std::sqrt(static_cast<float>(std::max(1, hidden_dim)));
    ActType act = act_type();

    apply_parametric_act_fwd(A1.topRows(cur_B), b1.val, act_a1.val, H1.topRows(cur_B), act,
                             p_drop, drop_seed ^ 0x11111111u, mask1);

    gemm_f32(false, false, cur_B, hidden_dim, hidden_dim, H1, W2.val, A2, inv_sqrt_hidden);
    apply_parametric_act_fwd(A2.topRows(cur_B), b2.val, act_a2.val, H2.topRows(cur_B), act,
                             p_drop, drop_seed ^ 0x22222222u, mask2);

    gemm_f32(false, false, cur_B, hidden_dim, hidden_dim, H2, W3.val, A3, inv_sqrt_hidden);
    apply_parametric_act_fwd(A3.topRows(cur_B), b3.val, act_a3.val, H3.topRows(cur_B), act,
                             p_drop, drop_seed ^ 0x33333333u, mask3);

    gemm_f32(false, false, cur_B, output_dim, hidden_dim, H3, W4.val, Out, inv_sqrt_hidden);
    Out.topRows(cur_B).rowwise() += b4.val.row(0);
  }

  // Forward pass through MLP — writes into pre-allocated FP32 workspace (dispatches sgemm to Apple AMX)
  void forward_mlp(const Eigen::MatrixXf& E, int cur_B,
                   Eigen::MatrixXf& H0, Eigen::MatrixXf& A1, Eigen::MatrixXf& H1,
                   Eigen::MatrixXf& A2, Eigen::MatrixXf& H2,
                   Eigen::MatrixXf& A3, Eigen::MatrixXf& H3,
                   Eigen::MatrixXf& Out,
                   float p_drop = 0.0f,
                   uint32_t drop_seed = 0u,
                   uint8_t* mask1 = nullptr,
                   uint8_t* mask2 = nullptr,
                   uint8_t* mask3 = nullptr) const {
    int embed_d = static_cast<int>(E.cols());
    float inv_sqrt_w1 = 1.0f / std::sqrt(static_cast<float>(std::max(1, embed_d)));

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (embed_d >= 4 && static_cast<size_t>(cur_B) * static_cast<size_t>(embed_d) >= 32768u)
#endif
    for (int c = 0; c < embed_d; ++c) {
      float sc = front_scale.val(0, c);
      const float* e_col = E.col(c).data();
      float* h0_col = H0.col(c).data();
      for (int r = 0; r < cur_B; ++r) {
        h0_col[r] = e_col[r] * sc;
      }
    }

    gemm_f32(false, false, cur_B, hidden_dim, embed_d, H0, W1.val, A1, inv_sqrt_w1);
    forward_from_a1(A1, cur_B, H1, A2, H2, A3, H3, Out, p_drop, drop_seed, mask1, mask2, mask3);
  }

  // Shared output-head postprocessing (destandardization / sigmoid / softmax, NaN/Inf safe)
  static void logits_to_preds(const Eigen::MatrixXf& Out, int N,
                              const std::string& task_name, int out_dim,
                              double ym_val, double ys_val,
                              Eigen::MatrixXd& out_preds,
                              int row_offset = 0) {
    if (N <= 0) return;
    if (task_name == "regression") {
      double ys = (std::isfinite(ys_val) && ys_val > 1e-8) ? ys_val : 1.0;
      double ym = std::isfinite(ym_val) ? ym_val : 0.0;
      const float* __restrict__ o0 = Out.col(0).data();
      double* __restrict__ p0 = out_preds.col(0).data() + row_offset;
      for (int i = 0; i < N; ++i) {
        const double raw = static_cast<double>(o0[i]);
        const double z = std::isfinite(raw) ? std::clamp(raw, -50.0, 50.0) : 0.0;
        p0[i] = z * ys + ym;
      }
    } else if (task_name == "classification") {
      const float* __restrict__ o0 = Out.col(0).data();
      double* __restrict__ p0 = out_preds.col(0).data() + row_offset;
      for (int i = 0; i < N; ++i) {
        const double raw = static_cast<double>(o0[i]);
        const double z = std::isfinite(raw) ? std::clamp(raw, -30.0, 30.0) : 0.0;
        p0[i] = 1.0 / (1.0 + std::exp(-z));
      }
    } else {
      const double unif = 1.0 / static_cast<double>(std::max(1, out_dim));
      for (int i = 0; i < N; ++i) {
        const double raw0 = static_cast<double>(Out(i, 0));
        double max_val = std::isfinite(raw0) ? std::clamp(raw0, -50.0, 50.0) : 0.0;
        for (int c = 1; c < out_dim; ++c) {
          const double raw = static_cast<double>(Out(i, c));
          const double v = std::isfinite(raw) ? std::clamp(raw, -50.0, 50.0) : 0.0;
          if (v > max_val) max_val = v;
        }
        double sum_exp = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          const double raw = static_cast<double>(Out(i, c));
          const double v = std::isfinite(raw) ? std::clamp(raw, -50.0, 50.0) : 0.0;
          const double ep = std::exp(v - max_val);
          out_preds(row_offset + i, c) = ep;
          sum_exp += ep;
        }
        if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
          const double inv_sum = 1.0 / sum_exp;
          for (int c = 0; c < out_dim; ++c) {
            out_preds(row_offset + i, c) *= inv_sum;
          }
        } else {
          for (int c = 0; c < out_dim; ++c) {
            out_preds(row_offset + i, c) = unif;
          }
        }
      }
    }
  }

  // Evaluate forward prediction in-place into workspace buffers and out_preds without dynamic heap allocation
  template <typename WorkspaceType>
  void forward_predict_inplace(
      const Eigen::MatrixXf& E_in,
      int N,
      const std::string& task_name,
      int out_dim,
      double ym_val,
      double ys_val,
      WorkspaceType& ws,
      Eigen::MatrixXd& out_preds) const {
    forward_mlp(E_in, N, ws.H0, ws.A1, ws.H1, ws.A2, ws.H2, ws.A3, ws.H3, ws.Out);
    logits_to_preds(ws.Out, N, task_name, out_dim, ym_val, ys_val, out_preds);
  }

  template <typename WorkspaceType>
  void forward_predict_inplace(
      const Eigen::MatrixXf& E_in,
      int N,
      WorkspaceType& ws,
      Eigen::MatrixXd& out_preds) const {
    forward_predict_inplace(E_in, N, task, output_dim, y_mean, y_std, ws, out_preds);
  }

  // Standardized prediction helper (L3-cache chunked to cap memory at <= 2048 rows)
  Eigen::MatrixXd predict_standardized(const Eigen::Ref<const Eigen::MatrixXf>& X_norm) const {
    const int N_total = static_cast<int>(X_norm.rows());
    if (N_total <= 0) return Eigen::MatrixXd(0, output_dim);
    constexpr int CHUNK_ROWS = 2048;
    const int cap = std::min(N_total, CHUNK_ROWS);
    const int embed_dim = embedder.total_out_dim();

    Eigen::MatrixXf E(cap, embed_dim);
    std::vector<Eigen::MatrixXf> local_Z_buf;
    Eigen::MatrixXf H0(cap, embed_dim), A1(cap, hidden_dim), H1(cap, hidden_dim);
    Eigen::MatrixXf A2(cap, hidden_dim), H2(cap, hidden_dim), A3(cap, hidden_dim), H3(cap, hidden_dim);
    Eigen::MatrixXf Out(cap, output_dim);
    Eigen::MatrixXd result(N_total, output_dim);

    for (int start = 0; start < N_total; start += cap) {
      const int cur_B = std::min(cap, N_total - start);
      embedder.forward_nocache(X_norm.middleRows(start, cur_B), E, local_Z_buf);
      forward_mlp(E, cur_B, H0, A1, H1, A2, H2, A3, H3, Out);
      logits_to_preds(Out, cur_B, task, output_dim, y_mean, y_std, result, start);
    }
    return result;
  }

  // Full prediction on test data (bounded-memory L3-chunked standardization + MLP forward)
  Eigen::MatrixXd predict(const Eigen::Ref<const Eigen::MatrixXd>& X_raw, bool normalize_input = true) const {
    if (n_features > 0 && X_raw.cols() != n_features) {
      Rcpp::stop("Input matrix column count does not match model n_features.");
    }
    const int N_total = static_cast<int>(X_raw.rows());
    const int D = static_cast<int>(X_raw.cols());
    if (N_total <= 0) return Eigen::MatrixXd(0, output_dim);

    constexpr int CHUNK_ROWS = 2048;
    const int cap = std::min(N_total, CHUNK_ROWS);
    const int embed_dim = embedder.total_out_dim();
    const bool do_norm = (normalize_input && x_mean.size() == D && x_std.size() == D);

    Eigen::VectorXd x_inv_std;
    if (do_norm) {
      x_inv_std.resize(D);
      for (int j = 0; j < D; ++j) {
        const double s = x_std(j);
        x_inv_std(j) = (s < 1e-5 || !std::isfinite(s)) ? 1.0 : (1.0 / s);
      }
    }

    Eigen::MatrixXf X_chunk(cap, D);
    Eigen::MatrixXf E(cap, embed_dim);
    std::vector<Eigen::MatrixXf> local_Z_buf;
    Eigen::MatrixXf H0(cap, embed_dim), A1(cap, hidden_dim), H1(cap, hidden_dim);
    Eigen::MatrixXf A2(cap, hidden_dim), H2(cap, hidden_dim), A3(cap, hidden_dim), H3(cap, hidden_dim);
    Eigen::MatrixXf Out(cap, output_dim);
    Eigen::MatrixXd result(N_total, output_dim);
    const bool is_col_contig = (X_raw.innerStride() == 1);
    const size_t raw_stride = static_cast<size_t>(X_raw.outerStride());
    const double* raw_base = X_raw.data();

    for (int start = 0; start < N_total; start += cap) {
      const int cur_B = std::min(cap, N_total - start);
      if (do_norm) {
        if (is_col_contig) {
          for (int j = 0; j < D; ++j) {
            const double* __restrict__ src_col = raw_base + static_cast<size_t>(j) * raw_stride + start;
            float* __restrict__ dst_col = X_chunk.col(j).data();
            const double m = x_mean(j);
            const double inv_s = x_inv_std(j);
            if (smooth_clip) {
              for (int i = 0; i < cur_B; ++i) {
                const double v = src_col[i];
                dst_col[i] = std::isfinite(v) ? smooth_clip_3_f32((v - m) * inv_s) : 0.0f;
              }
            } else {
              for (int i = 0; i < cur_B; ++i) {
                const double v = src_col[i];
                dst_col[i] = std::isfinite(v)
                    ? static_cast<float>(std::clamp((v - m) * inv_s, -30.0, 30.0))
                    : 0.0f;
              }
            }
          }
        } else {
          for (int j = 0; j < D; ++j) {
            float* __restrict__ dst_col = X_chunk.col(j).data();
            const double m = x_mean(j);
            const double inv_s = x_inv_std(j);
            if (smooth_clip) {
              for (int i = 0; i < cur_B; ++i) {
                const double v = X_raw(start + i, j);
                dst_col[i] = std::isfinite(v) ? smooth_clip_3_f32((v - m) * inv_s) : 0.0f;
              }
            } else {
              for (int i = 0; i < cur_B; ++i) {
                const double v = X_raw(start + i, j);
                dst_col[i] = std::isfinite(v)
                    ? static_cast<float>(std::clamp((v - m) * inv_s, -30.0, 30.0))
                    : 0.0f;
              }
            }
          }
        }
      } else {
        for (int j = 0; j < D; ++j) {
          float* __restrict__ dst_col = X_chunk.col(j).data();
          for (int i = 0; i < cur_B; ++i) {
            const double v = X_raw(start + i, j);
            dst_col[i] = std::isfinite(v) ? static_cast<float>(v) : 0.0f;
          }
        }
      }

      embedder.forward_nocache(X_chunk.topRows(cur_B), E, local_Z_buf);
      forward_mlp(E, cur_B, H0, A1, H1, A2, H2, A3, H3, Out);
      logits_to_preds(Out, cur_B, task, output_dim, y_mean, y_std, result, start);
    }
    return result;
  }

  // Compute feature importances via Mean Occlusion in PBLD Embedding Space using pre-allocated workspace
  // and incremental delta-A1 updates across features.
  std::vector<double> compute_importances(
      const Eigen::Ref<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>& X_eval,
      const std::vector<double>& y_eval,
      FeatureImportanceWorkspace& ws,
      int threads = 1) const {

    int D = n_features;
    std::vector<double> imp(D, 1.0 / std::max(1, D));
    int N_eval = static_cast<int>(X_eval.rows());
    if (D <= 0 || N_eval <= 0 || static_cast<int>(y_eval.size()) < N_eval) {
      return imp;
    }

    int embed_dim = embedder.total_out_dim();
    int d_proj = embedder.d_proj;
    int k_freq = embedder.k_freq;
    int block_width = 1 + d_proj;

    int omp_nt = evofe::clamp_omp_threads(threads);
    int n_t_imp = (omp_nt > 1 && D >= 2 && N_eval >= 64) ? std::min(omp_nt, D) : 1;
    int need_z_bufs = 1;
#ifdef _OPENMP
    need_z_bufs = std::max(1, omp_get_max_threads());
#endif
    int need_tls = std::max(need_z_bufs, n_t_imp);

    if (ws.E_base.rows() < N_eval || ws.E_base.cols() < embed_dim ||
        ws.A1_base.rows() < N_eval || ws.A1_base.cols() < hidden_dim ||
        ws.E_zero.rows() < block_width || ws.E_zero.cols() < D ||
        ws.base_preds.rows() < N_eval || ws.base_preds.cols() < output_dim ||
        static_cast<int>(ws.thread_Z_buf.size()) < need_z_bufs ||
        static_cast<int>(ws.imp_tls.size()) < need_tls) {
      ws.allocate(N_eval, D, output_dim, hidden_dim, embed_dim, d_proj, k_freq, need_tls);
    }

    // 1. Precompute base embedding -> H0 -> A1_base and baseline predictions
    embedder.forward_nocache(X_eval, ws.E_base, ws.thread_Z_buf);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (embed_dim >= 4 && static_cast<size_t>(N_eval) * static_cast<size_t>(embed_dim) >= 32768u)
#endif
    for (int c = 0; c < embed_dim; ++c) {
      float sc = front_scale.val(0, c);
      const float* e_col = ws.E_base.col(c).data();
      float* h0_col = ws.H0.col(c).data();
      for (int r = 0; r < N_eval; ++r) {
        h0_col[r] = e_col[r] * sc;
      }
    }
    float inv_sqrt_w1 = 1.0f / std::sqrt(static_cast<float>(std::max(1, embed_dim)));
    gemm_f32(false, false, N_eval, hidden_dim, embed_dim, ws.H0, W1.val, ws.A1_base, inv_sqrt_w1);
    auto& buf0 = ws.imp_tls[0];
    forward_from_a1(ws.A1_base, N_eval, buf0.H1, buf0.A2, buf0.H2, buf0.A3, buf0.H3, buf0.Out);
    logits_to_preds(buf0.Out, N_eval, task, output_dim, y_mean, y_std, ws.base_preds);
    double base_loss = evofe::nn::compute_occlusion_loss(ws.base_preds, y_eval.data(), N_eval, output_dim, task);

    // 2. Precompute zero-feature embedding for all features into contiguous ws.E_zero ((1 + d_proj) x D)
    std::vector<float> cos_b(std::max(1, k_freq));
    for (int j = 0; j < D; ++j) {
      ws.E_zero(0, j) = 0.0f;
      evofe::nn::vcos_f32(k_freq, embedder.b_phase.val.col(j).data(), cos_b.data());
      for (int c = 0; c < d_proj; ++c) {
        float dot = 0.0f;
        const float* w_col = embedder.W_proj[j].val.col(c).data();
        for (int k = 0; k < k_freq; ++k) {
          dot += cos_b[k] * w_col[k];
        }
        ws.E_zero(1 + c, j) = dot + embedder.beta_proj.val(c, j);
      }
    }

    // 3. Incremental delta-A1 occlusion across features (parallelized across features)
#if defined(_OPENMP)
#pragma omp parallel num_threads(n_t_imp) if (n_t_imp > 1)
#endif
    {
#if defined(_OPENMP)
      int tid = omp_get_thread_num();
#else
      int tid = 0;
#endif
      auto& buf = ws.imp_tls[tid];
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int j = 0; j < D; ++j) {
        int out_col_start = j * block_width;
        for (int u = 0; u < block_width; ++u) {
          float hz_u = ws.E_zero(u, j) * front_scale.val(0, out_col_start + u);
          const float* h0_col = ws.H0.col(out_col_start + u).data();
          float* d_col = buf.Delta_H0.col(u).data();
          for (int i = 0; i < N_eval; ++i) {
            d_col[i] = hz_u - h0_col[i];
          }
        }

        if (buf.A1.rows() == N_eval && ws.A1_base.rows() == N_eval) {
          std::memcpy(buf.A1.data(), ws.A1_base.data(),
                      static_cast<size_t>(N_eval) * static_cast<size_t>(hidden_dim) * sizeof(float));
        } else {
          buf.A1.topRows(N_eval).noalias() = ws.A1_base.topRows(N_eval);
        }
        gemm_f32_raw(false, false, N_eval, hidden_dim, block_width,
                     buf.Delta_H0.data(), static_cast<int>(buf.Delta_H0.outerStride()),
                     W1.val.data() + out_col_start, static_cast<int>(W1.val.outerStride()),
                     buf.A1.data(), static_cast<int>(buf.A1.outerStride()),
                     inv_sqrt_w1, 1.0f);

        forward_from_a1(buf.A1, N_eval, buf.H1, buf.A2, buf.H2, buf.A3, buf.H3, buf.Out);
        logits_to_preds(buf.Out, N_eval, task, output_dim, y_mean, y_std, buf.preds);
        double loss_occ = evofe::nn::compute_occlusion_loss(buf.preds, y_eval.data(), N_eval, output_dim, task);
        double pred_shift = (buf.preds.topRows(N_eval) - ws.base_preds.topRows(N_eval)).cwiseAbs().mean();
        imp[j] = std::max(0.0, loss_occ - base_loss) + 0.1 * pred_shift;
      }
    }

    // 4. Normalize importances to sum to 1.0
    double sum_imp = 0.0;
    for (double v : imp) sum_imp += v;
    if (sum_imp > 1e-12 && std::isfinite(sum_imp)) {
      for (int j = 0; j < D; ++j) imp[j] /= sum_imp;
    } else {
      std::fill(imp.begin(), imp.end(), 1.0 / D);
    }

    return imp;
  }

  std::vector<double> compute_importances(
      const Eigen::Ref<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>& X_eval,
      const std::vector<double>& y_eval) const {
    FeatureImportanceWorkspace ws;
    return compute_importances(X_eval, y_eval, ws, 1);
  }

  // Fallback overload if called without arguments
  std::vector<double> compute_importances() const {
    return std::vector<double>(n_features, 1.0 / std::max(1, n_features));
  }

  struct StateSnapshot {
    Eigen::MatrixXf W1;
    Eigen::VectorXf b1;
    Eigen::VectorXf act_a1;
    Eigen::MatrixXf W2;
    Eigen::VectorXf b2;
    Eigen::VectorXf act_a2;
    Eigen::MatrixXf W3;
    Eigen::VectorXf b3;
    Eigen::VectorXf act_a3;
    Eigen::MatrixXf W4;
    Eigen::VectorXf b4;
    // Embedder weights and normalization parameters
    Eigen::MatrixXf embedder_omega;
    Eigen::MatrixXf embedder_b_phase;
    std::vector<Eigen::MatrixXf> embedder_W_proj;
    Eigen::MatrixXf embedder_beta_proj;
    Eigen::MatrixXf front_scale;
    Eigen::VectorXd x_mean;
    Eigen::VectorXd x_std;

    void capture_from(const RealMLPModel& m) {
      embedder_omega = m.embedder.omega.val;
      embedder_b_phase = m.embedder.b_phase.val;
      embedder_W_proj.resize(m.embedder.W_proj.size());
      for (size_t i = 0; i < m.embedder.W_proj.size(); ++i) {
        embedder_W_proj[i] = m.embedder.W_proj[i].val;
      }
      embedder_beta_proj = m.embedder.beta_proj.val;
      front_scale = m.front_scale.val;
      W1 = m.W1.val;
      if (m.b1.val.rows() > 0) b1 = m.b1.val.row(0);
      if (m.act_a1.val.rows() > 0) act_a1 = m.act_a1.val.row(0);
      W2 = m.W2.val;
      if (m.b2.val.rows() > 0) b2 = m.b2.val.row(0);
      if (m.act_a2.val.rows() > 0) act_a2 = m.act_a2.val.row(0);
      W3 = m.W3.val;
      if (m.b3.val.rows() > 0) b3 = m.b3.val.row(0);
      if (m.act_a3.val.rows() > 0) act_a3 = m.act_a3.val.row(0);
      W4 = m.W4.val;
      if (m.b4.val.rows() > 0) b4 = m.b4.val.row(0);
      x_mean = m.x_mean;
      x_std = m.x_std;
    }

    void restore_to(RealMLPModel& m) const {
      m.embedder.omega.val = embedder_omega;
      m.embedder.b_phase.val = embedder_b_phase;
      for (size_t i = 0; i < embedder_W_proj.size(); ++i) {
        m.embedder.W_proj[i].val = embedder_W_proj[i];
      }
      m.embedder.beta_proj.val = embedder_beta_proj;
      m.front_scale.val = front_scale;
      m.W1.val = W1;
      if (b1.size() > 0) m.b1.val.row(0) = b1;
      if (act_a1.size() > 0) m.act_a1.val.row(0) = act_a1;
      m.W2.val = W2;
      if (b2.size() > 0) m.b2.val.row(0) = b2;
      if (act_a2.size() > 0) m.act_a2.val.row(0) = act_a2;
      m.W3.val = W3;
      if (b3.size() > 0) m.b3.val.row(0) = b3;
      if (act_a3.size() > 0) m.act_a3.val.row(0) = act_a3;
      m.W4.val = W4;
      if (b4.size() > 0) m.b4.val.row(0) = b4;
      m.x_mean = x_mean;
      m.x_std = x_std;
    }
  };

  StateSnapshot get_snapshot() const {
    StateSnapshot s;
    s.capture_from(*this);
    return s;
  }

  void restore_snapshot(const StateSnapshot& s) {
    s.restore_to(*this);
  }
};

} // namespace realmlp

#endif // EVOFE_REALMLP_CORE_H
