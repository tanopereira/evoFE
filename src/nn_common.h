#ifndef EVOFE_NN_COMMON_H
#define EVOFE_NN_COMMON_H

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "utils.h"
#ifdef _OPENMP
#include <omp.h>
#endif

// M_PI is POSIX, not C++17 standard — provide fallback for strict compilers
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
// Include cblas_new.h and vForce.h directly instead of <Accelerate/Accelerate.h>
// because Accelerate.h pulls in Fortran blas_new.h which conflicts with RcppEigen's blas.h.
#include <vecLib/cblas_new.h>
#include <vecLib/vForce.h>
#endif

namespace evofe {
namespace nn {

using evofe::clamp_omp_threads;
using evofe::fast_expf;

// Raw-pointer ColMajor FP32 GEMM wrapper: dispatches to Apple Accelerate cblas_sgemm$NEWLAPACK
// on macOS (bypassing Fortran sgemm_ shadowing by R's libopenblas), with Eigen fallback elsewhere.
inline void gemm_f32_raw(bool transA, bool transB, int M, int N, int K,
                         const float* A, int lda,
                         const float* B, int ldb,
                         float* C, int ldc,
                         float alpha = 1.0f, float beta = 0.0f) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__)
  cblas_sgemm(CblasColMajor,
              transA ? CblasTrans : CblasNoTrans,
              transB ? CblasTrans : CblasNoTrans,
              M, N, K, alpha,
              A, lda,
              B, ldb,
              beta,
              C, ldc);
#else
  using ConstMatMap = Eigen::Map<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>;
  using MatMap = Eigen::Map<Eigen::MatrixXf, 0, Eigen::OuterStride<>>;
  ConstMatMap A_map(A, transA ? K : M, transA ? M : K, Eigen::OuterStride<>(lda));
  ConstMatMap B_map(B, transB ? N : K, transB ? K : N, Eigen::OuterStride<>(ldb));
  MatMap C_map(C, M, N, Eigen::OuterStride<>(ldc));
  if (beta == 0.0f) {
    if (!transA && !transB) {
      C_map.noalias() = (A_map * B_map) * alpha;
    } else if (!transA && transB) {
      C_map.noalias() = (A_map * B_map.transpose()) * alpha;
    } else if (transA && !transB) {
      C_map.noalias() = (A_map.transpose() * B_map) * alpha;
    } else {
      C_map.noalias() = (A_map.transpose() * B_map.transpose()) * alpha;
    }
  } else {
    if (beta != 1.0f) {
      C_map *= beta;
    }
    if (!transA && !transB) {
      C_map.noalias() += (A_map * B_map) * alpha;
    } else if (!transA && transB) {
      C_map.noalias() += (A_map * B_map.transpose()) * alpha;
    } else if (transA && !transB) {
      C_map.noalias() += (A_map.transpose() * B_map) * alpha;
    } else {
      C_map.noalias() += (A_map.transpose() * B_map.transpose()) * alpha;
    }
  }
#endif
}

// Eigen::MatrixXf convenience wrapper preserving realmlp call sites (beta defaults to 0.0f)
inline void gemm_f32(bool transA, bool transB, int M, int N, int K,
                     const Eigen::MatrixXf& A, const Eigen::MatrixXf& B,
                     Eigen::MatrixXf& C, float alpha = 1.0f, float beta = 0.0f) {
  gemm_f32_raw(transA, transB, M, N, K,
               A.data(), static_cast<int>(A.outerStride()),
               B.data(), static_cast<int>(B.outerStride()),
               C.data(), static_cast<int>(C.outerStride()),
               alpha, beta);
}

// Symmetric rank-k update into lower triangle of ColMajor N x N matrix C:
// C := alpha * op(A) * op(A)^T + beta * C, where op(A) is N x K.
inline void syrk_lower_f32(bool trans, int N, int K,
                           const float* A, int lda,
                           float* C, int ldc,
                           float alpha = 1.0f, float beta = 0.0f) {
  if (N <= 0 || K <= 0) return;
#if defined(__APPLE__)
  cblas_ssyrk(CblasColMajor, CblasLower,
              trans ? CblasTrans : CblasNoTrans,
              N, K, alpha, A, lda, beta, C, ldc);
#else
  using ConstMatMap = Eigen::Map<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>;
  using MatMap = Eigen::Map<Eigen::MatrixXf, 0, Eigen::OuterStride<>>;
  ConstMatMap A_map(A, trans ? K : N, trans ? N : K, Eigen::OuterStride<>(lda));
  MatMap C_map(C, N, N, Eigen::OuterStride<>(ldc));
  if (beta == 0.0f) {
    C_map.triangularView<Eigen::Lower>().setZero();
  } else if (beta != 1.0f) {
    C_map.triangularView<Eigen::Lower>() *= beta;
  }
  if (trans) {
    C_map.selfadjointView<Eigen::Lower>().rankUpdate(A_map.transpose(), alpha);
  } else {
    C_map.selfadjointView<Eigen::Lower>().rankUpdate(A_map, alpha);
  }
#endif
}

// Symmetric rank-k update into lower triangle of ColMajor FP64 N x N matrix C:
// C := alpha * op(A) * op(A)^T + beta * C, where op(A) is N x K.
inline void syrk_lower_f64(bool trans, int N, int K,
                           const double* A, int lda,
                           double* C, int ldc,
                           double alpha = 1.0, double beta = 0.0) {
  if (N <= 0 || K <= 0) return;
#if defined(__APPLE__)
  cblas_dsyrk(CblasColMajor, CblasLower,
              trans ? CblasTrans : CblasNoTrans,
              N, K, alpha, A, lda, beta, C, ldc);
#else
  using ConstMatMap = Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
  using MatMap = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
  ConstMatMap A_map(A, trans ? K : N, trans ? N : K, Eigen::OuterStride<>(lda));
  MatMap C_map(C, N, N, Eigen::OuterStride<>(ldc));
  if (beta == 0.0) {
    C_map.triangularView<Eigen::Lower>().setZero();
  } else if (beta != 1.0) {
    C_map.triangularView<Eigen::Lower>() *= beta;
  }
  if (trans) {
    C_map.selfadjointView<Eigen::Lower>().rankUpdate(A_map.transpose(), alpha);
  } else {
    C_map.selfadjointView<Eigen::Lower>().rankUpdate(A_map, alpha);
  }
#endif
}

// Raw-pointer ColMajor FP64 GEMM wrapper: dispatches to Apple Accelerate cblas_dgemm$NEWLAPACK
// on macOS, with Eigen fallback elsewhere.
inline void gemm_f64_raw(bool transA, bool transB, int M, int N, int K,
                         const double* A, int lda,
                         const double* B, int ldb,
                         double* C, int ldc,
                         double alpha = 1.0, double beta = 0.0) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__)
  cblas_dgemm(CblasColMajor,
              transA ? CblasTrans : CblasNoTrans,
              transB ? CblasTrans : CblasNoTrans,
              M, N, K, alpha,
              A, lda,
              B, ldb,
              beta,
              C, ldc);
#else
  using ConstMatMap = Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
  using MatMap = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
  ConstMatMap A_map(A, transA ? K : M, transA ? M : K, Eigen::OuterStride<>(lda));
  ConstMatMap B_map(B, transB ? N : K, transB ? K : N, Eigen::OuterStride<>(ldb));
  MatMap C_map(C, M, N, Eigen::OuterStride<>(ldc));
  if (beta == 0.0) {
    if (!transA && !transB) {
      C_map.noalias() = (A_map * B_map) * alpha;
    } else if (!transA && transB) {
      C_map.noalias() = (A_map * B_map.transpose()) * alpha;
    } else if (transA && !transB) {
      C_map.noalias() = (A_map.transpose() * B_map) * alpha;
    } else {
      C_map.noalias() = (A_map.transpose() * B_map.transpose()) * alpha;
    }
  } else {
    if (beta != 1.0) {
      C_map *= beta;
    }
    if (!transA && !transB) {
      C_map.noalias() += (A_map * B_map) * alpha;
    } else if (!transA && transB) {
      C_map.noalias() += (A_map * B_map.transpose()) * alpha;
    } else if (transA && !transB) {
      C_map.noalias() += (A_map.transpose() * B_map) * alpha;
    } else {
      C_map.noalias() += (A_map.transpose() * B_map.transpose()) * alpha;
    }
  }
#endif
}

// Vectorized FP32 math wrappers (Apple Accelerate vForce on macOS, scalar fallback elsewhere)
inline void vcos_f32(int n, const float* in, float* out) noexcept {
  if (n <= 0) return;
#if defined(__APPLE__)
  vvcosf(out, in, &n);
#else
  for (int i = 0; i < n; ++i) {
    out[i] = std::cos(in[i]);
  }
#endif
}

inline void vsin_f32(int n, const float* in, float* out) noexcept {
  if (n <= 0) return;
#if defined(__APPLE__)
  vvsinf(out, in, &n);
#else
  for (int i = 0; i < n; ++i) {
    out[i] = std::sin(in[i]);
  }
#endif
}

inline void vexp_f32(int n, const float* in, float* out) noexcept {
  if (n <= 0) return;
#if defined(__APPLE__)
  vvexpf(out, in, &n);
#else
  for (int i = 0; i < n; ++i) {
    out[i] = std::exp(in[i]);
  }
#endif
}

// Supported FP32 neural network activations
enum class ActType : int {
  SELU = 0,
  Mish = 1
};

namespace detail {

constexpr float SELU_LAMBDA = 1.0507009873554804934193349852946f;
constexpr float SELU_ALPHA  = 1.6732632423543772848170429916717f;
constexpr float SELU_LAMBDA_ALPHA = SELU_LAMBDA * SELU_ALPHA;

template <ActType Act>
static inline float eval_act_scalar(float z) noexcept {
  if constexpr (Act == ActType::SELU) {
    return (z > 0.0f) ? (SELU_LAMBDA * z) : (SELU_LAMBDA_ALPHA * (fast_expf(z) - 1.0f));
  } else {
    // Cancellation-free branchless Mish: tanh(ln(1 + e^z)) = n / (n + 2), n = e^z * (2 + e^z)
    const float zc = (z < 20.0f) ? z : 20.0f;
    const float ez = fast_expf(zc);
    const float n = ez * (2.0f + ez);
    return z * (n / (n + 2.0f));
  }
}

template <ActType Act>
static inline float eval_act_grad_scalar(float a) noexcept {
  if constexpr (Act == ActType::SELU) {
    return (a > 0.0f) ? SELU_LAMBDA : (SELU_LAMBDA_ALPHA * fast_expf(a));
  } else {
    const float ac = (a < 20.0f) ? a : 20.0f;
    const float ea = fast_expf(ac);
    const float n = ea * (2.0f + ea);
    const float inv_np2 = 1.0f / (n + 2.0f);
    const float tsp = n * inv_np2;
    const float sig = ea / (1.0f + ea);
    const float sech2 = 4.0f * (n + 1.0f) * inv_np2 * inv_np2;
    return (a > 20.0f) ? 1.0f : (tsp + a * sig * sech2);
  }
}

template <ActType Act>
inline void apply_activation_with_bias_impl(const Eigen::Ref<const Eigen::MatrixXf>& in,
                                            const float* b_data,
                                            Eigen::Ref<Eigen::MatrixXf> out) {
  int R = static_cast<int>(in.rows());
  int C = static_cast<int>(in.cols());
  int in_stride = static_cast<int>(in.outerStride());
  int out_stride = static_cast<int>(out.outerStride());
  const float* in_data = in.data();
  float* out_data = out.data();
  const size_t total = static_cast<size_t>(R) * static_cast<size_t>(C);
  constexpr size_t omp_min_elems = (Act == ActType::SELU) ? 32768u : 16384u;
  constexpr int omp_min_cols = (Act == ActType::SELU) ? 4 : 2;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (C >= omp_min_cols && total >= omp_min_elems)
#endif
  for (int c = 0; c < C; ++c) {
    float b = b_data[c];
    const float* in_col = in_data + c * in_stride;
    float* out_col = out_data + c * out_stride;
    for (int r = 0; r < R; ++r) {
      out_col[r] = eval_act_scalar<Act>(in_col[r] + b);
    }
  }
}

template <ActType Act>
inline void apply_activation_grad_accum_bias_impl(const Eigen::Ref<const Eigen::MatrixXf>& act_in,
                                                  const float* b_data,
                                                  Eigen::Ref<Eigen::MatrixXf> delta,
                                                  float* gb_data,
                                                  const Eigen::Ref<const Eigen::MatrixXf>* act_out) {
  int R = static_cast<int>(delta.rows());
  int C = static_cast<int>(delta.cols());
  int d_stride = static_cast<int>(delta.outerStride());
  float* d_data = delta.data();
  const size_t total = static_cast<size_t>(R) * static_cast<size_t>(C);

  // SELU derivatives depend only on forward output H, avoiding expf or pre-activation reads.
  if constexpr (Act == ActType::SELU) {
    if (act_out != nullptr) {
      int h_stride = static_cast<int>(act_out->outerStride());
      const float* h_data = act_out->data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (C >= 4 && total >= 32768u)
#endif
      for (int c = 0; c < C; ++c) {
        const float* h_col = h_data + c * h_stride;
        float* d_col = d_data + c * d_stride;
        float sum = 0.0f;
        for (int r = 0; r < R; ++r) {
          float h = h_col[r];
          float factor = (h > 0.0f) ? SELU_LAMBDA : (h + SELU_LAMBDA_ALPHA);
          float d = d_col[r] * factor;
          d_col[r] = d;
          sum += d;
        }
        gb_data[c] = sum;
      }
      return;
    }
  }

  int a_stride = static_cast<int>(act_in.outerStride());
  const float* a_data = act_in.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (C >= 2 && total >= 16384u)
#endif
  for (int c = 0; c < C; ++c) {
    float b = b_data[c];
    const float* a_col = a_data + c * a_stride;
    float* d_col = d_data + c * d_stride;
    float sum = 0.0f;
    for (int r = 0; r < R; ++r) {
      float a = a_col[r] + b;
      float d = d_col[r] * eval_act_grad_scalar<Act>(a);
      d_col[r] = d;
      sum += d;
    }
    gb_data[c] = sum;
  }
}

template <ActType Act>
inline void apply_parametric_act_fwd_impl(const Eigen::Ref<const Eigen::MatrixXf>& in,
                                          const float* b_data,
                                          const float* a_data,
                                          Eigen::Ref<Eigen::MatrixXf> out,
                                          float p_drop,
                                          uint32_t drop_seed,
                                          uint8_t* mask_data) {
  const int R = static_cast<int>(in.rows());
  const int C = static_cast<int>(in.cols());
  const int in_stride = static_cast<int>(in.outerStride());
  const int out_stride = static_cast<int>(out.outerStride());
  const float* in_data = in.data();
  float* out_data = out.data();
  const size_t total = static_cast<size_t>(R) * static_cast<size_t>(C);
  constexpr size_t omp_min_elems = (Act == ActType::SELU) ? 32768u : 16384u;
  constexpr int omp_min_cols = (Act == ActType::SELU) ? 4 : 2;
  const bool do_drop = (p_drop > 1e-6f && p_drop < 0.99f && mask_data != nullptr);
  const float inv_keep = do_drop ? (1.0f / (1.0f - p_drop)) : 1.0f;
  const uint32_t keep_thresh = do_drop ? static_cast<uint32_t>(std::lround((1.0 - static_cast<double>(p_drop)) * 256.0)) : 256u;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (C >= omp_min_cols && total >= omp_min_elems)
#endif
  for (int c = 0; c < C; ++c) {
    const float b = b_data[c];
    const float alpha = a_data[c];
    const float one_m_a = 1.0f - alpha;
    const float* in_col = in_data + static_cast<size_t>(c) * static_cast<size_t>(in_stride);
    float* out_col = out_data + static_cast<size_t>(c) * static_cast<size_t>(out_stride);
    if (!do_drop) {
      for (int r = 0; r < R; ++r) {
        const float z = in_col[r] + b;
        out_col[r] = alpha * eval_act_scalar<Act>(z) + one_m_a * z;
      }
    } else {
      uint8_t* m_col = mask_data + static_cast<size_t>(c) * static_cast<size_t>(R);
      uint32_t rng = drop_seed ^ (static_cast<uint32_t>(c + 1) * 0x9e3779b1u);
      rng ^= rng >> 16;
      rng *= 0x7feb352du;
      rng ^= rng >> 15;
      if (rng == 0u) rng = 0x9e3779b1u;
      for (int r = 0; r < R; ++r) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        const bool keep = ((rng >> 24) < keep_thresh);
        m_col[r] = keep ? 1u : 0u;
        if (keep) {
          const float z = in_col[r] + b;
          out_col[r] = (alpha * eval_act_scalar<Act>(z) + one_m_a * z) * inv_keep;
        } else {
          out_col[r] = 0.0f;
        }
      }
    }
  }
}

template <ActType Act>
inline void apply_parametric_act_bwd_accum_impl(const Eigen::Ref<const Eigen::MatrixXf>& act_in,
                                                const float* b_data,
                                                const float* a_data,
                                                Eigen::Ref<Eigen::MatrixXf> delta,
                                                float* gb_data,
                                                float* ga_data,
                                                float p_drop,
                                                const uint8_t* mask_data) {
  const int R = static_cast<int>(delta.rows());
  const int C = static_cast<int>(delta.cols());
  const int a_stride = static_cast<int>(act_in.outerStride());
  const int d_stride = static_cast<int>(delta.outerStride());
  const float* a_in_data = act_in.data();
  float* d_data = delta.data();
  const size_t total = static_cast<size_t>(R) * static_cast<size_t>(C);
  constexpr size_t omp_min_elems = (Act == ActType::SELU) ? 32768u : 16384u;
  constexpr int omp_min_cols = (Act == ActType::SELU) ? 4 : 2;
  const bool do_drop = (p_drop > 1e-6f && p_drop < 0.99f && mask_data != nullptr);
  const float inv_keep = do_drop ? (1.0f / (1.0f - p_drop)) : 1.0f;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (C >= omp_min_cols && total >= omp_min_elems)
#endif
  for (int c = 0; c < C; ++c) {
    const float b = b_data[c];
    const float alpha = a_data[c];
    const float one_m_a = 1.0f - alpha;
    const float* a_col = a_in_data + static_cast<size_t>(c) * static_cast<size_t>(a_stride);
    float* d_col = d_data + static_cast<size_t>(c) * static_cast<size_t>(d_stride);
    const uint8_t* m_col = do_drop ? (mask_data + static_cast<size_t>(c) * static_cast<size_t>(R)) : nullptr;
    float sum_gb = 0.0f;
    float sum_ga = 0.0f;
    for (int r = 0; r < R; ++r) {
      float d = d_col[r];
      if (do_drop) {
        if (m_col[r] == 0u) {
          d_col[r] = 0.0f;
          continue;
        }
        d *= inv_keep;
      }
      const float z = a_col[r] + b;
      float phi, phi_grad;
      if constexpr (Act == ActType::SELU) {
        if (z > 0.0f) {
          phi = SELU_LAMBDA * z;
          phi_grad = SELU_LAMBDA;
        } else {
          const float ef = SELU_LAMBDA_ALPHA * fast_expf(z);
          phi = ef - SELU_LAMBDA_ALPHA;
          phi_grad = ef;
        }
      } else {
        const float zc = (z < 20.0f) ? z : 20.0f;
        const float ez = fast_expf(zc);
        const float n = ez * (2.0f + ez);
        const float inv_np2 = 1.0f / (n + 2.0f);
        const float tsp = n * inv_np2;
        phi = z * tsp;
        if (z > 20.0f) {
          phi_grad = 1.0f;
        } else {
          const float sig = ez / (1.0f + ez);
          const float sech2 = 4.0f * (n + 1.0f) * inv_np2 * inv_np2;
          phi_grad = tsp + z * sig * sech2;
        }
      }
      sum_ga += d * (phi - z);
      const float dz = d * (alpha * phi_grad + one_m_a);
      d_col[r] = dz;
      sum_gb += dz;
    }
    gb_data[c] = sum_gb;
    ga_data[c] = sum_ga;
  }
}

template <bool Parallel, bool WithWD>
inline void adamw_step_impl(float* __restrict__ val_ptr,
                            float* __restrict__ m_ptr,
                            float* __restrict__ v_ptr,
                            const float* __restrict__ g_ptr,
                            int sz,
                            float alpha, float eps_scaled,
                            float b1_f, float one_m_b1,
                            float b2_f, float one_m_b2,
                            float wd_step) noexcept {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (Parallel && sz >= 262144)
#endif
  for (int i = 0; i < sz; ++i) {
    float g = g_ptr[i];
    float m_val = b1_f * m_ptr[i] + one_m_b1 * g;
    float v_val = b2_f * v_ptr[i] + one_m_b2 * g * g;
    m_ptr[i] = m_val;
    v_ptr[i] = v_val;
    float step = alpha * m_val / (std::sqrt(std::max(0.0f, v_val)) + eps_scaled);
    if constexpr (WithWD) {
      val_ptr[i] = val_ptr[i] * (1.0f - wd_step) - step;
    } else {
      val_ptr[i] -= step;
    }
  }
}

} // namespace detail

inline void apply_activation_with_bias(const Eigen::Ref<const Eigen::MatrixXf>& in,
                                       const Eigen::Ref<const Eigen::MatrixXf>& bias,
                                       Eigen::Ref<Eigen::MatrixXf> out,
                                       ActType act) {
  const float* b_data = bias.data();
  switch (act) {
    case ActType::SELU: detail::apply_activation_with_bias_impl<ActType::SELU>(in, b_data, out); break;
    case ActType::Mish: detail::apply_activation_with_bias_impl<ActType::Mish>(in, b_data, out); break;
  }
}

inline void apply_activation_grad_and_accum_bias(const Eigen::Ref<const Eigen::MatrixXf>& act_in,
                                                 const Eigen::Ref<const Eigen::MatrixXf>& bias,
                                                 Eigen::Ref<Eigen::MatrixXf> delta,
                                                 Eigen::MatrixXf& grad_b,
                                                 ActType act,
                                                 const Eigen::Ref<const Eigen::MatrixXf>* act_out = nullptr) {
  const float* b_data = bias.data();
  float* gb_data = grad_b.data();
  switch (act) {
    case ActType::SELU: detail::apply_activation_grad_accum_bias_impl<ActType::SELU>(act_in, b_data, delta, gb_data, act_out); break;
    case ActType::Mish: detail::apply_activation_grad_accum_bias_impl<ActType::Mish>(act_in, b_data, delta, gb_data, act_out); break;
  }
}

inline void apply_parametric_act_fwd(const Eigen::Ref<const Eigen::MatrixXf>& in,
                                     const Eigen::Ref<const Eigen::MatrixXf>& bias,
                                     const Eigen::Ref<const Eigen::MatrixXf>& act_alpha,
                                     Eigen::Ref<Eigen::MatrixXf> out,
                                     ActType act,
                                     float p_drop = 0.0f,
                                     uint32_t drop_seed = 0u,
                                     uint8_t* mask_data = nullptr) {
  const float* b_data = bias.data();
  const float* a_data = act_alpha.data();
  switch (act) {
    case ActType::SELU:
      detail::apply_parametric_act_fwd_impl<ActType::SELU>(in, b_data, a_data, out, p_drop, drop_seed, mask_data);
      break;
    case ActType::Mish:
      detail::apply_parametric_act_fwd_impl<ActType::Mish>(in, b_data, a_data, out, p_drop, drop_seed, mask_data);
      break;
  }
}

inline void apply_parametric_act_bwd_accum(const Eigen::Ref<const Eigen::MatrixXf>& act_in,
                                           const Eigen::Ref<const Eigen::MatrixXf>& bias,
                                           const Eigen::Ref<const Eigen::MatrixXf>& act_alpha,
                                           Eigen::Ref<Eigen::MatrixXf> delta,
                                           Eigen::MatrixXf& grad_b,
                                           Eigen::MatrixXf& grad_alpha,
                                           ActType act,
                                           float p_drop = 0.0f,
                                           const uint8_t* mask_data = nullptr) {
  const float* b_data = bias.data();
  const float* a_data = act_alpha.data();
  float* gb_data = grad_b.data();
  float* ga_data = grad_alpha.data();
  switch (act) {
    case ActType::SELU:
      detail::apply_parametric_act_bwd_accum_impl<ActType::SELU>(act_in, b_data, a_data, delta, gb_data, ga_data, p_drop, mask_data);
      break;
    case ActType::Mish:
      detail::apply_parametric_act_bwd_accum_impl<ActType::Mish>(act_in, b_data, a_data, delta, gb_data, ga_data, p_drop, mask_data);
      break;
  }
}

// Flat-cosine schedule used by PyTabKit RealMLP for dropout & weight decay:
// 1.0 for the first 50% of training, then smooth cosine decay to 0.0.
inline double flat_cos_schedule(double t) noexcept {
  t = std::clamp(t, 0.0, 1.0);
  if (t <= 0.5) return 1.0;
  return 0.5 * (1.0 + std::cos(M_PI * (t - 0.5) / 0.5));
}

// Per-matrix L2 gradient clipping with non-finite sanitization (zero cost on healthy small norms)
inline void clip_and_sanitize_grad(Eigen::MatrixXf& grad, float max_norm) noexcept {
  const int sz = static_cast<int>(grad.size());
  if (sz <= 0 || max_norm <= 0.0f) return;
  float* __restrict__ ptr = grad.data();
  double sum_sq = 0.0;
  for (int i = 0; i < sz; ++i) {
    float v = ptr[i];
    if (!std::isfinite(v)) {
      ptr[i] = 0.0f;
    } else {
      sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
  }
  const double max_sq = static_cast<double>(max_norm) * static_cast<double>(max_norm);
  if (sum_sq > max_sq && std::isfinite(sum_sq)) {
    const float scale = static_cast<float>(max_norm / std::sqrt(sum_sq));
    for (int i = 0; i < sz; ++i) {
      ptr[i] *= scale;
    }
  }
}

// Multi-cycle Coslog schedule as defined in PyTabKit (David Holzmüller et al.):
// Combines cosine annealing with logarithmic cycle layout across n_cycles.
inline double coslog_schedule(double t, int n_cycles = 4) {
  t = std::clamp(t, 0.0, 1.0);
  double scale = std::pow(2.0, n_cycles) - 1.0;
  double u = std::log2(1.0 + scale * t);
  return 0.5 * (1.0 - std::cos(2.0 * M_PI * u));
}

// Linear warmup + cosine decay schedule (for AdamW training in TabM)
inline double cosine_warmup_schedule(double t, double warmup_frac = 0.05, double min_lr_ratio = 0.0) noexcept {
  t = std::clamp(t, 0.0, 1.0);
  double wf = std::clamp(warmup_frac, 0.0, 0.5);
  if (wf > 0.0 && t < wf) {
    return t / wf;
  }
  double denom = std::max(1e-12, 1.0 - wf);
  double u = (t - wf) / denom;
  double cos_decay = 0.5 * (1.0 + std::cos(M_PI * u));
  return min_lr_ratio + (1.0 - min_lr_ratio) * cos_decay;
}

// Single-element Adam step helper (used in elementwise fused embedding updates)
static inline void adam_scalar_step(float& val, float& m, float& v, float g,
                                    float alpha, float eps_scaled,
                                    float b1_f, float one_m_b1,
                                    float b2_f, float one_m_b2) noexcept {
  float m_val = b1_f * m + one_m_b1 * g;
  float v_val = b2_f * v + one_m_b2 * g * g;
  m = m_val;
  v = v_val;
  val -= alpha * m_val / (std::sqrt(std::max(0.0f, v_val)) + eps_scaled);
}

// Zero-allocation, vectorized in-place Adam / AdamW optimizer state (FP32)
struct AdamParam {
  Eigen::MatrixXf val;
  Eigen::MatrixXf m;
  Eigen::MatrixXf v;

  void init(int rows, int cols) {
    val = Eigen::MatrixXf::Zero(rows, cols);
    m = Eigen::MatrixXf::Zero(rows, cols);
    v = Eigen::MatrixXf::Zero(rows, cols);
  }

  template <bool Parallel>
  inline void update_impl(const Eigen::MatrixXf& grad, double lr, double beta1, double beta2, double eps,
                          double b1_corr, double b2_corr, double weight_decay = 0.0) {
    float alpha = static_cast<float>(lr * std::sqrt(b2_corr) / b1_corr);
    float eps_scaled = static_cast<float>(eps * std::sqrt(b2_corr));
    float b1_f = static_cast<float>(beta1);
    float one_m_b1 = static_cast<float>(1.0 - beta1);
    float b2_f = static_cast<float>(beta2);
    float one_m_b2 = static_cast<float>(1.0 - beta2);
    int sz = static_cast<int>(val.size());

    if (weight_decay > 0.0) {
      float wd_step = static_cast<float>(lr * weight_decay);
      detail::adamw_step_impl<Parallel, true>(val.data(), m.data(), v.data(), grad.data(),
                                              sz, alpha, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2, wd_step);
    } else {
      detail::adamw_step_impl<Parallel, false>(val.data(), m.data(), v.data(), grad.data(),
                                               sz, alpha, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2, 0.0f);
    }
  }

  void update(const Eigen::MatrixXf& grad, double lr, double beta1, double beta2, double eps,
              double b1_corr, double b2_corr, double weight_decay = 0.0) {
    update_impl<true>(grad, lr, beta1, beta2, eps, b1_corr, b2_corr, weight_decay);
  }

  void update_serial(const Eigen::MatrixXf& grad, double lr, double beta1, double beta2, double eps,
                     double b1_corr, double b2_corr, double weight_decay = 0.0) {
    update_impl<false>(grad, lr, beta1, beta2, eps, b1_corr, b2_corr, weight_decay);
  }

  // Serial AdamW update with explicit per-step decoupled weight decay step (safe even when lr == 0)
  void update_serial_wd_step(const Eigen::MatrixXf& grad, double lr, double beta1, double beta2, double eps,
                             double b1_corr, double b2_corr, double wd_step) {
    float alpha = static_cast<float>(lr * std::sqrt(b2_corr) / b1_corr);
    float eps_scaled = static_cast<float>(eps * std::sqrt(b2_corr));
    float b1_f = static_cast<float>(beta1);
    float one_m_b1 = static_cast<float>(1.0 - beta1);
    float b2_f = static_cast<float>(beta2);
    float one_m_b2 = static_cast<float>(1.0 - beta2);
    int sz = static_cast<int>(val.size());
    if (wd_step > 0.0) {
      float wd_f = static_cast<float>(std::min(0.25, wd_step));
      detail::adamw_step_impl<false, true>(val.data(), m.data(), v.data(), grad.data(),
                                           sz, alpha, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2, wd_f);
    } else {
      detail::adamw_step_impl<false, false>(val.data(), m.data(), v.data(), grad.data(),
                                            sz, alpha, eps_scaled, b1_f, one_m_b1, b2_f, one_m_b2, 0.0f);
    }
  }
};

// Column statistics for NA-mean-imputation: ignores non-finite values in mean,
// then computes exact post-imputation sample SD (zero squared diff on imputed entries).
struct FiniteColumnStats {
  double mean;
  double sd;
  double inv_std;
  int n_finite;
};

inline FiniteColumnStats compute_finite_column_stats(const double* __restrict__ col, int N) {
  if (N <= 0) return { 0.0, 1.0, 1.0, 0 };

  double sum = 0.0;
  int n_fin = 0;
  for (int i = 0; i < N; ++i) {
    double v = col[i];
    if (std::isfinite(v)) {
      sum += v;
      n_fin++;
    }
  }
  double mean = (n_fin > 0) ? (sum / n_fin) : 0.0;
  if (!std::isfinite(mean)) mean = 0.0;

  double sum_sq = 0.0;
  for (int i = 0; i < N; ++i) {
    double v = col[i];
    if (std::isfinite(v)) {
      double diff = v - mean;
      sum_sq += diff * diff;
    }
  }
  double sd = (N > 1 && n_fin > 0) ? std::sqrt(sum_sq / static_cast<double>(N - 1)) : 1.0;
  if (!std::isfinite(sd) || sd == 0.0) {
    sd = 1.0;
  }
  double inv_s = (sd < 1e-5) ? 1.0 : (1.0 / sd);
  return { mean, sd, inv_s, n_fin };
}

// PyTabKit RealMLP Robust Scaling stats: median location + IQR/1.349 scale (with SD fallback for binary/sparse cols)
inline FiniteColumnStats compute_robust_column_stats(const double* __restrict__ col, int N) {
  if (N <= 0) return { 0.0, 1.0, 0.0, 0 };

  std::vector<double> vals;
  vals.reserve(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) {
    double v = col[i];
    if (std::isfinite(v)) vals.push_back(v);
  }
  const int n_fin = static_cast<int>(vals.size());
  if (n_fin == 0) return { 0.0, 1.0, 0.0, 0 };
  if (n_fin == 1) return { vals[0], 1.0, 0.0, 1 };

  const int idx50 = n_fin / 2;
  std::nth_element(vals.begin(), vals.begin() + idx50, vals.end());
  double med = vals[idx50];
  if ((n_fin & 1) == 0) {
    double lo = *std::max_element(vals.begin(), vals.begin() + idx50);
    med = 0.5 * (med + lo);
  }

  const int idx25 = n_fin / 4;
  std::nth_element(vals.begin(), vals.begin() + idx25, vals.begin() + idx50);
  const double q25 = vals[idx25];

  const int idx75 = (3 * n_fin) / 4;
  std::nth_element(vals.begin() + idx50, vals.begin() + idx75, vals.end());
  const double q75 = vals[idx75];

  double scale = (q75 - q25) / 1.3489795003921634;
  if (!std::isfinite(scale) || scale <= 1e-6) {
    double sum = 0.0;
    for (int i = 0; i < n_fin; ++i) sum += vals[i];
    double mean_v = sum / static_cast<double>(n_fin);
    double sum_sq = 0.0;
    for (int i = 0; i < n_fin; ++i) {
      double d = vals[i] - mean_v;
      sum_sq += d * d;
    }
    double sd = (n_fin > 1) ? std::sqrt(sum_sq / static_cast<double>(n_fin - 1)) : 0.0;
    if (std::isfinite(sd) && sd > 1e-6) {
      scale = sd;
    } else {
      return { med, 1.0, 0.0, n_fin };
    }
  }
  return { med, scale, 1.0 / scale, n_fin };
}

// Generalized SmoothClip scalar: u / sqrt(1 + (u / bound)^2) in (-bound, bound)
static inline float smooth_clip_f32(double u, double bound) noexcept {
  if (!std::isfinite(u)) return 0.0f;
  if (bound <= 0.0) {
    return static_cast<float>(std::clamp(u, -30.0, 30.0));
  }
  const double r = u / bound;
  if (r > 1e7) return static_cast<float>(bound);
  if (r < -1e7) return static_cast<float>(-bound);
  return static_cast<float>(u / std::sqrt(1.0 + r * r));
}

// PyTabKit SmoothClip scalar: x / sqrt(1 + (x/3)^2) in (-3, 3)
static inline float smooth_clip_3_f32(double u) noexcept {
  return smooth_clip_f32(u, 3.0);
}

// Single-Pass Fused Standardization + SmoothClip (-bound, bound) into FP32 (for selected numeric column subset)
inline void fuse_standardize_smooth_clip_cols_f32(
    const double* __restrict__ src,
    float* __restrict__ dst,
    int N,
    const std::vector<int>& col_indices,
    const double* __restrict__ x_loc,
    const double* __restrict__ x_inv_scale,
    double clip_bound) {
  const int n_num = static_cast<int>(col_indices.size());
  if (N <= 0 || n_num <= 0) return;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_num >= 2 && static_cast<size_t>(N) * static_cast<size_t>(n_num) >= 131072u)
#endif
  for (int j = 0; j < n_num; ++j) {
    const int src_col_idx = col_indices[j];
    const double* src_col = src + static_cast<size_t>(src_col_idx) * static_cast<size_t>(N);
    float* dst_col = dst + static_cast<size_t>(j) * static_cast<size_t>(N);
    const double m = x_loc[j];
    const double inv_s = x_inv_scale[j];
    if (inv_s == 0.0) {
      std::memset(dst_col, 0, static_cast<size_t>(N) * sizeof(float));
      continue;
    }
    if (clip_bound > 0.0) {
      const double inv_b2 = 1.0 / (clip_bound * clip_bound);
      const float bound_f = static_cast<float>(clip_bound);
      for (int i = 0; i < N; ++i) {
        const double v = src_col[i];
        if (!std::isfinite(v)) {
          dst_col[i] = 0.0f;
        } else {
          const double u = (v - m) * inv_s;
          if (u > 1e7 * clip_bound) dst_col[i] = bound_f;
          else if (u < -1e7 * clip_bound) dst_col[i] = -bound_f;
          else dst_col[i] = static_cast<float>(u / std::sqrt(1.0 + u * u * inv_b2));
        }
      }
    } else {
      for (int i = 0; i < N; ++i) {
        const double v = src_col[i];
        dst_col[i] = std::isfinite(v)
            ? static_cast<float>(std::clamp((v - m) * inv_s, -30.0, 30.0))
            : 0.0f;
      }
    }
  }
}

// Single-Pass Fused Robust Standardization + SmoothClip (-3, 3) into FP32
inline void fuse_robust_smooth_clip_f32(
    const double* __restrict__ src,
    float* __restrict__ dst,
    int N, int D,
    const double* __restrict__ x_loc,
    const double* __restrict__ x_inv_scale) {
  if (N <= 0 || D <= 0) return;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (D >= 2 && static_cast<size_t>(N) * static_cast<size_t>(D) >= 131072u)
#endif
  for (int j = 0; j < D; ++j) {
    size_t offset = static_cast<size_t>(j) * static_cast<size_t>(N);
    const double* src_col = src + offset;
    float* dst_col = dst + offset;
    const double m = x_loc[j];
    const double inv_s = x_inv_scale[j];
    if (inv_s == 0.0) {
      std::memset(dst_col, 0, static_cast<size_t>(N) * sizeof(float));
      continue;
    }
    for (int i = 0; i < N; ++i) {
      const double v = src_col[i];
      dst_col[i] = std::isfinite(v) ? smooth_clip_3_f32((v - m) * inv_s) : 0.0f;
    }
  }
}

// Single-Pass Fused Matrix Standardization into FP32 (float):
// Imputes non-finite entries to column mean (z = 0.0f), standardizes in FP64,
// clamps to [-30, 30], and stores directly as FP32 for AMX/SIMD acceleration.
inline void fuse_standardize_matrix_f32(
    const double* __restrict__ src,
    float* __restrict__ dst,
    int N, int D,
    const double* __restrict__ x_mean,
    const double* __restrict__ x_inv_std) {
  if (N <= 0 || D <= 0) return;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (D >= 2 && static_cast<size_t>(N) * static_cast<size_t>(D) >= 131072u)
#endif
  for (int j = 0; j < D; ++j) {
    size_t offset = static_cast<size_t>(j) * N;
    const double* src_col = src + offset;
    float* dst_col = dst + offset;
    double m = x_mean[j];
    double inv_s = x_inv_std[j];

    for (int i = 0; i < N; ++i) {
      double v = src_col[i];
      dst_col[i] = std::isfinite(v)
          ? static_cast<float>(std::clamp((v - m) * inv_s, -30.0, 30.0))
          : 0.0f;
    }
  }
}

// Fused standardize matrix helper into FP32 accepting Eigen::Ref with zero dynamic reallocations
inline Eigen::MatrixXf fuse_standardize_matrix_f32(
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const Eigen::VectorXd& x_mean,
    const Eigen::VectorXd& x_std) {
  int B = static_cast<int>(X.rows());
  int D = static_cast<int>(X.cols());
  Eigen::MatrixXf X_norm(B, D);
  Eigen::VectorXd x_inv_std(D);
  for (int j = 0; j < D; ++j) {
    double s = x_std(j);
    if (s < 1e-5 || !std::isfinite(s)) {
      x_inv_std(j) = 1.0;
    } else {
      x_inv_std(j) = 1.0 / s;
    }
  }
  if (X.innerStride() == 1 && X.outerStride() == B) {
    fuse_standardize_matrix_f32(X.data(), X_norm.data(), B, D, x_mean.data(), x_inv_std.data());
  } else {
    for (int j = 0; j < D; ++j) {
      double m = x_mean(j);
      double inv_s = x_inv_std(j);
      for (int i = 0; i < B; ++i) {
        double v = X(i, j);
        X_norm(i, j) = std::isfinite(v)
            ? static_cast<float>(std::clamp((v - m) * inv_s, -30.0, 30.0))
            : 0.0f;
      }
    }
  }
  return X_norm;
}

// Shared loss evaluator for embedding/feature occlusion importance (RealMLP & TabM).
inline double compute_occlusion_loss(const Eigen::MatrixXd& preds,
                                     const double* y_eval,
                                     int N_eval,
                                     int output_dim,
                                     const std::string& task) {
  if (N_eval <= 0) return 0.0;
  if (task == "regression") {
    double ss = 0.0;
    for (int i = 0; i < N_eval; ++i) {
      double d = preds(i, 0) - y_eval[i];
      ss += d * d;
    }
    return ss / static_cast<double>(N_eval);
  }
  if (task == "classification") {
    double ll = 0.0;
    for (int i = 0; i < N_eval; ++i) {
      double p = std::clamp(preds(i, 0), 1e-15, 1.0 - 1e-15);
      double y = (y_eval[i] > 0.0) ? 1.0 : 0.0;
      ll -= (y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
    }
    return ll / static_cast<double>(N_eval);
  }
  double ll = 0.0;
  for (int i = 0; i < N_eval; ++i) {
    double yv = y_eval[i];
    int c = std::isfinite(yv) ? static_cast<int>(yv) : -1;
    double p = 1e-15;
    if (c >= 0 && c < output_dim) {
      p = std::clamp(preds(i, c), 1e-15, 1.0);
    }
    ll -= std::log(p);
  }
  return ll / static_cast<double>(N_eval);
}

} // namespace nn
} // namespace evofe

#endif // EVOFE_NN_COMMON_H
