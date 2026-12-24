#ifndef EVOFE_REALMLP_WORKSPACE_H
#define EVOFE_REALMLP_WORKSPACE_H

#include <Eigen/Dense>
#include <vector>
#include <utility>
#include <algorithm>

namespace realmlp {

// Dedicated pre-allocated workspace for per-epoch validation evaluation.
// Eliminates all dynamic heap allocations across training epoch validation iterations.
struct ValidationWorkspace {
  Eigen::MatrixXf E;
  Eigen::MatrixXf H0, A1, H1, A2, H2, A3, H3, Out;
  Eigen::MatrixXd preds;
  std::vector<std::pair<double, int>> auc_pairs;
  std::vector<Eigen::MatrixXf> thread_Z_buf;

  void allocate(int N_val, int D_num, int out_dim, int hidden_dim, int embed_dim, int k_freq, int max_threads = 1) {
    if (N_val <= 0 || embed_dim <= 0) return;
    E.resize(N_val, embed_dim);
    H0.resize(N_val, embed_dim);
    A1.resize(N_val, hidden_dim);
    H1.resize(N_val, hidden_dim);
    A2.resize(N_val, hidden_dim);
    H2.resize(N_val, hidden_dim);
    A3.resize(N_val, hidden_dim);
    H3.resize(N_val, hidden_dim);
    Out.resize(N_val, out_dim);
    preds.resize(N_val, out_dim);
    auc_pairs.resize(N_val);

    int actual_threads = std::max(1, max_threads);
    thread_Z_buf.resize(actual_threads);
    if (D_num > 0) {
      for (int t = 0; t < actual_threads; ++t) {
        thread_Z_buf[t].resize(N_val, std::max(1, k_freq));
      }
    }
  }
};

// Dedicated pre-allocated workspace for feature importance occlusion ablation.
// Eliminates E_occ copy and inner-loop heap allocations via incremental delta-A1 updates.
struct ImpThreadScratch {
  Eigen::MatrixXf Delta_H0;
  Eigen::MatrixXf A1, H1, A2, H2, A3, H3, Out;
  Eigen::MatrixXd preds;

  void resize(int N_eval, int max_block_width, int hidden_dim, int out_dim) {
    Delta_H0.resize(N_eval, std::max(1, max_block_width));
    A1.resize(N_eval, hidden_dim);
    H1.resize(N_eval, hidden_dim);
    A2.resize(N_eval, hidden_dim);
    H2.resize(N_eval, hidden_dim);
    A3.resize(N_eval, hidden_dim);
    H3.resize(N_eval, hidden_dim);
    Out.resize(N_eval, out_dim);
    preds.resize(N_eval, out_dim);
  }
};

struct FeatureImportanceWorkspace {
  Eigen::MatrixXf E_base;
  Eigen::MatrixXf H0;
  Eigen::MatrixXf A1_base;
  Eigen::MatrixXd base_preds;
  Eigen::MatrixXf E_zero; // Contiguous max_block_width x D buffer (column j = baseline/occluded embedding)
  std::vector<Eigen::MatrixXf> thread_Z_buf;
  std::vector<ImpThreadScratch> imp_tls;

  void allocate(int N_eval, int D_total, int out_dim, int hidden_dim, int embed_dim, int max_block_width, int k_freq = 0, int max_threads = 1) {
    if (N_eval <= 0 || D_total <= 0 || embed_dim <= 0) return;
    int bw = std::max(1, max_block_width);
    E_base.resize(N_eval, embed_dim);
    H0.resize(N_eval, embed_dim);
    A1_base.resize(N_eval, hidden_dim);
    base_preds.resize(N_eval, out_dim);
    E_zero.resize(bw, D_total);

    int actual_threads = std::max(1, max_threads);
    thread_Z_buf.resize(actual_threads);
    for (int t = 0; t < actual_threads; ++t) {
      thread_Z_buf[t].resize(N_eval, std::max(1, k_freq));
    }
    imp_tls.resize(actual_threads);
    for (int t = 0; t < actual_threads; ++t) {
      imp_tls[t].resize(N_eval, bw, hidden_dim, out_dim);
    }
  }
};

} // namespace realmlp

#endif // EVOFE_REALMLP_WORKSPACE_H
