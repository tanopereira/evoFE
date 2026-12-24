#include <Rcpp.h>
#include <RcppEigen.h>
#include <cstring>
#include <chrono>
#include "rcpp_nn_bridge.h"
#include "nn_common.h"
#include "realmlp_workspace.h"
#include "realmlp_core.h"
#include "metrics_calibration.h"

// [[Rcpp::depends(RcppEigen)]]

using namespace Rcpp;
using namespace realmlp;
using evofe::nn::ThreadGuard;
using evofe::nn::BlasThreadGuard;
using evofe::nn::copy_eigen_fast;
using evofe::nn::to_rcpp;
using evofe::nn::to_rcpp_vec;
using evofe::nn::to_eigen_vec;
using evofe::nn::MetricResult;
using evofe::nn::compute_val_metric;

// Convert model state to an Rcpp::List with explicit names
// Transpose embedder matrices at the R boundary so R keeps (n_num x k_freq/d_proj) shapes.
List model_to_list(const RealMLPModel& m) {
  List W_proj_list(m.embedder.n_features);
  for (int j = 0; j < m.embedder.n_features; ++j) {
    W_proj_list[j] = to_rcpp(m.embedder.W_proj[j].val);
  }

  Eigen::MatrixXf om_t = m.embedder.omega.val.transpose();
  Eigen::MatrixXf bp_t = m.embedder.b_phase.val.transpose();
  Eigen::MatrixXf bt_t = m.embedder.beta_proj.val.transpose();

  List p_embed = List::create(
    Named("omega") = to_rcpp(om_t),
    Named("b_phase") = to_rcpp(bp_t),
    Named("beta_proj") = to_rcpp(bt_t),
    Named("W_proj") = W_proj_list,
    Named("k_freq") = m.embedder.k_freq,
    Named("d_proj") = m.embedder.d_proj,
    Named("sigma") = m.embedder.sigma
  );

  const int n_num = static_cast<int>(m.num_col_indices.size());
  IntegerVector num_cols_1based(no_init(n_num));
  for (int j = 0; j < n_num; ++j) num_cols_1based[j] = m.num_col_indices[j] + 1;

  const int n_cat = static_cast<int>(m.cat_col_indices.size());
  IntegerVector cat_cols_1based(no_init(n_cat));
  IntegerVector cat_cards_r(no_init(n_cat));
  IntegerVector cat_emb_dims_r(no_init(n_cat));
  List cat_tables_list(n_cat);
  for (int c = 0; c < n_cat; ++c) {
    cat_cols_1based[c] = m.cat_col_indices[c] + 1;
    cat_cards_r[c] = m.cat_cardinalities[c];
    cat_emb_dims_r[c] = m.cat_emb_dims[c];
    cat_tables_list[c] = to_rcpp(m.cat_tables[c].val);
  }

  List res = List::create(
    Named("task") = m.task,
    Named("n_features") = m.n_features,
    Named("output_dim") = m.output_dim,
    Named("hidden_dim") = m.hidden_dim,
    Named("smooth_clip") = (m.smooth_clip_bound > 0.0),
    Named("smooth_clip_bound") = m.smooth_clip_bound,
    Named("y_mean") = m.y_mean,
    Named("y_std") = m.y_std,
    Named("y_min") = m.y_min,
    Named("y_max") = m.y_max,
    Named("num_cols") = num_cols_1based,
    Named("cat_cols") = cat_cols_1based,
    Named("cat_cards") = cat_cards_r,
    Named("cat_emb_dims") = cat_emb_dims_r,
    Named("cat_tables") = cat_tables_list,
    Named("x_mean") = to_rcpp_vec(m.x_mean),
    Named("x_std") = to_rcpp_vec(m.x_std),
    Named("embedder") = p_embed,
    Named("front_scale") = to_rcpp(m.front_scale.val),
    Named("W1") = to_rcpp(m.W1.val),
    Named("b1") = to_rcpp(m.b1.val),
    Named("act_a1") = to_rcpp(m.act_a1.val),
    Named("W2") = to_rcpp(m.W2.val),
    Named("b2") = to_rcpp(m.b2.val),
    Named("act_a2") = to_rcpp(m.act_a2.val),
    Named("W3") = to_rcpp(m.W3.val),
    Named("b3") = to_rcpp(m.b3.val),
    Named("act_a3") = to_rcpp(m.act_a3.val),
    Named("W4") = to_rcpp(m.W4.val),
    Named("b4") = to_rcpp(m.b4.val)
  );

  return res;
}

// Reconstruct RealMLPModel from Rcpp::List for prediction
RealMLPModel list_to_model(const List& lst) {
  RealMLPModel m;
  m.task = as<std::string>(lst["task"]);
  m.is_classification = (m.task == "classification" || m.task == "multiclass");
  m.n_features = as<int>(lst["n_features"]);
  m.output_dim = as<int>(lst["output_dim"]);
  m.hidden_dim = as<int>(lst["hidden_dim"]);
  if (lst.containsElementNamed("smooth_clip_bound")) {
    m.smooth_clip_bound = as<double>(lst["smooth_clip_bound"]);
  } else if (lst.containsElementNamed("smooth_clip") && as<bool>(lst["smooth_clip"])) {
    m.smooth_clip_bound = 3.0;
  } else {
    m.smooth_clip_bound = 0.0;
  }
  m.y_mean = as<double>(lst["y_mean"]);
  m.y_std = as<double>(lst["y_std"]);
  m.y_min = lst.containsElementNamed("y_min") ? as<double>(lst["y_min"]) : -std::numeric_limits<double>::infinity();
  m.y_max = lst.containsElementNamed("y_max") ? as<double>(lst["y_max"]) : std::numeric_limits<double>::infinity();

  if (lst.containsElementNamed("num_cols")) {
    IntegerVector nc = as<IntegerVector>(lst["num_cols"]);
    m.num_col_indices.resize(nc.size());
    for (int j = 0; j < nc.size(); ++j) m.num_col_indices[j] = nc[j] - 1;
  } else {
    m.num_col_indices.resize(m.n_features);
    for (int j = 0; j < m.n_features; ++j) m.num_col_indices[j] = j;
  }

  if (lst.containsElementNamed("x_mean") && lst.containsElementNamed("x_std")) {
    m.x_mean = to_eigen_vec(as<NumericVector>(lst["x_mean"]));
    m.x_std = to_eigen_vec(as<NumericVector>(lst["x_std"]));
  }

  List p_embed = lst["embedder"];
  m.embedder.n_features = static_cast<int>(m.num_col_indices.size());
  m.embedder.k_freq = as<int>(p_embed["k_freq"]);
  m.embedder.d_proj = as<int>(p_embed["d_proj"]);
  m.embedder.sigma = as<double>(p_embed["sigma"]);

  NumericMatrix om = as<NumericMatrix>(p_embed["omega"]);
  m.embedder.omega.val = copy_eigen_fast(om).transpose();
  NumericMatrix bp = as<NumericMatrix>(p_embed["b_phase"]);
  m.embedder.b_phase.val = copy_eigen_fast(bp).transpose();
  NumericMatrix bt = as<NumericMatrix>(p_embed["beta_proj"]);
  m.embedder.beta_proj.val = copy_eigen_fast(bt).transpose();

  List W_proj_list = p_embed["W_proj"];
  m.embedder.W_proj.resize(m.embedder.n_features);
  for (int j = 0; j < m.embedder.n_features; ++j) {
    NumericMatrix wj = as<NumericMatrix>(W_proj_list[j]);
    m.embedder.W_proj[j].val = copy_eigen_fast(wj);
  }

  m.total_cat_emb_dim = 0;
  if (lst.containsElementNamed("cat_cols") && lst.containsElementNamed("cat_tables")) {
    IntegerVector cc = as<IntegerVector>(lst["cat_cols"]);
    IntegerVector cards = as<IntegerVector>(lst["cat_cards"]);
    List tabs = as<List>(lst["cat_tables"]);
    const int n_cat = cc.size();
    m.cat_col_indices.resize(n_cat);
    m.cat_cardinalities.resize(n_cat);
    m.cat_emb_dims.resize(n_cat);
    m.cat_out_offsets.resize(n_cat);
    m.cat_tables.resize(n_cat);
    const int pbld_dim = m.embedder.total_out_dim();
    for (int c = 0; c < n_cat; ++c) {
      m.cat_col_indices[c] = cc[c] - 1;
      m.cat_cardinalities[c] = cards[c];
      NumericMatrix tm = as<NumericMatrix>(tabs[c]);
      m.cat_tables[c].val = copy_eigen_fast(tm);
      const int dc = static_cast<int>(m.cat_tables[c].val.cols());
      m.cat_emb_dims[c] = dc;
      m.cat_out_offsets[c] = pbld_dim + m.total_cat_emb_dim;
      m.total_cat_emb_dim += dc;
    }
  }

  auto load_param = [](const List& l, const char* name) {
    NumericMatrix mat = as<NumericMatrix>(l[name]);
    return copy_eigen_fast(mat);
  };

  m.front_scale.val = load_param(lst, "front_scale");
  m.W1.val = load_param(lst, "W1");
  m.b1.val = load_param(lst, "b1");
  m.act_a1.val = lst.containsElementNamed("act_a1") ? load_param(lst, "act_a1") : Eigen::MatrixXf::Ones(1, m.hidden_dim);
  m.W2.val = load_param(lst, "W2");
  m.b2.val = load_param(lst, "b2");
  m.act_a2.val = lst.containsElementNamed("act_a2") ? load_param(lst, "act_a2") : Eigen::MatrixXf::Ones(1, m.hidden_dim);
  m.W3.val = load_param(lst, "W3");
  m.b3.val = load_param(lst, "b3");
  m.act_a3.val = lst.containsElementNamed("act_a3") ? load_param(lst, "act_a3") : Eigen::MatrixXf::Ones(1, m.hidden_dim);
  m.W4.val = load_param(lst, "W4");
  m.b4.val = load_param(lst, "b4");

  return m;
}

static void resolve_realmlp_cat_schema_args(const NumericMatrix& x_train,
                                            int N, int D,
                                            Nullable<IntegerVector> cat_cols,
                                            Nullable<IntegerVector> cat_cardinalities,
                                            std::vector<int>& out_cols_0based,
                                            std::vector<int>& out_cards) {
  out_cols_0based.clear();
  out_cards.clear();

  auto fill_missing_cards = [&]() {
    if (out_cards.size() == out_cols_0based.size()) return;
    out_cards.resize(out_cols_0based.size(), 1);
    const double* x_ptr = x_train.begin();
    for (size_t c = 0; c < out_cols_0based.size(); ++c) {
      const double* col_ptr = x_ptr + static_cast<size_t>(out_cols_0based[c]) * static_cast<size_t>(N);
      int max_k = 1;
      for (int i = 0; i < N; ++i) {
        double v = col_ptr[i];
        if (std::isfinite(v)) {
          long k = std::lround(v);
          if (k > max_k && k < 1000000L) max_k = static_cast<int>(k);
        }
      }
      out_cards[c] = max_k;
    }
  };

  if (cat_cols.isNotNull()) {
    IntegerVector cc(cat_cols);
    int n_cat = cc.size();
    out_cols_0based.reserve(n_cat);
    for (int i = 0; i < n_cat; ++i) {
      int idx1 = cc[i];
      if (idx1 == NA_INTEGER || idx1 < 1 || idx1 > D) {
        stop("cat_cols contains out-of-range or NA 1-based column index.");
      }
      out_cols_0based.push_back(idx1 - 1);
    }
    if (cat_cardinalities.isNotNull()) {
      IntegerVector cards(cat_cardinalities);
      if (cards.size() != n_cat) {
        stop("cat_cardinalities length must match cat_cols length.");
      }
      out_cards.reserve(n_cat);
      for (int i = 0; i < n_cat; ++i) {
        int cv = cards[i];
        out_cards.push_back((cv == NA_INTEGER || cv < 1) ? 1 : cv);
      }
    } else {
      fill_missing_cards();
    }
    return;
  }

  SEXP cs_attr = x_train.attr("cat_schema");
  if (!Rf_isNull(cs_attr) && TYPEOF(cs_attr) == VECSXP) {
    List cs(cs_attr);
    if (cs.containsElementNamed("cols")) {
      IntegerVector cc = cs["cols"];
      int n_cat = cc.size();
      out_cols_0based.reserve(n_cat);
      for (int i = 0; i < n_cat; ++i) {
        int idx1 = cc[i];
        if (idx1 != NA_INTEGER && idx1 >= 1 && idx1 <= D) {
          out_cols_0based.push_back(idx1 - 1);
        }
      }
      if (cs.containsElementNamed("cardinalities") && static_cast<int>(out_cols_0based.size()) == n_cat) {
        IntegerVector cards = cs["cardinalities"];
        if (cards.size() == n_cat) {
          out_cards.reserve(n_cat);
          for (int i = 0; i < n_cat; ++i) {
            int cv = cards[i];
            out_cards.push_back((cv == NA_INTEGER || cv < 1) ? 1 : cv);
          }
        }
      }
      fill_missing_cards();
    }
  }
}

//' Train RealMLP Model in C++
//'
//' @param x_train Numeric matrix of training features.
//' @param y_train Numeric vector of training targets.
//' @param x_val Optional numeric matrix of validation features.
//' @param y_val Optional numeric vector of validation targets.
//' @param task String: "regression", "classification", or "multiclass".
//' @param n_epochs Integer: number of training epochs (default 256).
//' @param batch_size Integer: batch size (default 256).
//' @param lr Numeric: base learning rate (<0 for tuned defaults).
//' @param early_stopping_rounds Integer: patience for early stopping (0 = disabled).
//' @param seed Integer: random seed.
//' @param verbose Integer: verbosity level (0 = silent, 1 = normal, 2 = detailed).
//' @param num_classes Integer: number of classes for multiclass task.
//' @param threads Integer: number of threads for parallel computation.
//' @param metric String: validation metric to optimize and report.
//' @param hidden_dim Integer: hidden layer dimension (default 256).
//' @param n_cycles Integer: number of cycles in the coslog schedule (default 4; 0 = auto-scale based on epochs).
//' @param stop_epoch Integer: optional target stopping epoch (<= n_epochs) when refitting without validation while preserving the n_epochs coslog schedule horizon (default 0 = run all n_epochs).
//' @param compute_importances Logical: whether to compute feature importances via mean occlusion (default TRUE).
//' @param p_drop Numeric: hidden dropout probability with flat-cosine schedule (<0 = capacity/epoch-adaptive default up to 0.15).
//' @param weight_decay Numeric: decoupled AdamW weight decay strength (default 0.02, matching PyTabKit RealMLP_TD).
//' @param label_smoothing Numeric: classification label smoothing epsilon in [0, 0.4] (default 0.0, matching PyTabKit TabArena).
//' @param cat_cols Optional 1-based integer indices of categorical columns.
//' @param cat_cardinalities Optional integer cardinalities aligned with `cat_cols`.
//' @param d_embedding Maximum learned embedding dimension per categorical feature (default 8).
//' @return A List containing model weights, training statistics, and feature importances.
// [[Rcpp::export]]
List rcpp_realmlp_train(NumericMatrix x_train,
                        NumericVector y_train,
                        Nullable<NumericMatrix> x_val = R_NilValue,
                        Nullable<NumericVector> y_val = R_NilValue,
                        std::string task = "regression",
                        int n_epochs = 256,
                        int batch_size = -1,
                        double lr = -1.0,
                        int early_stopping_rounds = 0,
                        int seed = 42,
                        int verbose = 0,
                        int num_classes = 0,
                        int threads = 1,
                        std::string metric = "default",
                        int hidden_dim = 256,
                        int n_cycles = 4,
                        int stop_epoch = 0,
                        bool compute_importances = true,
                        double p_drop = -1.0,
                        double weight_decay = 0.02,
                        double label_smoothing = 0.0,
                        Nullable<IntegerVector> cat_cols = R_NilValue,
                        Nullable<IntegerVector> cat_cardinalities = R_NilValue,
                        int d_embedding = 8) {

  int N = x_train.nrow();
  int D = x_train.ncol();

  if (N <= 0 || D <= 0) Rcpp::stop("x_train must have positive dimensions.");
  if (y_train.size() != N) Rcpp::stop("y_train length must match nrow(x_train).");

  bool is_cls = (task == "classification");
  bool is_multi = (task == "multiclass");

  int actual_cycles = n_cycles;
  if (actual_cycles <= 0) {
    if (n_epochs < 64) {
      actual_cycles = 2;
    } else if (n_epochs < 150) {
      actual_cycles = 3;
    } else {
      actual_cycles = 4;
    }
  }

  int out_dim = 1;
  if (is_multi) {
    if (num_classes <= 1) {
      stop("num_classes must be >= 2 for multiclass task.");
    }
    out_dim = num_classes;
  }

  // Tuned defaults for learning rate (matches PyTabKit TD defaults: 0.04 for classification, 0.20 for regression)
  double base_lr = lr;
  if (base_lr <= 0.0) {
    base_lr = (is_cls || is_multi) ? 0.04 : 0.20;
  }

  // RAII thread state management: keep BLAS/Eigen inline (1 thread) when minibatch matrices are small
  // so Apple Accelerate GCD dispatch never collides with OpenMP worker threads across 8 GEMMs/batch.
  const bool inline_blas = (hidden_dim <= 512);
  ThreadGuard thread_guard(threads, inline_blas, inline_blas);

  // Resolve categorical vs numeric columns (explicit args or cat_schema attribute)
  std::vector<int> cat_cols_0based;
  std::vector<int> cat_cards;
  resolve_realmlp_cat_schema_args(x_train, N, D, cat_cols, cat_cardinalities, cat_cols_0based, cat_cards);

  // Initialize model (partitions raw columns into numeric + categorical and builds PBLD + cat embeddings)
  RealMLPModel model;
  model.init(D, out_dim, task, seed, hidden_dim, cat_cols_0based, cat_cards, std::max(1, d_embedding));

  const int n_num = static_cast<int>(model.num_col_indices.size());
  const int n_cat = static_cast<int>(model.cat_col_indices.size());
  const double clip_bound = model.smooth_clip_bound; // 6.0: z-score + gentle SmoothClip(-6, 6)

  // Standardized numeric matrix (N x n_num) + integer categorical matrix (N x n_cat)
  const double* x_train_ptr = x_train.begin();
  Eigen::MatrixXf X_tr(N, n_num);
  Eigen::MatrixXi X_cat_tr(N, n_cat);
  Eigen::VectorXd x_mean(n_num);
  Eigen::VectorXd x_std(n_num);
  Eigen::VectorXd x_inv_std(n_num);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_num >= 2 && static_cast<size_t>(N) * static_cast<size_t>(n_num) >= 32768u)
#endif
  for (int j = 0; j < n_num; ++j) {
    const double* col_ptr = x_train_ptr + static_cast<size_t>(model.num_col_indices[j]) * static_cast<size_t>(N);
    evofe::nn::FiniteColumnStats stats = evofe::nn::compute_finite_column_stats(col_ptr, N);
    x_mean(j) = stats.mean;
    if (!std::isfinite(stats.sd) || stats.sd < 1e-6) {
      x_std(j) = 0.0; // marks constant column for exact train/predict parity
      x_inv_std(j) = 0.0;
    } else {
      x_std(j) = stats.sd;
      x_inv_std(j) = 1.0 / stats.sd;
    }
  }
  if (n_num > 0) {
    fuse_standardize_smooth_clip_cols_f32(x_train_ptr, X_tr.data(), N, model.num_col_indices,
                                          x_mean.data(), x_inv_std.data(), clip_bound);
  }
  if (n_cat > 0) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_cat >= 2 && static_cast<size_t>(N) * static_cast<size_t>(n_cat) >= 32768u)
#endif
    for (int c = 0; c < n_cat; ++c) {
      const double* src_col = x_train_ptr + static_cast<size_t>(model.cat_col_indices[c]) * static_cast<size_t>(N);
      int* dst_col = X_cat_tr.col(c).data();
      const int card = model.cat_cardinalities[c];
      for (int i = 0; i < N; ++i) {
        dst_col[i] = RealMLPModel::encode_cat_val(src_col[i], card);
      }
    }
  }

  // Targets processing (FP32)
  Eigen::MatrixXf Y_tr(N, out_dim);
  double y_mean_val = 0.0;
  double y_std_val = 1.0;
  double y_min_val = -std::numeric_limits<double>::infinity();
  double y_max_val = std::numeric_limits<double>::infinity();
  const double ls_eps = (std::isfinite(label_smoothing) && label_smoothing > 0.0)
      ? std::clamp(label_smoothing, 0.0, 0.4)
      : 0.0;

  if (task == "regression") {
    double sum = 0.0;
    double ymin = std::numeric_limits<double>::infinity();
    double ymax = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < N; ++i) {
      double yv = y_train[i];
      if (!std::isfinite(yv)) Rcpp::stop("y_train contains non-finite values.");
      sum += yv;
      if (yv < ymin) ymin = yv;
      if (yv > ymax) ymax = yv;
    }
    y_mean_val = sum / N;
    y_min_val = ymin;
    y_max_val = ymax;

    double sum_sq = 0.0;
    for (int i = 0; i < N; ++i) {
      double diff = y_train[i] - y_mean_val;
      sum_sq += diff * diff;
    }
    y_std_val = std::sqrt(sum_sq / std::max(1, N - 1));
    if (y_std_val < 1e-8 || !std::isfinite(y_std_val)) y_std_val = 1.0;

    for (int i = 0; i < N; ++i) {
      Y_tr(i, 0) = static_cast<float>((y_train[i] - y_mean_val) / y_std_val);
    }
  } else if (is_cls) {
    for (int i = 0; i < N; ++i) {
      double yv = y_train[i];
      if (!std::isfinite(yv)) Rcpp::stop("y_train contains non-finite values.");
      double y_val_raw = (yv > 0.0) ? 1.0 : 0.0;
      Y_tr(i, 0) = static_cast<float>(y_val_raw * (1.0 - ls_eps) + 0.5 * ls_eps);
    }
  } else {
    float eps_smooth = static_cast<float>(ls_eps);
    float smooth_base = eps_smooth / static_cast<float>(out_dim);
    Y_tr.fill(smooth_base);
    for (int i = 0; i < N; ++i) {
      double yv = y_train[i];
      if (!std::isfinite(yv)) Rcpp::stop("y_train contains non-finite values.");
      if (yv >= -0.5 && yv < static_cast<double>(out_dim) - 0.5) {
        int c = static_cast<int>(std::lround(yv));
        if (c >= 0 && c < out_dim) {
          Y_tr(i, c) += (1.0f - eps_smooth);
        }
      }
    }
  }

  model.y_mean = y_mean_val;
  model.y_std = y_std_val;
  model.y_min = y_min_val;
  model.y_max = y_max_val;
  model.x_mean = x_mean;
  model.x_std = x_std;

  // Validation data
  bool has_x_val = x_val.isNotNull();
  bool has_val = (has_x_val && y_val.isNotNull());
  Eigen::MatrixXf X_v;
  Eigen::MatrixXi X_cat_v;
  NumericVector y_v_vec;
  const double* y_v_ptr = nullptr;
  int N_val = 0;

  if (has_x_val) {
    NumericMatrix xv(x_val);
    if (xv.ncol() != D) Rcpp::stop("x_val ncol must match x_train ncol.");
    N_val = xv.nrow();
    if (has_val) {
      y_v_vec = NumericVector(y_val);
      if (y_v_vec.size() != N_val) Rcpp::stop("y_val length must match nrow(x_val).");
      y_v_ptr = y_v_vec.begin();
    }
    X_v.resize(N_val, n_num);
    X_cat_v.resize(N_val, n_cat);
    if (n_num > 0) {
      fuse_standardize_smooth_clip_cols_f32(xv.begin(), X_v.data(), N_val, model.num_col_indices,
                                            x_mean.data(), x_inv_std.data(), clip_bound);
    }
    if (n_cat > 0) {
      const double* xv_ptr = xv.begin();
      for (int c = 0; c < n_cat; ++c) {
        const double* src_col = xv_ptr + static_cast<size_t>(model.cat_col_indices[c]) * static_cast<size_t>(N_val);
        int* dst_col = X_cat_v.col(c).data();
        const int card = model.cat_cardinalities[c];
        for (int i = 0; i < N_val; ++i) {
          dst_col[i] = RealMLPModel::encode_cat_val(src_col[i], card);
        }
      }
    }
  }

  int embed_dim = model.total_embed_dim();

  // Training parameters: if batch_size > 0, use user choice (clamped to N); if <= 0, use smart auto defaults
  int actual_batch_size = 256;
  if (batch_size > 0) {
    actual_batch_size = std::min(batch_size, N);
  } else {
    // Smart auto batch sizing based on dataset size for peak throughput & convergence
    if (N >= 32000) {
      actual_batch_size = 1024;
    } else if (N >= 8000) {
      actual_batch_size = 512;
    } else if (N > 32) {
      actual_batch_size = std::min(256, std::max(32, N / 4));
    } else {
      actual_batch_size = std::max(1, N);
    }
  }
  actual_batch_size = std::max(1, actual_batch_size);
  int n_batches = (N + actual_batch_size - 1) / actual_batch_size;
  int total_steps = n_epochs * n_batches;

  double beta1 = 0.9;
  double beta2 = 0.95;
  double eps = 1e-8;
  // Capacity/epoch-adaptive dropout when p_drop < 0 (auto): full 0.15 for H>=256 & ep>=48,
  // smoothly ramping to 0 for narrow/short Stage-2 fits (e.g. H=128, 12-30 epochs).
  double base_p_drop = 0.0;
  if (!std::isfinite(p_drop) || p_drop < 0.0) {
    double h_fac = std::clamp(static_cast<double>(hidden_dim - 128) / 128.0, 0.0, 1.0);
    double e_fac = std::clamp(static_cast<double>(n_epochs - 16) / 32.0, 0.0, 1.0);
    base_p_drop = 0.15 * h_fac * e_fac;
  } else {
    base_p_drop = std::clamp(p_drop, 0.0, 0.75);
  }
  const double base_wd = (std::isfinite(weight_decay) && weight_decay > 0.0) ? std::max(0.0, weight_decay) : 0.0;
  const double wd_batch_norm = std::max(1.0, static_cast<double>(n_batches) / 64.0);

  std::mt19937 shuffle_rng(static_cast<unsigned int>(seed + 100));
  std::vector<int> perm(N);
  for (int i = 0; i < N; ++i) perm[i] = i;

  // PyTabKit Neural Tangent Parameterization (NTP) scaling factors:
  // Fused directly into BLAS cblas_sgemm alpha parameter for zero overhead.
  float inv_sqrt_w1 = 1.0f / std::sqrt(static_cast<float>(std::max(1, embed_dim)));
  float inv_sqrt_hidden = 1.0f / std::sqrt(static_cast<float>(std::max(1, hidden_dim)));

  int max_epochs = (stop_epoch > 0 && stop_epoch < n_epochs) ? stop_epoch : n_epochs;

  double best_val_score = std::numeric_limits<double>::quiet_NaN();
  std::string val_metric_nm = "Val metric";
  RealMLPModel::StateSnapshot best_snapshot;
  bool has_best_snapshot = false;
  int no_improve_epochs = 0;
  int collapsed_epochs = 0;
  int nonfinite_epochs = 0;
  bool stopped_early = false;
  int stopped_epoch = max_epochs;
  int best_epoch = max_epochs;

  int log_interval = (verbose >= 3) ? 1 : ((verbose >= 2) ? 32 : 64);

  if (verbose >= 1) {
    std::string es_info = (early_stopping_rounds > 0 && has_val) ?
      (" (early stopping patience=" + std::to_string(early_stopping_rounds) + ")") :
      ((max_epochs < n_epochs) ? (" (target best epoch=" + std::to_string(max_epochs) + ")") : "");
    std::string cycle_info = (n_cycles <= 0) ?
      ("cycles: " + std::to_string(actual_cycles) + " [auto]") :
      ("cycles: " + std::to_string(actual_cycles));
    std::string feat_info = (n_cat > 0)
      ? (std::to_string(D) + " features: " + std::to_string(n_num) + " num, " + std::to_string(n_cat) + " cat")
      : (std::to_string(D) + " features");
    Rprintf("    [RealMLP C++ %s] Starting training: %d rows (%s) (epochs: %d, batch: %d, hidden: %d, %s%s)...\n",
            task.c_str(), N, feat_info.c_str(), n_epochs, actual_batch_size, hidden_dim, cycle_info.c_str(), es_info.c_str());
  }

  // ===== Pre-allocate ALL workspace (the key optimization) =====
  int max_B = actual_batch_size;

  int max_threads = (threads > 0) ? threads : 1;
#ifdef _OPENMP
  max_threads = std::max(1, omp_get_max_threads());
#endif

  TrainWorkspace ws;
  ws.allocate(max_B, n_num, out_dim, hidden_dim, embed_dim,
              n_num, model.embedder.k_freq, model.embedder.d_proj, N, max_threads,
              model.cat_cardinalities, model.cat_emb_dims);

  ValidationWorkspace val_ws;
  if (has_x_val && N_val > 0) {
    val_ws.allocate(N_val, n_num, out_dim, hidden_dim, embed_dim, model.embedder.k_freq, max_threads);
  }

  int step = 0;
  double t_shuf_s = 0.0, t_emb_fwd_s = 0.0, t_mlp_fwd_s = 0.0, t_loss_s = 0.0;
  double t_mlp_bwd_s = 0.0, t_emb_bwd_s = 0.0, t_adam_mlp_s = 0.0, t_imp_s = 0.0;
  using Clock = std::chrono::high_resolution_clock;
  const bool do_prof = (verbose >= 2);
  size_t total_mlp_params =
      static_cast<size_t>(embed_dim + 1) * static_cast<size_t>(hidden_dim) +
      2u * static_cast<size_t>(hidden_dim + 1) * static_cast<size_t>(hidden_dim) +
      static_cast<size_t>(hidden_dim + 1) * static_cast<size_t>(out_dim);

  for (int epoch = 0; epoch < max_epochs; ++epoch) {
    Clock::time_point t_sh0{};
    if (do_prof) t_sh0 = Clock::now();
    // Shuffle dataset once per epoch: column-contiguous raw pointers for hardware prefetching
    std::shuffle(perm.begin(), perm.end(), shuffle_rng);
    const int* __restrict__ p_idx = perm.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_num >= 4 && static_cast<size_t>(N) * static_cast<size_t>(n_num) >= 32768u)
#endif
    for (int j = 0; j < n_num; ++j) {
      const float* __restrict__ src = X_tr.col(j).data();
      float* __restrict__ dst = ws.X_shuf.col(j).data();
      for (int i = 0; i < N; ++i) {
        dst[i] = src[p_idx[i]];
      }
    }
    for (int c = 0; c < n_cat; ++c) {
      const int* __restrict__ src = X_cat_tr.col(c).data();
      int* __restrict__ dst = ws.X_cat_shuf.col(c).data();
      for (int i = 0; i < N; ++i) {
        dst[i] = src[p_idx[i]];
      }
    }
    for (int c = 0; c < out_dim; ++c) {
      const float* __restrict__ src = Y_tr.col(c).data();
      float* __restrict__ dst = ws.Y_shuf.col(c).data();
      for (int i = 0; i < N; ++i) {
        dst[i] = src[p_idx[i]];
      }
    }
    if (do_prof) t_shuf_s += std::chrono::duration<double>(Clock::now() - t_sh0).count();

    double epoch_loss_sum = 0.0;

    for (int b = 0; b < n_batches; ++b) {
      step++;
      int start = b * actual_batch_size;
      int end = std::min(start + actual_batch_size, N);
      int cur_B = end - start;
      if (cur_B <= 0) break;

      // Views into shuffled data — no copy needed
      auto X_batch = ws.X_shuf.middleRows(start, cur_B);
      auto X_cat_batch = ws.X_cat_shuf.middleRows(start, cur_B);
      auto Y_batch = ws.Y_shuf.middleRows(start, cur_B);

      double t_norm = (static_cast<double>(step) - 0.5) / static_cast<double>(std::max(1, total_steps));
      double sched_val = coslog_schedule(t_norm, actual_cycles);
      double reg_sched = flat_cos_schedule(t_norm);
      double cur_lr = base_lr * sched_val;
      // PyTabKit-aligned decoupled AdamW: scales with cur_lr * wd * flat_cos(t), so weights never
      // shrink at coslog troughs (lr -> 0) and PBLD/act_a use 0.01x (0.1 * 0.1) factor.
      double wd_unit = (base_wd > 0.0) ? ((cur_lr * (base_wd * reg_sched)) / wd_batch_norm) : 0.0;
      double wd_w = wd_unit;
      double wd_fs = wd_unit;
      double wd_pbld = wd_unit * 0.01;
      double wd_act = wd_unit * 0.01;
      double wd_cat = wd_unit;
      float cur_p_drop = static_cast<float>(base_p_drop * reg_sched);
      uint32_t drop_seed = static_cast<uint32_t>(seed) * 0x9e3779b1u ^ (static_cast<uint32_t>(step) * 0x85ebca6bu);
      double b1_corr = 1.0 - std::pow(beta1, step);
      double b2_corr = 1.0 - std::pow(beta2, step);

      // 1. Forward Embeddings (PBLD numeric + learned categorical lookups)
      Clock::time_point t_ef0{};
      if (do_prof) t_ef0 = Clock::now();
      model.embed_forward(X_batch, X_cat_batch, ws.E, ws.cache_Z, ws.cache_Theta, true);
      if (do_prof) t_emb_fwd_s += std::chrono::duration<double>(Clock::now() - t_ef0).count();

      // 2. Forward MLP — writes into ws.H0..H3, ws.Out (with parametric activation + scheduled dropout)
      Clock::time_point t_mf0{};
      if (do_prof) t_mf0 = Clock::now();
      model.forward_mlp(ws.E, cur_B, ws.H0, ws.A1, ws.H1, ws.A2, ws.H2, ws.A3, ws.H3, ws.Out,
                        cur_p_drop, drop_seed,
                        ws.drop_mask1.data(), ws.drop_mask2.data(), ws.drop_mask3.data());
      if (do_prof) t_mlp_fwd_s += std::chrono::duration<double>(Clock::now() - t_mf0).count();

      // Views for current batch size
      auto Out_b = ws.Out.topRows(cur_B);
      auto grad_out_b = ws.grad_out.topRows(cur_B);

      // 3. Loss & output gradient
      Clock::time_point t_ls0{};
      if (do_prof) t_ls0 = Clock::now();
      double batch_loss = 0.0;

      if (task == "regression") {
        grad_out_b.noalias() = Out_b - Y_batch;
        batch_loss = static_cast<double>(grad_out_b.squaredNorm()) / cur_B;
        grad_out_b *= (2.0f / static_cast<float>(cur_B));
      } else if (is_cls) {
        double loss_sum = 0.0;
        double inv_B = 1.0 / cur_B;
        float inv_B_f = static_cast<float>(inv_B);

        for (int i = 0; i < cur_B; ++i) {
          double raw_z = static_cast<double>(Out_b(i, 0));
          double z = std::isfinite(raw_z) ? std::clamp(raw_z, -30.0, 30.0) : 0.0;
          double ez = std::exp(-std::abs(z));
          double inv_1p = 1.0 / (1.0 + ez);
          double p = (z >= 0.0) ? inv_1p : (ez * inv_1p);
          double y = static_cast<double>(Y_batch(i, 0));
          grad_out_b(i, 0) = inv_B_f * static_cast<float>(p - y);
          loss_sum += std::log1p(ez) + std::max(z, 0.0) - y * z;
        }
        batch_loss = loss_sum * inv_B;
      } else {
        auto P_b = ws.P.topRows(cur_B);
        for (int i = 0; i < cur_B; ++i) {
          double raw0 = static_cast<double>(Out_b(i, 0));
          double max_val = std::isfinite(raw0) ? std::clamp(raw0, -50.0, 50.0) : 0.0;
          for (int c = 1; c < out_dim; ++c) {
            double raw = static_cast<double>(Out_b(i, c));
            double v = std::isfinite(raw) ? std::clamp(raw, -50.0, 50.0) : 0.0;
            if (v > max_val) max_val = v;
          }
          double sum_exp = 0.0;
          for (int c = 0; c < out_dim; ++c) {
            double raw = static_cast<double>(Out_b(i, c));
            double v = std::isfinite(raw) ? std::clamp(raw, -50.0, 50.0) : 0.0;
            double ep = std::exp(v - max_val);
            P_b(i, c) = static_cast<float>(ep);
            sum_exp += ep;
          }
          if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
            float inv_sum = static_cast<float>(1.0 / sum_exp);
            for (int c = 0; c < out_dim; ++c) {
              P_b(i, c) *= inv_sum;
            }
          } else {
            float inv_dim = 1.0f / static_cast<float>(out_dim);
            for (int c = 0; c < out_dim; ++c) {
              P_b(i, c) = inv_dim;
            }
          }
          double dot_yz = 0.0;
          for (int c = 0; c < out_dim; ++c) {
            double raw = static_cast<double>(Out_b(i, c));
            double v = std::isfinite(raw) ? std::clamp(raw, -50.0, 50.0) : 0.0;
            dot_yz += static_cast<double>(Y_batch(i, c)) * (v - max_val);
          }
          batch_loss += ((sum_exp > 0.0 && std::isfinite(sum_exp)) ? std::log(sum_exp) : std::log(static_cast<double>(out_dim))) - dot_yz;
        }
        batch_loss /= cur_B;
        grad_out_b.noalias() = (1.0f / static_cast<float>(cur_B)) * (P_b - Y_batch);
      }
      float max_g = grad_out_b.array().abs().maxCoeff();
      if (!std::isfinite(max_g)) {
        for (int c = 0; c < out_dim; ++c) {
          float* g_col = grad_out_b.col(c).data();
          for (int i = 0; i < cur_B; ++i) {
            g_col[i] = std::isfinite(g_col[i]) ? std::clamp(g_col[i], -10.0f, 10.0f) : 0.0f;
          }
        }
      } else if (max_g > 10.0f) {
        grad_out_b *= (10.0f / max_g);
      }

      epoch_loss_sum += batch_loss;
      if (do_prof) t_loss_s += std::chrono::duration<double>(Clock::now() - t_ls0).count();

      // 4. Backprop MLP — use pre-allocated FP32 workspace (AMX cblas_sgemm + SELU H-reuse)
      Clock::time_point t_mb0{};
      if (do_prof) t_mb0 = Clock::now();
      auto E_b = ws.E.topRows(cur_B);
      int embed_d = static_cast<int>(E_b.cols());
      evofe::nn::ActType act = model.act_type();

      gemm_f32(false, true, cur_B, hidden_dim, out_dim, ws.grad_out, model.W4.val, ws.delta3, inv_sqrt_hidden);
      apply_parametric_act_bwd_accum(ws.A3.topRows(cur_B), model.b3.val, model.act_a3.val,
                                     ws.delta3.topRows(cur_B), ws.grad_b3, ws.grad_act_a3,
                                     act, cur_p_drop, ws.drop_mask3.data());

      gemm_f32(false, true, cur_B, hidden_dim, hidden_dim, ws.delta3, model.W3.val, ws.delta2, inv_sqrt_hidden);
      apply_parametric_act_bwd_accum(ws.A2.topRows(cur_B), model.b2.val, model.act_a2.val,
                                     ws.delta2.topRows(cur_B), ws.grad_b2, ws.grad_act_a2,
                                     act, cur_p_drop, ws.drop_mask2.data());

      gemm_f32(false, true, cur_B, hidden_dim, hidden_dim, ws.delta2, model.W2.val, ws.delta1, inv_sqrt_hidden);
      apply_parametric_act_bwd_accum(ws.A1.topRows(cur_B), model.b1.val, model.act_a1.val,
                                     ws.delta1.topRows(cur_B), ws.grad_b1, ws.grad_act_a1,
                                     act, cur_p_drop, ws.drop_mask1.data());

      gemm_f32(false, true, cur_B, embed_d, hidden_dim, ws.delta1, model.W1.val, ws.delta0, inv_sqrt_w1);
      auto delta0_b = ws.delta0.topRows(cur_B);

      // Fused parallel column-wise pass for grad_scale and delta_E
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (embed_d >= 4 && static_cast<size_t>(cur_B) * static_cast<size_t>(embed_d) >= 32768u)
#endif
      for (int c = 0; c < embed_d; ++c) {
        float sc = model.front_scale.val(0, c);
        const float* d0_col = delta0_b.col(c).data();
        const float* e_col = E_b.col(c).data();
        float* de_col = ws.delta_E.col(c).data();
        float sum_scale = 0.0f;
        for (int r = 0; r < cur_B; ++r) {
          sum_scale += e_col[r] * d0_col[r];
          de_col[r] = d0_col[r] * sc;
        }
        ws.grad_scale(0, c) = sum_scale;
      }

      // Computation of layer weight gradients W1, W2, W3, W4 via Apple Accelerate cblas_sgemm
      gemm_f32(true, false, embed_d, hidden_dim, cur_B, ws.H0, ws.delta1, ws.grad_W1, inv_sqrt_w1);
      gemm_f32(true, false, hidden_dim, hidden_dim, cur_B, ws.H1, ws.delta2, ws.grad_W2, inv_sqrt_hidden);
      gemm_f32(true, false, hidden_dim, hidden_dim, cur_B, ws.H2, ws.delta3, ws.grad_W3, inv_sqrt_hidden);
      gemm_f32(true, false, hidden_dim, out_dim, cur_B, ws.H3, ws.grad_out, ws.grad_W4, inv_sqrt_hidden);
      ws.grad_b4 = grad_out_b.colwise().sum();
      if (do_prof) t_mlp_bwd_s += std::chrono::duration<double>(Clock::now() - t_mb0).count();

      // 5. Backprop PBLD + Categorical Embeddings and AdamW update (zero inner-loop heap allocations)
      Clock::time_point t_eb0{};
      if (do_prof) t_eb0 = Clock::now();
      model.embed_backward_and_update(X_batch, X_cat_batch, ws.delta_E.topRows(cur_B),
                                      ws.cache_Z, ws.cache_Theta,
                                      ws.grad_W_tls, ws.grad_Z_tls, ws.grad_Th_tls,
                                      ws.grad_cat,
                                      cur_lr, beta1, beta2, eps, b1_corr, b2_corr,
                                      wd_pbld, wd_cat);
      if (do_prof) t_emb_bwd_s += std::chrono::duration<double>(Clock::now() - t_eb0).count();

      // 6. Parallel layer-wise AdamW update with per-matrix L2 gradient clipping (scale 6.0, weights 1.0, bias/act_a 0.1)
      Clock::time_point t_ad0{};
      if (do_prof) t_ad0 = Clock::now();
      auto update_small_params = [&]() {
        clip_and_sanitize_grad(ws.grad_scale, 2.0f);
        model.front_scale.update_serial(ws.grad_scale, cur_lr * 6.0, beta1, beta2, eps, b1_corr, b2_corr);
        if (wd_fs > 0.0) {
          // Gentle decoupled decay of front_scale toward neutral 1.0 (not 0.0)
          const float keep_fs = static_cast<float>(1.0 - std::min(0.1, wd_fs));
          float* fs_ptr = model.front_scale.val.data();
          const int fs_sz = static_cast<int>(model.front_scale.val.size());
          for (int i = 0; i < fs_sz; ++i) {
            fs_ptr[i] = 1.0f + (fs_ptr[i] - 1.0f) * keep_fs;
          }
        }
        clip_and_sanitize_grad(ws.grad_b1, 2.0f);
        clip_and_sanitize_grad(ws.grad_b2, 2.0f);
        clip_and_sanitize_grad(ws.grad_b3, 2.0f);
        clip_and_sanitize_grad(ws.grad_act_a1, 2.0f);
        clip_and_sanitize_grad(ws.grad_act_a2, 2.0f);
        clip_and_sanitize_grad(ws.grad_act_a3, 2.0f);
        clip_and_sanitize_grad(ws.grad_W4, 5.0f);
        clip_and_sanitize_grad(ws.grad_b4, 2.0f);
        model.b1.update_serial(ws.grad_b1, cur_lr * 0.1, beta1, beta2, eps, b1_corr, b2_corr);
        model.b2.update_serial(ws.grad_b2, cur_lr * 0.1, beta1, beta2, eps, b1_corr, b2_corr);
        model.b3.update_serial(ws.grad_b3, cur_lr * 0.1, beta1, beta2, eps, b1_corr, b2_corr);
        model.act_a1.update_serial_wd_step(ws.grad_act_a1, cur_lr * 0.1, beta1, beta2, eps, b1_corr, b2_corr, wd_act);
        model.act_a2.update_serial_wd_step(ws.grad_act_a2, cur_lr * 0.1, beta1, beta2, eps, b1_corr, b2_corr, wd_act);
        model.act_a3.update_serial_wd_step(ws.grad_act_a3, cur_lr * 0.1, beta1, beta2, eps, b1_corr, b2_corr, wd_act);
        model.act_a1.val = model.act_a1.val.cwiseMax(-2.0f).cwiseMin(3.0f);
        model.act_a2.val = model.act_a2.val.cwiseMax(-2.0f).cwiseMin(3.0f);
        model.act_a3.val = model.act_a3.val.cwiseMax(-2.0f).cwiseMin(3.0f);
        model.W4.update_serial_wd_step(ws.grad_W4, cur_lr * 1.0, beta1, beta2, eps, b1_corr, b2_corr, wd_w);
        model.b4.update_serial(ws.grad_b4, cur_lr * 0.1, beta1, beta2, eps, b1_corr, b2_corr);
      };
#if defined(_OPENMP)
#pragma omp parallel sections if (max_threads >= 2 && total_mlp_params >= 32768u)
      {
#pragma omp section
        {
          clip_and_sanitize_grad(ws.grad_W1, 5.0f);
          model.W1.update_serial_wd_step(ws.grad_W1, cur_lr * 1.0, beta1, beta2, eps, b1_corr, b2_corr, wd_w);
        }
#pragma omp section
        {
          clip_and_sanitize_grad(ws.grad_W2, 5.0f);
          model.W2.update_serial_wd_step(ws.grad_W2, cur_lr * 1.0, beta1, beta2, eps, b1_corr, b2_corr, wd_w);
        }
#pragma omp section
        {
          clip_and_sanitize_grad(ws.grad_W3, 5.0f);
          model.W3.update_serial_wd_step(ws.grad_W3, cur_lr * 1.0, beta1, beta2, eps, b1_corr, b2_corr, wd_w);
        }
#pragma omp section
        {
          update_small_params();
        }
      }
#else
      clip_and_sanitize_grad(ws.grad_W1, 5.0f);
      model.W1.update_serial_wd_step(ws.grad_W1, cur_lr * 1.0, beta1, beta2, eps, b1_corr, b2_corr, wd_w);
      clip_and_sanitize_grad(ws.grad_W2, 5.0f);
      model.W2.update_serial_wd_step(ws.grad_W2, cur_lr * 1.0, beta1, beta2, eps, b1_corr, b2_corr, wd_w);
      clip_and_sanitize_grad(ws.grad_W3, 5.0f);
      model.W3.update_serial_wd_step(ws.grad_W3, cur_lr * 1.0, beta1, beta2, eps, b1_corr, b2_corr, wd_w);
      update_small_params();
#endif
      if (do_prof) t_adam_mlp_s += std::chrono::duration<double>(Clock::now() - t_ad0).count();
    }

    double avg_train_loss = epoch_loss_sum / n_batches;
    double val_score = std::numeric_limits<double>::quiet_NaN();

    if (has_val && N_val > 0) {
      model.embed_forward_nocache(X_v, X_cat_v, val_ws.E, val_ws.thread_Z_buf);
      model.forward_predict_inplace(val_ws.E, N_val, val_ws, val_ws.preds);
      MetricResult m_res = compute_val_metric(val_ws.preds, y_v_ptr, task, metric, out_dim, &val_ws.auc_pairs, threads);
      val_score = m_res.score;
      val_metric_nm = m_res.name;

      bool is_better = false;
      if (std::isfinite(val_score)) {
        if (std::isnan(best_val_score)) {
          is_better = true;
        } else {
          double rel_tol = 1e-6 * std::max(1.0, std::abs(best_val_score));
          is_better = m_res.higher_is_better ? (val_score > best_val_score + rel_tol)
                                             : (val_score < best_val_score - rel_tol);
        }
      }

      if (is_better) {
        best_val_score = val_score;
        best_snapshot.capture_from(model);
        has_best_snapshot = true;
        best_epoch = epoch + 1;
        no_improve_epochs = 0;
        collapsed_epochs = 0;
        nonfinite_epochs = 0;
      } else {
        no_improve_epochs++;
        if (!std::isfinite(val_score) || !std::isfinite(avg_train_loss)) {
          nonfinite_epochs++;
        } else {
          nonfinite_epochs = 0;
          // Collapse-only detection: never aborts healthy cyclic runs; only triggers if
          // validation predictions collapse to a constant (sd < 1e-5) with severe loss degradation.
          double max_pred_sd = 0.0;
          for (int c = 0; c < out_dim; ++c) {
            const double* pc = val_ws.preds.col(c).data();
            double sm = 0.0;
            for (int i = 0; i < N_val; ++i) sm += pc[i];
            double mu = sm / static_cast<double>(N_val);
            double s2 = 0.0;
            for (int i = 0; i < N_val; ++i) {
              double d = pc[i] - mu;
              s2 += d * d;
            }
            double sd = std::sqrt(s2 / static_cast<double>(std::max(1, N_val)));
            if (sd > max_pred_sd) max_pred_sd = sd;
          }
          bool severe_deg = false;
          if (has_best_snapshot && std::isfinite(best_val_score)) {
            if (m_res.higher_is_better) {
              severe_deg = (val_score < best_val_score - 0.08);
            } else {
              severe_deg = (val_score > best_val_score * 1.15 + 1e-4);
            }
          }
          if (has_best_snapshot && max_pred_sd < 1e-5 && severe_deg) {
            collapsed_epochs++;
          } else {
            collapsed_epochs = 0;
          }
        }
      }
    }

    int cur_epoch = epoch + 1;
    bool is_best = (no_improve_epochs == 0 && has_val);
    bool should_log = (verbose >= 1) && (
      cur_epoch % log_interval == 0 ||
      cur_epoch == 1 ||
      cur_epoch == max_epochs ||
      (verbose >= 2 && is_best)
    );

    if (should_log) {
      if (has_val) {
        std::string star = is_best ? "*" : "";
        Rprintf("    [RealMLP C++ %s] Epoch %3d/%d | Train loss: %.4f | %s: %.4f (best: %.4f%s)\n",
                task.c_str(), cur_epoch, n_epochs, avg_train_loss, val_metric_nm.c_str(),
                val_score, best_val_score, star.c_str());
      } else {
        Rprintf("    [RealMLP C++ %s] Epoch %3d/%d | Train loss: %.4f\n",
                task.c_str(), cur_epoch, n_epochs, avg_train_loss);
      }
    }

    if (has_val && (nonfinite_epochs >= 2 || collapsed_epochs >= 8)) {
      stopped_early = true;
      stopped_epoch = cur_epoch;
      if (verbose >= 1) {
        Rprintf("    [RealMLP C++ %s] Collapse bailout at epoch %d (%s, best epoch = %d, best val: %.4f)\n",
                task.c_str(), cur_epoch,
                (nonfinite_epochs >= 2) ? "non-finite loss" : "constant-prediction collapse",
                best_epoch, best_val_score);
      }
      break;
    }

    if (early_stopping_rounds > 0 && has_val && no_improve_epochs >= early_stopping_rounds) {
      stopped_early = true;
      stopped_epoch = cur_epoch;
      if (verbose >= 1) {
        Rprintf("    [RealMLP C++ %s] Early stopping triggered at epoch %d (patience = %d, best epoch = %d, best val: %.4f)\n",
                task.c_str(), cur_epoch, early_stopping_rounds, best_epoch, best_val_score);
      }
      break;
    }

    if (epoch % 16 == 0) {
      R_CheckUserInterrupt();
    }
  }

  if (has_val && has_best_snapshot) {
    best_snapshot.restore_to(model);
  }

  Rcpp::RObject val_preds_sexp = R_NilValue;
  if (has_x_val && N_val > 0) {
    model.embed_forward_nocache(X_v, X_cat_v, val_ws.E, val_ws.thread_Z_buf);
    model.forward_predict_inplace(val_ws.E, N_val, val_ws, val_ws.preds);
    NumericMatrix vp(no_init(N_val, out_dim));
    std::memcpy(vp.begin(), val_ws.preds.data(), static_cast<size_t>(N_val) * out_dim * sizeof(double));
    val_preds_sexp = vp;
  }

  // Compute feature importances via Mean Occlusion Ablation in C++
  // Use validation set if provided with labels, else training set (capped at 1,000 rows for lightning speed)
  std::vector<double> importances;
  if (compute_importances) {
    bool use_val_for_imp = (has_val && N_val > 0 && y_v_ptr != nullptr);
    const Eigen::MatrixXf& X_imp_source = use_val_for_imp ? X_v : X_tr;
    const Eigen::MatrixXi& X_cat_imp_source = use_val_for_imp ? X_cat_v : X_cat_tr;
    const double* y_imp_ptr = use_val_for_imp ? y_v_ptr : y_train.begin();
    int N_avail = use_val_for_imp ? N_val : N;
    int N_eval = std::min(N_avail, 1000);

    Clock::time_point t_imp0{};
    if (do_prof) t_imp0 = Clock::now();
    FeatureImportanceWorkspace fi_ws;
    fi_ws.allocate(N_eval, D, out_dim, hidden_dim, embed_dim, model.max_feature_block_width(), model.embedder.k_freq, max_threads);
    std::vector<double> y_eval(N_eval);
    BlasThreadGuard blas_st(max_threads > 1 ? 1 : 0);
    if (N_eval == N_avail) {
      std::memcpy(y_eval.data(), y_imp_ptr, static_cast<size_t>(N_eval) * sizeof(double));
      importances = model.compute_importances(X_imp_source.topRows(N_eval), X_cat_imp_source.topRows(N_eval), y_eval, fi_ws, max_threads);
    } else {
      std::vector<int> imp_idx(N_avail);
      for (int i = 0; i < N_avail; ++i) imp_idx[i] = i;
      std::mt19937 imp_rng(static_cast<unsigned int>(seed + 777));
      for (int i = 0; i < N_eval; ++i) {
        std::uniform_int_distribution<int> dist(i, N_avail - 1);
        std::swap(imp_idx[i], imp_idx[dist(imp_rng)]);
      }
      std::sort(imp_idx.begin(), imp_idx.begin() + N_eval);
      Eigen::MatrixXf X_sub(N_eval, n_num);
      for (int c = 0; c < n_num; ++c) {
        const float* src_col = X_imp_source.col(c).data();
        float* dst_col = X_sub.col(c).data();
        for (int i = 0; i < N_eval; ++i) {
          dst_col[i] = src_col[imp_idx[i]];
        }
      }
      Eigen::MatrixXi X_cat_sub(N_eval, n_cat);
      for (int c = 0; c < n_cat; ++c) {
        const int* src_col = X_cat_imp_source.col(c).data();
        int* dst_col = X_cat_sub.col(c).data();
        for (int i = 0; i < N_eval; ++i) {
          dst_col[i] = src_col[imp_idx[i]];
        }
      }
      for (int i = 0; i < N_eval; ++i) {
        y_eval[i] = y_imp_ptr[imp_idx[i]];
      }
      importances = model.compute_importances(X_sub, X_cat_sub, y_eval, fi_ws, max_threads);
    }
    if (do_prof) t_imp_s += std::chrono::duration<double>(Clock::now() - t_imp0).count();
  }

  if (verbose >= 2) {
    double total_sec = t_shuf_s + t_emb_fwd_s + t_mlp_fwd_s + t_loss_s + t_mlp_bwd_s + t_emb_bwd_s + t_adam_mlp_s + t_imp_s;
    Rprintf("    [RealMLP Profile (threads=%d)] Total: %.3fs | Shuf: %.3fs | EmbFwd: %.3fs | MLPFwd: %.3fs | Loss: %.3fs | MLPBwd: %.3fs | EmbBwd: %.3fs | AdamMLP: %.3fs | Imp: %.3fs\n",
            threads, total_sec, t_shuf_s, t_emb_fwd_s, t_mlp_fwd_s, t_loss_s, t_mlp_bwd_s, t_emb_bwd_s, t_adam_mlp_s, t_imp_s);
  }


  List res = List::create(
    Named("model_state") = model_to_list(model),
    Named("val_preds") = val_preds_sexp,
    Named("importances") = wrap(importances),
    Named("stopped_early") = stopped_early,
    Named("stopped_epoch") = stopped_epoch,
    Named("best_epoch") = best_epoch,
    Named("best_iteration") = best_epoch,
    Named("best_val_score") = best_val_score,
    Named("n_cycles") = actual_cycles,
    Named("base_lr") = base_lr
  );

  return res;
}

//' Predict with RealMLP Model in C++
//'
//' @param model_state List returned by `rcpp_realmlp_train`.
//' @param x_new Numeric matrix of new input features.
//' @param threads Integer: number of threads for parallel prediction (default 0 = unchanged).
//' @return A NumericMatrix of predictions.
// [[Rcpp::export]]
NumericMatrix rcpp_realmlp_predict(List model_state, NumericMatrix x_new, int threads = 0) {
  const bool inline_blas = (x_new.nrow() <= 4096);
  ThreadGuard guard(threads, inline_blas, inline_blas);
  RealMLPModel model = list_to_model(model_state);
  Eigen::Map<const Eigen::MatrixXd> X_map(x_new.begin(), x_new.nrow(), x_new.ncol());
  Eigen::MatrixXd preds = model.predict(X_map);
  return to_rcpp(preds);
}
