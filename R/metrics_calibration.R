.encode_multiclass_zero_index <- function(y, nc) {
  if (length(y) == 0L) return(integer(0L))
  nc_int <- as.integer(nc)
  if (is.factor(y)) {
    y_idx <- as.integer(y) - 1L
  } else {
    y_idx <- suppressWarnings(as.integer(y))
    fin <- !is.na(y_idx)
    if (any(fin) && min(y_idx[fin]) >= 1L && max(y_idx[fin]) == nc_int) {
      y_idx <- y_idx - 1L
    }
  }
  pmax(0L, pmin(as.integer(y_idx), nc_int - 1L))
}

#' Temperature Scaled Refinement Metric
#'
#' Computes the Temperature Scaled Refinement (TS-Refinement) metric for binary or multiclass classification.
#' The metric finds the temperature $T$ that minimizes the Laplace-smoothed log-loss of the temperature-scaled prediction margins (logits).
#'
#' @param y_true Numeric vector of true labels (0/1 for classification, or 0 to C-1 for multiclass classification).
#' @param y_pred Numeric vector or matrix of predicted probabilities (or logits, if \code{is_logits = TRUE}).
#' @param task Character. Either \code{"classification"} (binary) or \code{"multiclass"}.
#' @param num_class Integer. Number of classes (required for multiclass).
#' @param alpha Numeric. Laplace smoothing parameter (default is 1).
#' @param is_logits Logical. If \code{TRUE}, the input predictions \code{y_pred} are treated directly as prediction margins (logits). If \code{FALSE}, they are treated as probabilities and converted to logits.
#' @param threads Integer. Number of threads to use for parallel computation (defaults to option \code{"evoFE.threads"} or 1).
#' @return Numeric. The minimized smoothed log-loss.
#' @export
compute_ts_refinement <- function(y_true, y_pred, task = "classification", num_class = NULL, alpha = 1, is_logits = FALSE, threads = NULL) {
  if (!task %in% c("classification", "multiclass")) {
    stop("TS-Refinement metric is only supported for 'classification' and 'multiclass' tasks.")
  }

  th <- if (!is.null(threads)) as.integer(threads) else as.integer(getOption("evoFE.threads", 1L))
  if (is.na(th) || th < 1L) th <- 1L

  if (task == "classification") {
    y_true <- as.double(encode_binary_target(y_true))
    y_pred <- if (is.double(y_pred)) y_pred else as.double(y_pred)

    rcpp_compute_ts_refinement_binary(
      y_true = y_true,
      y_pred = y_pred,
      alpha = as.double(alpha),
      is_logits = isTRUE(is_logits),
      threads = th
    )
  } else if (task == "multiclass") {
    if (is.null(num_class)) {
      stop("num_class must be specified for multiclass TS-Refinement.")
    }

    if (!is.matrix(y_pred)) {
      y_pred <- matrix(as.double(y_pred), ncol = num_class, byrow = FALSE)
    } else if (!is.double(y_pred)) {
      storage.mode(y_pred) <- "double"
    }

    y_true_0 <- .encode_multiclass_zero_index(y_true, num_class)

    rcpp_compute_ts_refinement_multiclass(
      y_true = y_true_0,
      y_pred = y_pred,
      num_class = as.integer(num_class),
      alpha = as.double(alpha),
      is_logits = isTRUE(is_logits),
      threads = th
    )
  }
}

#' Compute Calibrated RMSE
#'
#' Computes the Root Mean Squared Error (RMSE) of y_pred after optimal linear post-calibration.
#' Mathematically equivalent to SD(y_true) * sqrt(1 - R^2) where R is the Pearson correlation.
#'
#' @param y_true Numeric vector of true target values.
#' @param y_pred Numeric vector of predicted values.
#' @return Numeric calibrated RMSE score.
#' @export
compute_calibrated_rmse <- function(y_true, y_pred) {
  if (length(y_true) == 0L || length(y_pred) == 0L) {
    return(0.0)
  }
  yt <- if (is.double(y_true)) y_true else as.double(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_calibrated_rmse(yt, yp)
}

#' Compute Calibrated MAE
#'
#' Computes the Mean Absolute Error (MAE) of y_pred after optimal L1 linear post-calibration.
#' Finds intercept 'a' and slope 'b' minimizing Mean(|y_true - (a + b * y_pred)|) via fast C++ Brent minimization.
#'
#' @param y_true Numeric vector of true target values.
#' @param y_pred Numeric vector of predicted values.
#' @return Numeric calibrated MAE score.
#' @export
compute_calibrated_mae <- function(y_true, y_pred) {
  if (length(y_true) == 0L || length(y_pred) == 0L) {
    return(0.0)
  }
  yt <- if (is.double(y_true)) y_true else as.double(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_calibrated_mae(yt, yp)
}

#' Build a Pre-Encoded Calibration Evaluation Closure for Iterative Learners
#'
#' Hoists target label encoding outside per-round boosting callbacks (LightGBM / XGBoost)
#' and dispatches directly to the underlying C++ calibration kernels.
#'
#' @param y_val Validation target vector (or NULL to fall back to dataset labels).
#' @param custom_eval_type One of "ts_refinement", "cal_rmse", or "cal_mae".
#' @param task Task type ("classification", "multiclass", or "regression").
#' @param num_class Number of classes for multiclass.
#' @param is_logits Logical; whether learner predictions are raw logits.
#' @param threads Integer thread count.
#' @return A function `f(preds, fallback_labels = NULL)` returning the scalar metric value.
#' @keywords internal
#' @noRd
make_calibration_eval_fn <- function(y_val, custom_eval_type, task = "classification",
                                     num_class = NULL, is_logits = FALSE, threads = 1L) {
  th <- as.integer(if (!is.null(threads) && !is.na(threads) && threads >= 1L) threads else 1L)
  is_log <- isTRUE(is_logits)
  n_cls <- if (!is.null(num_class)) as.integer(num_class) else NULL

  val_labels_num <- NULL
  val_labels_mc <- NULL
  if (!is.null(y_val)) {
    if (custom_eval_type == "ts_refinement" && task == "classification") {
      val_labels_num <- as.numeric(encode_binary_target(y_val))
    } else if (custom_eval_type == "ts_refinement" && task == "multiclass" && !is.null(n_cls)) {
      val_labels_mc <- .encode_multiclass_zero_index(y_val, n_cls)
    } else {
      val_labels_num <- as.numeric(y_val)
    }
  }

  function(preds, fallback_labels = NULL) {
    if (custom_eval_type == "ts_refinement") {
      if (task == "classification") {
        lbl <- if (!is.null(val_labels_num)) val_labels_num else as.numeric(encode_binary_target(fallback_labels))
        rcpp_compute_ts_refinement_binary(lbl, as.numeric(preds), 1.0, is_log, th)
      } else {
        lbl <- if (!is.null(val_labels_mc)) val_labels_mc else .encode_multiclass_zero_index(fallback_labels, n_cls)
        p_mat <- if (is.matrix(preds)) preds else matrix(preds, ncol = n_cls, byrow = FALSE)
        rcpp_compute_ts_refinement_multiclass(lbl, p_mat, n_cls, 1.0, is_log, th)
      }
    } else if (custom_eval_type == "cal_rmse") {
      lbl <- if (!is.null(val_labels_num)) val_labels_num else as.numeric(fallback_labels)
      rcpp_compute_calibrated_rmse(lbl, as.numeric(preds))
    } else {
      lbl <- if (!is.null(val_labels_num)) val_labels_num else as.numeric(fallback_labels)
      rcpp_compute_calibrated_mae(lbl, as.numeric(preds))
    }
  }
}

#' Fit 2-Parameter Platt Scaling (Intercept + Slope in Logit Space)
#' @keywords internal
#' @noRd
.fit_platt_calibrator <- function(yt, yp) {
  keep <- is.finite(yt) & is.finite(yp)
  if (sum(keep) < 20L) return(NULL)
  y <- as.numeric(yt[keep])
  if (length(unique(y)) < 2L) return(NULL)
  p <- pmin(pmax(as.numeric(yp[keep]), 1e-6), 1.0 - 1e-6)
  z <- stats::qlogis(p)
  opt <- tryCatch(
    stats::optim(
      par = c(0.0, 1.0),
      fn = function(par) {
        eta <- par[1L] + par[2L] * z
        mean(log1p(exp(-abs(eta))) + pmax(eta, 0.0) - y * eta) +
          1e-4 * (par[1L]^2 + (par[2L] - 1.0)^2)
      },
      gr = function(par) {
        eta <- par[1L] + par[2L] * z
        ph <- stats::plogis(pmin(pmax(eta, -35.0), 35.0))
        d <- ph - y
        c(mean(d) + 2e-4 * par[1L], mean(d * z) + 2e-4 * (par[2L] - 1.0))
      },
      method = "BFGS",
      control = list(maxit = 100L, reltol = 1e-9)
    ),
    error = function(e) NULL
  )
  if (is.null(opt) || !all(is.finite(opt$par))) return(NULL)
  a <- as.numeric(opt$par[1L])
  b <- as.numeric(opt$par[2L])
  if (!is.finite(b) || b < 0.25 || b > 4.0 || !is.finite(a) || abs(a) > 5.0) {
    return(NULL)
  }
  list(type = "platt", intercept = a, beta = b, b = b)
}

#' Fit PAVA Isotonic Calibrator for Binary Probabilities
#' @keywords internal
#' @noRd
.fit_isotonic_calibrator <- function(yt, yp, max_knots = 512L) {
  keep <- is.finite(yt) & is.finite(yp)
  if (sum(keep) < 200L) return(NULL)
  y <- as.numeric(yt[keep])
  p <- as.numeric(yp[keep])
  if (length(unique(y)) < 2L || length(unique(p)) < 5L) return(NULL)
  ord <- order(p, method = "radix")
  ps <- p[ord]
  ys <- y[ord]
  iso <- tryCatch(stats::isoreg(ps, ys), error = function(e) NULL)
  if (is.null(iso) || length(iso$yf) != length(ps)) return(NULL)
  yf <- pmin(pmax(as.numeric(iso$yf), 1e-6), 1.0 - 1e-6)
  # Collapse duplicate x values using run-length means (O(N))
  n <- length(ps)
  is_new <- c(TRUE, ps[-1L] != ps[-n])
  starts <- which(is_new)
  ends <- c(starts[-1L] - 1L, n)
  ux <- ps[starts]
  # Cumulative sum for exact run-length averages
  cs <- c(0.0, cumsum(yf))
  uy <- (cs[ends + 1L] - cs[starts]) / as.numeric(ends - starts + 1L)
  if (length(ux) > max_knots) {
    idx <- unique(as.integer(round(seq.int(1L, length(ux), length.out = max_knots))))
    ux <- ux[idx]
    uy <- uy[idx]
  }
  if (length(ux) < 2L) return(NULL)
  list(type = "isotonic", x_knots = ux, y_knots = uy)
}

#' Fit Multiclass Positive Class Multipliers for Macro-F1 / Accuracy via Coordinate Ascent
#' @keywords internal
#' @noRd
.fit_multiclass_multipliers <- function(yt0, p_mat, metric = "macro_f1", n_cls = ncol(p_mat), threads = 1L) {
  n <- nrow(p_mat)
  if (is.null(p_mat) || !is.matrix(p_mat) || n < 30L || n_cls < 2L || n_cls > 30L) return(NULL)
  p_clean <- pmax(p_mat, 1e-12)
  rs <- rowSums(p_clean)
  ok <- is.finite(rs) & rs > 0.0 & !is.na(yt0)
  if (sum(ok) < 30L) return(NULL)
  p_clean <- p_clean[ok, , drop = FALSE] / rs[ok]
  y_ok <- as.integer(yt0[ok])

  u <- rep(0.0, n_cls)
  score_u <- function(u_vec) {
    m <- exp(u_vec - mean(u_vec))
    pm <- sweep(p_clean, 2L, m, "*")
    sc <- compute_metric(y_ok, pm, task = "multiclass", metric = metric, num_class = n_cls, threads = threads)
    if (length(sc) == 1L && is.finite(sc)) sc else -Inf
  }

  best_sc <- score_u(u)
  for (pass in 1:2) {
    improved <- FALSE
    grid_half <- if (pass == 1L) 1.2 else 0.30
    n_pts <- if (pass == 1L) 13L else 9L
    for (c_idx in seq_len(n_cls)) {
      u_base <- u[c_idx]
      cand_vals <- seq(max(-1.6, u_base - grid_half), min(1.6, u_base + grid_half), length.out = n_pts)
      best_c_val <- u_base
      for (cv in cand_vals) {
        if (abs(cv - u_base) < 1e-9) next
        u_try <- u
        u_try[c_idx] <- cv
        sc_try <- score_u(u_try)
        if (sc_try > best_sc + 1e-7) {
          best_sc <- sc_try
          best_c_val <- cv
          improved <- TRUE
        }
      }
      u[c_idx] <- best_c_val
    }
    if (!improved) break
  }
  u <- u - mean(u)
  m <- pmin(pmax(exp(u), 0.2), 5.0)
  list(type = "mc_multipliers", metric = metric, multipliers = m)
}

#' Fit Monotone Ordinal Cutpoints for QWK (Regression or Multiclass Expected Grade)
#' @keywords internal
#' @noRd
.fit_qwk_cutpoints <- function(yt_int, score_vec, grades, is_multiclass = FALSE, num_class = NULL) {
  K <- length(grades)
  if (K < 3L || K > 20L) return(NULL)
  keep <- is.finite(yt_int) & is.finite(score_vec)
  if (sum(keep) < 30L) return(NULL)
  yi <- as.numeric(yt_int[keep])
  sv <- as.numeric(score_vec[keep])
  n <- length(yi)

  cuts_from_theta <- function(theta) {
    if (length(theta) == 1L) return(as.numeric(theta))
    cumsum(c(theta[1L], exp(pmin(pmax(theta[-1L], -10.0), 10.0))))
  }
  theta_from_cuts <- function(cuts) {
    cuts <- sort(as.numeric(cuts))
    if (length(cuts) == 1L) return(cuts)
    diffs <- pmax(1e-4, diff(cuts))
    c(cuts[1L], log(diffs))
  }
  eval_cuts <- function(cuts) {
    pred_g <- grades[findInterval(sv, cuts) + 1L]
    compute_qwk_from_ints(yi, pred_g)
  }

  # Init 1: standard integer midpoints
  mid_cuts <- (grades[-K] + grades[-1L]) / 2.0
  # Init 2: empirical target-proportion quantile cutpoints
  tab_g <- tabulate(match(yi, grades), nbins = K)
  cum_p <- cumsum(tab_g[-K]) / n
  cum_p <- pmin(pmax(cum_p, 1e-4), 1.0 - 1e-4)
  q_cuts <- as.numeric(stats::quantile(sv, probs = cum_p, names = FALSE))
  # Enforce strict separation on quantile init
  for (j in seq_along(q_cuts)) {
    if (j > 1L && q_cuts[j] <= q_cuts[j - 1L] + 1e-4) {
      q_cuts[j] <- q_cuts[j - 1L] + 1e-3
    }
  }

  best_cuts <- mid_cuts
  best_sc <- eval_cuts(mid_cuts)
  q_sc <- eval_cuts(q_cuts)
  if (is.finite(q_sc) && q_sc > best_sc) {
    best_cuts <- q_cuts
    best_sc <- q_sc
  }

  for (init_c in list(best_cuts, if (identical(best_cuts, mid_cuts)) q_cuts else mid_cuts)) {
    th0 <- theta_from_cuts(init_c)
    opt <- tryCatch(
      stats::optim(
        par = th0,
        fn = function(th) {
          cc <- cuts_from_theta(th)
          if (any(!is.finite(cc))) return(1e6)
          sc <- eval_cuts(cc)
          if (is.finite(sc)) -sc else 1e6
        },
        method = "Nelder-Mead",
        control = list(maxit = 250L)
      ),
      error = function(e) NULL
    )
    if (!is.null(opt) && is.finite(opt$value) && all(is.finite(opt$par))) {
      cc <- cuts_from_theta(opt$par)
      sc <- eval_cuts(cc)
      if (is.finite(sc) && sc > best_sc + 1e-7) {
        best_sc <- sc
        best_cuts <- cc
      }
    }
  }

  list(
    type = "qwk_cutpoints",
    grades = as.numeric(grades),
    cutpoints = as.numeric(best_cuts),
    is_multiclass = isTRUE(is_multiclass),
    num_class = if (!is.null(num_class)) as.integer(num_class) else NULL
  )
}

#' Fit Regression Target-Domain Clipping and Optional Shrunk Affine Calibrator
#' @keywords internal
#' @noRd
.fit_reg_post_calibrator <- function(yt, yp, metric = "rmse", use_affine = FALSE) {
  keep <- is.finite(yt) & is.finite(yp)
  if (sum(keep) < 15L) return(NULL)
  y <- as.numeric(yt[keep])
  p <- as.numeric(yp[keep])
  lo <- min(y)
  hi <- max(y)
  if (!is.finite(lo) || !is.finite(hi) || hi <= lo) return(NULL)
  if (identical(metric, "rmsle") || lo >= 0.0) {
    lo <- max(0.0, lo)
  }
  a_val <- 0.0
  b_val <- 1.0
  if (isTRUE(use_affine) && length(y) >= 40L) {
    vp <- stats::var(p)
    if (is.finite(vp) && vp > 1e-12) {
      b_ols <- stats::cov(y, p) / vp
      a_ols <- mean(y) - b_ols * mean(p)
      # Shrink 10% toward identity (0, 1) to prevent variance inflation
      b_s <- 0.9 * b_ols + 0.1
      a_s <- 0.9 * a_ols
      if (is.finite(b_s) && is.finite(a_s) && b_s >= 0.5 && b_s <= 2.0) {
        a_val <- as.numeric(a_s)
        b_val <- as.numeric(b_s)
      }
    }
  }
  list(
    type = "reg_clip_affine",
    metric = metric,
    a = a_val,
    b = b_val,
    lower = as.numeric(lo),
    upper = as.numeric(hi),
    use_affine = isTRUE(use_affine)
  )
}

#' Fit a Post-Hoc Calibrator With Strict Nested-CV Gating Across All Competition Metrics
#'
#' Validates candidate post-processors strictly out-of-fold on \code{fold_partition}
#' and adopts a post-processor only when nested CV improves. Returns the fitted
#' calibrator with \code{nested_oof}, \code{nested_score}, and \code{nested_improvement}
#' metadata attached when nested validation ran.
#'
#' @keywords internal
#' @noRd
.fit_nested_gated_calibrator <- function(y_true, oof_preds, task = "classification",
                                         metric = NULL, num_class = NULL,
                                         fold_partition = NULL, threads = 1L) {
  if (!is.character(metric) || length(metric) != 1L) {
    return(NULL)
  }
  cm <- canonical_metric_name(metric, task)
  n_obs <- length(y_true)
  has_folds <- !is.null(fold_partition) && length(fold_partition) == n_obs &&
    !anyNA(fold_partition) && length(unique(fold_partition)) >= 2L
  u_folds <- if (has_folds) sort(unique(fold_partition)) else integer(0)
  slice_p <- function(x, idx) if (is.matrix(x)) x[idx, , drop = FALSE] else x[idx]

  # Generic nested-CV evaluator for a candidate fit function f(y_tr, p_tr) -> calibrator
  eval_nested_candidate <- function(yt_work, p_work, fit_fn, eval_met, n_cls = NULL) {
    is_m <- is.matrix(p_work)
    cal_oof <- if (is_m) {
      matrix(NA_real_, nrow = n_obs, ncol = ncol(p_work), dimnames = dimnames(p_work))
    } else {
      numeric(n_obs)
    }
    for (f in u_folds) {
      tr <- which(fold_partition != f)
      te <- which(fold_partition == f)
      p_tr <- slice_p(p_work, tr)
      p_te <- slice_p(p_work, te)
      cal_f <- tryCatch(fit_fn(yt_work[tr], p_tr), error = function(e) NULL)
      p_cal_te <- if (!is.null(cal_f)) apply_post_calibrator(p_te, cal_f, threads = threads) else p_te
      if (is_m) cal_oof[te, ] <- p_cal_te else cal_oof[te] <- p_cal_te
    }
    sc <- compute_metric(yt_work, cal_oof, task = task, metric = eval_met, num_class = n_cls, threads = threads)
    list(oof = cal_oof, score = if (length(sc) == 1L && is.finite(sc)) sc else -Inf)
  }

  # 1. Binary logloss / ts_refinement: nested tournament across Temperature, Platt, and Isotonic (N >= 1000)
  if (identical(task, "classification") && cm %in% c("logloss", "ts_refinement")) {
    if (!has_folds || n_obs < 40L || is.null(oof_preds) || length(oof_preds) != n_obs) {
      if (identical(cm, "ts_refinement")) {
        return(fit_post_calibrator(y_true, oof_preds, task = task, metric = cm, threads = threads))
      }
      return(NULL)
    }
    yt_work <- encode_binary_target(y_true)
    p_work <- as.numeric(oof_preds)
    eval_met <- if (identical(cm, "ts_refinement")) "logloss" else cm
    raw_sc <- compute_metric(yt_work, p_work, task = task, metric = eval_met, threads = threads)

    fit_ts <- function(y_tr, p_tr) fit_post_calibrator(y_tr, p_tr, task = "classification", metric = "ts_refinement", threads = threads)
    res_ts <- eval_nested_candidate(yt_work, p_work, fit_ts, eval_met)
    res_pl <- eval_nested_candidate(yt_work, p_work, .fit_platt_calibrator, eval_met)
    res_iso <- if (n_obs >= 1000L) eval_nested_candidate(yt_work, p_work, .fit_isotonic_calibrator, eval_met) else list(oof = NULL, score = -Inf)

    # Parsimonious selection: prefer 1-param TS unless Platt improves > 1e-4, or Isotonic improves > 2e-4
    pick_kind <- "ts"
    pick_res <- res_ts
    if (is.finite(res_pl$score) && res_pl$score > pick_res$score + 1e-4) {
      pick_kind <- "platt"
      pick_res <- res_pl
    }
    if (is.finite(res_iso$score) && res_iso$score > pick_res$score + 2e-4) {
      pick_kind <- "isotonic"
      pick_res <- res_iso
    }

    if (identical(cm, "logloss")) {
      if (!is.finite(raw_sc) || !is.finite(pick_res$score) || pick_res$score <= raw_sc + 1e-5) {
        return(NULL)
      }
    }
    full_cal <- tryCatch(
      if (pick_kind == "ts") fit_ts(yt_work, p_work)
      else if (pick_kind == "platt") .fit_platt_calibrator(yt_work, p_work)
      else .fit_isotonic_calibrator(yt_work, p_work),
      error = function(e) NULL
    )
    if (is.null(full_cal)) return(NULL)
    if (identical(full_cal$type, "ts_binary") && identical(cm, "logloss")) {
      if (is.null(full_cal$beta) || !is.finite(full_cal$beta) || full_cal$beta < 0.25 || full_cal$beta > 4.0) {
        return(NULL)
      }
    }
    full_cal$nested_improvement <- pick_res$score - raw_sc
    full_cal$nested_score <- compute_metric(yt_work, pick_res$oof, task = task, metric = cm, threads = threads)
    full_cal$nested_oof <- pick_res$oof
    return(full_cal)
  }

  # 2. Binary hard-threshold metrics: nested-CV validated threshold_shift
  if (identical(task, "classification") && cm %in% c("f1", "mcc", "balanced_accuracy", "accuracy", "qwk")) {
    if (!has_folds || n_obs < 30L || is.null(oof_preds) || length(oof_preds) != n_obs) {
      return(fit_post_calibrator(y_true, oof_preds, task = task, metric = cm, threads = threads))
    }
    yt_work <- encode_binary_target(y_true)
    p_work <- as.numeric(oof_preds)
    raw_sc <- compute_metric(yt_work, p_work, task = task, metric = cm, threads = threads)
    fit_thr <- function(y_tr, p_tr) fit_post_calibrator(y_tr, p_tr, task = "classification", metric = cm, threads = threads)
    res_thr <- eval_nested_candidate(yt_work, p_work, fit_thr, cm)
    if (!is.finite(res_thr$score) || (is.finite(raw_sc) && res_thr$score < raw_sc - 1e-6)) {
      return(NULL)
    }
    full_cal <- fit_thr(yt_work, p_work)
    if (is.null(full_cal)) return(NULL)
    full_cal$nested_improvement <- res_thr$score - raw_sc
    full_cal$nested_score <- res_thr$score
    full_cal$nested_oof <- res_thr$oof
    return(full_cal)
  }

  # 3. Multiclass logloss / ts_refinement
  if (identical(task, "multiclass") && cm %in% c("logloss", "ts_refinement")) {
    n_cls <- if (!is.null(num_class)) as.integer(num_class) else if (is.matrix(oof_preds)) ncol(oof_preds) else 0L
    if (is.na(n_cls) || n_cls < 2L) return(NULL)
    if (!has_folds || n_obs < 40L || is.null(oof_preds)) {
      if (identical(cm, "ts_refinement")) {
        return(fit_post_calibrator(y_true, oof_preds, task = task, metric = cm, num_class = n_cls, threads = threads))
      }
      return(NULL)
    }
    p_work <- if (is.matrix(oof_preds)) oof_preds else matrix(oof_preds, ncol = n_cls, byrow = FALSE)
    if (nrow(p_work) != n_obs) return(NULL)
    yt_work <- .encode_multiclass_zero_index(y_true, n_cls)
    eval_met <- if (identical(cm, "ts_refinement")) "logloss" else cm
    raw_sc <- compute_metric(yt_work, p_work, task = task, metric = eval_met, num_class = n_cls, threads = threads)
    fit_mc <- function(y_tr, p_tr) fit_post_calibrator(y_tr, p_tr, task = "multiclass", metric = "ts_refinement", num_class = n_cls, threads = threads)
    res_mc <- eval_nested_candidate(yt_work, p_work, fit_mc, eval_met, n_cls = n_cls)
    if (identical(cm, "logloss")) {
      if (!is.finite(raw_sc) || !is.finite(res_mc$score) || res_mc$score <= raw_sc + 1e-5) {
        return(NULL)
      }
    }
    full_cal <- tryCatch(fit_mc(yt_work, p_work), error = function(e) NULL)
    if (is.null(full_cal)) return(NULL)
    if (identical(cm, "logloss") && (is.null(full_cal$beta) || !is.finite(full_cal$beta) || full_cal$beta < 0.25 || full_cal$beta > 4.0)) {
      return(NULL)
    }
    full_cal$nested_improvement <- res_mc$score - raw_sc
    full_cal$nested_score <- compute_metric(yt_work, res_mc$oof, task = task, metric = cm, num_class = n_cls, threads = threads)
    full_cal$nested_oof <- res_mc$oof
    return(full_cal)
  }

  # 4. Multiclass macro_f1 / accuracy: nested-CV gated class-multiplier optimization
  if (identical(task, "multiclass") && cm %in% c("macro_f1", "accuracy")) {
    n_cls <- if (!is.null(num_class)) as.integer(num_class) else if (is.matrix(oof_preds)) ncol(oof_preds) else 0L
    if (!has_folds || n_obs < 60L || is.na(n_cls) || n_cls < 2L || n_cls > 30L || is.null(oof_preds)) {
      return(NULL)
    }
    p_work <- if (is.matrix(oof_preds)) oof_preds else matrix(oof_preds, ncol = n_cls, byrow = FALSE)
    if (nrow(p_work) != n_obs) return(NULL)
    yt_work <- .encode_multiclass_zero_index(y_true, n_cls)
    raw_sc <- compute_metric(yt_work, p_work, task = task, metric = cm, num_class = n_cls, threads = threads)
    fit_m <- function(y_tr, p_tr) .fit_multiclass_multipliers(y_tr, p_tr, metric = cm, n_cls = n_cls, threads = threads)
    res_m <- eval_nested_candidate(yt_work, p_work, fit_m, cm, n_cls = n_cls)
    if (!is.finite(raw_sc) || !is.finite(res_m$score) || res_m$score <= raw_sc + 1e-4) {
      return(NULL)
    }
    full_cal <- tryCatch(fit_m(yt_work, p_work), error = function(e) NULL)
    if (is.null(full_cal)) return(NULL)
    full_cal$nested_improvement <- res_m$score - raw_sc
    full_cal$nested_score <- res_m$score
    full_cal$nested_oof <- res_m$oof
    return(full_cal)
  }

  # 5. Multiclass & Regression QWK: nested-CV gated ordinal cutpoint optimization
  if (identical(cm, "qwk") && task %in% c("multiclass", "regression")) {
    if (!has_folds || n_obs < 50L || is.null(oof_preds)) return(NULL)
    if (identical(task, "multiclass")) {
      n_cls <- if (!is.null(num_class)) as.integer(num_class) else if (is.matrix(oof_preds)) ncol(oof_preds) else 0L
      if (is.na(n_cls) || n_cls < 3L || n_cls > 20L) return(NULL)
      p_work <- if (is.matrix(oof_preds)) oof_preds else matrix(oof_preds, ncol = n_cls, byrow = FALSE)
      if (nrow(p_work) != n_obs) return(NULL)
      yt_work <- .encode_multiclass_zero_index(y_true, n_cls)
      grades <- seq.int(0L, n_cls - 1L)
      raw_sc <- compute_metric(yt_work, p_work, task = "multiclass", metric = "qwk", num_class = n_cls, threads = threads)
      fit_q_mc <- function(y_tr, p_tr) {
        rs <- pmax(rowSums(p_tr), 1e-12)
        exp_sc <- as.numeric((p_tr %*% as.numeric(grades)) / rs)
        .fit_qwk_cutpoints(y_tr, exp_sc, grades = grades, is_multiclass = TRUE, num_class = n_cls)
      }
      res_q <- eval_nested_candidate(yt_work, p_work, fit_q_mc, "qwk", n_cls = n_cls)
      if (!is.finite(raw_sc) || !is.finite(res_q$score) || res_q$score <= raw_sc + 1e-4) {
        return(NULL)
      }
      full_cal <- tryCatch(fit_q_mc(yt_work, p_work), error = function(e) NULL)
      if (is.null(full_cal)) return(NULL)
      full_cal$nested_improvement <- res_q$score - raw_sc
      full_cal$nested_score <- res_q$score
      full_cal$nested_oof <- res_q$oof
      return(full_cal)
    } else {
      yt_work <- as.numeric(y_true)
      p_work <- as.numeric(oof_preds)
      if (length(p_work) != n_obs) return(NULL)
      grades <- sort(unique(round(yt_work[is.finite(yt_work)])))
      if (length(grades) < 3L || length(grades) > 20L) return(NULL)
      raw_sc <- compute_metric(yt_work, p_work, task = "regression", metric = "qwk", threads = threads)
      fit_q_reg <- function(y_tr, p_tr) {
        .fit_qwk_cutpoints(round(y_tr), p_tr, grades = grades, is_multiclass = FALSE)
      }
      res_q <- eval_nested_candidate(yt_work, p_work, fit_q_reg, "qwk")
      if (!is.finite(raw_sc) || !is.finite(res_q$score) || res_q$score <= raw_sc + 1e-4) {
        return(NULL)
      }
      full_cal <- tryCatch(fit_q_reg(yt_work, p_work), error = function(e) NULL)
      if (is.null(full_cal)) return(NULL)
      full_cal$nested_improvement <- res_q$score - raw_sc
      full_cal$nested_score <- res_q$score
      full_cal$nested_oof <- res_q$oof
      return(full_cal)
    }
  }

  # 6. Regression cal_rmse / cal_mae (direct affine + nested diagnostic)
  if (identical(task, "regression") && cm %in% c("cal_rmse", "cal_mae")) {
    full_cal <- fit_post_calibrator(y_true, oof_preds, task = task, metric = cm, threads = threads)
    if (!is.null(full_cal) && has_folds && n_obs >= 30L && length(oof_preds) == n_obs) {
      yt_work <- as.numeric(y_true)
      p_work <- as.numeric(oof_preds)
      raw_sc <- compute_metric(yt_work, p_work, task = task, metric = cm, threads = threads)
      fit_c <- function(y_tr, p_tr) fit_post_calibrator(y_tr, p_tr, task = "regression", metric = cm, threads = threads)
      res_c <- eval_nested_candidate(yt_work, p_work, fit_c, cm)
      if (is.finite(res_c$score)) {
        full_cal$nested_improvement <- res_c$score - raw_sc
        full_cal$nested_score <- res_c$score
        full_cal$nested_oof <- res_c$oof
      }
    }
    return(full_cal)
  }

  # 7. Regression standard metrics: nested-CV gated target-domain clip & shrunk affine (L2)
  if (identical(task, "regression") && cm %in% c("rmse", "mae", "rmsle", "r2", "mape", "smape")) {
    if (!has_folds || n_obs < 40L || is.null(oof_preds) || length(oof_preds) != n_obs) {
      return(NULL)
    }
    yt_work <- as.numeric(y_true)
    p_work <- as.numeric(oof_preds)
    raw_sc <- compute_metric(yt_work, p_work, task = "regression", metric = cm, threads = threads)
    if (!is.finite(raw_sc)) return(NULL)
    min_gain <- max(1e-6, 1e-5 * abs(raw_sc))

    fit_clip <- function(y_tr, p_tr) .fit_reg_post_calibrator(y_tr, p_tr, metric = cm, use_affine = FALSE)
    res_clip <- eval_nested_candidate(yt_work, p_work, fit_clip, cm)

    best_use_aff <- FALSE
    best_res <- res_clip
    if (cm %in% c("rmse", "r2") && n_obs >= 60L) {
      fit_aff <- function(y_tr, p_tr) .fit_reg_post_calibrator(y_tr, p_tr, metric = cm, use_affine = TRUE)
      res_aff <- eval_nested_candidate(yt_work, p_work, fit_aff, cm)
      # Require affine to beat pure clipping by a clean margin
      if (is.finite(res_aff$score) && res_aff$score > max(raw_sc, res_clip$score) + min_gain) {
        best_use_aff <- TRUE
        best_res <- res_aff
      }
    }
    if (!is.finite(best_res$score) || best_res$score <= raw_sc + min_gain) {
      return(NULL)
    }
    full_cal <- tryCatch(
      .fit_reg_post_calibrator(yt_work, p_work, metric = cm, use_affine = best_use_aff),
      error = function(e) NULL
    )
    if (is.null(full_cal)) return(NULL)
    full_cal$nested_improvement <- best_res$score - raw_sc
    full_cal$nested_score <- best_res$score
    full_cal$nested_oof <- best_res$oof
    return(full_cal)
  }

  NULL
}

#' Fit a Post-Hoc Calibrator for Calibration-Refined Metrics
#'
#' Extracts the optimal temperature scaling parameter (\code{beta = 1 / T}) for
#' \code{"ts_refinement"} or optimal affine parameters (\code{a, b}) for
#' \code{"cal_rmse"} / \code{"cal_mae"} on out-of-fold / validation predictions.
#' Returns \code{NULL} for all other metrics.
#'
#' @param y_true Validation target vector.
#' @param y_pred Validation predictions (numeric vector or matrix).
#' @param task Character task type (\code{"classification"}, \code{"multiclass"}, or \code{"regression"}).
#' @param metric Character metric name.
#' @param num_class Integer number of classes for multiclass.
#' @param threads Integer thread count.
#' @return A list describing the fitted calibrator, or \code{NULL}.
#' @keywords internal
#' @noRd
fit_post_calibrator <- function(y_true, y_pred, task = "classification", metric = NULL,
                                num_class = NULL, threads = 1L) {
  if (!is.character(metric) || length(metric) != 1L) {
    return(NULL)
  }
  metric <- canonical_metric_name(metric, task)
  if (!metric %in% c("ts_refinement", "cal_rmse", "cal_mae", "f1", "mcc", "balanced_accuracy", "accuracy", "qwk")) {
    return(NULL)
  }
  if (is.null(y_true) || is.null(y_pred) || length(y_true) == 0L) {
    return(NULL)
  }
  th <- as.integer(if (!is.null(threads) && !is.na(threads) && threads >= 1L) threads else 1L)

  if (metric == "ts_refinement" && task == "classification") {
    yt <- as.numeric(encode_binary_target(y_true))
    yp <- as.numeric(y_pred)
    keep <- is.finite(yt) & is.finite(yp)
    if (sum(keep) < 2L) return(NULL)
    rcpp_fit_post_calibrator(yt[keep], yp[keep], task = "classification",
                             metric = "ts_refinement", threads = th)
  } else if (metric %in% c("f1", "mcc", "balanced_accuracy", "accuracy", "qwk") && task == "classification") {
    opt <- optimize_threshold(y_true, y_pred, metric = metric)
    if (is.null(opt) || !is.finite(opt$threshold)) return(NULL)
    list(
      type = "threshold_shift",
      metric = metric,
      threshold = opt$threshold,
      best_score = opt$best_score,
      default_score = opt$default_score
    )
  } else if (metric == "ts_refinement" && task == "multiclass") {
    n_cls <- if (!is.null(num_class)) as.integer(num_class) else if (is.matrix(y_pred)) ncol(y_pred) else 0L
    if (is.na(n_cls) || n_cls < 2L) return(NULL)
    p_mat <- if (is.matrix(y_pred)) y_pred else matrix(y_pred, ncol = n_cls, byrow = FALSE)
    yt <- .encode_multiclass_zero_index(y_true, n_cls)
    keep <- !is.na(yt) & rowSums(!is.finite(p_mat)) == 0L
    if (sum(keep) < 2L) return(NULL)
    rcpp_fit_post_calibrator(yt[keep], p_mat[keep, , drop = FALSE], task = "multiclass",
                             metric = "ts_refinement", num_class = n_cls, threads = th)
  } else if (metric %in% c("cal_rmse", "cal_mae") && task == "regression") {
    yt <- as.numeric(y_true)
    yp <- as.numeric(y_pred)
    keep <- is.finite(yt) & is.finite(yp)
    if (sum(keep) < 2L) return(NULL)
    rcpp_fit_post_calibrator(yt[keep], yp[keep], task = "regression",
                             metric = metric, threads = th)
  } else {
    NULL
  }
}

#' Apply a Fitted Post-Hoc Calibrator to Predictions
#'
#' Applies temperature scaling (\code{ts_binary} / \code{ts_multiclass}),
#' Platt scaling (\code{platt}), isotonic calibration (\code{isotonic}),
#' decision-boundary prior-odds shift (\code{threshold_shift}), multiclass
#' class multipliers (\code{mc_multipliers}), ordinal QWK cutpoints
#' (\code{qwk_cutpoints}), regression domain clipping / affine calibration
#' (\code{reg_clip_affine}), or linear calibration (\code{linear}).
#'
#' @param preds Numeric vector or matrix of raw model predictions.
#' @param calibrator List returned by \code{fit_post_calibrator} or
#'   \code{.fit_nested_gated_calibrator}, or \code{NULL}.
#' @return Calibrated predictions with the same dimensions and dimnames as \code{preds}.
#' @keywords internal
#' @noRd
apply_post_calibrator <- function(preds, calibrator, threads = NULL) {
  if (is.null(calibrator) || is.null(preds) || is.null(calibrator$type)) {
    return(preds)
  }
  ctype <- as.character(calibrator$type)
  if (identical(ctype, "platt")) {
    p <- pmin(pmax(as.numeric(preds), 1e-6), 1.0 - 1e-6)
    z <- stats::qlogis(p)
    out <- stats::plogis(calibrator$intercept + calibrator$beta * z)
    out[!is.finite(preds)] <- preds[!is.finite(preds)]
    return(out)
  }
  if (identical(ctype, "isotonic")) {
    xp <- as.numeric(preds)
    out <- stats::approx(
      x = calibrator$x_knots, y = calibrator$y_knots, xout = xp,
      method = "linear", rule = 2L, ties = "ordered"
    )$y
    out <- pmin(pmax(out, 1e-6), 1.0 - 1e-6)
    out[!is.finite(xp)] <- xp[!is.finite(xp)]
    return(out)
  }
  if (identical(ctype, "mc_multipliers")) {
    if (!is.matrix(preds)) return(preds)
    mult <- as.numeric(calibrator$multipliers)
    if (length(mult) != ncol(preds)) return(preds)
    out <- sweep(pmax(preds, 0.0), 2L, mult, "*")
    rs <- rowSums(out)
    pos <- is.finite(rs) & rs > 0.0
    if (any(pos)) out[pos, ] <- out[pos, , drop = FALSE] / rs[pos]
    dimnames(out) <- dimnames(preds)
    return(out)
  }
  if (identical(ctype, "qwk_cutpoints")) {
    grades <- as.numeric(calibrator$grades)
    cuts <- as.numeric(calibrator$cutpoints)
    if (isTRUE(calibrator$is_multiclass)) {
      if (!is.matrix(preds)) return(preds)
      n_r <- nrow(preds)
      n_c <- ncol(preds)
      if (length(grades) != n_c) return(preds)
      rs <- pmax(rowSums(preds), 1e-12)
      exp_sc <- as.numeric((preds %*% grades) / rs)
      cls_idx <- findInterval(exp_sc, cuts) + 1L
      cls_idx <- pmin(pmax(cls_idx, 1L), n_c)
      out <- matrix(0.0, nrow = n_r, ncol = n_c, dimnames = dimnames(preds))
      out[cbind(seq_len(n_r), cls_idx)] <- 1.0
      return(out)
    }
    xp <- as.numeric(preds)
    out <- grades[findInterval(xp, cuts) + 1L]
    out[!is.finite(xp)] <- xp[!is.finite(xp)]
    return(out)
  }
  if (identical(ctype, "reg_clip_affine")) {
    xp <- as.numeric(preds)
    out <- xp
    if (isTRUE(calibrator$use_affine) && is.finite(calibrator$a) && is.finite(calibrator$b)) {
      out <- calibrator$a + calibrator$b * out
    }
    if (!is.null(calibrator$lower) && is.finite(calibrator$lower)) {
      out <- pmax(out, calibrator$lower)
    }
    if (!is.null(calibrator$upper) && is.finite(calibrator$upper)) {
      out <- pmin(out, calibrator$upper)
    }
    out[!is.finite(xp)] <- xp[!is.finite(xp)]
    return(out)
  }

  if (!ctype %in% c("ts_binary", "threshold_shift", "ts_multiclass", "linear")) {
    return(preds)
  }
  th <- if (!is.null(threads)) as.integer(threads) else as.integer(getOption("evoFE.threads", 1L))
  if (is.na(th) || th < 1L) th <- 1L

  if (ctype == "ts_multiclass") {
    if (!is.matrix(preds)) return(preds)
    if (!is.double(preds)) storage.mode(preds) <- "double"
  }
  rcpp_apply_post_calibrator(preds, calibrator, th)
}
