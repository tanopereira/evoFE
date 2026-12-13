#' Classification loss and performance metrics
#'
#' @noRd
.prep_binary_y_sexp <- function(y_true) {
  if (typeof(y_true) %in% c("double", "integer", "logical")) {
    y_true
  } else {
    encode_binary_target(y_true)
  }
}

#' @noRd
.prep_multiclass_y_sexp <- function(y_true, num_class) {
  if (typeof(y_true) %in% c("double", "integer", "logical")) {
    y_true
  } else {
    .encode_multiclass_zero_index(y_true, num_class)
  }
}

#' @noRd
.prep_multiclass_pred_mat <- function(y_pred, num_class) {
  if (is.matrix(y_pred)) {
    if (!is.double(y_pred)) storage.mode(y_pred) <- "double"
    y_pred
  } else {
    matrix(as.double(y_pred), ncol = as.integer(num_class), byrow = FALSE)
  }
}

#' @noRd
compute_exp_neg_logloss <- function(y_true, y_pred, threads = 1L) {
  yt <- .prep_binary_y_sexp(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_binary_metric(yt, yp, "logloss", 0.5, as.integer(threads))
}

#' @noRd
compute_exp_neg_multiclass_logloss <- function(y_true, y_pred, num_class, threads = 1L) {
  nc <- as.integer(num_class)
  yt <- .prep_multiclass_y_sexp(y_true, nc)
  yp <- .prep_multiclass_pred_mat(y_pred, nc)
  rcpp_compute_multiclass_metric(yt, yp, nc, "logloss", as.integer(threads))
}

#' @noRd
compute_auc <- function(y_true, y_pred, threads = 1L) {
  yt <- .prep_binary_y_sexp(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_binary_metric(yt, yp, "auc", 0.5, as.integer(threads))
}

#' @noRd
compute_multiclass_auc <- function(y_true, y_pred_matrix, num_class, threads = 1L) {
  nc <- as.integer(num_class)
  yt <- .prep_multiclass_y_sexp(y_true, nc)
  yp <- .prep_multiclass_pred_mat(y_pred_matrix, nc)
  rcpp_compute_multiclass_metric(yt, yp, nc, "auc", as.integer(threads))
}

#' @noRd
compute_f1 <- function(y_true, y_pred, threshold = 0.5, threads = 1L) {
  yt <- .prep_binary_y_sexp(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_binary_metric(yt, yp, "f1", as.double(threshold), as.integer(threads))
}

#' @noRd
compute_mcc <- function(y_true, y_pred, threshold = 0.5, threads = 1L) {
  yt <- .prep_binary_y_sexp(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_binary_metric(yt, yp, "mcc", as.double(threshold), as.integer(threads))
}

#' @noRd
compute_balanced_accuracy <- function(y_true, y_pred, threshold = 0.5, threads = 1L) {
  yt <- .prep_binary_y_sexp(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_binary_metric(yt, yp, "balanced_accuracy", as.double(threshold), as.integer(threads))
}

#' @noRd
compute_accuracy <- function(y_true, y_pred, threshold = 0.5, threads = 1L) {
  yt <- .prep_binary_y_sexp(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_binary_metric(yt, yp, "accuracy", as.double(threshold), as.integer(threads))
}

#' @noRd
compute_aucpr <- function(y_true, y_pred, threads = 1L) {
  yt <- .prep_binary_y_sexp(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_binary_metric(yt, yp, "aucpr", 0.5, as.integer(threads))
}

#' @noRd
compute_qwk_binary <- function(y_true, y_pred, threshold = 0.5, threads = 1L) {
  yt <- .prep_binary_y_sexp(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_compute_binary_metric(yt, yp, "qwk", as.double(threshold), as.integer(threads))
}

#' @noRd
compute_multiclass_accuracy <- function(y_true, y_pred, num_class, threads = 1L) {
  nc <- as.integer(num_class)
  yt <- .prep_multiclass_y_sexp(y_true, nc)
  yp <- .prep_multiclass_pred_mat(y_pred, nc)
  rcpp_compute_multiclass_metric(yt, yp, nc, "accuracy", as.integer(threads))
}

#' @noRd
compute_macro_f1 <- function(y_true, y_pred, num_class, threads = 1L) {
  nc <- as.integer(num_class)
  yt <- .prep_multiclass_y_sexp(y_true, nc)
  yp <- .prep_multiclass_pred_mat(y_pred, nc)
  rcpp_compute_multiclass_metric(yt, yp, nc, "macro_f1", as.integer(threads))
}

#' @noRd
compute_qwk_multiclass <- function(y_true, y_pred, num_class, threads = 1L) {
  nc <- as.integer(num_class)
  yt <- .prep_multiclass_y_sexp(y_true, nc)
  yp <- .prep_multiclass_pred_mat(y_pred, nc)
  rcpp_compute_multiclass_metric(yt, yp, nc, "qwk", as.integer(threads))
}

#' Find Optimal Binary Decision Threshold on Out-Of-Fold Predictions
#'
#' Computes the exact global optimum decision threshold \eqn{\tau^* \in [0.02, 0.98]}
#' maximizing \code{"f1"}, \code{"mcc"}, \code{"balanced_accuracy"}, \code{"accuracy"},
#' or \code{"qwk"} in a single sorted cumulative-sum pass.
#'
#' @param y_true Binary ground-truth labels (0/1, factor, logical, or character).
#' @param y_pred Predicted positive-class probabilities in \eqn{[0, 1]}.
#' @param metric Character string: \code{"f1"}, \code{"mcc"}, \code{"balanced_accuracy"},
#'   \code{"accuracy"}, or \code{"qwk"}.
#' @return A list with \code{threshold} (optimal \eqn{\tau^*}), \code{best_score},
#'   and \code{default_score} (score at \eqn{\tau = 0.5}).
#' @export
optimize_threshold <- function(y_true, y_pred,
                               metric = c("f1", "mcc", "balanced_accuracy", "accuracy", "qwk")) {
  metric <- match.arg(metric)
  yt <- .prep_binary_y_sexp(y_true)
  yp <- if (is.double(y_pred)) y_pred else as.double(y_pred)
  rcpp_optimize_threshold(yt, yp, metric)
}
