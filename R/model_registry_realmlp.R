# --- RealMLP helpers (keep train_func concise) ---

#' Compute column medians and impute NA/non-finite values in a matrix
#' @param mat Numeric matrix to impute.
#' @param col_meds Precomputed column medians (computed from training set).
#' @return A list with `mat` (imputed matrix) and `col_meds`.
#' @keywords internal
#' @noRd
.realmlp_impute_matrix <- function(mat, col_meds = NULL) {
  if (is.null(mat) || !anyNA(mat)) return(list(mat = mat, col_meds = col_meds))
  if (is.null(col_meds)) {
    col_meds <- vapply(seq_len(ncol(mat)), function(j) {
      col <- mat[, j]
      if (!anyNA(col)) return(stats::median(col))
      fin <- col[!is.na(col)]
      if (length(fin) == 0L) 0.0 else stats::median(fin)
    }, numeric(1))
  }
  for (j in seq_len(ncol(mat))) {
    col <- mat[, j]
    if (anyNA(col)) {
      mat[is.na(col), j] <- if (j <= length(col_meds)) col_meds[j] else 0.0
    }
  }
  list(mat = mat, col_meds = col_meds)
}

#' Encode target variable to numeric for the C++ engine
#' @param y Target vector (factor, numeric, or character).
#' @param task One of "regression", "classification", "multiclass".
#' @param num_class Optional integer number of classes.
#' @param levels_target Optional vector of target class levels.
#' @return A list with `y_num`, `levels_target`, and `num_classes_int`.
#' @keywords internal
#' @noRd
.realmlp_prepare_target <- function(y, task, num_class = NULL, levels_target = NULL) {
  num_classes_int <- 0L
  if (task == "regression") {
    y_num <- as.numeric(y)
  } else if (task == "classification") {
    y_bin <- encode_binary_target(y)
    levels_target <- if (!is.null(levels_target)) levels_target else c("0", "1")
    y_num <- as.numeric(y_bin)
  } else if (task == "multiclass") {
    if (!is.null(levels_target)) {
      # Use provided levels_target
    } else if (is.factor(y)) {
      levels_target <- levels(y)
    } else if (is.character(y)) {
      levels_target <- sort(unique(stats::na.omit(y)))
    } else if (is.numeric(y)) {
      u_vals <- sort(unique(stats::na.omit(y)))
      if (!is.null(num_class) && all(u_vals %in% seq(0, num_class - 1))) {
        levels_target <- seq(0, num_class - 1)
      } else if (!is.null(num_class) && all(u_vals %in% seq(1, num_class))) {
        levels_target <- seq(1, num_class)
      } else {
        levels_target <- if (!is.null(num_class)) seq(0, num_class - 1) else u_vals
      }
    } else {
      levels_target <- if (!is.null(num_class)) seq(0, num_class - 1) else sort(unique(y))
    }
    num_classes_int <- as.integer(length(levels_target))
    if (!is.null(num_class) && num_classes_int < as.integer(num_class)) {
      num_classes_int <- as.integer(num_class)
    }
    y_num <- as.numeric(factor(y, levels = levels_target)) - 1.0
  } else {
    stop(sprintf("Unsupported task '%s' for RealMLP evaluator.", task))
  }
  list(y_num = y_num, levels_target = levels_target, num_classes_int = num_classes_int)
}

# 6. RealMLP Evaluator (Native C++ with PBLD Embeddings)
register_evaluator(
  "realmlp",
  train_func = function(x_train, y_train, x_val = NULL, task = "regression",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    extra_params <- list(...)
    .warn_ignored_offsets(extra_params, "realmlp")
    if (!is.null(extra_params$threads)) threads <- as.integer(extra_params$threads)
    if (!is.null(extra_params$nthreads)) threads <- as.integer(extra_params$nthreads)
    if (!is.null(extra_params$nthread)) threads <- as.integer(extra_params$nthread)
    if (!is.null(extra_params$num_threads)) threads <- as.integer(extra_params$num_threads)
    if (!is.null(extra_params$n_jobs)) threads <- as.integer(extra_params$n_jobs)
    if (!is.null(extra_params$nrounds)) nrounds <- as.integer(extra_params$nrounds)
    if (!is.null(extra_params$num_rounds)) nrounds <- as.integer(extra_params$num_rounds)
    if (!is.null(extra_params$n_rounds)) nrounds <- as.integer(extra_params$n_rounds)
    if (!is.null(extra_params$num_round)) nrounds <- as.integer(extra_params$num_round)
    if (!is.null(extra_params$nround)) nrounds <- as.integer(extra_params$nround)
    if (!is.null(extra_params$iterations)) nrounds <- as.integer(extra_params$iterations)
    if (!is.null(extra_params$n_iterations)) nrounds <- as.integer(extra_params$n_iterations)
    if (!is.null(extra_params$epochs)) nrounds <- as.integer(extra_params$epochs)
    if (!is.null(extra_params$n_epochs)) nrounds <- as.integer(extra_params$n_epochs)
    if (!is.null(extra_params$realmlp_epochs)) nrounds <- as.integer(extra_params$realmlp_epochs)
    y_val <- extra_params$y_val
    early_stopping_rounds <- if (!is.null(extra_params$early_stopping_rounds)) as.integer(extra_params$early_stopping_rounds) else 0L

    seed_val <- if (!is.null(extra_params$realmlp_seed)) {
      as.integer(extra_params$realmlp_seed)
    } else if (!is.null(extra_params$seed)) {
      as.integer(extra_params$seed)
    } else {
      42L
    }
    n_epochs <- as.integer(nrounds)
    batch_size <- if (!is.null(extra_params$batch_size)) as.integer(extra_params$batch_size) else -1L
    lr_val <- if (!is.null(extra_params$realmlp_lr)) as.numeric(extra_params$realmlp_lr) else if (!is.null(extra_params$lr)) as.numeric(extra_params$lr) else -1.0

    verbose_int <- .nn_verbose_level(
      extra_params,
      learner_opt = "evoFE.realmlp_verbose",
      param_keys = c("realmlp_verbose", "nn_verbose")
    )
    show_log <- verbose_int >= 1L
    is_detail <- verbose_int >= 2L

    use_es <- early_stopping_rounds > 0L && !is.null(x_val) && !is.null(y_val)
    es_rounds_to_pass <- if (use_es) early_stopping_rounds else 0L
    stop_epoch_val <- if (!use_es && !is.null(extra_params$stop_epoch) &&
                          is.numeric(extra_params$stop_epoch) && extra_params$stop_epoch > 0) {
      as.integer(min(extra_params$stop_epoch, n_epochs))
    } else {
      0L
    }

    if (!isTRUE(extra_params$.pre_sanitized)) {
      x_train <- .sanitize_feature_matrix(x_train, threads = threads)
    }
    cs <- attr(x_train, "cat_schema", exact = TRUE)
    if (is.null(cs) && !is.null(extra_params$cat_schema)) {
      cs <- extra_params$cat_schema
    }
    if (!isTRUE(extra_params$.pre_sanitized)) {
      x_val <- .sanitize_feature_matrix(x_val, threads = threads, cat_schema = cs)
    }

    imp <- .realmlp_impute_matrix(x_train)
    x_train  <- imp$mat
    col_meds <- imp$col_meds
    x_val <- .realmlp_impute_matrix(x_val, col_meds)$mat

    t0 <- Sys.time()

    target <- .realmlp_prepare_target(y_train, task, num_class)
    y_train_num   <- target$y_num
    levels_target <- target$levels_target
    y_val_num <- if (!is.null(y_val)) .realmlp_prepare_target(y_val, task, num_class, levels_target = target$levels_target)$y_num else NULL

    metric_arg <- if (!is.null(extra_params$metric)) as.character(extra_params$metric) else "default"
    hidden_dim_val <- if (!is.null(extra_params$hidden_dim)) as.integer(extra_params$hidden_dim) else 256L
    n_cycles_val <- if (!is.null(extra_params$realmlp_n_cycles)) {
      as.integer(extra_params$realmlp_n_cycles)
    } else if (!is.null(extra_params$n_cycles)) {
      if (identical(extra_params$n_cycles, "auto")) 0L else as.integer(extra_params$n_cycles)
    } else {
      4L
    }

    compute_imp <- !isFALSE(extra_params$compute_importances)
    fit_res <- rcpp_realmlp_train(
      x_train = x_train, y_train = y_train_num,
      x_val = x_val,
      y_val = if (use_es) y_val_num else NULL,
      task = task, n_epochs = n_epochs, batch_size = batch_size, lr = lr_val,
      early_stopping_rounds = es_rounds_to_pass, seed = seed_val,
      verbose = verbose_int, num_classes = target$num_classes_int,
      threads = as.integer(threads), metric = metric_arg,
      hidden_dim = hidden_dim_val,
      n_cycles = n_cycles_val,
      stop_epoch = stop_epoch_val,
      compute_importances = compute_imp
    )

    preds <- NULL
    if (!is.null(x_val)) {
      raw_preds <- if (!is.null(fit_res$val_preds)) {
        fit_res$val_preds
      } else {
        rcpp_realmlp_predict(fit_res$model_state, x_val, threads = as.integer(threads))
      }
      if (task == "multiclass") {
        probs <- as.matrix(raw_preds)
        colnames(probs) <- as.character(levels_target)
        preds <- probs
      } else {
        preds <- as.numeric(raw_preds)
      }
    }

    best_it <- if (use_es && !is.null(fit_res$best_epoch) && fit_res$best_epoch > 0) {
      as.integer(fit_res$best_epoch)
    } else if (use_es && !is.null(fit_res$stopped_epoch) && fit_res$stopped_epoch > 0) {
      as.integer(fit_res$stopped_epoch)
    } else if (stop_epoch_val > 0L) {
      stop_epoch_val
    } else {
      NULL
    }

    if (show_log) {
      elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
      es_status <- if (isTRUE(fit_res$stopped_early)) {
        sprintf("stopped at epoch %d, best epoch %d (patience=%d)", fit_res$stopped_epoch, fit_res$best_epoch, early_stopping_rounds)
      } else if (use_es) {
        sprintf("best epoch %d (patience=%d)", fit_res$best_epoch, early_stopping_rounds)
      } else if (stop_epoch_val > 0L && stop_epoch_val < n_epochs) {
        sprintf("target best epoch %d/%d", stop_epoch_val, n_epochs)
      } else {
        "OFF"
      }
      msg <- sprintf("    [RealMLP C++ %s] Fitted %d rows (Early stopping: %s, %.3fs)",
                     task, nrow(x_train), es_status, elapsed)
      if (is_detail) msg <- sprintf("%s [Features: %d]", msg, ncol(x_train))
      message(msg)
    }

    importances <- as.numeric(fit_res$importances)
    if (length(importances) == ncol(x_train)) {
      names(importances) <- colnames(x_train)
    } else {
      importances <- NULL
    }

    wrapped_model <- list(
      model_state = fit_res$model_state,
      cat_schema = cs,
      col_meds = col_meds,
      levels_target = levels_target,
      best_iteration = best_it,
      best_epoch = best_it,
      n_epochs = as.integer(n_epochs),
      n_cycles = as.integer(fit_res$n_cycles),
      base_lr = as.numeric(fit_res$base_lr),
      threads = as.integer(threads)
    )

    list(model = wrapped_model, predictions = preds, importances = importances,
         best_iteration = best_it, best_epoch = best_it)
  },

  predict_func = function(model, x_new, task, ...) {
    extra_args <- list(...)
    th <- resolve_param_aliases(extra_args)$threads
    n_threads <- if (!is.null(th)) {
      as.integer(th)
    } else if (!is.null(model$threads)) {
      as.integer(model$threads)
    } else {
      default_threads()
    }
    if (!isTRUE(attr(x_new, "sanitized", exact = TRUE))) {
      x_new <- .sanitize_feature_matrix(x_new, threads = n_threads, cat_schema = model$cat_schema)
    }

    if (anyNA(x_new)) {
      col_meds <- model$col_meds
      if (is.null(col_meds) && !is.null(model$model_state)) {
        col_meds <- model$model_state$x_mean
      }
      if (!is.null(col_meds)) {
        for (j in seq_len(ncol(x_new))) {
          if (j <= length(col_meds)) {
            col <- x_new[, j]
            if (anyNA(col)) x_new[is.na(col), j] <- col_meds[j]
          }
        }
      }
    }

    raw_preds <- rcpp_realmlp_predict(model$model_state, x_new, threads = n_threads)

    if (task == "regression") {
      as.numeric(raw_preds)
    } else if (task == "classification") {
      as.numeric(raw_preds)
    } else if (task == "multiclass") {
      probs <- as.matrix(raw_preds)
      if (!is.null(model$levels_target)) {
        colnames(probs) <- as.character(model$levels_target)
      }
      probs
    }
  },

  cleanup_func = NULL,
  traits = list(is_tree = FALSE, iteration_param = "epochs", scale_iterations_with_data = FALSE)
)
