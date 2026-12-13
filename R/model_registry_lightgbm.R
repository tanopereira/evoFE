# Safely release native LightGBM Booster or Dataset handle
.lightgbm_finalize_handle <- function(obj) {
  if (is.null(obj)) return(invisible(NULL))
  env <- tryCatch(obj$.__enclos_env__, error = function(e) NULL)
  if (is.environment(env) && is.environment(env$private) && is.function(env$private$finalize)) {
    tryCatch(env$private$finalize(), error = function(e) NULL)
  }
  invisible(NULL)
}

# Shared LightGBM Training Core (used by lightgbm and lightgbm_rf)
.lightgbm_fit_core <- function(x_train, y_train, x_val = NULL, task = "classification",
                               threads = default_threads(), num_class = NULL, nrounds = 50,
                               default_params = list(num_leaves = 15, learning_rate = 0.1),
                               enforce_params = list(), ...) {
  if (!requireNamespace("lightgbm", quietly = TRUE)) {
    stop("The 'lightgbm' package is required to use the 'lightgbm' evaluator. Please install it.")
  }
  extra_params <- list(...)
  if (!is.null(extra_params[["threads"]])) threads <- as.integer(extra_params[["threads"]])
  if (!is.null(extra_params[["nthreads"]])) threads <- as.integer(extra_params[["nthreads"]])
  if (!is.null(extra_params[["nthread"]])) threads <- as.integer(extra_params[["nthread"]])
  if (!is.null(extra_params[["num_threads"]])) threads <- as.integer(extra_params[["num_threads"]])
  if (!is.null(extra_params[["n_jobs"]])) threads <- as.integer(extra_params[["n_jobs"]])
  if (!is.null(extra_params$epochs)) nrounds <- as.integer(extra_params$epochs)
  if (!is.null(extra_params$n_epochs)) nrounds <- as.integer(extra_params$n_epochs)
  if (!is.null(extra_params$iterations)) nrounds <- as.integer(extra_params$iterations)
  if (!is.null(extra_params$n_iterations)) nrounds <- as.integer(extra_params$n_iterations)
  if (!is.null(extra_params$num_round)) nrounds <- as.integer(extra_params$num_round)
  if (!is.null(extra_params$nround)) nrounds <- as.integer(extra_params$nround)
  if (!is.null(extra_params$num_rounds)) nrounds <- as.integer(extra_params$num_rounds)
  if (!is.null(extra_params$n_rounds)) nrounds <- as.integer(extra_params$n_rounds)
  if (!is.null(extra_params$nrounds)) nrounds <- as.integer(extra_params$nrounds)

  if (!isTRUE(extra_params$.pre_sanitized)) {
    x_train <- .sanitize_feature_matrix(x_train, threads = threads)
  }
  cs <- attr(x_train, "cat_schema", exact = TRUE)
  tr_feat_names <- colnames(x_train)
  if (!isTRUE(extra_params$.pre_sanitized)) {
    x_val <- .sanitize_feature_matrix(x_val, threads = threads, cat_schema = cs, feature_names = tr_feat_names)
  } else if (!is.null(x_val) && !is.null(tr_feat_names)) {
    x_val <- .align_feature_columns(x_val, tr_feat_names)
  }
  cat_info <- .resolve_cat_cols(x_train, extra_args = extra_params, cat_schema = cs)
  cat_cols <- cat_info$cols

  sw <- .resolve_sample_weights(extra_params, n_train = nrow(x_train))

  offs <- .resolve_offset_args(
    extra_params,
    n_train = nrow(x_train),
    n_val = if (!is.null(x_val)) nrow(x_val) else NULL,
    task = task,
    num_class = num_class
  )

  y_val <- extra_params$y_val
  enc_y <- .encode_booster_labels(y_train, y_val, task = task, num_class = num_class)
  y_train <- enc_y$train
  y_val <- enc_y$val

  dtrain <- if (length(cat_cols) > 0L) {
    lightgbm::lgb.Dataset(data = x_train, label = y_train, weight = sw, categorical_feature = cat_cols)
  } else {
    lightgbm::lgb.Dataset(data = x_train, label = y_train, weight = sw)
  }
  if (!is.null(offs$train)) {
    lightgbm::set_field(dtrain, "init_score", as.numeric(offs$train))
  }

  metric_arg <- extra_params$metric
  early_stopping_rounds <- extra_params$early_stopping_rounds

  cm_arg <- if (!is.null(metric_arg) && is.character(metric_arg) && length(metric_arg) == 1L) {
    canonical_metric_name(metric_arg, task)
  } else {
    NULL
  }
  is_mae_metric <- !is.null(cm_arg) && cm_arg %in% c("mae", "cal_mae")
  reg_obj <- if (is_mae_metric) "regression_l1" else "regression"
  reg_metric <- if (is_mae_metric) "mae" else if (identical(cm_arg, "mape")) "mape" else "rmse"
  cls_metric <- if (identical(cm_arg, "auc")) {
    "auc"
  } else if (identical(cm_arg, "aucpr")) {
    "average_precision"
  } else if (identical(cm_arg, "accuracy")) {
    "binary_error"
  } else {
    "binary_logloss"
  }
  mc_metric <- if (identical(cm_arg, "accuracy")) "multi_error" else "multi_logloss"

  learner_verbose <- is_learner_verbose(extra_params$verbose)
  compute_imp <- !isFALSE(extra_params$compute_importances)
  seed_val <- if (!is.null(extra_params$seed) && is.numeric(extra_params$seed) && is.finite(extra_params$seed)) {
    as.integer(extra_params$seed)
  } else {
    42L
  }

  params <- list(
    objective = switch(task,
      classification = "binary",
      multiclass     = "multiclass",
      reg_obj
    ),
    metric = switch(task,
      classification = cls_metric,
      multiclass     = mc_metric,
      reg_metric
    ),
    verbose = if (learner_verbose) 1L else -1L,
    num_threads = threads,
    seed = seed_val
  )
  for (dp_name in names(default_params)) {
    params[[dp_name]] <- default_params[[dp_name]]
  }
  if (task == "multiclass") params$num_class <- num_class

  use_custom_eval <- FALSE
  custom_eval_type <- NULL
  if (!is.null(metric_arg) && is.character(metric_arg)) {
    metric_lower <- tolower(metric_arg)
    if (metric_lower %in% c("eval-ts-refinement", "ts-refinement", "ts_refinement", "eval_ts_refinement")) {
      use_custom_eval <- TRUE
      custom_eval_type <- "ts_refinement"
    } else if (metric_lower %in% c("cal_rmse", "cal-rmse")) {
      use_custom_eval <- TRUE
      custom_eval_type <- "cal_rmse"
    } else if (metric_lower %in% c("cal_mae", "cal-mae")) {
      use_custom_eval <- TRUE
      custom_eval_type <- "cal_mae"
    }
  }

  if (use_custom_eval) {
    params$metric <- "None"
  }

  control_params <- .evaluator_control_params
  extra_params <- extra_params[!names(extra_params) %in% control_params]
  for (name in names(extra_params)) {
    params[[name]] <- extra_params[[name]]
  }
  for (ep_name in names(enforce_params)) {
    params[[ep_name]] <- enforce_params[[ep_name]]
  }
  if (identical(params$boosting, "rf")) {
    if (is.null(params$bagging_freq) || !is.finite(params$bagging_freq) || as.integer(params$bagging_freq) < 1L) {
      params$bagging_freq <- 1L
    } else {
      params$bagging_freq <- as.integer(params$bagging_freq)
    }
    bf <- if (!is.null(params$bagging_fraction) && is.finite(params$bagging_fraction)) {
      as.numeric(params$bagging_fraction)
    } else {
      0.8
    }
    ff <- if (!is.null(params$feature_fraction) && is.finite(params$feature_fraction)) {
      as.numeric(params$feature_fraction)
    } else {
      0.8
    }
    if (bf <= 0 || bf > 1.0) bf <- 0.8
    if (ff <= 0 || ff > 1.0) ff <- 0.8
    if (bf >= 1.0 && ff >= 1.0) {
      bf <- 0.8
      ff <- 0.8
    }
    params$bagging_fraction <- bf
    params$feature_fraction <- ff
  }

  valids <- list()
  needs_val <- (!is.null(early_stopping_rounds) && early_stopping_rounds > 0) || learner_verbose
  if (needs_val && !is.null(x_val) && !is.null(y_val)) {
    dval <- if (length(cat_cols) > 0L) {
      lightgbm::lgb.Dataset(data = x_val, label = y_val, reference = dtrain, categorical_feature = cat_cols)
    } else {
      lightgbm::lgb.Dataset(data = x_val, label = y_val, reference = dtrain)
    }
    if (!is.null(offs$val)) {
      lightgbm::set_field(dval, "init_score", as.numeric(offs$val))
    }
    valids$val <- dval
  }

  cal_eval_score <- if (use_custom_eval && length(valids) > 0) {
    make_calibration_eval_fn(y_val, custom_eval_type, task = task, num_class = num_class, is_logits = FALSE, threads = threads)
  } else {
    NULL
  }

  # early_stopping_rounds requires at least one validation dataset
  esr <- if (length(valids) > 0) early_stopping_rounds else NULL
  eval_fn <- if (!is.null(cal_eval_score)) {
    function(preds, dtrain) {
      score <- cal_eval_score(preds, if (is.null(y_val)) lightgbm::get_field(dtrain, "label") else NULL)
      list(name = custom_eval_type, value = score, higher_better = FALSE)
    }
  } else {
    NULL
  }

  if (learner_verbose) {
    model <- lightgbm::lgb.train(
      params = params,
      data = dtrain,
      nrounds = nrounds,
      valids = valids,
      eval = eval_fn,
      early_stopping_rounds = esr,
      verbose = 1L
    )
  } else {
    utils::capture.output({
      model <- lightgbm::lgb.train(
        params = params,
        data = dtrain,
        nrounds = nrounds,
        valids = valids,
        eval = eval_fn,
        early_stopping_rounds = esr,
        verbose = -1L
      )
    })
  }

  attr(model, "evofe_cat_schema") <- cs
  attr(model, "evofe_feature_names") <- tr_feat_names
  attr(model, "evofe_num_class") <- if (task == "multiclass") as.integer(num_class) else NULL

  best_it <- if (!is.null(model$best_iter) && is.finite(model$best_iter) && model$best_iter > 0) {
    as.integer(model$best_iter)
  } else if (!is.null(esr) && is.finite(esr) && esr > 0) {
    ci <- tryCatch(model$current_iter(), error = function(e) NULL)
    if (!is.null(ci) && is.finite(ci) && ci > 0) as.integer(ci) else NULL
  } else {
    NULL
  }
  preds <- if (!is.null(x_val)) {
    p_val <- if (!is.null(offs$val)) {
      # predict.lgb.Booster does not add test init_score automatically; combine in raw margin space
      raw_p <- if (!is.null(best_it)) {
        stats::predict(model, x_val, num_iteration = best_it, type = "raw", params = list(num_threads = threads))
      } else {
        stats::predict(model, x_val, type = "raw", params = list(num_threads = threads))
      }
      .apply_raw_margin_offset(raw_p, offs$val, task = task, n_rows = nrow(x_val), num_class = num_class)
    } else if (!is.null(best_it)) {
      stats::predict(model, x_val, num_iteration = best_it, params = list(num_threads = threads))
    } else {
      stats::predict(model, x_val, params = list(num_threads = threads))
    }
    if (identical(task, "multiclass")) {
      .normalize_multiclass_probs(p_val, n_rows = nrow(x_val), num_class = num_class, byrow_if_vec = TRUE)
    } else {
      p_val
    }
  } else {
    NULL
  }

  importances <- if (compute_imp) {
    tryCatch(
      {
        n_tr <- nrow(x_train)
        if (n_tr > 2000L) {
          sub_idx <- with_seed(seed_val, sample.int(n_tr, 2000L))
          x_sub <- as.matrix(.slice_feature_matrix(x_train, sub_idx))
          sh <- stats::predict(model, x_sub, type = "contrib", num_iteration = best_it, params = list(num_threads = threads))
        } else {
          sh <- stats::predict(model, as.matrix(x_train), type = "contrib", num_iteration = best_it, params = list(num_threads = threads))
        }
        .extract_shap_importances(sh, ncol(x_train), colnames(x_train))
      },
      error = function(e) {
        tryCatch({
          df_imp <- lightgbm::lgb.importance(model)
          imp <- stats::setNames(numeric(ncol(x_train)), colnames(x_train))
          if (is.data.frame(df_imp) && nrow(df_imp) > 0 && "Feature" %in% names(df_imp) && "Gain" %in% names(df_imp)) {
            imp[df_imp$Feature] <- df_imp$Gain
          }
          imp
        }, error = function(e2) NULL)
      }
    )
  } else {
    NULL
  }

  if (length(valids) > 0L && !is.null(valids$val)) {
    .lightgbm_finalize_handle(valids$val)
  }
  .lightgbm_finalize_handle(dtrain)
  rm(dtrain, valids)
  list(model = model, predictions = preds, importances = importances, best_iteration = best_it)
}

.lightgbm_predict_core <- function(model, x_new, task, ...) {
  if (!requireNamespace("lightgbm", quietly = TRUE)) {
    stop("The 'lightgbm' package is required to use the 'lightgbm' evaluator. Please install it.")
  }
  extra_args <- list(...)
  th <- resolve_param_aliases(extra_args)$threads
  if (is.null(th)) {
    th <- if (!is.null(model$params$num_threads)) as.integer(model$params$num_threads) else default_threads()
  }
  cs <- attr(model, "evofe_cat_schema", exact = TRUE)
  fnms <- attr(model, "evofe_feature_names", exact = TRUE)
  x_new <- .sanitize_feature_matrix(x_new, threads = th, cat_schema = cs, feature_names = fnms)
  nc <- attr(model, "evofe_num_class", exact = TRUE)
  if (is.null(nc) && identical(task, "multiclass")) nc <- model$params$num_class
  off_new <- .resolve_offset_args(extra_args, n_new = nrow(x_new), task = task, num_class = nc)$new

  num_iter <- if (!is.null(extra_args$num_iteration)) {
    as.integer(extra_args$num_iteration)
  } else if (!is.null(model$best_iter) && model$best_iter > 0) {
    model$best_iter
  } else {
    NULL
  }

  preds <- if (!is.null(off_new)) {
    raw_p <- if (!is.null(num_iter) && num_iter > 0) {
      stats::predict(model, x_new, num_iteration = num_iter, type = "raw", params = list(num_threads = th))
    } else {
      stats::predict(model, x_new, type = "raw", params = list(num_threads = th))
    }
    .apply_raw_margin_offset(raw_p, off_new, task = task, n_rows = nrow(x_new), num_class = nc)
  } else if (!is.null(num_iter) && num_iter > 0) {
    stats::predict(model, x_new, num_iteration = num_iter, params = list(num_threads = th))
  } else {
    stats::predict(model, x_new, params = list(num_threads = th))
  }

  if (identical(task, "multiclass")) {
    .normalize_multiclass_probs(preds, n_rows = nrow(x_new), num_class = nc, byrow_if_vec = TRUE)
  } else {
    preds
  }
}

# 1. LightGBM Evaluator
register_evaluator(
  "lightgbm",
  train_func = function(x_train, y_train, x_val = NULL, task = "classification",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    .lightgbm_fit_core(
      x_train = x_train, y_train = y_train, x_val = x_val,
      task = task, threads = threads, num_class = num_class, nrounds = nrounds,
      default_params = list(num_leaves = 15, learning_rate = 0.1),
      ...
    )
  },
  predict_func = function(model, x_new, task, ...) {
    .lightgbm_predict_core(model = model, x_new = x_new, task = task, ...)
  },
  cleanup_func = .lightgbm_finalize_handle,
  traits = list(is_tree = TRUE, iteration_param = "nrounds", scale_iterations_with_data = TRUE)
)

# 1b. LightGBM Extra-Trees Random Forest Evaluator
register_evaluator(
  "lightgbm_rf",
  train_func = function(x_train, y_train, x_val = NULL, task = "classification",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    .lightgbm_fit_core(
      x_train = x_train, y_train = y_train, x_val = x_val,
      task = task, threads = threads, num_class = num_class, nrounds = nrounds,
      default_params = list(
        boosting = "rf",
        extra_trees = TRUE,
        num_leaves = 63L,
        bagging_freq = 1L,
        bagging_fraction = 0.8,
        feature_fraction = 0.7,
        min_data_in_leaf = 10L
      ),
      enforce_params = list(boosting = "rf", extra_trees = TRUE),
      ...
    )
  },
  predict_func = function(model, x_new, task, ...) {
    .lightgbm_predict_core(model = model, x_new = x_new, task = task, ...)
  },
  cleanup_func = .lightgbm_finalize_handle,
  traits = list(is_tree = TRUE, iteration_param = "nrounds", scale_iterations_with_data = FALSE)
)
