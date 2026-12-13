# 8. Random Fourier Features / Nystrom Kernel Evaluator (Native C++17)
register_evaluator(
  "rff",
  train_func = function(x_train, y_train, x_val = NULL, task = "regression",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    fn_train <- get0("rcpp_rff_train", mode = "function")
    fn_predict <- get0("rcpp_rff_predict", mode = "function")
    if (is.null(fn_train) || is.null(fn_predict)) {
      stop("Native C++ entrypoints 'rcpp_rff_train'/'rcpp_rff_predict' are not available in this build.")
    }

    extra_params <- list(...)
    compute_imp <- !isFALSE(extra_params$compute_importances)
    threads <- max(1L, .resolve_eval_threads(extra_params, threads))

    if (!isTRUE(extra_params$.pre_sanitized) && !isTRUE(attr(x_train, "sanitized", exact = TRUE))) {
      x_train <- .sanitize_feature_matrix(x_train, threads = threads)
    }
    cs <- attr(x_train, "cat_schema", exact = TRUE)
    if (is.null(cs) && !is.null(extra_params$cat_schema)) {
      cs <- extra_params$cat_schema
    }
    tr_feat_names <- colnames(x_train)
    if (!is.null(x_val) && !isTRUE(extra_params$.pre_sanitized) && !isTRUE(attr(x_val, "sanitized", exact = TRUE))) {
      x_val <- .sanitize_feature_matrix(x_val, threads = threads, cat_schema = cs, feature_names = tr_feat_names)
    } else if (!is.null(x_val) && !is.null(tr_feat_names)) {
      x_val <- .align_feature_columns(x_val, tr_feat_names)
    }

    max_cat_levels <- as.integer(.pick_first_param(extra_params, "max_cat_levels", 32L))
    ohe_tr <- .build_categorical_ohe_or_matrix(
      x_train,
      cat_schema = cs,
      max_cat_levels = max_cat_levels,
      threads = threads
    )
    x_tr_num <- ohe_tr$matrix
    x_va_num <- if (!is.null(x_val)) {
      .build_categorical_ohe_or_matrix(x_val, state = ohe_tr$state, threads = threads)
    } else {
      NULL
    }

    target <- .realmlp_prepare_target(y_train, task, num_class)
    y_val_num <- if (!is.null(extra_params$y_val)) {
      .realmlp_prepare_target(extra_params$y_val, task, num_class, levels_target = target$levels_target)$y_num
    } else {
      NULL
    }

    sigma_val <- if (!is.null(extra_params$sigma) && is.numeric(extra_params$sigma) && is.finite(extra_params$sigma)) {
      as.numeric(extra_params$sigma)
    } else if (!is.null(extra_params$gamma) && is.numeric(extra_params$gamma) &&
               is.finite(extra_params$gamma) && extra_params$gamma > 0) {
      1.0 / sqrt(2.0 * as.numeric(extra_params$gamma))
    } else {
      -1.0
    }
    lam_raw <- .pick_first_param(extra_params, c("lambda", "l2_reg"), -1.0)
    lambda_val <- if (is.numeric(lam_raw) && length(lam_raw) == 1L && is.finite(lam_raw) && lam_raw > 0) {
      as.numeric(lam_raw)
    } else {
      -1.0
    }
    n_features <- max(16L, as.integer(.pick_first_param(extra_params, c("n_features", "n_components"), 512L)))
    approx_method <- as.character(.pick_first_param(extra_params, c("approx_method", "feature_map"), "rff"))
    kernel_str <- as.character(.pick_first_param(extra_params, "kernel", "rbf"))
    max_irls_iter <- max(1L, as.integer(.pick_first_param(extra_params, "max_irls_iter", 25L)))
    irls_tol <- as.numeric(.pick_first_param(extra_params, "irls_tol", 1e-6))
    seed_val <- as.integer(.pick_first_param(extra_params, "seed", 42L))
    metric_arg <- as.character(.pick_first_param(extra_params, "metric", "default"))

    offs <- .resolve_offset_args(
      extra_params,
      n_train = nrow(x_tr_num),
      n_val = if (!is.null(x_va_num)) nrow(x_va_num) else NULL,
      task = task,
      num_class = if (task == "multiclass") target$num_classes_int else NULL,
      target_levels = target$levels_target
    )

    fit_res <- fn_train(
      x_train = x_tr_num,
      y_train = target$y_num,
      x_val = x_va_num,
      y_val = y_val_num,
      task = task,
      sigma = sigma_val,
      lambda = lambda_val,
      n_features = n_features,
      kernel = kernel_str,
      approx_method = approx_method,
      threads = threads,
      seed = seed_val,
      num_classes = target$num_classes_int,
      metric = metric_arg,
      offset_train = if (!is.null(offs$train)) as.numeric(offs$train) else NULL,
      offset_val = if (!is.null(offs$val)) as.numeric(offs$val) else NULL,
      max_irls_iter = max_irls_iter,
      irls_tol = irls_tol,
      compute_importances = compute_imp
    )

    preds <- NULL
    if (!is.null(x_va_num)) {
      raw_preds <- if (!is.null(fit_res$val_preds)) {
        fit_res$val_preds
      } else if (!is.null(fit_res$predictions)) {
        fit_res$predictions
      } else {
        fn_predict(
          fit_res$model_state,
          x_va_num,
          offset_new = if (!is.null(offs$val)) as.numeric(offs$val) else NULL,
          threads = threads
        )
      }
      if (task == "multiclass") {
        preds <- .normalize_multiclass_probs(raw_preds, n_rows = nrow(x_va_num), num_class = target$num_classes_int, col_names = target$levels_target)
      } else {
        preds <- as.numeric(raw_preds)
      }
    }

    importances <- if (compute_imp && length(fit_res$importances) > 0L) {
      .aggregate_grouped_importances(
        fit_res$importances,
        ohe_tr$col_group,
        ncol(x_train),
        colnames(x_train)
      )
    } else {
      NULL
    }

    wrapped <- list(
      model_state = fit_res$model_state,
      ohe_state = ohe_tr$state,
      cat_schema = cs,
      feature_names = tr_feat_names,
      levels_target = target$levels_target,
      num_class = target$num_classes_int,
      uses_offset = !is.null(offs$train),
      best_lambda = fit_res$best_lambda,
      threads = threads
    )
    list(
      model = wrapped,
      predictions = preds,
      importances = importances,
      best_lambda = fit_res$best_lambda
    )
  },
  predict_func = function(model, x_new, task, ...) {
    fn_predict <- get0("rcpp_rff_predict", mode = "function")
    if (is.null(fn_predict)) {
      stop("Native C++ entrypoint 'rcpp_rff_predict' is not available in this build.")
    }
    extra_args <- list(...)
    th <- resolve_param_aliases(extra_args)$threads
    n_threads <- if (!is.null(th)) {
      as.integer(th)
    } else if (!is.null(model$threads)) {
      as.integer(model$threads)
    } else {
      default_threads()
    }
    x_san <- if (isTRUE(attr(x_new, "sanitized", exact = TRUE))) {
      .align_feature_columns(x_new, model$feature_names)
    } else {
      .sanitize_feature_matrix(x_new, threads = n_threads, cat_schema = model$cat_schema, feature_names = model$feature_names)
    }
    x_num <- .build_categorical_ohe_or_matrix(x_san, state = model$ohe_state, threads = n_threads)
    off_new <- .resolve_offset_args(
      extra_args,
      n_new = nrow(x_num),
      task = task,
      num_class = if (identical(task, "multiclass")) model$num_class else NULL,
      target_levels = model$levels_target
    )$new
    raw_preds <- fn_predict(
      model$model_state,
      x_num,
      offset_new = if (!is.null(off_new)) as.numeric(off_new) else NULL,
      threads = n_threads
    )
    if (identical(task, "multiclass")) {
      .normalize_multiclass_probs(raw_preds, n_rows = nrow(x_num), num_class = model$num_class, col_names = model$levels_target)
    } else {
      as.numeric(raw_preds)
    }
  },
  traits = list(is_tree = FALSE, iteration_param = NULL, scale_iterations_with_data = FALSE)
)
