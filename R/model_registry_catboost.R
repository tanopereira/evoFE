.cb_fn <- function(name) {
  getExportedValue("catboost", name)
}

.cb_load_pool <- function(data, label = NULL, weight = NULL, cat_cols = integer(0L),
                          baseline = NULL, thread_count = 1L) {
  args <- list(data = data, thread_count = as.integer(thread_count))
  if (!is.null(label)) args$label <- label
  if (!is.null(weight)) args$weight <- as.numeric(weight)
  if (!is.null(cat_cols) && length(cat_cols) > 0L) {
    # catboost.load_pool on a numeric matrix strictly requires 0-based indices
    args$cat_features <- as.integer(cat_cols - 1L)
  }
  if (!is.null(baseline)) {
    args$baseline <- if (is.matrix(baseline)) {
      storage.mode(baseline) <- "double"
      baseline
    } else {
      matrix(as.numeric(baseline), ncol = 1L)
    }
  }
  do.call(.cb_fn("catboost.load_pool"), args)
}

# 3. CatBoost Evaluator
register_evaluator(
  "catboost",
  train_func = function(x_train, y_train, x_val = NULL, task = "classification",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    if (system.file(package = "catboost") == "") {
      stop("The 'catboost' package is required to use the 'catboost' evaluator. Please install it.")
    }

    extra_params <- list(...)

    # 1. Thread count
    threads_val <- threads
    for (th_key in c("threads", "nthreads", "nthread", "num_threads", "n_jobs")) {
      if (!is.null(extra_params[[th_key]])) {
        threads_val <- as.integer(extra_params[[th_key]])
        break
      }
    }
    threads <- max(1L, threads_val)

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

    dtrain <- .cb_load_pool(
      data = x_train,
      label = y_train,
      weight = sw,
      cat_cols = cat_cols,
      baseline = offs$train,
      thread_count = threads
    )

    # 2. Iterations / nrounds
    iters_val <- nrounds
    for (it_key in c("iterations", "n_iterations", "nrounds", "num_rounds", "n_rounds",
                     "num_round", "nround", "epochs", "n_epochs")) {
      if (!is.null(extra_params[[it_key]])) {
        iters_val <- as.integer(extra_params[[it_key]])
        break
      }
    }
    iters <- max(1L, as.integer(iters_val))

    # 3. Learning rate / eta
    lr_val <- if (!is.null(extra_params$learning_rate)) {
      extra_params$learning_rate
    } else if (!is.null(extra_params$eta)) {
      extra_params$eta
    } else if (!is.null(extra_params$lr)) {
      extra_params$lr
    } else {
      0.1
    }
    lr <- if (is.numeric(lr_val) && is.finite(lr_val) && lr_val > 0) as.numeric(lr_val) else 0.1

    # 4. Depth / max_depth (strictly clamped to [1, 16] for CatBoost C++ constraints)
    depth_val <- if (!is.null(extra_params$depth)) {
      extra_params$depth
    } else if (!is.null(extra_params$max_depth)) {
      extra_params$max_depth
    } else {
      NULL
    }
    depth <- if (!is.null(depth_val) && is.numeric(depth_val) && is.finite(depth_val)) {
      min(16L, max(1L, as.integer(round(depth_val))))
    } else {
      NULL
    }

    # 5. Regularization l2_leaf_reg / lambda
    l2_val <- if (!is.null(extra_params$l2_leaf_reg)) {
      extra_params$l2_leaf_reg
    } else if (!is.null(extra_params$lambda)) {
      extra_params$lambda
    } else if (!is.null(extra_params$reg_lambda)) {
      extra_params$reg_lambda
    } else {
      NULL
    }
    l2_reg <- if (!is.null(l2_val) && is.numeric(l2_val) && is.finite(l2_val) && l2_val >= 0) {
      as.numeric(l2_val)
    } else {
      NULL
    }

    # 6. Column subsampling: rsm / colsample_bytree / feature_fraction (must be in (0, 1])
    rsm_val <- if (!is.null(extra_params$rsm)) {
      extra_params$rsm
    } else if (!is.null(extra_params$colsample_bytree)) {
      extra_params$colsample_bytree
    } else if (!is.null(extra_params$feature_fraction)) {
      extra_params$feature_fraction
    } else {
      NULL
    }
    rsm <- if (!is.null(rsm_val) && is.numeric(rsm_val) && is.finite(rsm_val) && rsm_val > 0 && rsm_val <= 1.0) {
      as.numeric(rsm_val)
    } else {
      NULL
    }

    # 7. Row subsampling / bagging: subsample vs bagging_temperature
    # CatBoost rule: Bayesian bootstrap does NOT support 'subsample'.
    # If bagging_temperature is given, use Bayesian bootstrap and drop subsample.
    # If subsample < 1.0 is given without bagging_temperature, use Bernoulli bootstrap.
    bag_temp <- if (!is.null(extra_params$bagging_temperature) && is.numeric(extra_params$bagging_temperature) && is.finite(extra_params$bagging_temperature)) {
      max(0.0, as.numeric(extra_params$bagging_temperature))
    } else {
      NULL
    }

    sub_val <- if (!is.null(extra_params$subsample)) {
      extra_params$subsample
    } else if (!is.null(extra_params$bagging_fraction)) {
      extra_params$bagging_fraction
    } else if (!is.null(extra_params$subsample_ratio)) {
      extra_params$subsample_ratio
    } else {
      NULL
    }
    subsample <- if (is.null(bag_temp) && !is.null(sub_val) && is.numeric(sub_val) && is.finite(sub_val) && sub_val > 0 && sub_val <= 1.0) {
      as.numeric(sub_val)
    } else {
      NULL
    }

    bootstrap_type <- if (!is.null(extra_params$bootstrap_type)) {
      as.character(extra_params$bootstrap_type)
    } else if (!is.null(bag_temp)) {
      "Bayesian"
    } else if (!is.null(subsample) && subsample < 1.0) {
      "Bernoulli"
    } else {
      NULL
    }

    # 8. Random seed
    seed_val <- if (!is.null(extra_params$random_seed) && is.numeric(extra_params$random_seed) && is.finite(extra_params$random_seed)) {
      as.integer(extra_params$random_seed)
    } else if (!is.null(extra_params$seed) && is.numeric(extra_params$seed) && is.finite(extra_params$seed)) {
      as.integer(extra_params$seed)
    } else {
      42L
    }

    # 9. Loss function
    metric_arg <- extra_params$metric
    is_mae_metric <- !is.null(metric_arg) && is.character(metric_arg) && tolower(metric_arg) %in% c("mae", "cal_mae", "cal-mae")
    reg_loss <- if (is_mae_metric) "MAE" else "RMSE"
    loss_fn <- switch(task,
      classification = "Logloss",
      multiclass     = "MultiClass",
      reg_loss
    )

    # 10. Evaluation metric (validate against task and loss function)
    valid_em <- switch(task,
      classification = c("Logloss", "CrossEntropy", "AUC", "Accuracy", "Precision", "Recall", "F1", "TotalF1", "MCC", "BrierScore"),
      multiclass     = c("MultiClass", "MultiClassOneVsAll", "Accuracy", "TotalF1", "Kappa", "WKappa"),
      c("RMSE", "MAE", "Quantile", "MAPE", "MSLE", "MedianAbsoluteError", "SMAPE", "Huber", "R2")
    )
    eval_metric <- NULL
    if (!is.null(extra_params$eval_metric) && is.character(extra_params$eval_metric) && length(extra_params$eval_metric) == 1L) {
      em_cand <- extra_params$eval_metric
      if (em_cand %in% valid_em) {
        eval_metric <- em_cand
      }
    } else if (!is.null(metric_arg) && is.character(metric_arg) && length(metric_arg) == 1L && nzchar(metric_arg)) {
      cm <- canonical_metric_name(metric_arg, task)
      em_cand <- if (identical(task, "classification")) {
        switch(cm, auc = "AUC", accuracy = "Accuracy", f1 = "F1", mcc = "MCC", logloss = "Logloss", NULL)
      } else if (identical(task, "multiclass")) {
        switch(cm, accuracy = "Accuracy", macro_f1 = "TotalF1", qwk = "WKappa", logloss = "MultiClass", NULL)
      } else {
        switch(cm,
          mae = "MAE", cal_mae = "MAE", mape = "MAPE", smape = "SMAPE", r2 = "R2",
          rmsle = if (is.numeric(y_train) && all(y_train >= 0, na.rm = TRUE)) "MSLE" else NULL,
          NULL
        )
      }
      if (!is.null(em_cand) && em_cand %in% valid_em) {
        eval_metric <- em_cand
      }
    }

    # 11. Early stopping patience (from any alias)
    es_val <- NULL
    for (es_key in c("early_stopping_rounds", "early_stopping_round", "early_stop_round", "early_stopping", "od_wait")) {
      if (!is.null(extra_params[[es_key]]) && is.numeric(extra_params[[es_key]]) && is.finite(extra_params[[es_key]])) {
        es_val <- as.integer(extra_params[[es_key]])
        break
      }
    }

    y_val <- extra_params$y_val
    has_val_data <- !is.null(x_val) && !is.null(y_val) && (if (is.matrix(x_val) || is.data.frame(x_val)) nrow(x_val) > 0L else length(x_val) > 0L)
    use_early_stopping <- has_val_data && !is.null(es_val) && (es_val > 0L)

    opt_verbose <- getOption("evoFE.verbose", 0)
    verbose_arg <- if (!is.null(extra_params$verbose)) extra_params$verbose else opt_verbose
    learner_verbose <- is_learner_verbose(verbose_arg)

    params <- list(
      loss_function       = loss_fn,
      iterations          = iters,
      learning_rate       = lr,
      thread_count        = threads,
      logging_level       = if (learner_verbose) "Verbose" else "Silent",
      allow_writing_files = FALSE,
      train_dir           = tempdir(),
      random_seed         = seed_val
    )

    if (!is.null(depth)) params$depth <- depth
    if (!is.null(l2_reg)) params$l2_leaf_reg <- l2_reg
    if (!is.null(rsm)) params$rsm <- rsm
    if (!is.null(bootstrap_type)) params$bootstrap_type <- bootstrap_type
    if (!is.null(subsample)) params$subsample <- subsample
    if (!is.null(bag_temp)) params$bagging_temperature <- bag_temp
    if (!is.null(eval_metric)) params$eval_metric <- eval_metric

    if (!is.null(extra_params$random_strength) && is.numeric(extra_params$random_strength) && is.finite(extra_params$random_strength)) {
      params$random_strength <- as.numeric(extra_params$random_strength)
    }
    if (!is.null(extra_params$border_count) && is.numeric(extra_params$border_count) && is.finite(extra_params$border_count)) {
      params$border_count <- min(254L, max(1L, as.integer(extra_params$border_count)))
    }
    if (!is.null(extra_params$min_data_in_leaf) && is.numeric(extra_params$min_data_in_leaf) && is.finite(extra_params$min_data_in_leaf)) {
      params$min_data_in_leaf <- max(1L, as.integer(extra_params$min_data_in_leaf))
    }

    # Add other safe, allowed CatBoost parameters from extra_params
    catboost_allowed_extra <- c(
      "nan_mode", "counter_calc_method", "leaf_estimation_iterations", "leaf_estimation_method",
      "metric_period", "ctr_leaf_count_limit", "store_all_simple_ctr", "max_ctr_complexity",
      "has_time", "classes_count", "class_weights", "auto_class_weights",
      "sampling_unit", "sampling_frequency", "score_function", "fold_len_multiplier",
      "approx_on_full_history", "task_type"
    )
    for (nm in intersect(names(extra_params), catboost_allowed_extra)) {
      params[[nm]] <- extra_params[[nm]]
    }
    if (identical(task, "multiclass") && !is.null(num_class) && is.finite(num_class) &&
        as.integer(num_class) >= 2L && is.null(params$classes_count)) {
      params$classes_count <- as.integer(num_class)
    }

    # Force CRAN-compliant file safety
    params$allow_writing_files <- FALSE
    params$train_dir <- tempdir()

    # Build validation pool for early stopping when possible
    dval_es <- NULL
    if (use_early_stopping) {
      dval_es <- .cb_load_pool(
        data = x_val,
        label = y_val,
        cat_cols = cat_cols,
        baseline = offs$val,
        thread_count = threads
      )
      params$od_type <- if (!is.null(extra_params$od_type)) as.character(extra_params$od_type) else "Iter"
      params$od_wait <- es_val
    } else {
      params$od_wait <- NULL
      params$od_type <- NULL
      params$od_pval <- NULL
      params$early_stopping_rounds <- NULL
      params$early_stopping_round <- NULL
      params$early_stop_round <- NULL
      params$early_stopping <- NULL
    }

    cb_train_call <- function() {
      suppressWarnings(.cb_fn("catboost.train")(dtrain, test_pool = dval_es, params = params))
    }

    model <- if (learner_verbose) {
      cb_train_call()
    } else {
      utils::capture.output({
        res <- cb_train_call()
      })
      res
    }

    attr(model, "evofe_cat_cols") <- cat_cols
    attr(model, "evofe_cat_schema") <- cs
    attr(model, "evofe_feature_names") <- tr_feat_names
    attr(model, "evofe_num_class") <- if (task == "multiclass") as.integer(num_class) else NULL

    preds <- NULL
    if (!is.null(x_val)) {
      dval <- if (!is.null(dval_es)) {
        dval_es
      } else {
        .cb_load_pool(
          data = x_val,
          cat_cols = cat_cols,
          baseline = offs$val,
          thread_count = threads
        )
      }
      pred_type <- if (task == "regression") "RawFormulaVal" else "Probability"
      preds <- suppressWarnings(.cb_fn("catboost.predict")(model, dval, prediction_type = pred_type, thread_count = threads))
      if (is.null(dval_es)) rm(dval)

      if (task == "multiclass") {
        preds <- .normalize_multiclass_probs(preds, n_rows = nrow(x_val), num_class = num_class, byrow_if_vec = TRUE)
      }
    }

    # Fetch feature importance and map column names
    compute_imp <- !isFALSE(extra_params$compute_importances)
    importances <- if (compute_imp) {
      tryCatch(
        {
          n_tr <- nrow(x_train)
          is_sub <- (n_tr > 2000L)
          pool_imp <- if (is_sub) {
            sub_idx <- with_seed(seed_val, sample.int(n_tr, 2000L))
            sub_base <- if (!is.null(offs$train)) {
              if (is.matrix(offs$train)) offs$train[sub_idx, , drop = FALSE] else offs$train[sub_idx]
            } else {
              NULL
            }
            .cb_load_pool(
              data = .slice_feature_matrix(x_train, sub_idx),
              label = y_train[sub_idx],
              weight = if (!is.null(sw)) sw[sub_idx] else NULL,
              cat_cols = cat_cols,
              baseline = sub_base,
              thread_count = threads
            )
          } else {
            dtrain
          }
          sh <- .cb_fn("catboost.get_feature_importance")(model, pool = pool_imp, type = "ShapValues", thread_count = threads)
          if (is_sub) rm(pool_imp)
          .extract_shap_importances(sh, ncol(x_train), colnames(x_train))
        },
        error = function(e) {
          tryCatch(
            {
              raw_imp <- .cb_fn("catboost.get_feature_importance")(model, pool = dtrain, type = "PredictionValuesChange", thread_count = threads)
              stats::setNames(as.numeric(raw_imp), colnames(x_train))
            },
            error = function(e2) NULL
          )
        }
      )
    } else {
      NULL
    }

    rm(dtrain)
    if (!is.null(dval_es)) rm(dval_es)
    best_it <- tryCatch(
      if (!is.null(model$tree_count) && model$tree_count > 0) as.integer(model$tree_count) else NULL,
      error = function(e) NULL
    )
    list(model = model, predictions = preds, importances = importances, best_iteration = best_it)
  },
  predict_func = function(model, x_new, task, ...) {
    if (system.file(package = "catboost") == "") {
      stop("The 'catboost' package is required to use the 'catboost' evaluator. Please install it.")
    }
    user_args <- list(...)
    th <- if (!is.null(user_args$threads)) {
      as.integer(user_args$threads)
    } else if (!is.null(user_args$thread_count)) {
      as.integer(user_args$thread_count)
    } else {
      default_threads()
    }
    cs_model <- attr(model, "evofe_cat_schema", exact = TRUE)
    fnms <- attr(model, "evofe_feature_names", exact = TRUE)
    x_new <- .sanitize_feature_matrix(x_new, threads = th, cat_schema = cs_model, feature_names = fnms)
    cat_cols <- attr(model, "evofe_cat_cols", exact = TRUE)
    nc <- attr(model, "evofe_num_class", exact = TRUE)
    if (is.null(nc) && !is.null(user_args$num_class)) nc <- user_args$num_class
    off_new <- .resolve_offset_args(user_args, n_new = nrow(x_new), task = task, num_class = nc)$new

    dval <- .cb_load_pool(
      data = x_new,
      cat_cols = cat_cols,
      baseline = off_new,
      thread_count = th
    )
    pred_type <- if (task == "regression") "RawFormulaVal" else "Probability"
    preds <- suppressWarnings(.cb_fn("catboost.predict")(model, dval, prediction_type = pred_type, thread_count = th))
    rm(dval)

    if (task == "multiclass") {
      preds <- .normalize_multiclass_probs(preds, n_rows = nrow(x_new), num_class = nc, byrow_if_vec = TRUE)
    }
    preds
  },
  traits = list(is_tree = TRUE, iteration_param = "iterations", scale_iterations_with_data = TRUE)
)
