# Internal helper to read the 1-based best iteration from a trained xgboost model,
# supporting both legacy xgboost < 2.0 (model$best_iteration, 1-based) and
# xgboost >= 2.0/3.0 (attr(model, "early_stop")$best_iteration, 1-based, while
# C++ xgb.attr(model, "best_iteration") is 0-based).
.xgb_best_iter <- function(model) {
  es <- attr(model, "early_stop", exact = TRUE)
  if (is.null(es) && is.list(model)) es <- model$early_stop
  if (!is.null(es) && !is.null(es$best_iteration)) {
    bi <- suppressWarnings(as.integer(es$best_iteration))
    if (length(bi) == 1L && !is.na(bi) && bi >= 1L) return(bi)
    return(NULL)
  }
  if (is.list(model) && !is.null(model$best_iteration)) {
    bi <- suppressWarnings(as.integer(model$best_iteration))
    if (length(bi) == 1L && !is.na(bi) && bi >= 1L) return(bi)
  }
  val <- tryCatch(xgboost::xgb.attr(model, "best_iteration"), error = function(e) NULL)
  if (!is.null(val)) {
    bi0 <- suppressWarnings(as.integer(as.numeric(val)))
    if (length(bi0) == 1L && !is.na(bi0) && bi0 >= 0L) return(bi0 + 1L)
  }
  NULL
}

# Build version-appropriate iterationrange for 1-based best_iter
.xgb_iter_range <- function(best_iter) {
  if (is.null(best_iter) || !is.finite(best_iter) || best_iter < 1L) return(NULL)
  bi <- as.integer(best_iter)
  if (utils::packageVersion("xgboost") >= "2.0.0") {
    c(1L, bi)
  } else {
    c(1L, bi + 1L)
  }
}

.xgb_make_dmatrix <- function(data, label = NULL, weight = NULL, cat_cols = integer(0L),
                             feature_types = NULL, base_margin = NULL, nthread = 1L,
                             one_based = FALSE) {
  if (!is.null(cat_cols) && length(cat_cols) > 0L) {
    already_sanitized <- isTRUE(attr(data, "sanitized", exact = TRUE)) &&
      !is.null(attr(data, "cat_schema", exact = TRUE))
    if (isTRUE(one_based) || !already_sanitized) {
      for (j in cat_cols) {
        if (j >= 1L && j <= ncol(data)) {
          col_v <- data[, j]
          if (isTRUE(one_based)) {
            col_v <- col_v - 1.0
          }
          neg <- !is.na(col_v) & col_v < 0
          if (any(neg)) col_v[neg] <- NA_real_
          if (isTRUE(one_based) || any(neg)) {
            data[, j] <- col_v
          }
        }
      }
    }
  }
  args <- list(data = data, missing = NA, nthread = as.integer(nthread))
  if (!is.null(label)) args$label <- label
  if (!is.null(weight)) args$weight <- as.numeric(weight)
  if (!is.null(feature_types)) args$feature_types <- feature_types
  if (!is.null(base_margin)) {
    # XGBoost C++ expects multiclass base_margin in row-major [row1_c0..cK, row2_c0..cK] layout
    args$base_margin <- if (is.matrix(base_margin) && ncol(base_margin) > 1L) {
      as.numeric(t(base_margin))
    } else {
      as.numeric(base_margin)
    }
  }
  do.call(xgboost::xgb.DMatrix, args)
}

# 2. XGBoost Evaluator
register_evaluator(
  "xgboost",
  train_func = function(x_train, y_train, x_val = NULL, task = "classification",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    if (!requireNamespace("xgboost", quietly = TRUE)) {
      stop("The 'xgboost' package is required to use the 'xgboost' evaluator. Please install it.")
    }
    extra_params <- list(...)
    if (!is.null(extra_params$threads)) threads <- as.integer(extra_params$threads)
    if (!is.null(extra_params$nthreads)) threads <- as.integer(extra_params$nthreads)
    if (!is.null(extra_params$nthread)) threads <- as.integer(extra_params$nthread)
    if (!is.null(extra_params$num_threads)) threads <- as.integer(extra_params$num_threads)
    if (!is.null(extra_params$n_jobs)) threads <- as.integer(extra_params$n_jobs)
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
    cat_one_based <- !is.null(cs) && length(cat_cols) > 0L
    ft <- if (length(cat_cols) > 0L) {
      f_vec <- rep("q", ncol(x_train))
      f_vec[cat_cols] <- "c"
      f_vec
    } else {
      NULL
    }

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

    dtrain <- .xgb_make_dmatrix(
      data = x_train,
      label = y_train,
      weight = sw,
      cat_cols = cat_cols,
      feature_types = ft,
      base_margin = offs$train,
      nthread = threads,
      one_based = cat_one_based
    )
    metric_arg <- extra_params$metric
    early_stopping_rounds <- extra_params$early_stopping_rounds

    cm_arg <- if (!is.null(metric_arg) && is.character(metric_arg) && length(metric_arg) == 1L) {
      canonical_metric_name(metric_arg, task)
    } else {
      NULL
    }
    is_mae_metric <- !is.null(cm_arg) && cm_arg %in% c("mae", "cal_mae")
    reg_obj <- if (is_mae_metric) "reg:absoluteerror" else "reg:squarederror"
    reg_eval_metric <- if (is_mae_metric) "mae" else if (identical(cm_arg, "mape")) "mape" else "rmse"
    cls_eval_metric <- if (identical(cm_arg, "auc")) {
      "auc"
    } else if (identical(cm_arg, "aucpr")) {
      "aucpr"
    } else if (identical(cm_arg, "accuracy")) {
      "error"
    } else {
      "logloss"
    }
    mc_eval_metric <- if (identical(cm_arg, "accuracy")) "merror" else "mlogloss"

    learner_verbose <- is_learner_verbose(extra_params$verbose)
    compute_imp <- !isFALSE(extra_params$compute_importances)
    seed_val <- if (!is.null(extra_params$seed) && is.numeric(extra_params$seed) && is.finite(extra_params$seed)) {
      as.integer(extra_params$seed)
    } else {
      42L
    }

    params <- list(
      objective = switch(task,
        classification = "binary:logistic",
        multiclass     = "multi:softprob",
        reg_obj
      ),
      eval_metric = switch(task,
        classification = cls_eval_metric,
        multiclass     = mc_eval_metric,
        reg_eval_metric
      ),
      nthread = threads,
      max_depth = 6,
      eta = 0.1,
      min_child_weight = 1,
      seed = seed_val,
      verbosity = if (learner_verbose) 1L else 0L
    )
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
      params$eval_metric <- NULL
    }

    control_params <- .evaluator_control_params
    extra_params <- extra_params[!names(extra_params) %in% control_params]
    xgb_alias_map <- c(
      learning_rate = "eta",
      reg_lambda = "lambda",
      reg_alpha = "alpha",
      min_split_loss = "gamma"
    )
    explicit_params <- character(0)
    for (name in names(extra_params)) {
      val <- extra_params[[name]]
      if (is.null(val)) next
      canon <- if (name %in% names(xgb_alias_map)) unname(xgb_alias_map[[name]]) else name
      params[[canon]] <- val
      explicit_params <- c(explicit_params, canon)
    }

    if (is.null(params$tree_method) || identical(params$tree_method, "auto") ||
        (length(cat_cols) > 0L && identical(params$tree_method, "exact"))) {
      params$tree_method <- "hist"
    }
    if (length(cat_cols) > 0L) {
      if (!("max_cat_threshold" %in% explicit_params)) {
        params$max_cat_threshold <- 32L
      }
      if (!("min_child_weight" %in% explicit_params)) {
        n_tr <- nrow(x_train)
        params$min_child_weight <- if (identical(task, "regression")) {
          min(10, max(1, floor(n_tr * 0.02)))
        } else {
          min(3, max(1, floor(n_tr * 0.005)))
        }
      }
      if (!("lambda" %in% explicit_params)) {
        params$lambda <- 5.0
      }
    }

    if (identical(params$booster, "gblinear")) {
      params$nthread <- 1L
    }

    dval_metric <- NULL
    # Early stopping or verbose logging requires a validation set in `evals`
    needs_val <- (!is.null(early_stopping_rounds) && early_stopping_rounds > 0) || learner_verbose
    if (needs_val && !is.null(x_val) && !is.null(y_val)) {
      dval_metric <- .xgb_make_dmatrix(
        data = x_val,
        label = y_val,
        cat_cols = cat_cols,
        feature_types = ft,
        base_margin = offs$val,
        nthread = threads,
        one_based = cat_one_based
      )
      evals <- list(val = dval_metric)
    } else {
      evals <- list()
      early_stopping_rounds <- NULL
    }

    cal_eval_score <- if (use_custom_eval && length(evals) > 0) {
      make_calibration_eval_fn(y_val, custom_eval_type, task = task, num_class = num_class, is_logits = TRUE, threads = threads)
    } else {
      NULL
    }

    xgb_feval <- if (!is.null(cal_eval_score)) {
      function(preds, dtrain) {
        score <- cal_eval_score(preds, if (is.null(y_val)) xgboost::getinfo(dtrain, "label") else NULL)
        list(metric = custom_eval_type, value = score)
      }
    } else {
      NULL
    }

    use_feval <- !is.null(xgb_feval)
    xgb_train_call <- function() {
      suppressWarnings(xgboost::xgb.train(
        params = params,
        data = dtrain,
        nrounds = nrounds,
        evals = evals,
        custom_metric = if (use_feval) xgb_feval else NULL,
        early_stopping_rounds = early_stopping_rounds,
        maximize = if (use_feval) FALSE else NULL,
        verbose = if (learner_verbose) 1L else 0L
      ))
    }

    model <- if (learner_verbose) {
      xgb_train_call()
    } else {
      utils::capture.output({
        res <- xgb_train_call()
      })
      res
    }

    attr(model, "call") <- NULL
    attr(model, "evoFE_threads") <- as.integer(params$nthread)
    attr(model, "evofe_feature_types") <- ft
    attr(model, "evofe_cat_cols") <- cat_cols
    attr(model, "evofe_cat_schema") <- cs
    attr(model, "evofe_feature_names") <- tr_feat_names
    attr(model, "evofe_cat_one_based") <- cat_one_based
    attr(model, "evofe_num_class") <- if (task == "multiclass") as.integer(num_class) else NULL
    best_iter <- .xgb_best_iter(model)
    best_it_range <- .xgb_iter_range(best_iter)

    preds <- if (!is.null(x_val)) {
      dval <- if (!is.null(dval_metric)) {
        dval_metric
      } else {
        .xgb_make_dmatrix(
          data = x_val,
          cat_cols = cat_cols,
          feature_types = ft,
          base_margin = offs$val,
          nthread = threads,
          one_based = cat_one_based
        )
      }
      p <- if (!is.null(best_it_range)) {
        stats::predict(model, dval, iterationrange = best_it_range)
      } else {
        stats::predict(model, dval)
      }
      if (identical(task, "multiclass")) {
        p <- .normalize_multiclass_probs(p, n_rows = nrow(x_val), num_class = num_class, byrow_if_vec = TRUE)
      }
      if (is.null(dval_metric)) rm(dval)
      p
    } else {
      NULL
    }

    importances <- if (compute_imp) {
      tryCatch(
        {
          n_tr <- nrow(x_train)
          if (n_tr > 2000L) {
            sub_idx <- with_seed(seed_val, sample.int(n_tr, 2000L))
            dsub <- tryCatch(
              xgboost::slice(dtrain, sub_idx),
              error = function(e) {
                sub_margin <- if (!is.null(offs$train)) {
                  if (is.matrix(offs$train)) offs$train[sub_idx, , drop = FALSE] else offs$train[sub_idx]
                } else {
                  NULL
                }
                .xgb_make_dmatrix(
                  data = .slice_feature_matrix(x_train, sub_idx),
                  cat_cols = cat_cols,
                  feature_types = ft,
                  base_margin = sub_margin,
                  nthread = threads,
                  one_based = cat_one_based
                )
              }
            )
            sh <- stats::predict(model, dsub, predcontrib = TRUE, iterationrange = best_it_range)
            rm(dsub)
          } else {
            sh <- stats::predict(model, dtrain, predcontrib = TRUE, iterationrange = best_it_range)
          }
          .extract_shap_importances(sh, ncol(x_train), colnames(x_train))
        },
        error = function(e) {
          tryCatch({
            df_imp <- xgboost::xgb.importance(model = model)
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

    rm(dtrain)
    if (!is.null(dval_metric)) rm(dval_metric)
    list(model = model, predictions = preds, importances = importances, best_iteration = best_iter)
  },
  predict_func = function(model, x_new, task, ...) {
    if (!requireNamespace("xgboost", quietly = TRUE)) {
      stop("The 'xgboost' package is required to use the 'xgboost' evaluator. Please install it.")
    }
    extra_args <- list(...)
    th <- resolve_param_aliases(extra_args)$threads
    model_th <- attr(model, "evoFE_threads", exact = TRUE)
    if (is.null(th)) {
      th <- if (!is.null(model_th)) as.integer(model_th) else default_threads()
    }
    if (!identical(model_th, th)) {
      tryCatch({
        xgboost::xgb.model.parameters(model) <- list(nthread = th)
      }, error = function(e) NULL)
    }
    cs_model <- attr(model, "evofe_cat_schema", exact = TRUE)
    fnms <- attr(model, "evofe_feature_names", exact = TRUE)
    x_new <- .sanitize_feature_matrix(x_new, threads = th, cat_schema = cs_model, feature_names = fnms)
    ft <- attr(model, "evofe_feature_types", exact = TRUE)
    cat_cols <- attr(model, "evofe_cat_cols", exact = TRUE)
    cat_one_based <- isTRUE(attr(model, "evofe_cat_one_based", exact = TRUE))
    nc <- attr(model, "evofe_num_class", exact = TRUE)
    off_new <- .resolve_offset_args(extra_args, n_new = nrow(x_new), task = task, num_class = nc)$new

    best_iter <- .xgb_best_iter(model)
    iter_range <- if (!is.null(extra_args$iterationrange)) {
      extra_args$iterationrange
    } else {
      .xgb_iter_range(best_iter)
    }
    dmatrix <- .xgb_make_dmatrix(
      data = x_new,
      cat_cols = cat_cols,
      feature_types = ft,
      base_margin = off_new,
      nthread = th,
      one_based = cat_one_based
    )
    preds <- if (!is.null(iter_range)) {
      stats::predict(model, dmatrix, iterationrange = iter_range)
    } else {
      stats::predict(model, dmatrix)
    }
    if (identical(task, "multiclass")) {
      preds <- .normalize_multiclass_probs(preds, n_rows = nrow(x_new), num_class = nc, byrow_if_vec = TRUE)
    }
    rm(dmatrix)
    preds
  },
  traits = list(is_tree = TRUE, iteration_param = "nrounds", scale_iterations_with_data = TRUE)
)
