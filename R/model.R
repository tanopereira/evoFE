#' Train a boosted tree model
#'
#' Internal helper that encapsulates LightGBM / XGBoost parameter construction
#' and training. Returns the fitted model, optional predictions on validation
#' data, and feature importances.
#'
#' @param x_train Numeric matrix of training features.
#' @param y_train Numeric vector of training labels.
#' @param x_val Optional numeric matrix of validation features.
#' @param y_val Optional numeric vector of validation labels.
#' @param task Task type: "classification", "multiclass", or "regression".
#' @param evaluator Model type: "lightgbm" or "xgboost".
#' @param threads Number of threads.
#' @param num_class Number of classes (required for multiclass).
#' @param nrounds Number of boosting rounds.
#' @param ... Additional arguments passed to the evaluator training function.
#' @return A list with elements \code{model},
#'   \code{predictions} (NULL when \code{x_val} is NULL),
#'   and \code{importances} (named numeric vector or NULL).
#' @keywords internal
train_model <- function(x_train = NULL, y_train = NULL, x_val = NULL, y_val = NULL,
                        task = "classification", evaluator = "lightgbm",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {

  evaluator_entry <- get_evaluator(evaluator)

  dots <- .expand_evaluator_extra_args(evaluator, list(...))
  resolved <- resolve_param_aliases(dots, defaults = list(threads = threads, nrounds = nrounds))
  threads <- resolved$threads
  nrounds <- resolved$nrounds
  dots$nrounds <- NULL
  dots$threads <- NULL

  if (!is.null(x_train)) {
    x_train <- .sanitize_feature_matrix(x_train, threads = threads)
    dots$.pre_sanitized <- TRUE
  }
  x_val   <- .sanitize_feature_matrix(
    x_val,
    threads = threads,
    cat_schema = if (!is.null(x_train)) attr(x_train, "cat_schema", exact = TRUE) else NULL,
    feature_names = if (!is.null(x_train)) colnames(x_train) else NULL
  )

  do.call(evaluator_entry$train_func, .merge_call_args(
    list(
      x_train = x_train,
      y_train = y_train,
      x_val = x_val,
      y_val = y_val,
      task = task,
      threads = threads,
      num_class = num_class,
      nrounds = nrounds
    ),
    dots
  ))
}

#' Fit a K-fold bagged ensemble of fold-specific feature pipelines and models
#'
#' Each fold fits its own supervised feature states strictly on its training split
#' and trains its model with exact early-stopping on its validation split.
#'
#' @keywords internal
#' @noRd
.fit_fold_models_bag <- function(ind, data_dt, fold_ids, target_col, task,
                                 classes = NULL, num_class = NULL, metric = "default",
                                 evaluator = "lightgbm", best_params = NULL,
                                 extra_args = list(), threads = default_threads(),
                                 seed = NULL, state_cache = NULL, shared_full = NULL,
                                 shared_folds = NULL,
                                 target_transform = getOption("evoFE.target_transform", "none"),
                                 verbose = FALSE) {
  if (is.null(fold_ids) || length(fold_ids) != nrow(data_dt)) return(NULL)
  u_folds <- sort(unique(fold_ids[!is.na(fold_ids)]))
  if (length(u_folds) < 2L) return(NULL)

  use_tt <- identical(task, "regression") && !is.null(target_transform) && !identical(target_transform, "none")
  use_smear <- metric_uses_smearing(metric, task)

  resolved <- resolve_tuned_evaluator(evaluator, best_params, extra_args, always_unwrap = TRUE)
  final_eval <- resolved$evaluator
  model_args <- resolved$extra_args
  clean_ind <- strip_individual_state(ind)
  if (is.null(state_cache)) state_cache <- new.env(hash = TRUE, parent = emptyenv())
  if (is.null(shared_full)) shared_full <- shallow_copy_dt(data.table::as.data.table(data_dt))

  fold_models <- vector("list", length(u_folds))
  for (idx in seq_along(u_folds)) {
    f <- u_folds[idx]
    tr_idx <- which(fold_ids != f)
    va_idx <- which(fold_ids == f)
    if (length(tr_idx) == 0L || length(va_idx) == 0L) next

    if (!is.null(shared_folds) && f <= length(shared_folds) && !is.null(shared_folds[[f]])) {
      tr_dt <- shallow_copy_dt(shared_folds[[f]]$train)
      va_dt <- shallow_copy_dt(shared_folds[[f]]$val)
    } else {
      tr_dt <- shallow_copy_dt(data.table::as.data.table(data_dt[tr_idx, ]))
      va_dt <- shallow_copy_dt(data.table::as.data.table(data_dt[va_idx, ]))
      data.table::setattr(tr_dt, ".row_id", tr_idx)
      .attach_oof_folds(tr_dt, fold_ids[tr_idx])
      data.table::setattr(va_dt, ".row_id", va_idx)
    }

    res_f <- apply_individual(
      clean_ind, tr_dt, va_dt, target_col = target_col,
      state_cache = state_cache, allow_prune = TRUE,
      full_data = shared_full, validate_genes = FALSE
    )
    if (!is.null(res_f$full)) shared_full <- res_f$full
    ind_f <- strip_loo_state(res_f$ind)
    features <- extract_individual_features(ind_f, target_col = target_col)

    x_tr <- .sanitize_feature_matrix(.shallow_select_dt(res_f$train, features), threads = threads)
    fold_cat_schema <- attr(x_tr, "cat_schema", exact = TRUE)
    x_va <- .sanitize_feature_matrix(.shallow_select_dt(res_f$val, features), threads = threads,
                                     cat_schema = fold_cat_schema)
    y_tr <- res_f$train[[target_col]]
    y_va <- res_f$val[[target_col]]
    if (task == "multiclass") {
      y_tr <- encode_multiclass_target(y_tr, classes)
      y_va <- encode_multiclass_target(y_va, classes)
    } else if (task == "classification") {
      bp <- .encode_binary_target_pair(y_tr, y_va)
      y_tr <- bp$train
      y_va <- bp$val
    }

    tt_state_f <- NULL
    if (use_tt) {
      tt_fit <- .fit_target_transform(y_tr, target_transform)
      y_tr <- tt_fit$y_trans
      y_va <- .apply_target_transform(y_va, tt_fit$state)
      tt_state_f <- tt_fit$state
    }

    fold_seed <- if (!is.null(seed) && is.finite(seed)) as.integer(seed) + as.integer(idx) else NULL
    fold_model_args <- .slice_weights_and_offsets_extra_args(model_args, tr_idx, va_idx, nrow(data_dt))
    fold_model_args$compute_importances <- FALSE
    res_m <- do.call(train_model, .merge_call_args(
      list(
        x_train = x_tr, y_train = y_tr,
        x_val = x_va, y_val = y_va,
        task = task, evaluator = final_eval,
        threads = threads, num_class = num_class,
        metric = metric, verbose = FALSE,
        best_params = best_params, seed = fold_seed
      ),
      fold_model_args
    ))
    if (use_tt && isTRUE(use_smear) && !is.null(tt_state_f)) {
      tt_state_f <- .estimate_model_train_smearing(
        tt_state_f, final_eval, res_m$model, x_tr,
        res_f$train[[target_col]], task = task, threads = threads,
        seed = if (!is.null(fold_seed)) fold_seed else 42L
      )
    }
    fold_models[[idx]] <- list(
      ind = ind_f,
      model = res_m$model,
      evaluator = final_eval,
      best_iteration = extract_best_iteration(res_m),
      cat_schema = fold_cat_schema,
      target_transform_state = tt_state_f,
      use_smearing = use_smear
    )
  }

  fold_models[!vapply(fold_models, is.null, logical(1))]
}

#' Predict with a K-fold bagged list of fold models
#' @keywords internal
#' @noRd
.predict_fold_models_bag <- function(fold_models, dt_input, target_col = NULL,
                                     task = "classification", classes = NULL,
                                     threads = default_threads(), user_args = list(),
                                     state_cache = NULL, preds_cache_map = NULL) {
  if (is.null(fold_models) || length(fold_models) == 0L) return(NULL)
  dt_base <- shallow_copy_dt(data.table::as.data.table(dt_input))
  avg_preds <- NULL
  n_valid <- 0L
  x_san_cache <- new.env(hash = TRUE, parent = emptyenv())
  if (is.null(preds_cache_map)) {
    preds_cache_map <- new.env(hash = TRUE, parent = emptyenv())
  }

  for (fm in fold_models) {
    if (is.null(fm) || is.null(fm$model) || is.null(fm$ind)) next
    eval_entry <- get_evaluator(fm$evaluator)
    fm_cat_schema <- if (!is.null(fm$cat_schema)) fm$cat_schema else if (is.list(fm$model)) fm$model$cat_schema else NULL
    no_genes <- length(fm$ind$genes) == 0L
    if (no_genes) {
      feats <- extract_individual_features(fm$ind, target_col = target_col, unique = TRUE)
      cs_hash <- if (is.null(fm_cat_schema)) "0" else digest::digest(fm_cat_schema, algo = "xxhash64")
      x_key <- digest::digest(list(feats, cs_hash), algo = "xxhash64")
      if (exists(x_key, envir = x_san_cache, inherits = FALSE)) {
        x_new <- get(x_key, envir = x_san_cache, inherits = FALSE)
      } else {
        dt_f <- if (all(feats %in% names(dt_base))) {
          dt_base
        } else {
          .fill_missing_features(shallow_copy_dt(dt_base), feats, fm_cat_schema)
        }
        x_new <- .sanitize_feature_matrix(
          .shallow_select_dt(dt_f, feats),
          threads = threads,
          cat_schema = fm_cat_schema
        )
        assign(x_key, x_new, envir = x_san_cache)
      }
    } else {
      dt_f <- shallow_copy_dt(dt_base)
      res_f <- apply_individual(
        fm$ind, dt_f, val_data = NULL, target_col = NULL,
        allow_prune = TRUE, state_cache = NULL, full_data = NULL,
        preds_cache_map = preds_cache_map
      )
      feats <- extract_individual_features(res_f$ind, target_col = target_col, unique = TRUE)
      res_f$train <- .fill_missing_features(res_f$train, feats, fm_cat_schema)
      x_new <- .sanitize_feature_matrix(
        .shallow_select_dt(res_f$train, feats),
        threads = threads,
        cat_schema = fm_cat_schema
      )
    }
    preds_f <- do.call(eval_entry$predict_func, c(
      list(model = fm$model, x_new = x_new, task = task, threads = threads),
      user_args
    ))
    if (!is.null(fm$target_transform_state)) {
      preds_f <- .invert_target_transform(
        preds_f,
        fm$target_transform_state,
        use_smearing = !identical(fm$use_smearing, FALSE)
      )
    }
    if (!is.null(classes)) {
      preds_f <- format_multiclass_predictions(preds_f, classes)
    }
    if (is.null(avg_preds)) {
      avg_preds <- preds_f
    } else {
      avg_preds <- avg_preds + preds_f
    }
    n_valid <- n_valid + 1L
  }

  if (n_valid > 0L) avg_preds / n_valid else NULL
}

#' Fit a Final Full-Data Model for an Evolved Individual
#'
#' Encapsulates feature sanitization, target encoding, iteration scaling,
#' tuned-evaluator resolution, target transforms (with OOF/in-sample log1p
#' smearing estimation), and model training for final refits in
#' \code{evolve_features()} and \code{ensemble_islands()}.
#'
#' @keywords internal
#' @noRd
.fit_final_individual_model <- function(ind, train_dt, target_col, task,
                                        classes = NULL, num_class = NULL,
                                        metric = "default", evaluator = "lightgbm",
                                        best_params = NULL, extra_args = list(),
                                        threads = default_threads(), seed = NULL,
                                        target_transform = "none",
                                        training_size = NULL,
                                        oof_y = NULL, oof_preds_trans = NULL,
                                        verbose = FALSE, log_iterations = FALSE) {
  features <- extract_individual_features(ind, target_col = target_col)
  x_full <- .sanitize_feature_matrix(.shallow_select_dt(train_dt, features), threads = threads)
  cat_schema <- attr(x_full, "cat_schema", exact = TRUE)

  y_full <- train_dt[[target_col]]
  if (task == "multiclass") {
    y_full <- encode_multiclass_target(y_full, classes)
  } else if (task == "classification") {
    y_full <- encode_binary_target(y_full)
  }

  final_args <- extra_args
  target_iters <- NULL
  if (!is.null(ind$best_iteration) && is.numeric(ind$best_iteration) &&
      is.finite(ind$best_iteration) && ind$best_iteration > 0) {
    total_data_size <- nrow(x_full)
    tr_size <- if (!is.null(training_size) && is.numeric(training_size) && training_size > 0) {
      as.numeric(training_size)
    } else {
      total_data_size
    }
    scales_it <- .evaluator_scales_iterations(evaluator)
    target_iters <- if (scales_it) {
      scale_evaluator_iterations(evaluator, ind$best_iteration, tr_size, total_data_size)
    } else {
      as.integer(ind$best_iteration)
    }
    if (isTRUE(log_iterations) && isTRUE(as.logical(verbose))) {
      scale_factor <- if (tr_size > 0 && total_data_size > tr_size) total_data_size / tr_size else 1.0
      if (scales_it && scale_factor > 1.0 && target_iters != as.integer(ind$best_iteration)) {
        message(sprintf("  Using best validation iterations scaled by data size (%.2fx: %d -> %d) for final model",
                        scale_factor, ind$best_iteration, target_iters))
      } else {
        iter_label <- if (unwrap_evaluator(evaluator) %in% c("realmlp", "tabm")) "epochs" else "iterations/rounds"
        message(sprintf("  Using best validation %s for final model: %d", iter_label, target_iters))
      }
    }
    final_args <- apply_iteration_target(final_args, target_iters, evaluator)
  } else if (unwrap_evaluator(evaluator) %in% c("realmlp", "tabm")) {
    final_args <- apply_iteration_target(final_args, NULL, evaluator)
  }

  resolved_final <- resolve_tuned_evaluator(evaluator, best_params, final_args, always_unwrap = TRUE)
  final_evaluator <- resolved_final$evaluator
  final_args <- resolved_final$extra_args

  use_tt <- identical(task, "regression") && !is.null(target_transform) && !identical(target_transform, "none")
  use_smear <- metric_uses_smearing(metric, task)
  y_full_raw <- y_full
  tt_state <- NULL
  if (use_tt) {
    tt_fit <- .fit_target_transform(y_full, target_transform)
    y_full <- tt_fit$y_trans
    tt_state <- tt_fit$state
  }

  final_args$compute_importances <- FALSE
  train_call <- list(
    x_train = x_full, y_train = y_full,
    task = task, evaluator = final_evaluator,
    threads = threads, num_class = num_class, metric = metric,
    verbose = verbose, best_params = best_params
  )
  if (!is.null(seed)) train_call$seed <- seed

  res_model <- do.call(train_model, .merge_call_args(train_call, final_args))
  if (use_tt && isTRUE(use_smear) && !is.null(tt_state) && identical(tt_state$method, "log1p")) {
    has_oof_pairs <- !is.null(oof_preds_trans) && !is.null(oof_y) &&
      length(oof_preds_trans) == length(oof_y) &&
      sum(is.finite(oof_preds_trans) & is.finite(oof_y)) >= 5L
    if (has_oof_pairs) {
      tt_state <- .update_target_transform_smearing(tt_state, oof_y, oof_preds_trans)
    } else {
      tt_state <- .estimate_model_train_smearing(
        tt_state, final_evaluator, res_model$model, x_full,
        y_full_raw, task = task, threads = threads,
        seed = if (!is.null(seed) && is.finite(seed)) as.integer(seed) else 42L
      )
    }
  }

  list(
    model = res_model$model,
    cat_schema = cat_schema,
    target_transform_state = tt_state,
    use_smearing = use_smear,
    target_iters = target_iters
  )
}
