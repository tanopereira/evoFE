#' Evaluate holdout fitness for an individual
#'
#' @param ind An \code{evo_individual} object.
#' @param data A data.frame or data.table.
#' @param split_ids Character vector of split identifiers.
#' @param shared_splits Optional pre-split data tables.
#' @param target_col Target column name.
#' @param task Task type.
#' @param evaluator Evaluator name.
#' @param threads Thread count.
#' @param state_cache State cache environment.
#' @param classes Class levels.
#' @param num_class Number of classes.
#' @param metric Metric name.
#' @param verbose Verbosity.
#' @param ... Additional arguments.
#' @return An updated \code{evo_individual} with \code{holdout_fitness} evaluated on the holdout partition.
#' @keywords internal
evaluate_holdout_fitness <- function(ind, data, split_ids, shared_splits,
                                     target_col, task, evaluator, threads,
                                     state_cache, classes, num_class, metric = "default",
                                     target_transform = getOption("evoFE.target_transform", "none"),
                                     verbose = FALSE, ...) {
  use_tt <- identical(task, "regression") && !is.null(target_transform) && !identical(target_transform, "none")
  use_smear <- metric_uses_smearing(metric, task)
  if (!is.null(shared_splits)) {
    train_fold <- shared_splits$train
    val_fold <- shared_splits$val
    holdout_fold <- shared_splits$holdout
  } else {
    train_fold <- data.table::as.data.table(data[split_ids == "train", ])
    val_fold <- data.table::as.data.table(data[split_ids == "val", ])
    holdout_fold <- if ("holdout" %in% split_ids) data.table::as.data.table(data[split_ids == "holdout", ]) else NULL
  }

  if (is.null(holdout_fold)) {
    ind$holdout_fitness <- NULL
    return(ind)
  }

  train_fold <- shallow_copy_dt(train_fold)
  val_fold <- shallow_copy_dt(val_fold)
  holdout_fold <- shallow_copy_dt(holdout_fold)

  res <- tryCatch(
    {
      apply_individual(ind, train_fold, val_fold, target_col,
                       state_cache = state_cache, validate_genes = FALSE)
    },
    error = function(e) NULL
  )

  if (is.null(res)) {
    ind$holdout_fitness <- -Inf
    return(ind)
  }

  train_fold_feat <- res$train
  val_fold_feat <- res$val

  features <- extract_individual_features(res$ind, target_col = target_col)

  x_train <- .sanitize_feature_matrix(train_fold_feat[, features, with = FALSE], threads = threads)
  ho_cat_schema <- attr(x_train, "cat_schema", exact = TRUE)
  x_val   <- .sanitize_feature_matrix(val_fold_feat[, features, with = FALSE], threads = threads,
                                      cat_schema = ho_cat_schema)
  y_train <- train_fold_feat[[target_col]]
  y_val <- val_fold_feat[[target_col]]
  if (task == "multiclass") {
    y_train <- encode_multiclass_target(y_train, classes)
    y_val <- encode_multiclass_target(y_val, classes)
  } else if (task == "classification") {
    bp <- .encode_binary_target_pair(y_train, y_val)
    y_train <- bp$train
    y_val <- bp$val
  }

  tt_state_ho <- NULL
  if (use_tt) {
    tt_fit <- .fit_target_transform(y_train, target_transform)
    y_train <- tt_fit$y_trans
    y_val <- .apply_target_transform(y_val, tt_fit$state)
    tt_state_ho <- tt_fit$state
  }

  # Crucial distinction: The holdout fold is strictly for testing generalization performance on unseen
  # data, and must NEVER be used to drive parameter tuning. Therefore, we bypass the tuner (e.g.
  # lightgbm_mbo) and train the base evaluator (e.g. lightgbm) directly using the best parameters
  # found during evolution.
  resolved_eval <- resolve_tuned_evaluator(evaluator, ind$best_params, list(...), always_unwrap = TRUE)
  final_evaluator <- resolved_eval$evaluator
  final_args <- resolved_eval$extra_args
  tr_orig_off <- attr(train_fold, ".orig_row_id", exact = TRUE)
  va_orig_off <- attr(val_fold, ".orig_row_id", exact = TRUE)
  ho_orig_off <- attr(holdout_fold, ".orig_row_id", exact = TRUE)
  tr_idx_off <- if (!is.null(tr_orig_off)) tr_orig_off else attr(train_fold, ".row_id", exact = TRUE)
  va_idx_off <- if (!is.null(va_orig_off)) va_orig_off else attr(val_fold, ".row_id", exact = TRUE)
  ho_idx_off <- if (!is.null(ho_orig_off)) ho_orig_off else attr(holdout_fold, ".row_id", exact = TRUE)
  if (is.null(tr_idx_off) && !is.null(split_ids)) tr_idx_off <- which(split_ids == "train")
  if (is.null(va_idx_off) && !is.null(split_ids)) va_idx_off <- which(split_ids == "val")
  if (is.null(ho_idx_off) && !is.null(split_ids)) ho_idx_off <- which(split_ids == "holdout")
  n_total_off <- nrow(data)
  raw_extra <- final_args
  if (!is.null(tr_idx_off)) {
    final_args <- .slice_offset_extra_args(final_args, tr_idx_off, va_idx_off, n_total_off)
  }
  final_args$compute_importances <- FALSE
  if (is.null(final_args$serializable)) {
    final_args$serializable <- FALSE
  }

  res_model <- do.call(train_model, .merge_call_args(
    list(
      x_train = x_train, y_train = y_train, x_val = x_val, y_val = y_val, task = task,
      evaluator = final_evaluator, threads = threads,
      num_class = num_class, metric = metric,
      verbose = verbose
    ),
    final_args
  ))
  if (use_tt && isTRUE(use_smear) && !is.null(tt_state_ho)) {
    tt_state_ho <- .estimate_model_train_smearing(
      tt_state_ho, final_evaluator, res_model$model, x_train,
      train_fold_feat[[target_col]], task = task, threads = threads
    )
  }

  if (!is.null(res_model$best_params)) {
    ind$best_params <- res_model$best_params
  }

  iter_val <- extract_best_iteration(res_model)
  if (!is.null(iter_val)) {
    ind$best_iteration <- iter_val
  }
  ind$train_size <- nrow(train_fold)

  res_holdout <- tryCatch(
    {
      apply_individual(res$ind, holdout_fold, NULL, NULL, state_cache = state_cache)
    },
    error = function(e) NULL
  )

  evaluator_entry <- get_evaluator(final_evaluator)
  if (!is.null(res_holdout)) {
    x_holdout <- .sanitize_feature_matrix(res_holdout$train[, features, with = FALSE],
                                          threads = threads, cat_schema = ho_cat_schema)
    ho_pred_args <- list(model = res_model$model, x_new = x_holdout, task = task, threads = threads)
    if (!is.null(ho_idx_off)) {
      ho_pair <- .extract_sliced_offset_pair(raw_extra, ho_idx_off, NULL, n_total_off)
      if (!is.null(ho_pair) && !is.null(ho_pair$train)) {
        ho_pred_args$offset <- ho_pair$train
      }
    }
    preds_holdout <- do.call(evaluator_entry$predict_func, ho_pred_args)
    if (use_tt && !is.null(tt_state_ho)) {
      preds_holdout <- .invert_target_transform(preds_holdout, tt_state_ho, use_smearing = use_smear)
    }

    if (task == "multiclass") {
      y_holdout_encoded <- encode_multiclass_target(holdout_fold[[target_col]], classes)
      preds_holdout <- format_multiclass_predictions(preds_holdout, classes)
      ind$holdout_fitness <- compute_metric(y_holdout_encoded, preds_holdout, task, metric, num_class, threads = threads)
    } else if (task == "classification") {
      y_holdout_encoded <- .encode_binary_target_pair(train_fold_feat[[target_col]], holdout_fold[[target_col]])$val
      ind$holdout_fitness <- compute_metric(y_holdout_encoded, preds_holdout, task, metric, threads = threads)
    } else {
      ind$holdout_fitness <- compute_metric(holdout_fold[[target_col]], preds_holdout, task, metric, threads = threads)
    }
  } else {
    ind$holdout_fitness <- -Inf
  }

  if (!is.null(evaluator_entry$cleanup_func) && !is.null(res_model$model)) {
    tryCatch(evaluator_entry$cleanup_func(res_model$model), error = function(e) NULL)
  }

  # Propagate updated genes & restored raw masks, stripping LOO training vectors
  ind$genes <- res$ind$genes
  ind$numeric_cols <- res$ind$numeric_cols
  ind$categorical_cols <- res$ind$categorical_cols
  ind$datetime_cols <- res$ind$datetime_cols
  strip_loo_state(ind)
}
