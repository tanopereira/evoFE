#' Evaluate the fitness of an individual
#'
#' Trains a model using the features specified by the individual's recipe and evaluates
#' performance using cross-validation or train/val split.
#'
#' @param ind An evo_individual object.
#' @param data A data.frame or data.table containing the dataset.
#' @param target_col Name of the target column.
#' @param task "classification" or "regression".
#' @param cv_folds Number of cross-validation folds.
#' @param evaluation_strategy Character string, either "cv" (cross-validation) or "split" (train/validation split).
#' @param split_ids Optional vector of pre-defined split assignments (e.g. \code{c("train", "train", "val", "holdout", "train")}). Must have the same length as the number of rows in \code{data} and contain only "train", "val", or "holdout" labels.
#' @param shared_splits Optional list of shared data.table splits for in-place caching.
#' @param evaluator Character string specifying the model backend: "lightgbm", "xgboost", "catboost", "rf", or "lm".
#' @param fold_ids Optional integer vector of pre-assigned fold indices.
#' @param shared_folds Optional list of shared data.table fold splits for in-place caching.
#' @param shared_full Optional shared full data.table.
#' @param state_cache Optional environment used to cache transformer training states across evaluations.
#' @param threads Number of threads for model training.
#' @param metric Character string or evaluation metric.
#' @param verbose Logical.
#' @param allow_prune Logical.
#' @param complexity_penalty Numeric or \code{"none"}. Dimensionless penalty multiplier (default 0; \code{0} or \code{"none"} disables penalty).
#' @param complexity_mode Character. Complexity penalty strategy: "bic_dynamic" (default),
#'   "bic", "pac_bayes_dynamic", "pac_bayes", or "none".
#' @param complexity_floor Numeric in \code{[0, 1]}. Minimum safety floor factor for dynamic penalty (default \code{0.20}).
#' @param complexity_target Character. "all_features" (default, penalizes total active features) or "genes" (penalizes only derived genes).
#' @param running_best_fitness Optional numeric. Current running best fitness for dynamic BIC.
#' @param baseline_fitness Optional numeric. Generation 0 baseline fitness for dynamic BIC.
#' @param n_samples Optional integer. Dataset sample size N for BIC calculations. Defaults to nrow(data).
#' @param cv_strategy Fold construction strategy for CV: \code{"random"} (default), \code{"time"}, or \code{"group"}.
#' @param time_col Column name used when \code{cv_strategy = "time"}.
#' @param group_col Column name used when \code{cv_strategy = "group"}.
#' @param target_transform Optional regression target transformation (\code{"none"}, \code{"log1p"}, \code{"yeo_johnson"}, \code{"rank_gauss"}).
#' @param sd_penalty Non-negative numeric multiplier or \code{"none"} (default \code{0}) penalizing cross-validation fold standard error (\code{sd(fold_scores) / sqrt(K)}).
#' @param global_unsupervised Logical. If TRUE (default), unsupervised stateful transformers (e.g. UMAP, PCA, Lumbermark, Genie) are fit globally on the full input feature matrix X to ensure invariant cluster IDs and manifold coordinates across CV folds with zero target leakage, while supervised transformers remain strictly per-fold. Set to FALSE for strict per-fold unsupervised fitting.
#' @param fitness_cache Optional environment mapping schema keys to cached evaluated individuals and pruned gene states across generations.
#' @param retain_fold_models Logical. If TRUE, attaches trained per-fold models to \code{ind$fold_models} in CV mode instead of cleaning them up.
#' @param ... Additional arguments passed to the underlying evaluator training functions.
#' @return The input \code{evo_individual} with its \code{fitness} field set to
#'   the computed score (higher is better), \code{importances} set to a named
#'   numeric vector of feature importances, \code{holdout_fitness} set to
#'   \code{NULL}, and \code{genes} updated with fitted transformer states.
#' @export
evaluate_fitness <- function(ind, data, target_col, task = "classification",
                             cv_folds = 3, evaluation_strategy = "cv",
                             split_ids = NULL, shared_splits = NULL,
                             evaluator = "lightgbm", fold_ids = NULL,
                             shared_folds = NULL, shared_full = NULL,
                             state_cache = NULL, threads = default_threads(),
                             metric = "default", verbose = FALSE, allow_prune = TRUE,
                             complexity_penalty = 0, complexity_mode = "bic_dynamic",
                             complexity_floor = 0.20, complexity_target = "all_features",
                             running_best_fitness = NULL, baseline_fitness = NULL,
                             n_samples = NULL, cv_strategy = "random",
                             time_col = NULL, group_col = NULL,
                             target_transform = getOption("evoFE.target_transform", "none"),
                             sd_penalty = getOption("evoFE.sd_penalty", 0),
                             global_unsupervised = getOption("evoFE.global_unsupervised", TRUE),
                             fitness_cache = NULL, retain_fold_models = FALSE, ...) {
  if (!is.na(ind$fitness)) {
    return(ind)
  }

  if (is.null(complexity_penalty) || identical(complexity_penalty, "none")) {
    complexity_penalty <- 0
    complexity_mode <- "none"
  }
  if (is.null(complexity_mode)) {
    complexity_mode <- "none"
  }
  if (is.null(sd_penalty) || identical(sd_penalty, "none")) {
    sd_penalty <- 0
  }

  extra_args <- list(...)
  use_tt <- identical(task, "regression") && !is.null(target_transform) && !identical(target_transform, "none")
  tt_cache_tag <- if (use_tt) target_transform else "none"
  use_smear <- metric_uses_smearing(metric, task)

  num_class <- NULL
  classes <- NULL
  if (task == "multiclass") {
    cached_cls <- if (!is.null(shared_full)) attr(shared_full, ".target_classes", exact = TRUE) else NULL
    if (!is.null(cached_cls)) {
      classes <- cached_cls
    } else {
      y_src <- if (!is.null(data)) data[[target_col]] else if (!is.null(shared_full)) shared_full[[target_col]] else shared_splits$train[[target_col]]
      classes <- if (is.factor(y_src)) levels(y_src) else levels(as.factor(y_src))
      if (!is.null(shared_full) && data.table::is.data.table(shared_full)) {
        data.table::setattr(shared_full, ".target_classes", classes)
      }
    }
    num_class <- length(classes)
  }

  if (evaluation_strategy %in% c("split", "metacv", "meta_cv")) {
    # Train / Validation split strategy (strictly excluding holdout rows from global unsupervised fits)
    has_split_ho <- !is.null(split_ids) && ("holdout" %in% split_ids)
    if (!is.null(shared_splits)) {
      train_fold <- shared_splits$train
      val_fold <- shared_splits$val
    } else {
      tr_idx <- which(split_ids == "train")
      va_idx <- which(split_ids == "val")
      train_fold <- data.table::as.data.table(data[tr_idx, ])
      val_fold <- data.table::as.data.table(data[va_idx, ])
      if (has_split_ho && is.null(shared_full)) {
        non_ho_idx <- which(split_ids != "holdout")
        data.table::setattr(train_fold, ".row_id", match(tr_idx, non_ho_idx))
        data.table::setattr(train_fold, ".orig_row_id", tr_idx)
        data.table::setattr(val_fold, ".row_id", match(va_idx, non_ho_idx))
        data.table::setattr(val_fold, ".orig_row_id", va_idx)
      } else {
        data.table::setattr(train_fold, ".row_id", tr_idx)
        data.table::setattr(val_fold, ".row_id", va_idx)
      }
    }

    # Shallow-copy train/val/full splits so appending gene columns via := never mutates caller tables
    train_fold <- shallow_copy_dt(train_fold)
    val_fold <- shallow_copy_dt(val_fold)
    full_split_data <- if (!is.null(shared_full)) {
      shared_full
    } else if (has_split_ho) {
      shallow_copy_dt(data.table::as.data.table(data[which(split_ids != "holdout"), ]))
    } else if (!is.null(data)) {
      shallow_copy_dt(data.table::as.data.table(data))
    } else {
      NULL
    }

    # Apply genes
    res <- tryCatch(
      {
        apply_individual(ind, train_fold, val_fold, target_col, state_cache = state_cache,
                         allow_prune = allow_prune, full_data = full_split_data,
                         global_unsupervised = global_unsupervised)
      },
      error = function(e) {
        NULL
      }
    )

    if (is.null(res)) {
      # Lethal mutation: invalid gene dependency graph
      ind <- .clear_eval_artifacts(ind)
      ind$raw_fitness <- -Inf
      ind$penalty <- 0.0
      ind$fitness <- -Inf
      ind$holdout_fitness <- NULL
      return(ind)
    }

    if (!is.null(fitness_cache) && is.environment(fitness_cache) &&
        length(res$ind$genes) < length(ind$genes)) {
      post_cache_key <- .make_fitness_cache_key(
        res$ind, evaluator = evaluator, metric = metric, target_transform = tt_cache_tag
      )
      if (exists(post_cache_key, envir = fitness_cache, inherits = FALSE)) {
        cached_ind <- get(post_cache_key, envir = fitness_cache)
        attr(cached_ind, "collapsed_to_cached") <- TRUE
        return(cached_ind)
      }
    }

    train_fold_feat <- res$train
    val_fold_feat <- res$val

    features <- extract_individual_features(res$ind, target_col = target_col)
    dt_sub_tr <- train_fold_feat[, features, with = FALSE]
    dt_sub_va <- val_fold_feat[, features, with = FALSE]
    x_train <- .sanitize_feature_matrix(dt_sub_tr, threads = threads)
    split_cat_schema <- attr(x_train, "cat_schema", exact = TRUE)
    x_val <- .sanitize_feature_matrix(dt_sub_va, threads = threads, cat_schema = split_cat_schema)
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

    tt_state_split <- NULL
    if (use_tt) {
      tt_fit <- .fit_target_transform(y_train, target_transform)
      y_train <- tt_fit$y_trans
      y_val <- .apply_target_transform(y_val, tt_fit$state)
      tt_state_split <- tt_fit$state
    }

    tr_orig_off <- attr(train_fold, ".orig_row_id", exact = TRUE)
    va_orig_off <- attr(val_fold, ".orig_row_id", exact = TRUE)
    tr_idx_off <- if (!is.null(tr_orig_off)) tr_orig_off else attr(train_fold, ".row_id", exact = TRUE)
    va_idx_off <- if (!is.null(va_orig_off)) va_orig_off else attr(val_fold, ".row_id", exact = TRUE)
    if (is.null(tr_idx_off) && !is.null(split_ids)) tr_idx_off <- which(split_ids == "train")
    if (is.null(va_idx_off) && !is.null(split_ids)) va_idx_off <- which(split_ids == "val")
    n_total_off <- if (!is.null(tr_orig_off) && !is.null(data)) {
      nrow(data)
    } else if (!is.null(data) && !is.null(split_ids)) {
      nrow(data)
    } else if (!is.null(shared_full)) {
      nrow(shared_full)
    } else {
      nrow(data)
    }
    call_extra_args <- if (!is.null(tr_idx_off)) {
      .slice_offset_extra_args(extra_args, tr_idx_off, va_idx_off, n_total_off)
    } else {
      extra_args
    }
    if (is.null(call_extra_args$serializable)) {
      call_extra_args$serializable <- FALSE
    }

    res_model <- do.call(train_model, .merge_call_args(
      list(
        x_train, y_train, x_val,
        y_val = y_val, task = task,
        evaluator = evaluator, threads = threads,
        num_class = num_class, metric = metric,
        verbose = verbose
      ),
      call_extra_args
    ))
    preds_trans <- res_model$predictions
    preds <- preds_trans
    if (use_tt && !is.null(tt_state_split)) {
      if (isTRUE(use_smear)) {
        tt_state_split <- .estimate_model_train_smearing(
          tt_state_split, evaluator, res_model$model, x_train,
          train_fold_feat[[target_col]], task = task, threads = threads
        )
      }
      preds <- .invert_target_transform(preds_trans, tt_state_split, use_smearing = use_smear)
    }

    # Propagate the updated genes & any safety-restored raw masks, and compute complexity penalty
    # on the exact feature set used during model training
    ind$genes <- res$ind$genes
    ind$numeric_cols <- res$ind$numeric_cols
    ind$categorical_cols <- res$ind$categorical_cols
    ind$datetime_cols <- res$ind$datetime_cols
    ind$fold_sd <- 0.0

    if (!is.null(res_model$best_params)) {
      ind$best_params <- res_model$best_params
    }

    iter_val <- extract_best_iteration(res_model)
    if (!is.null(iter_val)) {
      ind$best_iteration <- iter_val
    }
    ind$train_size <- nrow(train_fold)

    eval_entry <- get_evaluator(evaluator)
    if (!is.null(eval_entry$cleanup_func) && !is.null(res_model$model)) {
      tryCatch(eval_entry$cleanup_func(res_model$model), error = function(e) NULL)
    }
    res_model$model <- NULL

    # Validation score -> raw_fitness (reuse precomputed score from tuned evaluator when available)
    y_val_encoded <- if (task %in% c("multiclass", "classification")) {
      y_val
    } else {
      val_fold_feat[[target_col]]
    }
    raw_score <- if (!use_tt && !is.null(res_model$score) && is.finite(res_model$score)) {
      res_model$score
    } else {
      compute_metric(y_val_encoded, preds, task, metric, num_class, threads = threads)
    }
    ind$val_preds <- preds
    ind$val_preds_trans <- if (use_tt) preds_trans else NULL
    ind$y_val <- y_val_encoded

    ind <- apply_complexity_penalty(
      raw_score = raw_score,
      ind = ind,
      n_samples = n_samples,
      task = task,
      complexity_penalty = complexity_penalty,
      complexity_mode = complexity_mode,
      complexity_floor = complexity_floor,
      complexity_target = complexity_target,
      running_best_fitness = running_best_fitness,
      baseline_fitness = baseline_fitness,
      metric = metric,
      data = data,
      shared_full = shared_full
    )

    ind <- .finalize_importances(ind, res_model$importances)
    if (!is.null(split_cat_schema)) ind$cat_schema <- split_cat_schema

    ind <- strip_loo_state(ind)
    ind$holdout_fitness <- NULL
  } else {
    # --- Existing CV strategy ---
    use_shared <- !is.null(shared_folds) && !is.null(shared_full)

    if (use_shared) {
      dt <- shared_full
      folds <- if (!is.null(fold_ids)) fold_ids else rep(seq_along(shared_folds), length.out = nrow(dt))
    } else {
      dt <- shallow_copy_dt(data.table::as.data.table(data))
      if (is.null(fold_ids)) {
        folds <- .build_cv_folds(dt, cv_folds, cv_strategy, time_col, group_col,
                                 target_col = target_col, task = task)
      } else {
        folds <- fold_ids
      }
    }

    unique_folds <- sort(unique(folds))
    k_folds <- length(unique_folds)
    metrics <- rep(NA_real_, k_folds)
    fold_importances <- list()
    fold_gene_lists <- list()
    last_cat_schema <- NULL
    keep_fold_models <- isTRUE(retain_fold_models)
    retained_models <- if (keep_fold_models) vector("list", k_folds) else NULL

    n_total <- nrow(dt)
    if (task == "multiclass") {
      oof_preds <- matrix(NA_real_, nrow = n_total, ncol = num_class)
      oof_y <- integer(n_total)
    } else {
      oof_preds <- rep(NA_real_, n_total)
      oof_y <- vector(mode = typeof(dt[[target_col]]), length = n_total)
    }
    oof_preds_trans <- if (use_tt) rep(NA_real_, n_total) else NULL

    fold_best_iters <- integer(0)
    fold_train_sizes <- integer(0)
    is_tuned <- is_tuned_evaluator(evaluator)
    eval_entry <- get_evaluator(evaluator)
    fold_data <- if (is_tuned) vector("list", k_folds) else NULL
    orig_gene_order <- if (length(ind$genes) > 0L) vapply(ind$genes, function(g) g$output_col, character(1)) else character(0)

    for (fi in seq_along(unique_folds)) {
      f <- unique_folds[fi]
      if (use_shared) {
        sf_slot <- if (fi <= length(shared_folds) && !is.null(shared_folds[[fi]])) shared_folds[[fi]] else shared_folds[[f]]
        train_fold <- shallow_copy_dt(sf_slot$train)
        val_fold <- shallow_copy_dt(sf_slot$val)
        va_attr <- attr(val_fold, ".row_id", exact = TRUE)
        val_idx <- if (!is.null(fold_ids)) which(fold_ids == f) else if (!is.null(va_attr)) va_attr else seq_len(nrow(val_fold))
        tr_orig_off <- attr(train_fold, ".orig_row_id", exact = TRUE)
        va_orig_off <- attr(val_fold, ".orig_row_id", exact = TRUE)
        tr_idx_off <- if (!is.null(tr_orig_off)) tr_orig_off else attr(train_fold, ".row_id", exact = TRUE)
        if (is.null(tr_idx_off) && !is.null(fold_ids)) tr_idx_off <- which(fold_ids != f)
        va_idx_off <- if (!is.null(va_orig_off)) va_orig_off else va_attr
        if (is.null(va_idx_off)) va_idx_off <- val_idx
      } else {
        train_idx <- which(folds != f)
        val_idx <- which(folds == f)
        train_fold <- dt[train_idx, ]
        val_fold <- dt[val_idx, ]
        data.table::setattr(train_fold, ".row_id", train_idx)
        .attach_oof_folds(train_fold, folds[train_idx])
        data.table::setattr(val_fold, ".row_id", val_idx)
        tr_idx_off <- train_idx
        va_idx_off <- val_idx
      }
      fold_train_sizes <- c(fold_train_sizes, nrow(train_fold))

      res <- tryCatch(
        {
          apply_individual(ind, train_fold, val_fold, target_col, state_cache = state_cache,
                           allow_prune = allow_prune, full_data = dt,
                           global_unsupervised = global_unsupervised)
        },
        error = function(e) {
          NULL
        }
      )

      if (is.null(res)) {
        # This fold failed (e.g. constant column on this split) — skip it.
        # The individual is only killed if every fold fails (handled below).
        next
      }

      # Propagate any safety-restored raw feature mask so all remaining folds use the exact same mask
      if (!identical(res$ind$numeric_cols, ind$numeric_cols) ||
          !identical(res$ind$categorical_cols, ind$categorical_cols) ||
          !identical(res$ind$datetime_cols, ind$datetime_cols)) {
        ind$numeric_cols <- res$ind$numeric_cols
        ind$categorical_cols <- res$ind$categorical_cols
        ind$datetime_cols <- res$ind$datetime_cols
      }

      if (fi == 1L && !keep_fold_models && !is.null(fitness_cache) &&
          is.environment(fitness_cache) && length(res$ind$genes) < length(ind$genes)) {
        post_cache_key <- .make_fitness_cache_key(
          res$ind, evaluator = evaluator, metric = metric, target_transform = tt_cache_tag
        )
        if (exists(post_cache_key, envir = fitness_cache, inherits = FALSE)) {
          cached_ind <- get(post_cache_key, envir = fitness_cache)
          attr(cached_ind, "collapsed_to_cached") <- TRUE
          return(cached_ind)
        }
      }

      train_fold_feat <- res$train
      val_fold_feat <- res$val
      if (!is.null(res$ind)) {
        fold_gene_lists[[length(fold_gene_lists) + 1L]] <- res$ind$genes
      }

      features <- extract_individual_features(res$ind, target_col = target_col)
      dt_sub_tr <- train_fold_feat[, features, with = FALSE]
      dt_sub_va <- val_fold_feat[, features, with = FALSE]
      x_train <- .sanitize_feature_matrix(dt_sub_tr, threads = threads)
      fold_cat_schema <- attr(x_train, "cat_schema", exact = TRUE)
      if (!is.null(fold_cat_schema)) last_cat_schema <- fold_cat_schema
      x_val <- .sanitize_feature_matrix(dt_sub_va, threads = threads, cat_schema = fold_cat_schema)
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

      tt_state_fi <- NULL
      if (use_tt) {
        tt_fit <- .fit_target_transform(y_train, target_transform)
        y_train <- tt_fit$y_trans
        y_val <- .apply_target_transform(y_val, tt_fit$state)
        tt_state_fi <- tt_fit$state
      }

      if (is_tuned) {
        fold_offset_pair <- if (!is.null(tr_idx_off)) {
          .extract_sliced_offset_pair(extra_args, tr_idx_off, va_idx_off, n_total)
        } else {
          NULL
        }
        fold_data[[fi]] <- list(
          ind_f = if (keep_fold_models) strip_loo_state(res$ind) else NULL,
          x_train = x_train,
          y_train = y_train,
          y_train_raw = train_fold_feat[[target_col]],
          x_val = x_val,
          y_val = y_val,
          val_idx = val_idx,
          y_val_raw = val_fold_feat[[target_col]],
          fold_idx = fi,
          tt_state = tt_state_fi,
          use_smearing = use_smear,
          cat_schema = fold_cat_schema,
          offset_args = fold_offset_pair
        )
      } else {
        fold_extra_args <- if (!is.null(tr_idx_off)) {
          .slice_offset_extra_args(extra_args, tr_idx_off, va_idx_off, n_total)
        } else {
          extra_args
        }
        if (!keep_fold_models && is.null(fold_extra_args$serializable)) {
          fold_extra_args$serializable <- FALSE
        }
        res_model <- do.call(train_model, .merge_call_args(
          list(
            x_train, y_train, x_val,
            y_val = y_val, task = task,
            evaluator = evaluator, threads = threads,
            num_class = num_class, metric = metric,
            verbose = verbose
          ),
          fold_extra_args
        ))
        preds_trans <- res_model$predictions
        preds <- preds_trans
        if (use_tt && !is.null(tt_state_fi)) {
          if (length(val_idx) == length(preds_trans)) {
            oof_preds_trans[val_idx] <- preds_trans
          }
          if (isTRUE(use_smear)) {
            tt_state_fi <- .estimate_model_train_smearing(
              tt_state_fi, evaluator, res_model$model, x_train,
              train_fold_feat[[target_col]], task = task, threads = threads
            )
          }
          preds <- .invert_target_transform(preds_trans, tt_state_fi, use_smearing = use_smear)
        }
        if (!is.null(res_model$importances)) {
          fold_importances[[fi]] <- res_model$importances
        }
        if (!is.null(res_model$best_params)) {
          ind$best_params <- res_model$best_params
        }

        iter_val <- extract_best_iteration(res_model)
        if (!is.null(iter_val)) {
          fold_best_iters <- c(fold_best_iters, iter_val)
        }

        if (task == "multiclass") {
          y_val_encoded <- y_val
          metrics[fi] <- compute_metric(y_val_encoded, preds, task, metric, num_class, threads = threads)
          if (length(val_idx) == length(y_val_encoded)) {
            if (is.matrix(preds)) {
              oof_preds[val_idx, ] <- preds
            } else {
              oof_preds[val_idx, ] <- matrix(preds, ncol = num_class, byrow = FALSE)
            }
            oof_y[val_idx] <- y_val_encoded
          }
        } else if (task == "classification") {
          y_val_encoded <- y_val
          metrics[fi] <- compute_metric(y_val_encoded, preds, task, metric, threads = threads)
          if (length(val_idx) == length(preds)) {
            oof_preds[val_idx] <- preds
            oof_y[val_idx] <- y_val_encoded
          }
        } else {
          metrics[fi] <- compute_metric(val_fold_feat[[target_col]], preds, task, metric, threads = threads)
          if (length(val_idx) == length(preds)) {
            oof_preds[val_idx] <- preds
            oof_y[val_idx] <- val_fold_feat[[target_col]]
          }
        }

        if (keep_fold_models && !is.null(res_model$model)) {
          retained_models[[fi]] <- list(
            ind = strip_loo_state(res$ind),
            model = res_model$model,
            evaluator = unwrap_evaluator(evaluator),
            best_iteration = iter_val,
            cat_schema = fold_cat_schema,
            target_transform_state = tt_state_fi,
            use_smearing = use_smear
          )
        } else {
          if (!is.null(eval_entry$cleanup_func) && !is.null(res_model$model)) {
            tryCatch(eval_entry$cleanup_func(res_model$model), error = function(e) NULL)
          }
          res_model$model <- NULL
        }
        res_model <- NULL
      }
    }

    if (is_tuned) {
      valid_fold_data <- fold_data[!vapply(fold_data, is.null, logical(1))]
      if (length(valid_fold_data) > 0) {
        res_model <- train_model(
          x_train = NULL, y_train = NULL, x_val = NULL, y_val = NULL,
          task = task, evaluator = evaluator, threads = threads,
          num_class = num_class, metric = metric, verbose = verbose,
          best_params = ind$best_params, fold_data = valid_fold_data,
          retain_fold_models = keep_fold_models, ...
        )

        if (!is.null(res_model$best_params)) {
          ind$best_params <- res_model$best_params
        }
        if (!is.null(res_model$best_lambda) && is.numeric(res_model$best_lambda) &&
            length(res_model$best_lambda) == 1L && is.finite(res_model$best_lambda) &&
            res_model$best_lambda > 0) {
          if (is.null(ind$best_params)) ind$best_params <- list()
          if (is.null(ind$best_params$lambda)) ind$best_params$lambda <- as.numeric(res_model$best_lambda)
        }

        eval_entry <- get_evaluator(evaluator)
        assemble_fold_res <- function(fold_res_list, collect_imp = TRUE) {
          m_vec <- rep(NA_real_, k_folds)
          f_imp <- list()
          f_bi <- integer(0)
          ret_m <- if (keep_fold_models) vector("list", k_folds) else NULL
          op <- if (task == "multiclass") {
            matrix(NA_real_, nrow = n_total, ncol = num_class)
          } else {
            rep(NA_real_, n_total)
          }
          oy <- if (task == "multiclass") {
            integer(n_total)
          } else {
            vector(mode = typeof(dt[[target_col]]), length = n_total)
          }
          op_tr <- if (use_tt) rep(NA_real_, n_total) else NULL

          for (i in seq_along(valid_fold_data)) {
            fd <- valid_fold_data[[i]]
            orig_fi <- fd$fold_idx
            res_m <- fold_res_list[[i]]
            if (is.null(res_m) || is.null(res_m$predictions)) {
              if (!is.null(res_m) && !is.null(res_m$model) && !is.null(eval_entry$cleanup_func)) {
                tryCatch(eval_entry$cleanup_func(res_m$model), error = function(e) NULL)
              }
              next
            }
            preds_trans <- res_m$predictions
            preds <- preds_trans
            tt_st <- if (!is.null(res_m$tt_state)) res_m$tt_state else fd$tt_state
            if (use_tt && !is.null(tt_st)) {
              if (length(fd$val_idx) == length(preds_trans)) {
                op_tr[fd$val_idx] <- preds_trans
              }
              if (isTRUE(use_smear) && is.null(res_m$tt_state)) {
                tt_st <- .estimate_model_train_smearing(
                  tt_st, evaluator, res_m$model, fd$x_train,
                  fd$y_train_raw, task = task, threads = threads
                )
              }
              preds <- .invert_target_transform(preds_trans, tt_st, use_smearing = use_smear)
            }
            val_idx <- fd$val_idx
            if (isTRUE(collect_imp) && !is.null(res_m$importances)) {
              f_imp[[orig_fi]] <- res_m$importances
            }
            iter_val <- extract_best_iteration(res_m)
            if (!is.null(iter_val)) {
              f_bi <- c(f_bi, iter_val)
            }
            y_val_encoded <- if (task %in% c("multiclass", "classification")) {
              fd$y_val
            } else {
              fd$y_val_raw
            }
            m_vec[orig_fi] <- if (!use_tt && !is.null(res_m$score) && is.finite(res_m$score)) {
              res_m$score
            } else {
              compute_metric(y_val_encoded, preds, task, metric, num_class, threads = threads)
            }
            if (task == "multiclass") {
              if (length(val_idx) == length(y_val_encoded)) {
                if (is.matrix(preds)) {
                  op[val_idx, ] <- preds
                } else {
                  op[val_idx, ] <- matrix(preds, ncol = num_class, byrow = FALSE)
                }
                oy[val_idx] <- y_val_encoded
              }
            } else if (length(val_idx) == length(preds)) {
              op[val_idx] <- preds
              oy[val_idx] <- y_val_encoded
            }
            if (keep_fold_models && !is.null(res_m$model) && !is.null(fd$ind_f)) {
              ret_m[[orig_fi]] <- list(
                ind = fd$ind_f,
                model = res_m$model,
                evaluator = unwrap_evaluator(evaluator),
                best_iteration = iter_val,
                cat_schema = fd$cat_schema,
                target_transform_state = tt_st,
                use_smearing = use_smear
              )
            } else {
              if (!is.null(eval_entry$cleanup_func) && !is.null(res_m$model)) {
                tryCatch(eval_entry$cleanup_func(res_m$model), error = function(e) NULL)
              }
              res_m$model <- NULL
            }
          }
          fin_m <- m_vec[!is.na(m_vec)]
          list(
            metrics = m_vec,
            raw_score = if (length(fin_m) == 0L) -Inf else mean(fin_m),
            oof_preds = op,
            oof_preds_trans = op_tr,
            oof_y = oy,
            fold_importances = f_imp,
            fold_best_iters = f_bi,
            retained_models = ret_m
          )
        }

        primary_asm <- assemble_fold_res(res_model$fold_res, collect_imp = TRUE)
        metrics <- primary_asm$metrics
        oof_preds <- primary_asm$oof_preds
        oof_preds_trans <- primary_asm$oof_preds_trans
        oof_y <- primary_asm$oof_y
        fold_importances <- primary_asm$fold_importances
        fold_best_iters <- primary_asm$fold_best_iters
        retained_models <- primary_asm$retained_models

        if (!keep_fold_models && !is.null(res_model$top_k_configs) && length(res_model$top_k_configs) >= 1L &&
            !is.null(eval_entry$cleanup_func)) {
          fr1 <- res_model$top_k_configs[[1L]]$fold_res
          if (!is.null(fr1)) {
            for (k_i in seq_along(fr1)) {
              m1 <- fr1[[k_i]]$model
              m0 <- if (!is.null(res_model$fold_res) && k_i <= length(res_model$fold_res)) res_model$fold_res[[k_i]]$model else NULL
              if (!is.null(m1) && !identical(m1, m0)) {
                tryCatch(eval_entry$cleanup_func(m1), error = function(e) NULL)
              }
            }
          }
        }
        portfolio_inds <- NULL
        if (!is.null(res_model$top_k_configs) && length(res_model$top_k_configs) >= 2L) {
          accepted_oofs <- list(as.numeric(oof_preds))
          extra_list <- list()
          for (rk in seq.int(2L, length(res_model$top_k_configs))) {
            cfg_r <- res_model$top_k_configs[[rk]]
            fr_r <- cfg_r$fold_res
            cleanup_fr <- function(fl) {
              if (!is.null(fl) && !is.null(eval_entry$cleanup_func)) {
                for (item in fl) {
                  if (!is.null(item$model)) tryCatch(eval_entry$cleanup_func(item$model), error = function(e) NULL)
                }
              }
            }
            if (is.null(fr_r) || length(fr_r) != length(valid_fold_data) ||
                any(vapply(fr_r, is.null, logical(1L)))) {
              cleanup_fr(fr_r)
              next
            }
            asm_r <- assemble_fold_res(fr_r, collect_imp = FALSE)
            corr_ok <- is.finite(asm_r$raw_score) && all(is.finite(asm_r$oof_preds))
            if (corr_ok) {
              v_new <- as.numeric(asm_r$oof_preds)
              if (length(v_new) < 3L || stats::sd(v_new) <= 1e-12) {
                corr_ok <- FALSE
              } else {
                for (v_prev in accepted_oofs) {
                  c_val <- suppressWarnings(stats::cor(v_new, v_prev))
                  if (!is.finite(c_val) || c_val >= 0.999) {
                    corr_ok <- FALSE
                    break
                  }
                }
              }
            }
            if (!corr_ok) {
              if (keep_fold_models && !is.null(asm_r$retained_models)) {
                cleanup_fr(asm_r$retained_models)
              }
              next
            }
            p_ind <- ind
            p_ind$best_params <- cfg_r$params
            if (!is.null(cfg_r$best_lambda) && is.numeric(cfg_r$best_lambda) &&
                length(cfg_r$best_lambda) == 1L && is.finite(cfg_r$best_lambda) && cfg_r$best_lambda > 0) {
              if (is.null(p_ind$best_params)) p_ind$best_params <- list()
              if (is.null(p_ind$best_params$lambda)) p_ind$best_params$lambda <- as.numeric(cfg_r$best_lambda)
            }
            p_ind$evaluator <- evaluator
            p_ind$fold_metrics <- asm_r$metrics
            p_ind$raw_fitness <- asm_r$raw_score
            p_ind$fitness <- asm_r$raw_score
            p_ind$penalty <- 0.0
            p_ind$val_preds <- asm_r$oof_preds
            p_ind$val_preds_trans <- asm_r$oof_preds_trans
            p_ind$y_val <- asm_r$oof_y
            p_ind$best_iteration <- if (length(asm_r$fold_best_iters) > 0L) as.integer(round(mean(asm_r$fold_best_iters))) else NULL
            if (keep_fold_models) {
              p_ind$fold_models <- asm_r$retained_models[!vapply(asm_r$retained_models, is.null, logical(1L))]
            }
            p_ind$portfolio_inds <- NULL
            p_ind$holdout_fitness <- NULL
            accepted_oofs[[length(accepted_oofs) + 1L]] <- as.numeric(asm_r$oof_preds)
            extra_list[[length(extra_list) + 1L]] <- p_ind
          }
          if (length(extra_list) > 0L) portfolio_inds <- extra_list
        }
        res_model <- NULL
      }
      fold_data <- NULL
      valid_fold_data <- NULL
    }

    # Fitness: average over successful folds only; -Inf only when every fold failed.
    finite_metrics <- metrics[!is.na(metrics)]
    raw_score <- if (length(finite_metrics) == 0) -Inf else mean(finite_metrics)
    ind$fold_metrics <- metrics
    ind$raw_fold_sd <- if (length(finite_metrics) >= 2L) stats::sd(finite_metrics) else 0.0
    base_fm_opt <- getOption("evoFE.baseline_fold_metrics", NULL)
    base_fm <- if (is.list(base_fm_opt)) base_fm_opt[[unwrap_evaluator(evaluator)]] else base_fm_opt
    if (!is.null(base_fm) && length(base_fm) == length(metrics)) {
      diffs <- metrics - base_fm
      fin_diffs <- diffs[is.finite(diffs)]
      ind$fold_sd <- if (length(fin_diffs) >= 2L) stats::sd(fin_diffs) else 0.0
    } else {
      ind$fold_sd <- ind$raw_fold_sd
    }

    ind$raw_fitness <- raw_score
    ind$penalty <- 0.0
    if (length(finite_metrics) == 0L) {
      ind$val_preds <- NULL
      ind$val_preds_trans <- NULL
      ind$y_val <- NULL
    } else {
      ind$val_preds <- oof_preds
      ind$val_preds_trans <- oof_preds_trans
      ind$y_val <- oof_y
    }
    if (length(fold_best_iters) > 0) {
      ind$best_iteration <- as.integer(round(mean(fold_best_iters)))
    }
    if (length(fold_train_sizes) > 0) {
      ind$train_size <- as.integer(round(mean(fold_train_sizes)))
    }

    # Preserve surviving genes across folds in their original topological order
    if (length(fold_gene_lists) > 0L) {
      merged_genes <- list()
      for (fg in fold_gene_lists) {
        for (gg in fg) {
          merged_genes[[gg$output_col]] <- gg
        }
      }
      m_names <- names(merged_genes)
      ordered_names <- c(intersect(orig_gene_order, m_names), setdiff(m_names, orig_gene_order))
      ind$genes <- unname(merged_genes[ordered_names])
    } else if (length(finite_metrics) > 0L) {
      ind$genes <- list()
    }
    if (!is.null(last_cat_schema)) ind$cat_schema <- last_cat_schema

    ind <- apply_complexity_penalty(
      raw_score = raw_score,
      ind = ind,
      n_samples = n_samples,
      task = task,
      complexity_penalty = complexity_penalty,
      complexity_mode = complexity_mode,
      complexity_floor = complexity_floor,
      complexity_target = complexity_target,
      running_best_fitness = running_best_fitness,
      baseline_fitness = baseline_fitness,
      metric = metric,
      data = data,
      shared_full = shared_full
    )

    # Aggregate importances across folds
    ind <- .finalize_importances(
      ind,
      .aggregate_fold_importances(fold_importances)
    )

    if (is.numeric(sd_penalty) && length(sd_penalty) == 1L && sd_penalty > 0 &&
        length(finite_metrics) >= 2L && is.finite(ind$fitness)) {
      sd_pen <- sd_penalty * (ind$fold_sd / sqrt(length(finite_metrics)))
      ind$sd_penalty_val <- sd_pen
      ind$fitness <- ind$fitness - sd_pen
    } else {
      ind$sd_penalty_val <- 0.0
    }

    if (keep_fold_models) {
      ind$fold_models <- retained_models[!vapply(retained_models, is.null, logical(1))]
    }
    ind <- strip_loo_state(ind)
    if (exists("portfolio_inds", inherits = FALSE) && !is.null(portfolio_inds) && length(portfolio_inds) > 0L) {
      for (pi_idx in seq_along(portfolio_inds)) {
        portfolio_inds[[pi_idx]]$genes <- ind$genes
        portfolio_inds[[pi_idx]]$numeric_cols <- ind$numeric_cols
        portfolio_inds[[pi_idx]]$categorical_cols <- ind$categorical_cols
        portfolio_inds[[pi_idx]]$datetime_cols <- ind$datetime_cols
        portfolio_inds[[pi_idx]]$cat_schema <- ind$cat_schema
        portfolio_inds[[pi_idx]]$train_size <- ind$train_size
      }
      ind$portfolio_inds <- portfolio_inds
    }
    ind$holdout_fitness <- NULL
  }

  ind
}

#' @keywords internal
#' @noRd
.finalize_importances <- function(ind, raw_imp) {
  if (is.null(raw_imp) || length(raw_imp) == 0L) {
    ind$importances <- numeric(0)
    return(ind)
  }
  ind$importances <- .normalize_importances(raw_imp)
  ind
}

#' @keywords internal
#' @noRd
.aggregate_fold_importances <- function(fold_importances) {
  valid_folds <- fold_importances[!vapply(fold_importances, is.null, logical(1))]
  if (length(valid_folds) == 0L) {
    return(numeric(0))
  }
  all_feats <- unique(unlist(lapply(valid_folds, names), use.names = FALSE))
  if (length(all_feats) == 0L) {
    return(numeric(0))
  }
  k <- length(valid_folds)
  acc <- stats::setNames(numeric(length(all_feats)), all_feats)
  for (fold in valid_folds) {
    nms <- names(fold)
    if (length(nms) > 0L) {
      acc[nms] <- acc[nms] + as.numeric(fold)
    }
  }
  acc / k
}

#' @keywords internal
#' @noRd
.normalize_importances <- function(imp) {
  if (is.null(imp) || length(imp) == 0L) {
    return(numeric(0))
  }
  imp_sum <- sum(imp, na.rm = TRUE)
  if (imp_sum > 0) {
    imp <- imp / imp_sum
    threshold <- getOption("evoFE.importance_threshold", 0.001)
    imp[imp < threshold] <- 0
  }
  imp
}
