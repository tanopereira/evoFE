# 9. TabM BatchEnsemble MLP + PLE Evaluator (Native C++17)
register_evaluator(
  "tabm",
  train_func = function(x_train, y_train, x_val = NULL, task = "regression",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    fn_train <- get0("rcpp_tabm_train", mode = "function")
    fn_predict <- get0("rcpp_tabm_predict", mode = "function")
    if (is.null(fn_train) || is.null(fn_predict)) {
      stop("Native C++ entrypoints 'rcpp_tabm_train'/'rcpp_tabm_predict' are not available in this build.")
    }

    extra_params <- list(...)
    .warn_ignored_offsets(extra_params, "tabm")
    compute_imp <- !isFALSE(extra_params$compute_importances)
    threads <- max(1L, .resolve_eval_threads(extra_params, threads))

    n_epochs <- as.integer(.pick_first_param(
      extra_params,
      c("tabm_epochs", "epochs", "n_epochs", "iterations", "n_iterations",
        "nrounds", "num_rounds", "n_rounds", "num_round", "nround"),
      nrounds
    ))
    n_epochs <- max(1L, n_epochs)

    lr_val <- as.numeric(.pick_first_param(extra_params, c("tabm_lr", "lr"), 0.002))
    k_ens <- max(1L, as.integer(.pick_first_param(extra_params, c("k_ensemble", "tabm_k"), 16L)))
    d_block <- max(8L, as.integer(.pick_first_param(extra_params, c("d_block", "tabm_hidden_dim", "hidden_dim"), 128L)))
    n_blocks <- max(1L, as.integer(.pick_first_param(extra_params, c("n_blocks", "tabm_n_blocks"), 2L)))
    dropout <- min(0.9, max(0.0, as.numeric(.pick_first_param(extra_params, c("dropout", "tabm_dropout"), 0.1))))
    weight_decay <- max(0.0, as.numeric(.pick_first_param(extra_params, c("weight_decay", "tabm_weight_decay"), 1e-4)))
    num_emb <- as.character(.pick_first_param(extra_params, "num_emb", "pwl"))
    n_bins <- max(2L, as.integer(.pick_first_param(extra_params, "n_bins", 48L)))
    d_embedding <- max(1L, as.integer(.pick_first_param(extra_params, c("d_embedding", "d_cat"), 8L)))
    batch_size <- as.integer(.pick_first_param(extra_params, "batch_size", -1L))
    lr_warmup_frac <- min(0.5, max(0.0, as.numeric(.pick_first_param(extra_params, "lr_warmup_frac", 0.05))))
    stop_epoch_val <- max(0L, as.integer(.pick_first_param(extra_params, "stop_epoch", 0L)))
    seed_val <- as.integer(.pick_first_param(extra_params, c("tabm_seed", "seed"), 42L))
    metric_arg <- as.character(.pick_first_param(extra_params, "metric", "default"))

    y_val <- extra_params$y_val
    es_flag <- extra_params$early_stopping
    es_disabled <- !is.null(es_flag) && length(es_flag) >= 1L && !is.na(es_flag[[1L]]) &&
      (is.logical(es_flag) || is.character(es_flag)) &&
      !.parse_bool_flag(es_flag, default = TRUE)
    es_raw <- .pick_first_param(
      extra_params,
      c("early_stopping_rounds", "early_stopping_round", "early_stop_round", "early_stopping"),
      16L
    )
    es_rounds <- if (es_disabled) {
      0L
    } else if (length(es_raw) == 0L || is.na(es_raw[[1L]])) {
      16L
    } else if (is.logical(es_raw) || is.character(es_raw)) {
      if (.parse_bool_flag(es_raw, default = TRUE)) 16L else 0L
    } else if (is.numeric(es_raw) && is.finite(es_raw[[1L]])) {
      max(0L, as.integer(es_raw[[1L]]))
    } else {
      0L
    }
    use_es <- !is.null(x_val) && !is.null(y_val) && NROW(x_val) > 0L && es_rounds > 0L
    if (!use_es) es_rounds <- 0L
    stop_epoch_val <- if (use_es) 0L else min(stop_epoch_val, n_epochs)

    verbose_int <- .nn_verbose_level(
      extra_params,
      learner_opt = "evoFE.tabm_verbose",
      param_keys = c("tabm_verbose", "nn_verbose")
    )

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

    cat_info <- .resolve_cat_cols(x_train, extra_args = extra_params, cat_schema = cs)
    cat_cols_arg <- if (length(cat_info$cols) > 0L) as.integer(cat_info$cols) else NULL
    cat_cards_arg <- if (length(cat_info$cols) > 0L) as.integer(cat_info$cardinalities) else NULL

    target <- .realmlp_prepare_target(y_train, task, num_class)
    y_val_num <- if (!is.null(y_val)) {
      .realmlp_prepare_target(y_val, task, num_class, levels_target = target$levels_target)$y_num
    } else {
      NULL
    }

    fit_res <- fn_train(
      x_train = x_train,
      y_train = target$y_num,
      x_val = x_val,
      y_val = if (use_es) y_val_num else NULL,
      task = task,
      n_epochs = n_epochs,
      batch_size = batch_size,
      lr = lr_val,
      weight_decay = weight_decay,
      early_stopping_rounds = es_rounds,
      seed = seed_val,
      verbose = verbose_int,
      num_classes = target$num_classes_int,
      threads = threads,
      metric = metric_arg,
      k_ensemble = k_ens,
      d_block = d_block,
      n_blocks = n_blocks,
      dropout = dropout,
      num_emb = num_emb,
      n_bins = n_bins,
      cat_cols = cat_cols_arg,
      cat_cardinalities = cat_cards_arg,
      d_embedding = d_embedding,
      lr_warmup_frac = lr_warmup_frac,
      stop_epoch = stop_epoch_val,
      compute_importances = compute_imp
    )

    preds <- NULL
    if (!is.null(x_val)) {
      raw_preds <- if (!is.null(fit_res$val_preds)) {
        fit_res$val_preds
      } else if (!is.null(fit_res$predictions)) {
        fit_res$predictions
      } else {
        fn_predict(fit_res$model_state, x_val, threads = threads)
      }
      if (task == "multiclass") {
        preds <- .normalize_multiclass_probs(raw_preds, n_rows = nrow(x_val), num_class = target$num_classes_int, col_names = target$levels_target)
      } else {
        preds <- as.numeric(raw_preds)
      }
    }

    importances <- as.numeric(fit_res$importances)
    if (length(importances) == ncol(x_train)) {
      names(importances) <- colnames(x_train)
    } else {
      importances <- NULL
    }

    best_it <- if (use_es && !is.null(fit_res$best_epoch) && fit_res$best_epoch > 0) {
      as.integer(fit_res$best_epoch)
    } else if (!is.null(fit_res$best_iteration) && fit_res$best_iteration > 0) {
      as.integer(fit_res$best_iteration)
    } else if (stop_epoch_val > 0L) {
      as.integer(stop_epoch_val)
    } else {
      NULL
    }

    wrapped <- list(
      model_state = fit_res$model_state,
      cat_schema = cs,
      feature_names = tr_feat_names,
      levels_target = target$levels_target,
      best_iteration = best_it,
      best_epoch = best_it,
      threads = threads
    )
    list(model = wrapped, predictions = preds, importances = importances,
         best_iteration = best_it, best_epoch = best_it)
  },
  predict_func = function(model, x_new, task, ...) {
    fn_predict <- get0("rcpp_tabm_predict", mode = "function")
    if (is.null(fn_predict)) {
      stop("Native C++ entrypoint 'rcpp_tabm_predict' is not available in this build.")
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
    raw_preds <- fn_predict(model$model_state, x_san, threads = n_threads)
    if (identical(task, "multiclass")) {
      .normalize_multiclass_probs(raw_preds, n_rows = nrow(x_san), col_names = model$levels_target)
    } else {
      as.numeric(raw_preds)
    }
  },
  traits = list(is_tree = FALSE, iteration_param = "epochs", scale_iterations_with_data = FALSE)
)
