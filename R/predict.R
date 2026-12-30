.resolve_predict_threads_env <- function(object, user_args = list()) {
  th <- resolve_param_aliases(user_args)$threads
  if (is.null(th)) th <- object$threads
  if (is.null(th)) th <- getOption("evoFE.threads", NULL)
  if (is.null(th)) th <- default_threads()
  th <- max(1L, as.integer(th))
  if (!identical(as.integer(getOption("evoFE.threads", -1L)), th)) {
    setup_core_env(
      threads = th,
      max_clustering_size = getOption("evoFE.max_clustering_size", 5000L),
      seed = NULL
    )
  } else {
    NULL
  }
}

#' Apply feature engineering recipe to new data
#'
#' @param object An evo_recipe object
#' @param newdata A data.frame or data.table
#' @param ... Additional arguments
#' @return A \code{data.table} containing the engineered feature
#'   columns (original plus all gene-derived columns) for
#'   \code{newdata}, ready for downstream modelling.
#' @examples
#' \donttest{
#' data(mtcars)
#' df <- mtcars
#' df$am <- as.integer(df$am)
#'
#' recipe <- evolve_features(
#'   data = df,
#'   target_col = "am",
#'   task = "classification",
#'   evaluator = "xgboost",
#'   generations = 2,
#'   pop_size = 2,
#'   cv_folds = 2,
#'   seed = 42,
#'   verbose = FALSE
#' )
#'
#' # Extract engineered features
#' engineered_features <- predict(recipe, df[1:5, ])
#' print(engineered_features)
#' }
#' @export
predict.evo_recipe <- function(object, newdata, ...) {
  env_st <- .resolve_predict_threads_env(object, list(...))
  if (!is.null(env_st)) on.exit(restore_core_env(env_st), add = TRUE)

  ind <- object$best_individual
  
  dt_input <- shallow_copy_dt(data.table::as.data.table(newdata))
  res <- apply_individual(ind, dt_input, val_data = NULL, target_col = NULL, allow_prune = TRUE)
  applied_ind <- res$ind

  features <- extract_individual_features(applied_ind, target_col = object$target_col, unique = TRUE)
  cs <- if (!is.null(object$cat_schema)) object$cat_schema else applied_ind$cat_schema
  res$train <- .fill_missing_features(res$train, features, cat_schema = cs)
  res$train[, features, with = FALSE]
}

#' Apply engineered features from an ensemble of recipes
#'
#' @param object An evo_ensemble object
#' @param newdata A data.frame or data.table
#' @param ... Additional arguments
#' @return A data.table containing the combined engineered features across
#'   all active recipes in the ensemble.
#' @export
predict.evo_ensemble <- function(object, newdata, ...) {
  if (is.null(object$active_recipes) || length(object$active_recipes) == 0) {
    stop("No active recipes available in evo_ensemble object.")
  }

  env_st <- .resolve_predict_threads_env(object, list(...))
  if (!is.null(env_st)) on.exit(restore_core_env(env_st), add = TRUE)

  dt_base <- shallow_copy_dt(data.table::as.data.table(newdata))
  out_dt <- shallow_copy_dt(dt_base)
  all_features <- character(0)
  ens_state_cache <- new.env(hash = TRUE, parent = emptyenv())
  ens_preds_cache <- new.env(hash = TRUE, parent = emptyenv())

  for (name in names(object$active_recipes)) {
    ind_i <- object$active_recipes[[name]]
    dt_i <- shallow_copy_dt(out_dt)
    res_i <- apply_individual(ind_i, dt_i, val_data = NULL, target_col = NULL,
                              allow_prune = TRUE, state_cache = ens_state_cache, full_data = NULL,
                              preds_cache_map = ens_preds_cache)
    sub_dt <- res_i$train
    new_cols <- setdiff(names(sub_dt), names(out_dt))
    if (length(new_cols) > 0) {
      for (col in new_cols) {
        data.table::set(out_dt, j = col, value = sub_dt[[col]])
      }
    }
    feats_i <- extract_individual_features(res_i$ind, target_col = object$target_col, unique = TRUE)
    all_features <- union(all_features, feats_i)
  }

  combined_cat_schema <- NULL
  if (!is.null(object$active_cat_schemas) && length(object$active_cat_schemas) > 0L) {
    all_cat_names <- character(0L)
    all_cat_levels <- list()
    for (cs_entry in object$active_cat_schemas) {
      if (!is.null(cs_entry) && !is.null(cs_entry$names)) {
        all_cat_names <- union(all_cat_names, cs_entry$names)
      }
      if (!is.null(cs_entry) && !is.null(cs_entry$levels)) {
        for (nm in names(cs_entry$levels)) {
          if (is.null(all_cat_levels[[nm]])) {
            all_cat_levels[[nm]] <- cs_entry$levels[[nm]]
          }
        }
      }
    }
    if (length(all_cat_names) > 0L || length(all_cat_levels) > 0L) {
      combined_cat_schema <- list(names = all_cat_names, levels = all_cat_levels)
    }
  }
  out_dt <- .fill_missing_features(out_dt, all_features, cat_schema = combined_cat_schema)
  out_dt[, all_features, with = FALSE]
}

#' Predict target values using the fully evolved model or ensemble
#'
#' @param object An evo_recipe or evo_ensemble object containing trained model(s)
#' @param newdata A data.frame or data.table to make predictions on
#' @param ... Additional arguments (currently unused)
#' @return For binary classification and regression tasks a numeric vector of
#'   predictions.  For multiclass tasks a numeric matrix with one column per
#'   class (columns named after class levels).
#' @examples
#' \donttest{
#' data(mtcars)
#' df <- mtcars
#' df$am <- as.integer(df$am)
#'
#' recipe <- evolve_features(
#'   data = df,
#'   target_col = "am",
#'   task = "classification",
#'   evaluator = "xgboost",
#'   generations = 2,
#'   pop_size = 2,
#'   cv_folds = 2,
#'   seed = 42,
#'   verbose = FALSE
#' )
#'
#' # Get model predictions
#' predictions <- predict_model(recipe, df[1:5, ])
#' print(predictions)
#' }
#' @export
predict_model <- function(object, newdata, ...) {
  UseMethod("predict_model")
}

#' @rdname predict_model
#' @param bag_folds Optional logical. When \code{TRUE} (the default if \code{object} was
#'   trained with \code{bag_folds = TRUE}), averages predictions across the stored K-fold
#'   models rather than using only the single full-data refit model.
#' @export
predict_model.evo_recipe <- function(object, newdata, bag_folds = NULL, ...) {
  if (is.null(object$best_model) && (is.null(object$fold_models) || length(object$fold_models) == 0)) {
    stop("No model was trained or saved during evolution.")
  }

  user_args <- list(...)
  resolved_th <- resolve_param_aliases(user_args)$threads
  th <- if (!is.null(resolved_th)) {
    as.integer(resolved_th)
  } else if (!is.null(object$threads)) {
    as.integer(object$threads)
  } else {
    default_threads()
  }
  user_args[c("threads", "nthreads", "nthread", "num_threads", "n_jobs")] <- NULL

  use_bag <- if (!is.null(bag_folds)) isTRUE(bag_folds) else (isTRUE(object$bag_folds) || !is.null(object$fold_models))
  if (!use_bag && is.null(object$best_model) && !is.null(object$fold_models) && length(object$fold_models) > 0L) {
    warning("No full-data 'best_model' stored (fit_full_model = FALSE); falling back to bagged fold_models.", call. = FALSE)
    use_bag <- TRUE
  }
  if (use_bag && !is.null(object$fold_models) && length(object$fold_models) > 0) {
    preds <- .predict_fold_models_bag(
      fold_models = object$fold_models,
      dt_input = shallow_copy_dt(data.table::as.data.table(newdata)),
      target_col = object$target_col,
      task = object$task,
      classes = object$classes,
      threads = th,
      user_args = user_args
    )
    if (!is.null(object$calibrator)) {
      preds <- apply_post_calibrator(preds, object$calibrator)
    }
    return(preds)
  }

  # Step 1: Evolve features for newdata (zero-copy shallow column selection)
  env_st <- .resolve_predict_threads_env(object, list(threads = th))
  if (!is.null(env_st)) on.exit(restore_core_env(env_st), add = TRUE)
  ind <- object$best_individual
  dt_input <- shallow_copy_dt(data.table::as.data.table(newdata))
  res <- apply_individual(ind, dt_input, val_data = NULL, target_col = NULL, allow_prune = TRUE)
  applied_ind <- res$ind
  features <- extract_individual_features(applied_ind, target_col = object$target_col, unique = TRUE)
  cs <- if (!is.null(object$cat_schema)) object$cat_schema else applied_ind$cat_schema
  res$train <- .fill_missing_features(res$train, features, cat_schema = cs)
  features_dt <- .shallow_select_dt(res$train, features)

  # Step 2: Convert to clean numeric matrix
  x_new <- .sanitize_feature_matrix(features_dt, threads = th, cat_schema = cs)
  
  # Step 3: Run prediction
  evaluator_entry <- get_evaluator(object$evaluator)
  preds <- do.call(evaluator_entry$predict_func, c(
    list(model = object$best_model, x_new = x_new, task = object$task, threads = th),
    user_args
  ))
  if (!is.null(object$target_transform_state)) {
    preds <- .invert_target_transform(
      preds,
      object$target_transform_state,
      use_smearing = !identical(object$use_smearing, FALSE)
    )
  }
  
  if (!is.null(object$classes)) {
    preds <- format_multiclass_predictions(preds, object$classes)
  }

  if (!is.null(object$calibrator)) {
    preds <- apply_post_calibrator(preds, object$calibrator)
  }

  preds
}

#' @rdname predict_model
#' @export
predict_model.evo_ensemble <- function(object, newdata, bag_folds = NULL, ...) {
  has_active_models <- !is.null(object$active_models) && length(object$active_models) > 0
  has_active_folds <- !is.null(object$active_fold_models) && length(object$active_fold_models) > 0
  if (!has_active_models && !has_active_folds) {
    stop("No active models available in evo_ensemble object.")
  }

  weights <- object$weights
  active_names <- names(weights[abs(weights) > 1e-12])
  if (length(active_names) == 0) {
    stop("No active island models with positive weights found in evo_ensemble.")
  }

  user_args <- list(...)
  resolved_th <- resolve_param_aliases(user_args)$threads
  th <- if (!is.null(resolved_th)) {
    as.integer(resolved_th)
  } else if (!is.null(object$threads)) {
    as.integer(object$threads)
  } else {
    default_threads()
  }
  user_args[c("threads", "nthreads", "nthread", "num_threads", "n_jobs")] <- NULL

  use_bag <- if (!is.null(bag_folds)) isTRUE(bag_folds) else (isTRUE(object$bag_folds) || !is.null(object$active_fold_models))
  dt_base <- shallow_copy_dt(data.table::as.data.table(newdata))
  ens_preds_cache <- new.env(hash = TRUE, parent = emptyenv())
  preds_list <- vector("list", length(active_names))
  names(preds_list) <- active_names

  for (name in active_names) {
    ind_i <- object$active_recipes[[name]]
    mod_i <- object$active_models[[name]]
    eval_i <- if (!is.null(object$active_evaluators[[name]])) object$active_evaluators[[name]] else object$evaluator

    if (identical(eval_i, "precomputed_oof")) {
      tp_i <- if (!is.null(mod_i)) mod_i$test_preds else NULL
      if (is.null(tp_i)) {
        stop(sprintf("Precomputed OOF ensemble member '%s' has no stored test predictions.", name), call. = FALSE)
      }
      if (NROW(tp_i) != nrow(dt_base)) {
        stop(sprintf("Precomputed OOF member '%s' has %d test predictions but newdata has %d rows.",
                     name, NROW(tp_i), nrow(dt_base)), call. = FALSE)
      }
      preds_i <- tp_i
    } else if ((use_bag || is.null(mod_i)) && !is.null(object$active_fold_models) &&
        !is.null(object$active_fold_models[[name]]) &&
        length(object$active_fold_models[[name]]) > 0) {
      if (!use_bag && is.null(mod_i)) {
        warning(sprintf("No full-data model stored for ensemble member '%s'; falling back to bagged fold_models.", name), call. = FALSE)
      }
      preds_i <- .predict_fold_models_bag(
        fold_models = object$active_fold_models[[name]],
        dt_input = dt_base,
        target_col = object$target_col,
        task = object$task,
        classes = NULL,
        threads = th,
        user_args = user_args,
        preds_cache_map = ens_preds_cache
      )
    } else {
      evaluator_entry <- get_evaluator(eval_i)

      dt_i <- shallow_copy_dt(dt_base)
      res_i <- apply_individual(ind_i, dt_i, val_data = NULL, target_col = NULL,
                                allow_prune = TRUE, state_cache = NULL, full_data = NULL,
                                preds_cache_map = ens_preds_cache)
      applied_ind <- res_i$ind

      features <- extract_individual_features(applied_ind, target_col = object$target_col, unique = TRUE)
      cs_i <- if (!is.null(object$active_cat_schemas[[name]])) {
        object$active_cat_schemas[[name]]
      } else if (is.list(mod_i) && !is.null(mod_i$cat_schema)) {
        mod_i$cat_schema
      } else {
        NULL
      }
      res_i$train <- .fill_missing_features(res_i$train, features, cat_schema = cs_i)
      feat_dt <- .shallow_select_dt(res_i$train, features)
      x_new <- .sanitize_feature_matrix(feat_dt, threads = th, cat_schema = cs_i)

      preds_i <- do.call(evaluator_entry$predict_func, c(
        list(model = mod_i, x_new = x_new, task = object$task, threads = th),
        user_args
      ))
      if (!is.null(object$active_target_transforms) && !is.null(object$active_target_transforms[[name]])) {
        tt_entry <- object$active_target_transforms[[name]]
        preds_i <- .invert_target_transform(
          preds_i,
          tt_entry$state,
          use_smearing = !identical(tt_entry$use_smearing, FALSE)
        )
      }
    }

    if (!is.null(object$classes)) {
      preds_i <- format_multiclass_predictions(preds_i, object$classes)
    }

    if (isTRUE(object$rank_average)) {
      ecdf_entry <- if (!is.null(object$rank_ecdfs)) {
        if (!is.null(object$rank_ecdfs[[as.character(name)]])) {
          object$rank_ecdfs[[as.character(name)]]
        } else {
          object$rank_ecdfs[[as.character(which(active_names == name))]]
        }
      } else {
        NULL
      }
      if (!is.null(ecdf_entry)) {
        if (is.matrix(preds_i) && is.list(ecdf_entry)) {
          for (k in seq_len(ncol(preds_i))) {
            preds_i[, k] <- ecdf_entry[[k]](preds_i[, k])
          }
        } else if (is.function(ecdf_entry)) {
          preds_i <- as.numeric(ecdf_entry(preds_i))
        }
      } else {
        preds_i <- rank_transform_predictions(preds_i)
      }
      if (!is.null(object$classes)) {
        preds_i <- format_multiclass_predictions(preds_i, object$classes)
      }
    }

    preds_list[[name]] <- preds_i
  }

  eff_space <- if (!is.null(object$stack_space)) object$stack_space else "prob"
  active_w <- weights[active_names]
  weighted_preds <- .blend_ensemble_preds(preds_list, active_w, stack_space = eff_space, intercept = object$intercept)

  if (!is.null(object$residual_blender)) {
    weighted_preds <- .predict_residual_blender(object$residual_blender, weighted_preds, dt_base, preds_list = preds_list)
  }

  if (!is.null(object$calibrator) && !isTRUE(object$rank_average)) {
    weighted_preds <- apply_post_calibrator(weighted_preds, object$calibrator)
  }

  weighted_preds
}

#' @rdname predict_model
#' @export
predict_model.evo_competition_run <- function(object, newdata, bag_folds = NULL, ...) {
  if (!is.data.frame(newdata) || nrow(newdata) < 1L) {
    stop("'newdata' must be a data.frame or data.table with at least 1 row.", call. = FALSE)
  }
  spec <- object$inference_spec
  if (is.null(spec) || is.null(object$final_model)) {
    stop("This evo_competition_run object does not contain a complete inference_spec or final_model.", call. = FALSE)
  }

  if (isTRUE(spec$has_external_oof) && inherits(object$final_model, "evo_ensemble")) {
    act_nms <- names(object$final_model$weights[abs(object$final_model$weights) > 1e-12])
    for (nm in act_nms) {
      if (identical(object$final_model$active_evaluators[[nm]], "precomputed_oof")) {
        mod_i <- object$final_model$active_models[[nm]]
        tp_i <- if (!is.null(mod_i)) mod_i$test_preds else NULL
        if (is.null(tp_i) || NROW(tp_i) != nrow(newdata)) {
          stop(sprintf(
            "Cannot score arbitrary 'newdata' (%d rows) because active external_oof member '%s' has %d stored test predictions.",
            nrow(newdata), nm, if (is.null(tp_i)) 0L else NROW(tp_i)
          ), call. = FALSE)
        }
      }
    }
  }

  user_args <- list(...)
  resolved_th <- resolve_param_aliases(user_args)$threads
  th <- if (!is.null(resolved_th)) {
    as.integer(resolved_th)
  } else if (!is.null(object$final_model$threads)) {
    as.integer(object$final_model$threads)
  } else {
    default_threads()
  }
  eff_bag <- if (!is.null(bag_folds)) isTRUE(bag_folds) else isTRUE(object$bag_folds)

  raw_cols <- spec$raw_features
  keep_raw <- intersect(unique(c(raw_cols, spec$aux_cols)), names(newdata))
  new_dt <- shallow_copy_dt(.shallow_select_dt(data.table::as.data.table(newdata), keep_raw))
  new_dt <- .apply_raw_schema(new_dt, spec$raw_col_schema)

  tf_obj <- spec$stage3_transformer
  new_mega <- if (!is.null(tf_obj)) {
    data.table::as.data.table(stats::predict(tf_obj, newdata = new_dt, threads = th))
  } else {
    shallow_copy_dt(new_dt)
  }

  if (!is.null(spec$stage3_dae_spec) && isTRUE(spec$stage3_dae_spec$model$valid)) {
    dspec <- spec$stage3_dae_spec
    if (all(dspec$input_cols %in% names(new_dt))) {
      x_dae_new <- .extract_numeric_matrix(new_dt, dspec$input_cols)
      z_dae_new <- rcpp_dae_transform(dspec$model, x_dae_new, include_recon_error = TRUE, threads = th)
      if (is.matrix(z_dae_new) && ncol(z_dae_new) == length(dspec$out_cols)) {
        for (dj in seq_along(dspec$out_cols)) {
          data.table::set(new_mega, j = dspec$out_cols[dj], value = as.numeric(z_dae_new[, dj]))
        }
      }
    }
  }

  if (!is.null(spec$stage2b_genes) && length(spec$stage2b_genes) > 0L) {
    for (g2b in spec$stage2b_genes) {
      t_def <- evo_transformers[[g2b$transformer_name]]
      if (!is.null(t_def) && all(g2b$input_cols %in% names(new_mega))) {
        v2b <- tryCatch(t_def$apply_func(new_mega, g2b, g2b$state), error = function(e) NULL)
        if (!is.null(v2b) && length(v2b) == nrow(new_mega)) {
          data.table::set(new_mega, j = g2b$output_col, value = v2b)
        }
      }
    }
  }

  for (aux_col in spec$aux_cols) {
    if (!is.null(aux_col) && nzchar(aux_col) && aux_col %in% names(new_dt) && !aux_col %in% names(new_mega)) {
      new_mega[[aux_col]] <- new_dt[[aux_col]]
    }
  }

  mega_cols <- spec$mega_features
  missing_mega <- setdiff(mega_cols, names(new_mega))
  if (length(missing_mega) > 0L) {
    n_new <- nrow(new_mega)
    for (mc in missing_mega) {
      def_v <- if (!is.null(spec$mega_defaults[[mc]])) spec$mega_defaults[[mc]] else 0.0
      new_mega[, (mc) := rep(def_v, n_new)]
    }
  }
  extra_mega <- setdiff(names(new_mega), mega_cols)
  if (length(extra_mega) > 0L) {
    new_mega[, (extra_mega) := NULL]
  }
  data.table::setcolorder(new_mega, mega_cols)

  predict_model(object$final_model, new_mega, bag_folds = eff_bag, threads = th, ...)
}
