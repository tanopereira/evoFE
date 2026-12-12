#' Global environment for registered model evaluators
#'
#' @return An \code{environment} containing registered model evaluators.
#' @export
evo_evaluators <- new.env(parent = emptyenv())


# Internal helper to unify SHAP values across models
.extract_shap_importances <- function(sh, num_feats, feature_names) {
  if (length(dim(sh)) == 3) {
    # 3D Array: [N, num_classes, num_feats + 1] (CatBoost/XGBoost Multiclass)
    sh_feats <- sh[, , 1:num_feats, drop = FALSE]
    imp <- colMeans(rowSums(aperm(abs(sh_feats), c(1L, 3L, 2L)), dims = 2L))
  } else if (length(dim(sh)) == 2) {
    if (ncol(sh) == num_feats + 1) {
      # 2D Matrix: [N, num_feats + 1] (Regression/Binary)
      sh_feats <- sh[, 1:num_feats, drop = FALSE]
      imp <- colMeans(abs(sh_feats))
    } else {
      # 2D Matrix: [N, (num_feats + 1) * num_classes] (LightGBM Multiclass)
      num_classes <- ncol(sh) / (num_feats + 1)
      imp <- numeric(num_feats)
      for (c in seq_len(num_classes)) {
        cols <- (c - 1) * (num_feats + 1) + seq_len(num_feats)
        sh_feats <- sh[, cols, drop = FALSE]
        imp <- imp + colMeans(abs(sh_feats))
      }
    }
  } else {
    imp <- numeric(num_feats)
  }
  stats::setNames(as.numeric(imp), feature_names)
}
#' Register a model evaluator
#'
#' @param name Name of the evaluator.
#' @param train_func Function to train the model. Must accept \code{x_train},
#'   \code{y_train}, \code{x_val}, \code{task}, \code{threads}, \code{num_class},
#'   and any additional parameters, and return a list with \code{model},
#'   \code{predictions}, and \code{importances}.
#' @param predict_func Function to make predictions. Must accept \code{model},
#'   \code{x_new}, \code{task}, and any additional parameters, and return a
#'   vector or matrix of predictions.
#' @param base_evaluator Optional character name of the base registered model.
#' @param cleanup_func Optional function to clean up model resources/states after evaluation.
#' @return Invisible NULL. Called for the side effect of registering the evaluator in \code{evo_evaluators}.
#' @importFrom lightgbm lgb.train
#' @importFrom xgboost xgb.train
#' @examples
#' # Register a simple mock evaluator
#' register_evaluator(
#'   "mock_eval",
#'   train_func = function(x_train, y_train, x_val = NULL,
#'                         task = "regression", ...) {
#'     list(
#'       model = list(weights = colMeans(x_train)),
#'       predictions = if (!is.null(x_val)) rowMeans(x_val) else NULL,
#'       importances = stats::setNames(
#'         rep(1, ncol(x_train)), colnames(x_train)
#'       )
#'     )
#'   },
#'   predict_func = function(model, x_new, task, ...) {
#'     rowMeans(x_new)
#'   }
#' )
#'
#' # Verify it is registered
#' exists("mock_eval", envir = evo_evaluators)
#' @param traits Optional named list of evaluator capabilities/traits.
#' @return Invisible entry list. Called for the side effect of registering the evaluator in \code{evo_evaluators}.
#' @export
register_evaluator <- function(name, train_func, predict_func, base_evaluator = NULL, cleanup_func = NULL, traits = list()) {
  entry <- list(
    train_func = train_func,
    predict_func = predict_func,
    base_evaluator = base_evaluator,
    cleanup_func = cleanup_func,
    traits = traits,
    is_tuned = !is.null(base_evaluator) && is.character(base_evaluator) && length(base_evaluator) == 1 && nzchar(base_evaluator) && base_evaluator != name
  )
  assign(name, entry, envir = evo_evaluators)
  invisible(entry)
}

#' Check if an Evaluator is Registered
#'
#' @param name Character name of the evaluator.
#' @return Logical scalar indicating if the evaluator is present in \code{evo_evaluators}.
#' @export
has_evaluator <- function(name) {
  if (missing(name) || is.null(name) || !is.character(name) || length(name) != 1 || is.na(name)) {
    return(FALSE)
  }
  exists(name, envir = evo_evaluators)
}

#' List All Registered Evaluators
#'
#' @return Character vector of names of registered evaluators.
#' @export
list_evaluators <- function() {
  names(evo_evaluators)
}

#' Retrieve a Registered Model Evaluator
#'
#' @param name Character name of the evaluator.
#' @return List containing evaluator entry components (\code{train_func},
#'   \code{predict_func}, \code{base_evaluator}, \code{cleanup_func}, \code{traits}).
#' @export
get_evaluator <- function(name) {
  if (missing(name) || is.null(name) || !is.character(name) || length(name) != 1 || is.na(name) || !exists(name, envir = evo_evaluators)) {
    stop(sprintf("Model '%s' is not registered in evo_evaluators. Registered models: %s",
                 if (missing(name) || is.null(name) || length(name) == 0 || is.na(name)) "" else name,
                 paste(names(evo_evaluators), collapse = ", ")))
  }
  get(name, envir = evo_evaluators)
}

#' Get Base Evaluator Name
#'
#' Resolves tuner wrappers to find their underlying base evaluator name.
#'
#' @param evaluator Character name or evaluator list object.
#' @return Character name of the base evaluator (or the original evaluator name if not tuned).
#' @export
get_base_evaluator <- function(evaluator) {
  if (is.list(evaluator) && !is.null(evaluator$base_evaluator)) {
    return(evaluator$base_evaluator)
  }
  if (is.character(evaluator) && length(evaluator) == 1 && !is.na(evaluator) && has_evaluator(evaluator)) {
    ev <- get_evaluator(evaluator)
    if (!is.null(ev$base_evaluator)) return(ev$base_evaluator)
    return(evaluator)
  }
  evaluator
}

#' Recursively Unwrap Wrapped or Tuned Evaluators
#'
#' Resolves tuning or wrapping layers to find the canonical base evaluator name.
#'
#' @param evaluator Character name of evaluator or tuner.
#' @return Character name of the base evaluator.
#' @export
unwrap_evaluator <- function(evaluator) {
  if (!is.character(evaluator) || length(evaluator) != 1 || is.na(evaluator)) {
    return(evaluator)
  }
  curr <- evaluator
  visited <- character(0)
  while (is.character(curr) && length(curr) == 1 && !is.na(curr) && has_evaluator(curr) && !(curr %in% visited)) {
    visited <- c(visited, curr)
    entry <- get_evaluator(curr)
    if (!is.null(entry$base_evaluator) && is.character(entry$base_evaluator) &&
        length(entry$base_evaluator) == 1 && !is.na(entry$base_evaluator) &&
        entry$base_evaluator != curr) {
      curr <- entry$base_evaluator
    } else {
      break
    }
  }
  curr
}

#' Check if an Evaluator is Tuned / Wrapped
#'
#' @param evaluator Character name or evaluator list object.
#' @return Logical scalar TRUE if evaluator wraps a base evaluator via tuning.
#' @export
is_tuned_evaluator <- function(evaluator) {
  if (is.list(evaluator) && !is.null(evaluator$base_evaluator)) {
    return(TRUE)
  }
  if (is.character(evaluator) && length(evaluator) == 1 && !is.na(evaluator) && has_evaluator(evaluator)) {
    ev <- get_evaluator(evaluator)
    return(!is.null(ev$base_evaluator) && ev$base_evaluator != evaluator)
  }
  FALSE
}

#' Expand Per-Evaluator Extra Arguments Map for Multi-Evaluator Runs
#'
#' @param evaluator Character name of the active evaluator for the current island/model.
#' @param extra_args Named list of extra arguments (may contain \code{evaluator_extra_args}).
#' @return Updated \code{extra_args} with \code{evaluator_extra_args} stripped and matching entries merged.
#' @keywords internal
#' @noRd
.expand_evaluator_extra_args <- function(evaluator, extra_args) {
  if (is.null(extra_args) || !is.list(extra_args) || is.null(extra_args$evaluator_extra_args)) {
    return(extra_args)
  }
  ev_map <- extra_args$evaluator_extra_args
  extra_args$evaluator_extra_args <- NULL
  if (!is.list(ev_map) || length(ev_map) == 0L) {
    return(extra_args)
  }
  ev_spec <- if (is.character(evaluator) && length(evaluator) == 1L && evaluator %in% names(ev_map)) {
    ev_map[[evaluator]]
  } else if (is.character(evaluator) && length(evaluator) == 1L) {
    base_ev <- get_base_evaluator(evaluator)
    if (base_ev %in% names(ev_map)) {
      ev_map[[base_ev]]
    } else if (!is.null(names(ev_map))) {
      map_bases <- vapply(names(ev_map), get_base_evaluator, character(1L))
      match_idx <- which(map_bases == base_ev)
      if (length(match_idx) > 0L) ev_map[[match_idx[1L]]] else NULL
    } else {
      NULL
    }
  } else {
    NULL
  }
  if (is.list(ev_spec) && length(ev_spec) > 0L) {
    for (k in names(ev_spec)) {
      if (is.null(extra_args[[k]]) || identical(k, "verbose")) {
        extra_args[[k]] <- ev_spec[[k]]
      }
    }
  }
  extra_args
}

#' Merge Base and Extra Argument Lists for do.call Without Duplicate Formals
#'
#' Preserves unnamed positional arguments in \code{base_args} while appending
#' named arguments from \code{extra_args} that are not already present in
#' \code{names(base_args)} (and allowing \code{verbose = FALSE} in
#' \code{extra_args} to silence \code{base_args$verbose}).
#'
#' @param base_args List of explicit positional and named arguments.
#' @param extra_args List of additional named arguments.
#' @return Combined argument list free of duplicate argument names.
#' @keywords internal
#' @noRd
.merge_call_args <- function(base_args, extra_args) {
  if (is.null(extra_args) || length(extra_args) == 0L) {
    return(base_args)
  }
  base_names <- names(base_args)
  if (is.null(base_names)) {
    base_names <- rep("", length(base_args))
  }
  extra_names <- names(extra_args)
  for (i in seq_along(extra_args)) {
    nm <- if (!is.null(extra_names)) extra_names[i] else ""
    if (!is.na(nm) && nzchar(nm)) {
      if (nm %in% base_names) {
        if (identical(nm, "verbose") && isFALSE(extra_args[[i]])) {
          base_args[[nm]] <- FALSE
        }
      } else {
        base_args[[nm]] <- extra_args[[i]]
        base_names <- c(base_names, nm)
      }
    } else {
      base_args <- c(base_args, list(extra_args[[i]]))
      base_names <- c(base_names, "")
    }
  }
  base_args
}

#' Resolve Tuned Evaluator and Merge Pre-Tuned Hyperparameters
#'
#' When an individual has already been tuned (non-empty \code{best_params}),
#' unwraps the tunable evaluator to its base model and merges \code{best_params}
#' into \code{extra_args} so post-evolution re-evaluations (tournaments, OOF
#' harmonization, holdout scoring, and final refits) never re-run Bayesian
#' optimization from scratch.
#'
#' @param evaluator Character name of evaluator or tuner.
#' @param best_params Optional named list of pre-tuned hyperparameters.
#' @param extra_args List of additional arguments to pass to the evaluator.
#' @param always_unwrap Logical. If TRUE, unwraps \code{evaluator} even when
#'   \code{best_params} is empty (used for holdout and final full-data refits).
#' @return A list with \code{evaluator} and \code{extra_args}.
#' @keywords internal
#' @noRd
resolve_tuned_evaluator <- function(evaluator, best_params = NULL, extra_args = list(), always_unwrap = FALSE) {
  extra_args <- .expand_evaluator_extra_args(evaluator, as.list(extra_args))
  has_params <- !is.null(best_params) && length(best_params) > 0
  list(
    evaluator = if (always_unwrap || has_params) unwrap_evaluator(evaluator) else evaluator,
    extra_args = if (has_params) utils::modifyList(extra_args, as.list(best_params)) else extra_args
  )
}

#' Resolve Tuned Counterpart for a Base or Tuned Evaluator
#' @param ev Character evaluator or tuner name.
#' @param tune Character tuning tier: \code{"none"}, \code{"tabarena"}, or \code{"mbo"}.
#' @return Character evaluator name.
#' @keywords internal
#' @noRd
.resolve_tuned_counterpart <- function(ev, tune = c("none", "tabarena", "mbo")) {
  tune <- match.arg(tune)
  if (tune == "none") return(ev)
  base_ev <- get_base_evaluator(ev)
  if (tune == "tabarena") {
    cand <- paste0(base_ev, "_tabarena")
    if (has_evaluator(cand)) cand else {
      warning(sprintf("TabArena tuner '%s' not registered; falling back to '%s'.", cand, base_ev))
      base_ev
    }
  } else {
    cand <- paste0(base_ev, "_mbo")
    if (has_evaluator(cand)) cand else {
      warning(sprintf("MBO tuner '%s' not registered; falling back to '%s'.", cand, base_ev))
      base_ev
    }
  }
}

#' Check if an Evaluator is Tree-Based
#'
#' Inspects the traits of the evaluator (or its unwrapped base evaluator) to determine
#' if it is a tree-based algorithm (e.g. LightGBM, XGBoost, CatBoost).
#'
#' @param evaluator Character name or evaluator list object.
#' @return Logical scalar TRUE if tree-based, FALSE otherwise.
#' @export
is_tree_evaluator <- function(evaluator) {
  if (is.list(evaluator)) {
    if (!is.null(evaluator$traits) && !is.null(evaluator$traits$is_tree)) {
      return(isTRUE(evaluator$traits$is_tree))
    }
    if (!is.null(evaluator$base_evaluator)) {
      return(is_tree_evaluator(evaluator$base_evaluator))
    }
    return(FALSE)
  }
  if (!is.character(evaluator) || length(evaluator) != 1 || is.na(evaluator)) {
    return(FALSE)
  }
  base_name <- unwrap_evaluator(evaluator)
  if (has_evaluator(base_name)) {
    ev <- get_evaluator(base_name)
    if (!is.null(ev$traits) && !is.null(ev$traits$is_tree)) {
      return(isTRUE(ev$traits$is_tree))
    }
  }
  grepl("lightgbm|xgboost|catboost", tolower(evaluator))
}

#' Check Whether an Evaluator Should Scale Iterations With Dataset Size
#'
#' Inspects the traits of the evaluator (or its unwrapped base evaluator) to determine
#' whether validation iterations/rounds should scale with dataset size on full-data refit.
#'
#' @param evaluator Character name or evaluator list object.
#' @return Logical scalar TRUE when validation iterations should scale with data size.
#' @keywords internal
#' @noRd
.evaluator_scales_iterations <- function(evaluator) {
  if (is.list(evaluator)) {
    if (!is.null(evaluator$traits) && !is.null(evaluator$traits$scale_iterations_with_data)) {
      return(isTRUE(evaluator$traits$scale_iterations_with_data))
    }
    if (!is.null(evaluator$base_evaluator)) {
      return(.evaluator_scales_iterations(evaluator$base_evaluator))
    }
    return(is_tree_evaluator(evaluator))
  }
  if (!is.character(evaluator) || length(evaluator) != 1L || is.na(evaluator)) {
    return(FALSE)
  }
  base_name <- unwrap_evaluator(evaluator)
  if (has_evaluator(base_name)) {
    ev <- get_evaluator(base_name)
    if (!is.null(ev$traits) && !is.null(ev$traits$scale_iterations_with_data)) {
      return(isTRUE(ev$traits$scale_iterations_with_data))
    }
  }
  is_tree_evaluator(evaluator)
}

#' Check Whether an Evaluator Belongs to the TabWeave Family
#' @keywords internal
#' @noRd
.is_tabweave_evaluator <- function(evaluator) {
  if (!is.character(evaluator) || length(evaluator) != 1L || is.na(evaluator)) {
    return(FALSE)
  }
  base_ev <- unwrap_evaluator(evaluator)
  is.character(base_ev) && length(base_ev) == 1L && !is.na(base_ev) &&
    (identical(base_ev, "tabweave") || grepl("^tabweave_v0\\.[1-5]$", base_ev))
}

#' Check Whether an Evaluator Is Standalone GLT
#'
#' @param evaluator Character name of evaluator.
#' @return Logical scalar.
#' @keywords internal
#' @noRd
.is_glt_evaluator <- function(evaluator) {
  if (!is.character(evaluator) || length(evaluator) != 1L || is.na(evaluator)) {
    return(FALSE)
  }
  identical(unwrap_evaluator(evaluator), "glt")
}

#' Scale Evaluator Iterations with Dataset Size
#'
#' Scales tree-based iteration/round counts proportionally when moving from validation fold
#' to the full dataset during final model fitting.
#'
#' @param evaluator Character name or evaluator list object.
#' @param iters Integer initial number of iterations (e.g. \code{best_iteration}).
#' @param train_size Optional numeric size of training partition.
#' @param total_size Optional numeric total dataset size.
#' @param factor Optional numeric explicit scaling factor (defaults to \code{total_size / train_size}).
#' @return Integer scaled iterations, or original \code{iters} if not scaled.
#' @export
scale_evaluator_iterations <- function(evaluator, iters, train_size = NULL, total_size = NULL, factor = NULL) {
  if (is.null(iters) || is.na(iters) || !is.numeric(iters) || iters <= 0) return(iters)
  
  if (is.null(factor)) {
    if (!is.null(train_size) && !is.null(total_size) &&
        is.numeric(train_size) && is.numeric(total_size) &&
        train_size > 0 && total_size > train_size) {
      factor <- as.numeric(total_size) / as.numeric(train_size)
    } else {
      factor <- 1.0
    }
  }
  
  if (factor <= 1.0) return(as.integer(iters))
  
  should_scale <- .evaluator_scales_iterations(evaluator)
  
  if (should_scale) {
    as.integer(max(1L, round(iters * factor)))
  } else {
    as.integer(iters)
  }
}

# --- Register Default Evaluators ---

.evaluator_control_params <- c(
  "verbose", "metric", "best_params", "y_val", "mbo_iters", "mbo_init_design",
  "mbo_folds", "mbo_infill_opt", "tune_strategy", "mbo_design",
  "bhbo_min_folds", "bhbo_budget_folds", "bhbo_explore_frac", "bhbo_time_limit",
  "bhbo_keep_top_k", "active_folds", "early_stopping_rounds", "early_stopping_round",
  "early_stop_round", "early_stopping", "od_wait", "od_type", "od_pval", "fold_data",
  "bag_folds", "supervised_stage4", "evaluator_extra_args",
  "realmlp_device", "n_cycles", "realmlp_n_cycles", "realmlp_lr",
  "realmlp_epochs", "realmlp_seed", "realmlp_verbose", "hidden_dim", "stop_epoch",
  "nthread", "nthreads", "num_threads", "n_jobs", "threads",
  "nrounds", "num_rounds", "n_rounds", "num_round", "nround", "epochs",
  "n_epochs", "iterations", "n_iterations", "seed",
  "init_score", "base_margin", "baseline", "offset", "train_offset",
  "val_init_score", "val_base_margin", "val_baseline", "val_offset", "offset_val",
  "newoffset", "new_base_margin",
  "cat_schema", "cat_cols", "cat_cardinalities", "enable_categorical",
  "use_cv", "s", "lm_s", "evofe_threads", "num_iteration",
  "tabm_epochs", "tabm_lr", "tabm_k", "tabm_hidden_dim", "tabm_n_blocks",
  "tabm_dropout", "tabm_weight_decay", "tabm_seed", "tabm_verbose",
  "k_ensemble", "d_block", "n_blocks",
  "dropout", "num_emb", "n_bins", "d_embedding", "d_cat", "lr", "weight_decay",
  "batch_size", "lr_warmup_frac",
  "l2_leaf_reg", "rsm", "bagging_temperature", "bootstrap_type",
  "random_strength", "border_count",
  "nn_verbose", "nn_layers", "nn_units", "nn_dropout", "nn_learning_rate",
  "l2_reg", "relax", "standardize", "type.measure", "nfolds",
  "n_knots", "degree", "include_linear", "max_cat_levels",
  "approx_method", "feature_map", "n_components", "n_features", "sigma",
  "kernel", "max_irls_iter", "irls_tol",
  "mtry", "mtry_ratio", "num.trees", "splitrule", "min.node.size", "sample.fraction",
  "num.random.splits", "respect.unordered.factors", "save.memory", "replace",
  "max.depth", "compute_importances", ".pre_sanitized", "retain_fold_models",
  "tabweave_stage", "stage", "tabweave_seed", "tabweave_verbose",
  "use_ts_refinement", "tree_lr", "trunk_lr", "lambda_level", "colsample",
  "min_child_cnt", "enable_regime_gain", "regime_alpha", "serializable",
  "preset", "k_folds", "time_limit_sec", "surrogate_mode",
  "min_split_t2", "colsample_bynode", "nystrom_bw_mult",
  "direct_hidden_dim", "k_pathways", "nn_wd_mult", "nn_dropout_mult",
  "obv_depth", "obv_rounds",
  "n_landmarks", "top_k", "tangent_dim", "emb_dim", "max_steps",
  "metric_lr", "lambda_0", "bw_mult", "max_cliffs", "n_heads",
  "glm_alpha", "glm_s", "precomputed_model", "val_preds",
  "weights", "sample_weight", "sample_weights", "adv_weights", "obs_weights"
)

# Warn callers when native offsets are supplied to evaluators that ignore them
.warn_ignored_offsets <- function(extra_params, evaluator_name) {
  if (is.null(extra_params) || length(extra_params) == 0L) return(invisible(NULL))
  for (k in c(.OFFSET_TRAIN_KEYS, .OFFSET_VAL_KEYS)) {
    if (!is.null(extra_params[[k]])) {
      warning(sprintf(
        "Evaluator '%s' does not support native offsets/init_score/base_margin; supplied offset arguments are ignored.",
        evaluator_name
      ), call. = FALSE)
      break
    }
  }
  invisible(NULL)
}

# Combine raw margin predictions with offset and apply link inverse
.apply_raw_margin_offset <- function(raw_preds, offset_vec, task, n_rows, num_class = NULL) {
  if (task == "regression") {
    return(as.numeric(raw_preds) + as.numeric(offset_vec))
  }
  if (task == "classification") {
    return(stats::plogis(as.numeric(raw_preds) + as.numeric(offset_vec)))
  }
  raw_mat <- if (is.matrix(raw_preds)) {
    raw_preds
  } else {
    matrix(as.numeric(raw_preds), nrow = as.integer(n_rows), ncol = as.integer(num_class))
  }
  z <- raw_mat + offset_vec
  row_max <- z[cbind(seq_len(nrow(z)), max.col(z, ties.method = "first"))]
  ez <- exp(z - row_max)
  ez / rowSums(ez)
}

# Build dense numeric + bounded OHE matrix for RFF (zero-copy when purely numeric)
.build_categorical_ohe_or_matrix <- function(x, cat_schema = NULL, state = NULL,
                                             max_cat_levels = 32L, threads = 1L) {
  n <- nrow(x)
  if (is.null(state)) {
    p_in <- ncol(x)
    cat_info <- .resolve_cat_cols(x, cat_schema = cat_schema)
    if (length(cat_info$cols) == 0L) {
      return(list(
        matrix = x,
        col_group = seq_len(p_in),
        state = list(cat_cols = integer(0L), p_in = p_in)
      ))
    }
    max_cat_levels <- max(1L, as.integer(max_cat_levels))
    num_cols <- setdiff(seq_len(p_in), cat_info$cols)
    num_means <- numeric(0L)
    if (length(num_cols) > 0L) {
      imp <- .impute_and_col_stats(x[, num_cols, drop = FALSE], compute_sd = FALSE, threads = threads)
      num_means <- imp$col_means
      x_num <- imp$mat
    } else {
      x_num <- matrix(0.0, nrow = n, ncol = 0L)
    }

    cat_specs <- list()
    ohe_widths <- integer(length(cat_info$cols))
    for (i in seq_along(cat_info$cols)) {
      sel <- .select_top_cat_codes(x[, cat_info$cols[i]], cat_info$cardinalities[i], max_cat_levels)
      ohe_widths[i] <- sel$K_keep + 1L
      cat_specs[[i]] <- list(orig_col = cat_info$cols[i], K_keep = sel$K_keep, keep_codes = sel$keep_codes)
    }
    total_cols <- length(num_cols) + sum(ohe_widths)
    out <- matrix(0.0, nrow = n, ncol = total_cols)
    if (length(num_cols) > 0L) {
      out[, seq_along(num_cols)] <- x_num
    }
    col_group <- integer(total_cols)
    if (length(num_cols) > 0L) col_group[seq_along(num_cols)] <- num_cols

    offset <- length(num_cols)
    for (i in seq_along(cat_specs)) {
      cs <- cat_specs[[i]]
      w <- cs$K_keep + 1L
      if (n > 0L) {
        code <- .map_cat_codes(x[, cs$orig_col], cs$K_keep, cs$keep_codes)
        out[cbind(seq_len(n), offset + code)] <- 1.0
      }
      col_group[(offset + 1L):(offset + w)] <- cs$orig_col
      offset <- offset + w
    }

    return(list(
      matrix = out,
      col_group = col_group,
      state = list(
        p_in = p_in,
        num_cols = num_cols,
        num_means = num_means,
        cat_cols = cat_info$cols,
        cat_specs = cat_specs,
        total_cols = total_cols,
        col_group = col_group
      )
    ))
  }

  if (length(state$cat_cols) == 0L) {
    return(x)
  }
  out <- matrix(0.0, nrow = n, ncol = state$total_cols)
  if (length(state$num_cols) > 0L) {
    x_num <- .impute_and_col_stats(
      x[, state$num_cols, drop = FALSE],
      means = state$num_means,
      compute_sd = FALSE,
      threads = threads
    )$mat
    out[, seq_along(state$num_cols)] <- x_num
  }
  offset <- length(state$num_cols)
  for (cs in state$cat_specs) {
    w <- cs$K_keep + 1L
    if (n > 0L) {
      code <- .map_cat_codes(x[, cs$orig_col], cs$K_keep, cs$keep_codes)
      out[cbind(seq_len(n), offset + code)] <- 1.0
    }
    offset <- offset + w
  }
  out
}

# Shared parameter alias helper for new evaluators
# Exact lookup for glmnet regularization selection parameter (`lm_s` or `s`).
# Uses `[[` instead of `$` so R list partial matching never resolves `s` to `seed`.
.pick_glmnet_s <- function(extra_params, default = "lambda.min") {
  for (k in c("s", "lm_s")) {
    val <- extra_params[[k]]
    if (!is.null(val) &&
        length(val) == 1L &&
        (is.character(val) || (is.numeric(val) && is.finite(val)))) {
      return(val)
    }
  }
  default
}

.pick_first_param <- function(extra_params, keys, default = NULL) {
  for (k in keys) {
    v <- extra_params[[k]]
    if (!is.null(v) && length(v) > 0L) return(v)
  }
  default
}

.resolve_eval_threads <- function(extra_params, default = default_threads()) {
  as.integer(.pick_first_param(
    extra_params,
    c("threads", "nthreads", "nthread", "num_threads", "n_jobs"),
    default
  ))
}

# Map expanded basis/OHE importances back to original input columns
.aggregate_grouped_importances <- function(raw_imp, col_group, p_in, in_names = NULL) {
  imp_orig <- numeric(p_in)
  if (!is.null(raw_imp) && length(raw_imp) == length(col_group) && length(raw_imp) > 0L) {
    rs <- rowsum(abs(as.numeric(raw_imp)), group = col_group, reorder = FALSE)
    idx_g <- suppressWarnings(as.integer(rownames(rs)))
    valid_g <- !is.na(idx_g) & idx_g >= 1L & idx_g <= p_in
    imp_orig[idx_g[valid_g]] <- as.numeric(rs[valid_g, 1L])
  }
  if (!is.null(in_names) && length(in_names) == p_in) {
    names(imp_orig) <- in_names
  }
  imp_orig
}

# Precomputed OOF / Test Predictor Evaluator (used by as_oof_recipe() for zero-cost stacking)
register_evaluator(
  "precomputed_oof",
  train_func = function(x_train, y_train, x_val = NULL, task = "regression",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    extra <- list(...)
    list(
      model = extra$precomputed_model,
      predictions = extra$val_preds,
      importances = NULL
    )
  },
  predict_func = function(model, x_new, task, ...) {
    if (is.null(model) || is.null(model$test_preds)) {
      stop("precomputed_oof model has no stored predictions for new data.", call. = FALSE)
    }
    model$test_preds
  },
  traits = list(is_tree = FALSE, iteration_param = NULL, scale_iterations_with_data = FALSE)
)

