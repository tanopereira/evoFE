# Helper to prepare NA-free ranger inputs (zero-copy numeric matrix fast path, factor DF when cats exist)
.ranger_prepare_input <- function(x, cat_info = NULL, state = NULL, threads = 1L) {
  p <- ncol(x)
  if (is.null(state)) {
    in_names <- colnames(x)
    if (is.null(in_names) || length(in_names) != p) {
      in_names <- paste0("V", seq_len(p))
    } else {
      in_names <- make.unique(in_names)
    }
    cat_cols <- if (!is.null(cat_info$cols)) cat_info$cols else integer(0L)
    if (length(cat_cols) == 0L) {
      imp <- .impute_and_col_stats(x, compute_sd = FALSE, threads = threads)
      mat <- imp$mat
      if (is.null(colnames(mat)) || !identical(colnames(mat), in_names)) {
        colnames(mat) <- in_names
      }
      return(list(
        data = mat,
        state = list(
          has_cats = FALSE,
          in_names = in_names,
          num_means = imp$col_means,
          p_in = p
        )
      ))
    }

    num_cols <- setdiff(seq_len(p), cat_cols)
    num_means <- numeric(0L)
    x_num <- NULL
    if (length(num_cols) > 0L) {
      imp <- .impute_and_col_stats(x[, num_cols, drop = FALSE], compute_sd = FALSE, threads = threads)
      num_means <- imp$col_means
      x_num <- imp$mat
    }

    cs_levels <- if (!is.null(cat_info$schema$levels)) cat_info$schema$levels else NULL
    cat_specs <- vector("list", length(cat_cols))
    cols_list <- vector("list", p)
    names(cols_list) <- in_names

    num_pos <- 0L
    cat_pos <- 0L
    for (j in seq_len(p)) {
      idx_c <- match(j, cat_cols)
      if (is.na(idx_c)) {
        num_pos <- num_pos + 1L
        cols_list[[j]] <- x_num[, num_pos]
      } else {
        cat_pos <- cat_pos + 1L
        k_orig <- cat_info$cardinalities[idx_c]
        nm_j <- in_names[j]
        lv_entry <- if (!is.null(cs_levels) && !is.null(names(cs_levels)) && nm_j %in% names(cs_levels)) {
          cs_levels[[nm_j]]
        } else if (!is.null(cs_levels) && idx_c <= length(cs_levels)) {
          cs_levels[[idx_c]]
        } else {
          NULL
        }
        lv <- if (!is.null(lv_entry) && length(lv_entry) >= k_orig) {
          as.character(lv_entry[seq_len(k_orig)])
        } else {
          paste0("L", seq_len(k_orig))
        }
        lv_full <- if (".__NA__" %in% lv) lv else c(lv, ".__NA__")
        na_code <- match(".__NA__", lv_full)
        code <- suppressWarnings(as.integer(floor(x[, j])))
        bad <- is.na(code) | code < 1L | code > k_orig
        if (any(bad)) code[bad] <- na_code
        cols_list[[j]] <- structure(code, levels = lv_full, class = "factor")
        cat_specs[[cat_pos]] <- list(col = j, k_orig = k_orig, lv_full = lv_full, na_code = na_code)
      }
    }
    df_out <- as.data.frame(cols_list, optional = TRUE, stringsAsFactors = FALSE)
    return(list(
      data = df_out,
      state = list(
        has_cats = TRUE,
        in_names = in_names,
        num_cols = num_cols,
        num_means = num_means,
        cat_cols = cat_cols,
        cat_specs = cat_specs,
        p_in = p
      )
    ))
  }

  # Predict time
  if (!isTRUE(state$has_cats)) {
    imp <- .impute_and_col_stats(x, means = state$num_means, compute_sd = FALSE, threads = threads)
    mat <- imp$mat
    if (ncol(mat) == length(state$in_names)) {
      colnames(mat) <- state$in_names
    }
    return(mat)
  }

  x_num <- if (length(state$num_cols) > 0L) {
    .impute_and_col_stats(x[, state$num_cols, drop = FALSE], means = state$num_means, compute_sd = FALSE, threads = threads)$mat
  } else {
    NULL
  }
  cols_list <- vector("list", state$p_in)
  names(cols_list) <- state$in_names
  num_pos <- 0L
  for (j in seq_len(state$p_in)) {
    idx_c <- match(j, state$cat_cols)
    if (is.na(idx_c)) {
      num_pos <- num_pos + 1L
      cols_list[[j]] <- x_num[, num_pos]
    } else {
      spec <- state$cat_specs[[idx_c]]
      code <- suppressWarnings(as.integer(floor(x[, j])))
      bad <- is.na(code) | code < 1L | code > spec$k_orig
      if (any(bad)) code[bad] <- spec$na_code
      cols_list[[j]] <- structure(code, levels = spec$lv_full, class = "factor")
    }
  }
  as.data.frame(cols_list, optional = TRUE, stringsAsFactors = FALSE)
}

# Format ranger predictions identically across validation and test paths
.format_ranger_preds <- function(raw_p, n_rows, task, levels_target = NULL) {
  if (identical(task, "regression")) {
    return(as.numeric(raw_p))
  }
  p_mat <- as.matrix(raw_p)
  if (nrow(p_mat) != n_rows && ncol(p_mat) == n_rows) {
    p_mat <- t(p_mat)
  }
  if (identical(task, "classification")) {
    if ("1" %in% colnames(p_mat)) {
      return(as.numeric(p_mat[, "1"]))
    }
    return(if (ncol(p_mat) >= 2L) as.numeric(p_mat[, 2L]) else as.numeric(p_mat[, 1L]))
  }
  out <- matrix(0.0, nrow = n_rows, ncol = length(levels_target))
  colnames(out) <- levels_target
  common <- intersect(colnames(p_mat), levels_target)
  if (length(common) > 0L) {
    out[, common] <- p_mat[, common, drop = FALSE]
  }
  .normalize_multiclass_probs(out, n_rows = n_rows, num_class = length(levels_target), col_names = levels_target)
}

# 10. Ranger Extra-Trees Random Forest Evaluator (Python-free)
register_evaluator(
  "ranger",
  train_func = function(x_train, y_train, x_val = NULL, task = "regression",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    if (!requireNamespace("ranger", quietly = TRUE)) {
      stop("The 'ranger' package is required to use the 'ranger' evaluator.")
    }
    extra_params <- list(...)
    .warn_ignored_offsets(extra_params, "ranger")
    compute_imp <- !isFALSE(extra_params$compute_importances)
    threads <- max(1L, .resolve_eval_threads(extra_params, threads))

    num_trees <- max(1L, as.integer(.pick_first_param(
      extra_params,
      c("num.trees", "nrounds", "num_rounds", "n_rounds", "num_round", "nround",
        "iterations", "n_iterations", "epochs", "n_epochs"),
      nrounds
    )))

    if (!isTRUE(extra_params$.pre_sanitized)) {
      x_train <- .sanitize_feature_matrix(x_train, threads = threads)
    }
    cs <- attr(x_train, "cat_schema", exact = TRUE)
    orig_names <- colnames(x_train)
    if (!isTRUE(extra_params$.pre_sanitized)) {
      x_val <- .sanitize_feature_matrix(x_val, threads = threads, cat_schema = cs, feature_names = orig_names)
    } else if (!is.null(x_val) && !is.null(orig_names)) {
      x_val <- .align_feature_columns(x_val, orig_names)
    }

    cat_info <- .resolve_cat_cols(x_train, extra_args = extra_params, cat_schema = cs)
    prep_tr <- .ranger_prepare_input(x_train, cat_info = cat_info, threads = threads)
    x_tr_prep <- prep_tr$data
    prep_state <- prep_tr$state
    x_va_prep <- if (!is.null(x_val)) .ranger_prepare_input(x_val, state = prep_state, threads = threads) else NULL

    p_in <- ncol(x_train)
    sw <- .resolve_sample_weights(extra_params, n_train = nrow(x_train))

    # Degeneracy check for classification/multiclass
    if (task %in% c("classification", "multiclass")) {
      target <- .realmlp_prepare_target(y_train, task, num_class)
      u_obs <- unique(target$y_num[!is.na(target$y_num)])
      if (length(u_obs) < 2L) {
        single_cls <- if (length(u_obs) == 1L) u_obs[1L] else 0.0
        wrapped <- list(
          is_degenerate = TRUE,
          degenerate_class = single_cls,
          task = task,
          levels_target = as.character(target$levels_target),
          num_class = target$num_classes_int,
          prep_state = prep_state,
          cat_schema = cs,
          feature_names = orig_names,
          threads = threads
        )
        preds <- NULL
        if (!is.null(x_va_prep)) {
          n_va <- nrow(x_va_prep)
          if (task == "classification") {
            preds <- rep(if (single_cls >= 0.5) 1.0 else 0.0, n_va)
          } else {
            k <- max(2L, length(target$levels_target))
            preds <- matrix(0.0, nrow = n_va, ncol = k)
            colnames(preds) <- as.character(target$levels_target)
            col_i <- max(1L, min(k, as.integer(single_cls) + 1L))
            preds[, col_i] <- 1.0
          }
        }
        imp <- if (compute_imp) stats::setNames(numeric(p_in), orig_names) else NULL
        return(list(model = wrapped, predictions = preds, importances = imp))
      }
      if (task == "classification") {
        levels_target <- c("0", "1")
        y_fit <- factor(as.character(as.integer(target$y_num >= 0.5)), levels = levels_target)
        prob_flag <- TRUE
      } else {
        levels_target <- as.character(target$levels_target)
        y_fit <- droplevels(factor(levels_target[as.integer(target$y_num) + 1L], levels = levels_target))
        prob_flag <- TRUE
      }
    } else {
      levels_target <- NULL
      y_fit <- as.numeric(y_train)
      prob_flag <- FALSE
    }

    splitrule <- as.character(.pick_first_param(extra_params, "splitrule", "extratrees"))
    mtry_val <- if (!is.null(extra_params$mtry) && is.numeric(extra_params$mtry) && is.finite(extra_params$mtry)) {
      as.integer(extra_params$mtry)
    } else if (!is.null(extra_params$mtry_ratio) && is.numeric(extra_params$mtry_ratio) && is.finite(extra_params$mtry_ratio)) {
      as.integer(round(as.numeric(extra_params$mtry_ratio) * p_in))
    } else {
      NULL
    }
    if (!is.null(mtry_val)) {
      mtry_val <- max(1L, min(p_in, mtry_val))
    }

    seed_val <- as.integer(.pick_first_param(extra_params, "seed", 42L))

    ranger_args <- list(
      x = x_tr_prep,
      y = y_fit,
      num.trees = num_trees,
      splitrule = splitrule,
      probability = prob_flag,
      importance = if (compute_imp) "impurity" else "none",
      save.memory = FALSE,
      num.threads = threads,
      seed = seed_val,
      verbose = is_learner_verbose(extra_params$verbose)
    )
    if (!is.null(mtry_val)) ranger_args$mtry <- mtry_val
    if (!is.null(sw)) ranger_args$case.weights <- sw
    if (length(cat_info$cols) > 0L) {
      ranger_args$respect.unordered.factors <- as.character(
        .pick_first_param(extra_params, "respect.unordered.factors", "order")
      )
    }
    if (!is.null(extra_params$min.node.size) && is.numeric(extra_params$min.node.size) && is.finite(extra_params$min.node.size)) {
      ranger_args$min.node.size <- max(1L, as.integer(extra_params$min.node.size))
    }
    if (!is.null(extra_params$sample.fraction) && is.numeric(extra_params$sample.fraction) && is.finite(extra_params$sample.fraction)) {
      ranger_args$sample.fraction <- min(1.0, max(1e-3, as.numeric(extra_params$sample.fraction)))
    }
    if (identical(splitrule, "extratrees") && !is.null(extra_params$num.random.splits) &&
        is.numeric(extra_params$num.random.splits) && is.finite(extra_params$num.random.splits)) {
      ranger_args$num.random.splits <- max(1L, as.integer(extra_params$num.random.splits))
    }
    if (!is.null(extra_params$replace)) {
      ranger_args$replace <- .parse_bool_flag(extra_params$replace, default = TRUE)
    }
    if (!is.null(extra_params$max.depth) && is.numeric(extra_params$max.depth) && is.finite(extra_params$max.depth)) {
      ranger_args$max.depth <- max(0L, as.integer(extra_params$max.depth))
    }

    fit <- do.call(ranger::ranger, ranger_args)

    preds <- if (!is.null(x_va_prep)) {
      raw_p <- stats::predict(fit, data = x_va_prep, num.threads = threads, verbose = FALSE)$predictions
      .format_ranger_preds(raw_p, nrow(x_va_prep), task, levels_target)
    } else {
      NULL
    }

    imp <- if (compute_imp) {
      tryCatch({
        ri <- ranger::importance(fit)
        out_imp <- numeric(p_in)
        if (length(ri) == p_in) {
          out_imp <- as.numeric(ri)
        } else if (!is.null(names(ri))) {
          idx <- match(prep_state$in_names, names(ri))
          ok <- !is.na(idx)
          out_imp[ok] <- as.numeric(ri[idx[ok]])
        }
        if (!is.null(orig_names)) names(out_imp) <- orig_names
        out_imp
      }, error = function(e) NULL)
    } else {
      NULL
    }

    wrapped <- list(
      ranger_fit = fit,
      task = task,
      levels_target = levels_target,
      prep_state = prep_state,
      cat_schema = cs,
      feature_names = orig_names,
      threads = threads
    )
    list(model = wrapped, predictions = preds, importances = imp)
  },
  predict_func = function(model, x_new, task, ...) {
    if (!requireNamespace("ranger", quietly = TRUE)) {
      stop("The 'ranger' package is required to use the 'ranger' evaluator.")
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
    x_san <- .sanitize_feature_matrix(x_new, threads = n_threads, cat_schema = model$cat_schema, feature_names = model$feature_names)
    x_prep <- .ranger_prepare_input(x_san, state = model$prep_state, threads = n_threads)
    n_rows <- nrow(x_prep)

    if (isTRUE(model$is_degenerate)) {
      if (identical(task, "classification")) {
        return(rep(if (model$degenerate_class >= 0.5) 1.0 else 0.0, n_rows))
      }
      k <- max(2L, length(model$levels_target))
      out <- matrix(0.0, nrow = n_rows, ncol = k)
      if (!is.null(model$levels_target)) colnames(out) <- model$levels_target
      col_i <- max(1L, min(k, as.integer(model$degenerate_class) + 1L))
      out[, col_i] <- 1.0
      return(out)
    }

    raw_p <- stats::predict(model$ranger_fit, data = x_prep, num.threads = n_threads, verbose = FALSE)$predictions
    .format_ranger_preds(raw_p, n_rows, task, model$levels_target)
  },
  traits = list(is_tree = TRUE, iteration_param = "num.trees", scale_iterations_with_data = FALSE)
)

