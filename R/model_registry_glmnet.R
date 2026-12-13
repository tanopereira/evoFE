## 4. LM/GLM Evaluator (Penalized)
# Vectorized / metric-aware lambda selection from a single glmnet validation path
.select_glmnet_val_lambda <- function(p_all, lambdas, y_val, y_levels, task,
                                      metric_arg, cm_arg, s_choice, num_class, threads) {
  n_lam <- length(lambdas)
  if (n_lam <= 1L) return(1L)
  if (is.numeric(s_choice) && length(s_choice) == 1L && is.finite(s_choice)) {
    return(which.min(abs(lambdas - as.numeric(s_choice))))
  }

  use_1se <- identical(s_choice, "lambda.1se")
  cm_eff <- if (!is.null(cm_arg)) cm_arg else canonical_metric_name("default", task)

  loss_mat <- NULL
  if (!is.function(metric_arg) && identical(task, "regression") && identical(cm_eff, "rmse")) {
    yv <- as.numeric(y_val)
    loss_mat <- (p_all - yv)^2
  } else if (!is.function(metric_arg) && identical(task, "regression") && identical(cm_eff, "mae")) {
    yv <- as.numeric(y_val)
    loss_mat <- abs(p_all - yv)
  } else if (!is.function(metric_arg) && identical(task, "classification") && identical(cm_eff, "logloss")) {
    yb <- as.numeric(encode_binary_target(y_val))
    pc <- pmin(pmax(p_all, 1e-15), 1.0 - 1e-15)
    loss_mat <- -(yb * log(pc) + (1.0 - yb) * log(1.0 - pc))
  } else if (!is.function(metric_arg) && identical(task, "multiclass") && identical(cm_eff, "logloss")) {
    y_fac <- factor(y_val, levels = y_levels)
    y_idx <- as.integer(y_fac)
    n_val <- nrow(p_all)
    k_mat <- dim(p_all)[2L]
    idx_3d <- cbind(
      rep(seq_len(n_val), times = n_lam),
      rep(y_idx, times = n_lam),
      rep(seq_len(n_lam), each = n_val)
    )
    ok <- !is.na(y_idx) & y_idx >= 1L & y_idx <= k_mat
    probs <- numeric(n_val * n_lam)
    if (any(ok)) {
      probs[rep(ok, times = n_lam)] <- p_all[idx_3d[rep(ok, times = n_lam), , drop = FALSE]]
    }
    pc <- matrix(pmax(probs, 1e-15), nrow = n_val, ncol = n_lam)
    loss_mat <- -log(pc)
  }

  if (!is.null(loss_mat)) {
    mean_loss <- base::colMeans(loss_mat, na.rm = TRUE)
    mean_loss[!is.finite(mean_loss)] <- Inf
    best_idx <- which.min(mean_loss)
    if (use_1se && nrow(loss_mat) > 1L && is.finite(mean_loss[best_idx])) {
      se_min <- stats::sd(loss_mat[, best_idx], na.rm = TRUE) / sqrt(sum(is.finite(loss_mat[, best_idx])))
      if (is.finite(se_min) && se_min > 0) {
        cands <- which(mean_loss <= mean_loss[best_idx] + se_min)
        if (length(cands) > 0L) best_idx <- min(cands)
      }
    }
    return(best_idx)
  }

  scores <- numeric(n_lam)
  for (l in seq_len(n_lam)) {
    p_l <- if (identical(task, "multiclass")) {
      mat <- matrix(p_all[, , l], nrow = nrow(p_all), ncol = dim(p_all)[2L])
      colnames(mat) <- dimnames(p_all)[[2L]]
      mat
    } else {
      as.numeric(p_all[, l])
    }
    sc <- tryCatch(
      compute_metric(y_true = y_val, y_pred = p_l, task = task, metric = if (is.null(metric_arg)) "default" else metric_arg,
                     num_class = num_class, threads = threads),
      error = function(e) -Inf
    )
    scores[l] <- if (length(sc) == 1L && is.finite(sc)) sc else -Inf
  }
  which.max(scores)
}

# Strip full lambda path to the single selected lambda and drop embedded call matrices
.trim_glmnet_model <- function(fit, best_idx, alpha) {
  if (inherits(fit, "multnet")) {
    fit$a0 <- fit$a0[, best_idx, drop = FALSE]
    fit$beta <- lapply(fit$beta, function(b) b[, best_idx, drop = FALSE])
    if (!is.null(fit$dfmat)) fit$dfmat <- fit$dfmat[, best_idx, drop = FALSE]
    fit$dim <- c(nrow(fit$beta[[1L]]), 1L)
  } else {
    fit$a0 <- fit$a0[best_idx]
    fit$beta <- fit$beta[, best_idx, drop = FALSE]
    fit$dim <- c(nrow(fit$beta), 1L)
  }
  fit$df <- fit$df[best_idx]
  fit$lambda <- fit$lambda[best_idx]
  fit$dev.ratio <- fit$dev.ratio[best_idx]
  fit$call <- call("glmnet", alpha = alpha)
  fit
}

# Pad observed-class glmnet probability matrices or 3D arrays back to full class schema
.pad_glmnet_multiclass_probs <- function(p_obj, obs_levels, full_levels, n_rows) {
  if (is.null(full_levels) || length(full_levels) == 0L) {
    if (length(dim(p_obj)) == 3L) return(p_obj)
    return(.normalize_multiclass_probs(p_obj, n_rows = n_rows))
  }
  k_full <- length(full_levels)
  pos <- match(as.character(obs_levels), as.character(full_levels))
  if (length(dim(p_obj)) == 3L) {
    if (dim(p_obj)[2L] == k_full && !anyNA(pos) && identical(pos, seq_len(k_full))) {
      dimnames(p_obj)[[2L]] <- as.character(full_levels)
      return(p_obj)
    }
    n_lam <- dim(p_obj)[3L]
    out_3d <- array(0.0, dim = c(n_rows, k_full, n_lam), dimnames = list(NULL, as.character(full_levels), NULL))
    ok <- which(!is.na(pos) & pos >= 1L & pos <= k_full)
    if (length(ok) > 0L) {
      out_3d[, pos[ok], ] <- p_obj[, ok, , drop = FALSE]
    }
    return(out_3d)
  }
  p_mat <- if (is.matrix(p_obj)) p_obj else matrix(as.numeric(p_obj), nrow = n_rows)
  if (ncol(p_mat) == k_full && !anyNA(pos) && identical(pos, seq_len(k_full))) {
    return(.normalize_multiclass_probs(p_mat, n_rows = n_rows, num_class = k_full, col_names = full_levels))
  }
  out <- matrix(0.0, nrow = n_rows, ncol = k_full)
  ok <- which(!is.na(pos) & pos >= 1L & pos <= k_full & seq_along(pos) <= ncol(p_mat))
  if (length(ok) > 0L) {
    out[, pos[ok]] <- p_mat[, ok, drop = FALSE]
  }
  .normalize_multiclass_probs(out, n_rows = n_rows, num_class = k_full, col_names = full_levels)
}

# Shared Penalized Linear (glmnet) Core (used by lm and spline_lm)
.glmnet_fit_core <- function(x_train, y_train, x_val = NULL, task = "regression",
                             threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
  if (!requireNamespace("glmnet", quietly = TRUE)) {
    stop("The 'glmnet' package is required for the penalized lm evaluator.")
  }

  extra_params <- list(...)
  if (!is.null(extra_params[["threads"]])) threads <- as.integer(extra_params[["threads"]])
  if (!is.null(extra_params[["nthreads"]])) threads <- as.integer(extra_params[["nthreads"]])
  if (!is.null(extra_params[["nthread"]])) threads <- as.integer(extra_params[["nthread"]])
  if (!is.null(extra_params[["num_threads"]])) threads <- as.integer(extra_params[["num_threads"]])
  if (!is.null(extra_params[["n_jobs"]])) threads <- as.integer(extra_params[["n_jobs"]])

  compute_imp <- !isFALSE(extra_params[["compute_importances"]])
  is_sparse <- inherits(x_train, "sparseMatrix")
  cs <- attr(x_train, "cat_schema", exact = TRUE)
  if (is_sparse) {
    x_mat <- x_train
    col_means <- numeric(0L)
    if (compute_imp) {
      n_r <- nrow(x_mat)
      mu_sp <- Matrix::colMeans(x_mat)
      ex2_sp <- Matrix::colSums(x_mat^2)
      sd_x <- sqrt(pmax(0.0, (ex2_sp - n_r * (mu_sp^2)) / max(1.0, n_r - 1.0)))
      sd_x[!is.finite(sd_x) | sd_x <= 0] <- 1.0
    } else {
      sd_x <- numeric(0L)
    }
    val_mat <- if (!is.null(x_val)) x_val else NULL
  } else {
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
    imp_tr <- .impute_and_col_stats(x_train, compute_sd = compute_imp, threads = threads)
    x_mat <- imp_tr$mat
    col_means <- imp_tr$col_means
    sd_x <- imp_tr$col_sds
    if (!is.null(colnames(x_mat))) names(col_means) <- colnames(x_mat)
    val_mat <- if (!is.null(x_val)) {
      .impute_and_col_stats(x_val, means = col_means, compute_sd = FALSE, threads = threads)$mat
    } else {
      NULL
    }
  }

  all_feats <- colnames(x_mat)
  y_val <- extra_params[["y_val"]]

  alpha <- if (!is.null(extra_params[["alpha"]]) && is.numeric(extra_params[["alpha"]]) && is.finite(extra_params[["alpha"]])) {
    min(max(as.numeric(extra_params[["alpha"]]), 0.0), 1.0)
  } else {
    0.5
  }

  s_choice <- .pick_glmnet_s(extra_params, default = "lambda.min")

  lambda_val <- if (!is.null(extra_params[["lambda"]]) && is.numeric(extra_params[["lambda"]]) &&
                    length(extra_params[["lambda"]]) == 1L && is.finite(extra_params[["lambda"]]) &&
                    extra_params[["lambda"]] > 0) {
    as.numeric(extra_params[["lambda"]])
  } else {
    NULL
  }

  standardize <- if (!is.null(extra_params[["standardize"]]) && is.logical(extra_params[["standardize"]])) {
    isTRUE(extra_params[["standardize"]])
  } else {
    TRUE
  }
  relax <- isTRUE(extra_params[["relax"]])
  use_cv <- isTRUE(extra_params[["use_cv"]])

  metric_arg <- extra_params[["metric"]]
  cm_arg <- if (!is.null(metric_arg) && is.character(metric_arg) && length(metric_arg) == 1L) {
    canonical_metric_name(metric_arg, task)
  } else {
    NULL
  }

  type_measure <- if (!is.null(extra_params[["type.measure"]]) && is.character(extra_params[["type.measure"]])) {
    extra_params[["type.measure"]]
  } else if (!is.null(extra_params[["type_measure"]]) && is.character(extra_params[["type_measure"]])) {
    extra_params[["type_measure"]]
  } else if (task == "classification") {
    if (!is.null(cm_arg) && cm_arg == "auc") "auc" else "deviance"
  } else if (task == "regression") {
    if (!is.null(cm_arg) && cm_arg %in% c("mae", "cal_mae")) "mae" else "mse"
  } else if (task == "multiclass") {
    if (!is.null(cm_arg) && cm_arg %in% c("accuracy", "class")) "class" else "deviance"
  } else {
    "default"
  }

  sw <- .resolve_sample_weights(extra_params, n_train = nrow(x_mat))

  full_levels <- if (task == "regression") {
    NULL
  } else if (task == "classification") {
    levels(as.factor(y_train))
  } else if (is.factor(y_train)) {
    lv_f <- levels(y_train)
    if (!is.null(num_class) && length(lv_f) < as.integer(num_class)) {
      c(lv_f, paste0(".__missing_cls_", seq_len(as.integer(num_class) - length(lv_f))))
    } else {
      lv_f
    }
  } else if (!is.null(num_class) && is.numeric(y_train)) {
    nc_i <- as.integer(num_class)
    u_num <- sort(unique(stats::na.omit(y_train)))
    if (length(u_num) > 0L && all(u_num %in% seq(0L, nc_i - 1L))) {
      as.character(seq(0L, nc_i - 1L))
    } else if (length(u_num) > 0L && all(u_num %in% seq_len(nc_i))) {
      as.character(seq_len(nc_i))
    } else {
      as.character(seq(0L, nc_i - 1L))
    }
  } else {
    lv_c <- levels(as.factor(y_train))
    if (!is.null(num_class) && length(lv_c) < as.integer(num_class)) {
      c(lv_c, paste0(".__missing_cls_", seq_len(as.integer(num_class) - length(lv_c))))
    } else {
      lv_c
    }
  }

  y_fit <- if (task == "regression") {
    as.numeric(y_train)
  } else {
    droplevels(factor(as.character(y_train), levels = full_levels))
  }
  y_levels <- if (task == "regression") NULL else levels(y_fit)
  eff_nc <- if (task == "multiclass") {
    max(length(full_levels), if (!is.null(num_class)) as.integer(num_class) else 0L)
  } else {
    NULL
  }

  offs <- .resolve_offset_args(
    extra_params,
    n_train = nrow(x_mat),
    n_val = if (!is.null(val_mat)) nrow(val_mat) else NULL,
    task = task,
    num_class = eff_nc,
    target_levels = full_levels
  )
  off_tr <- offs$train
  off_va <- offs$val
  uses_offset <- !is.null(off_tr)
  if (uses_offset && task == "multiclass") {
    if (ncol(off_tr) == length(full_levels) && length(y_levels) < length(full_levels)) {
      obs_pos <- match(y_levels, full_levels)
      off_tr <- off_tr[, obs_pos, drop = FALSE]
      if (!is.null(off_va) && ncol(off_va) == length(full_levels)) {
        off_va <- off_va[, obs_pos, drop = FALSE]
      }
    }
    if (ncol(off_tr) != length(y_levels)) {
      stop(sprintf("Multiclass offset columns (%d) must match observed/full classes (%d).", ncol(off_tr), length(full_levels)))
    }
    colnames(off_tr) <- y_levels
    if (!is.null(off_va)) colnames(off_va) <- y_levels
  }
  if (uses_offset && !is.null(val_mat) && is.null(off_va)) {
    off_va <- if (task == "multiclass") {
      m <- matrix(0.0, nrow = nrow(val_mat), ncol = length(y_levels))
      colnames(m) <- y_levels
      m
    } else {
      numeric(nrow(val_mat))
    }
  }

  # Degeneracy checks: single-class targets, constant regression targets, or 0 features
  u_train <- unique(y_train[!is.na(y_train)])
  is_const_reg <- (task == "regression") && (length(unique(y_train[is.finite(y_train)])) < 2L)
  is_single_cls <- (task %in% c("classification", "multiclass")) && (length(y_levels) < 2L)
  if (is_single_cls || is_const_reg || ncol(x_mat) == 0L) {
    single_class <- if (length(u_train) >= 1L) u_train[1] else 0
    reg_const <- if (any(is.finite(y_train))) mean(y_train[is.finite(y_train)]) else 0.0
    model <- list(
      is_degenerate = TRUE,
      degenerate_class = single_class,
      degenerate_reg = reg_const,
      task = task,
      col_means = col_means,
      feature_names = all_feats,
      s = s_choice,
      num_class = eff_nc,
      uses_offset = uses_offset,
      offset_levels = y_levels,
      full_levels = full_levels,
      cat_schema = cs,
      is_sparse = is_sparse,
      call = call("glmnet", alpha = alpha)
    )
    preds <- NULL
    if (!is.null(val_mat)) {
      if (task == "regression") {
        preds <- rep(reg_const, nrow(val_mat))
        if (uses_offset) preds <- preds + as.numeric(off_va)
      } else if (task == "classification") {
        pred_val <- if (as.character(single_class) %in% c("1", "true", "TRUE")) 1.0 else 0.0
        preds <- rep(pred_val, nrow(val_mat))
      } else {
        k <- if (!is.null(eff_nc) && eff_nc > 0L) eff_nc else 2L
        preds <- matrix(0.0, nrow = nrow(val_mat), ncol = k)
        if (!is.null(full_levels) && length(full_levels) == k) colnames(preds) <- full_levels
        cls_pos <- if (!is.null(full_levels)) match(as.character(single_class), as.character(full_levels)) else NA_integer_
        if (!is.na(cls_pos) && cls_pos >= 1L && cls_pos <= k) {
          col_idx <- cls_pos
        } else {
          cls_idx <- suppressWarnings(as.integer(as.character(single_class)))
          col_idx <- if (!is.na(cls_idx) && cls_idx >= 0L && cls_idx < k) cls_idx + 1L else if (!is.na(cls_idx) && cls_idx == k) k else 1L
        }
        preds[, col_idx] <- 1.0
      }
    }
    importances <- if (!compute_imp) {
      NULL
    } else if (!is.null(all_feats)) {
      stats::setNames(rep(0, length(all_feats)), all_feats)
    } else {
      numeric(0L)
    }
    return(list(model = model, predictions = preds, importances = importances, col_means = col_means))
  }

  is_single_col <- (ncol(x_mat) == 1L)
  fit_mat <- if (is_single_col) cbind(x_mat, .__dummy__ = 0.0) else x_mat
  if (is_single_col && !is.null(val_mat)) val_mat <- cbind(val_mat, .__dummy__ = 0.0)

  # Protect glmnet binomial/multinomial from singleton classes (count == 1) via half-weight duplication
  fit_mat_eff <- fit_mat
  y_fit_eff <- y_fit
  off_tr_eff <- off_tr
  sw_eff <- sw
  if (task %in% c("classification", "multiclass")) {
    cls_cnt <- tabulate(y_fit, nbins = length(y_levels))
    if (any(cls_cnt == 1L)) {
      dup_rows <- which(as.integer(y_fit) %in% which(cls_cnt == 1L))
      if (length(dup_rows) > 0L) {
        fit_mat_eff <- rbind(fit_mat, fit_mat[dup_rows, , drop = FALSE])
        y_fit_eff <- factor(c(as.character(y_fit), as.character(y_fit[dup_rows])), levels = y_levels)
        if (!is.null(off_tr)) {
          off_tr_eff <- if (is.matrix(off_tr)) {
            rbind(off_tr, off_tr[dup_rows, , drop = FALSE])
          } else {
            c(off_tr, off_tr[dup_rows])
          }
        }
        base_w <- if (is.null(sw)) rep(1.0, nrow(fit_mat)) else as.numeric(sw)
        base_w[dup_rows] <- 0.5 * base_w[dup_rows]
        sw_eff <- c(base_w, base_w[dup_rows])
      }
    }
  }

  family_str <- switch(task,
    regression = "gaussian",
    classification = "binomial",
    multiclass = "multinomial",
    stop(sprintf("Unsupported task '%s' for glmnet.", task))
  )

  preds <- NULL
  best_lambda <- NULL
  s_extract <- s_choice
  muffle_small_class_warn <- function(expr) {
    withCallingHandlers(
      expr,
      warning = function(w) {
        if (grepl("fewer than 8", conditionMessage(w), fixed = TRUE)) {
          invokeRestart("muffleWarning")
        }
      }
    )
  }

  if (!is.null(lambda_val) && !isTRUE(relax)) {
    # Case A: scalar lambda supplied (e.g. MBO trial) -> single glmnet fit, zero CV
    glm_args <- list(
      x = fit_mat_eff,
      y = y_fit_eff,
      family = family_str,
      alpha = alpha,
      lambda = lambda_val,
      offset = off_tr_eff,
      standardize = standardize
    )
    if (!is.null(sw_eff)) glm_args$weights <- sw_eff
    model <- muffle_small_class_warn(do.call(glmnet::glmnet, glm_args))
    model$call <- call("glmnet", alpha = alpha)
    best_lambda <- lambda_val
    s_extract <- best_lambda
    if (!is.null(val_mat)) {
      if (task == "regression") {
        preds <- as.numeric(stats::predict(model, newx = val_mat, s = best_lambda, newoffset = off_va))
      } else if (task == "classification") {
        preds <- as.numeric(stats::predict(model, newx = val_mat, s = best_lambda, type = "response", newoffset = off_va))
      } else {
        p_array <- stats::predict(model, newx = val_mat, s = best_lambda, type = "response", newoffset = off_va)
        p_raw <- matrix(p_array[, , 1L], nrow = nrow(val_mat), ncol = dim(p_array)[2L])
        obs_lv <- if (!is.null(dimnames(p_array)[[2L]])) dimnames(p_array)[[2L]] else y_levels
        preds <- .pad_glmnet_multiclass_probs(p_raw, obs_lv, full_levels, nrow(val_mat))
      }
    }
  } else if (is.null(lambda_val) && !is.null(val_mat) && !is.null(y_val) && !use_cv && !isTRUE(relax)) {
    # Case B: validation set provided -> single glmnet path, score once on val_mat, keep winning lambda
    glm_args <- list(
      x = fit_mat_eff,
      y = y_fit_eff,
      family = family_str,
      alpha = alpha,
      offset = off_tr_eff,
      standardize = standardize
    )
    if (!is.null(sw_eff)) glm_args$weights <- sw_eff
    fit <- muffle_small_class_warn(do.call(glmnet::glmnet, glm_args))
    p_all <- stats::predict(fit, newx = val_mat, type = "response", newoffset = off_va)
    if (task == "multiclass") {
      obs_lv <- if (!is.null(dimnames(p_all)[[2L]])) dimnames(p_all)[[2L]] else y_levels
      p_all <- .pad_glmnet_multiclass_probs(p_all, obs_lv, full_levels, nrow(val_mat))
    }
    best_idx <- .select_glmnet_val_lambda(
      p_all = p_all,
      lambdas = fit$lambda,
      y_val = y_val,
      y_levels = if (task == "multiclass") full_levels else y_levels,
      task = task,
      metric_arg = metric_arg,
      cm_arg = cm_arg,
      s_choice = s_choice,
      num_class = eff_nc,
      threads = threads
    )
    best_lambda <- fit$lambda[best_idx]
    s_extract <- best_lambda
    if (task == "multiclass") {
      p_raw <- matrix(p_all[, , best_idx], nrow = nrow(val_mat), ncol = dim(p_all)[2L])
      preds <- .normalize_multiclass_probs(p_raw, n_rows = nrow(val_mat), num_class = eff_nc, col_names = full_levels)
    } else {
      preds <- as.numeric(p_all[, best_idx])
    }
    model <- .trim_glmnet_model(fit, best_idx, alpha)
  } else {
    # Case C: no validation set (or use_cv / relax requested) -> cv.glmnet fallback
    nfolds <- min(5L, nrow(fit_mat_eff))
    if (!is.null(extra_params[["nfolds"]])) {
      nfolds <- min(as.integer(extra_params[["nfolds"]]), nrow(fit_mat_eff))
    }
    if (task %in% c("classification", "multiclass")) {
      min_cls <- min(tabulate(y_fit_eff, nbins = length(y_levels)))
      if (is.finite(min_cls) && min_cls >= 2L) {
        nfolds <- min(nfolds, as.integer(min_cls))
      } else {
        nfolds <- 0L
      }
    }
    if (nfolds < 3L) {
      fallback_lam <- if (!is.null(lambda_val)) lambda_val else 0.01
      glm_args <- list(
        x = fit_mat_eff,
        y = y_fit_eff,
        family = family_str,
        alpha = alpha,
        lambda = fallback_lam,
        offset = off_tr_eff,
        standardize = standardize
      )
      if (!is.null(sw_eff)) glm_args$weights <- sw_eff
      model <- muffle_small_class_warn(do.call(glmnet::glmnet, glm_args))
      model$call <- call("glmnet", alpha = alpha)
      best_lambda <- fallback_lam
      s_extract <- best_lambda
    } else {
      cv_args <- list(
        x = fit_mat_eff,
        y = y_fit_eff,
        family = family_str,
        alpha = alpha,
        nfolds = nfolds,
        type.measure = type_measure,
        offset = off_tr_eff,
        standardize = standardize
      )
      if (!is.null(sw_eff)) cv_args$weights <- sw_eff
      if (isTRUE(relax)) cv_args$relax <- TRUE
      model <- muffle_small_class_warn(do.call(glmnet::cv.glmnet, cv_args))
      model$fit.preval <- NULL
      model$call <- call("cv.glmnet", alpha = alpha)
      if (!is.null(model$glmnet.fit)) model$glmnet.fit$call <- call("glmnet", alpha = alpha)
      best_lambda <- if (is.character(s_choice) && !is.null(model[[s_choice]])) {
        as.numeric(model[[s_choice]])
      } else if (is.numeric(s_choice)) {
        as.numeric(s_choice)
      } else {
        model$lambda.min
      }
      s_extract <- s_choice
    }

    if (!is.null(val_mat)) {
      if (task == "regression") {
        preds <- as.numeric(stats::predict(model, newx = val_mat, s = s_extract, newoffset = off_va))
      } else if (task == "classification") {
        preds <- as.numeric(stats::predict(model, newx = val_mat, s = s_extract, type = "response", newoffset = off_va))
      } else {
        p_array <- stats::predict(model, newx = val_mat, s = s_extract, type = "response", newoffset = off_va)
        p_raw <- matrix(p_array[, , 1L], nrow = nrow(val_mat), ncol = dim(p_array)[2L])
        obs_lv <- if (!is.null(dimnames(p_array)[[2L]])) dimnames(p_array)[[2L]] else y_levels
        preds <- .pad_glmnet_multiclass_probs(p_raw, obs_lv, full_levels, nrow(val_mat))
      }
    }
  }

  if (compute_imp) {
    if (task == "multiclass") {
      coefs_list <- stats::coef(model, s = s_extract)
      imp_matrix <- do.call(cbind, lapply(coefs_list, function(c_mat) abs(as.numeric(c_mat)[-1L])))
      imp <- rowMeans(imp_matrix)
      names(imp) <- rownames(coefs_list[[1L]])[-1L]
    } else {
      coefs <- as.matrix(stats::coef(model, s = s_extract))
      coefs <- coefs[rownames(coefs) != "(Intercept)", , drop = FALSE]
      imp <- stats::setNames(abs(as.numeric(coefs)), rownames(coefs))
    }
    if (is_single_col) {
      imp <- imp[seq_len(ncol(x_mat))]
    }
    importances <- imp * sd_x[seq_along(imp)]
    if (!is.null(all_feats)) names(importances) <- all_feats

    if (!is.null(all_feats)) {
      missing <- setdiff(all_feats, names(importances))
      if (length(missing) > 0L) {
        importances <- c(importances, stats::setNames(rep(0, length(missing)), missing))
      }
    }
  } else {
    importances <- NULL
  }

  model$col_means <- col_means
  model$feature_names <- all_feats
  model$s <- s_choice
  model$best_lambda <- best_lambda
  model$uses_offset <- uses_offset
  model$offset_levels <- y_levels
  model$full_levels <- full_levels
  model$num_class <- eff_nc
  model$cat_schema <- cs
  model$is_sparse <- is_sparse

  list(model = model, predictions = preds, importances = importances,
       col_means = col_means, best_lambda = best_lambda)
}

.glmnet_predict_core <- function(model, x_new, task, ...) {
  if (is.null(x_new)) return(numeric(0L))
  is_sparse <- isTRUE(model$is_sparse) || inherits(x_new, "sparseMatrix")
  if (is_sparse) {
    x_mat <- x_new
    if (nrow(x_mat) == 0L || ncol(x_mat) == 0L) return(numeric(0L))
  } else {
    x_mat <- .sanitize_feature_matrix(x_new, cat_schema = model$cat_schema, feature_names = model$feature_names)
    if (is.null(x_mat) || length(x_mat) == 0L) return(numeric(0L))
  }

  extra_args <- list(...)
  n_new <- nrow(x_mat)
  full_lvls <- if (!is.null(model$full_levels)) model$full_levels else model$offset_levels
  obs_lvls <- if (!is.null(model$offset_levels)) model$offset_levels else full_lvls

  off_new <- NULL
  if (isTRUE(model$uses_offset)) {
    off_new <- .resolve_offset_args(
      extra_args,
      n_new = n_new,
      task = task,
      num_class = model$num_class,
      target_levels = full_lvls
    )$new
    if (is.null(off_new)) {
      off_new <- if (identical(task, "multiclass")) {
        k <- if (!is.null(obs_lvls)) length(obs_lvls) else if (!is.null(model$num_class)) as.integer(model$num_class) else 2L
        matrix(0.0, nrow = n_new, ncol = k)
      } else {
        numeric(n_new)
      }
    } else if (identical(task, "multiclass") && !is.null(full_lvls) && !is.null(obs_lvls) &&
               ncol(off_new) == length(full_lvls) && length(obs_lvls) < length(full_lvls)) {
      off_new <- off_new[, match(obs_lvls, full_lvls), drop = FALSE]
    }
    if (identical(task, "multiclass") && !is.null(obs_lvls) && ncol(off_new) == length(obs_lvls)) {
      colnames(off_new) <- obs_lvls
    }
  }

  if (isTRUE(model$is_degenerate)) {
    if (task == "regression") {
      base_val <- if (!is.null(model$degenerate_reg)) model$degenerate_reg else 0.0
      out <- rep(base_val, n_new)
      return(if (!is.null(off_new)) out + as.numeric(off_new) else out)
    } else if (task == "classification") {
      pred_val <- if (as.character(model$degenerate_class) %in% c("1", "true", "TRUE")) 1.0 else 0.0
      return(rep(pred_val, n_new))
    } else if (task == "multiclass") {
      k <- if (!is.null(model$num_class)) as.integer(model$num_class) else 2L
      out_mat <- matrix(0.0, nrow = n_new, ncol = k)
      if (!is.null(full_lvls) && length(full_lvls) == k) colnames(out_mat) <- full_lvls
      cls_pos <- if (!is.null(full_lvls)) match(as.character(model$degenerate_class), as.character(full_lvls)) else NA_integer_
      if (!is.na(cls_pos) && cls_pos >= 1L && cls_pos <= k) {
        col_idx <- cls_pos
      } else {
        cls_idx <- suppressWarnings(as.integer(as.character(model$degenerate_class)))
        col_idx <- if (!is.na(cls_idx) && cls_idx >= 0L && cls_idx < k) cls_idx + 1L else if (!is.na(cls_idx) && cls_idx == k) k else 1L
      }
      out_mat[, col_idx] <- 1.0
      return(out_mat)
    }
  }

  if (!is_sparse) {
    col_means <- if (!is.null(model$col_means) && length(model$col_means) == ncol(x_mat)) {
      if (!is.null(colnames(x_mat)) && !is.null(names(model$col_means)) &&
          all(colnames(x_mat) %in% names(model$col_means))) {
        model$col_means[colnames(x_mat)]
      } else {
        model$col_means
      }
    } else {
      NULL
    }
    x_mat <- .impute_and_col_stats(x_mat, means = col_means, compute_sd = FALSE)$mat
  }

  s_choice <- .pick_glmnet_s(extra_args, default = if (!is.null(model[["s"]])) model[["s"]] else "lambda.min")

  s_eval <- if (!inherits(model, "cv.glmnet") && is.character(s_choice)) {
    if (!is.null(model$best_lambda) && is.finite(model$best_lambda)) {
      model$best_lambda
    } else {
      model$lambda[1L]
    }
  } else {
    s_choice
  }

  pred_mat <- if (ncol(x_mat) == 1L) cbind(x_mat, .__dummy__ = 0.0) else x_mat
  if (task == "regression") {
    p <- if (isTRUE(model$uses_offset)) {
      stats::predict(model, newx = pred_mat, s = s_eval, newoffset = off_new)
    } else {
      stats::predict(model, newx = pred_mat, s = s_eval)
    }
    as.numeric(p)
  } else if (task == "classification") {
    p <- if (isTRUE(model$uses_offset)) {
      stats::predict(model, newx = pred_mat, s = s_eval, type = "response", newoffset = off_new)
    } else {
      stats::predict(model, newx = pred_mat, s = s_eval, type = "response")
    }
    as.numeric(p)
  } else if (task == "multiclass") {
    p_array <- if (isTRUE(model$uses_offset)) {
      stats::predict(model, newx = pred_mat, s = s_eval, type = "response", newoffset = off_new)
    } else {
      stats::predict(model, newx = pred_mat, s = s_eval, type = "response")
    }
    p_raw <- matrix(p_array[, , 1L], nrow = n_new, ncol = dim(p_array)[2L])
    obs_lv <- if (!is.null(dimnames(p_array)[[2L]])) dimnames(p_array)[[2L]] else obs_lvls
    .pad_glmnet_multiclass_probs(p_raw, obs_lv, full_lvls, n_new)
  }
}

# Build sparse numeric + top-K frequency OHE matrix for lm (returns NULL when zero cat cols)
.build_lm_ohe_design <- function(x, cat_schema = NULL, state = NULL,
                                 max_cat_levels = 64L, threads = 1L, extra_args = NULL) {
  n <- nrow(x)
  if (is.null(state)) {
    p_in <- ncol(x)
    cat_info <- .resolve_cat_cols(x, extra_args = extra_args, cat_schema = cat_schema)
    if (length(cat_info$cols) == 0L) {
      return(NULL)
    }
    max_cat_levels <- max(1L, as.integer(max_cat_levels))
    num_cols <- setdiff(seq_len(p_in), cat_info$cols)
    in_names <- colnames(x)
    if (is.null(in_names)) in_names <- paste0("V", seq_len(p_in))

    num_means <- numeric(0L)
    x_num <- if (length(num_cols) > 0L) {
      imp <- .impute_and_col_stats(x[, num_cols, drop = FALSE], compute_sd = FALSE, threads = threads)
      num_means <- imp$col_means
      imp$mat
    } else {
      matrix(0.0, nrow = n, ncol = 0L)
    }

    use_sparse <- requireNamespace("Matrix", quietly = TRUE)
    blocks <- list()
    col_group <- integer(0L)
    out_names <- character(0L)
    if (length(num_cols) > 0L) {
      blocks[[1L]] <- if (use_sparse) Matrix::Matrix(x_num, sparse = TRUE) else x_num
      col_group <- c(col_group, num_cols)
      out_names <- c(out_names, in_names[num_cols])
    }

    cat_specs <- vector("list", length(cat_info$cols))
    for (i in seq_along(cat_info$cols)) {
      j <- cat_info$cols[i]
      sel <- .select_top_cat_codes(x[, j], cat_info$cardinalities[i], max_cat_levels)
      K_keep <- sel$K_keep
      w <- K_keep + 1L
      if (use_sparse) {
        blk <- if (n > 0L) {
          code <- .map_cat_codes(x[, j], K_keep, sel$keep_codes)
          Matrix::sparseMatrix(i = seq_len(n), j = code, x = 1.0, dims = c(n, w))
        } else {
          Matrix::sparseMatrix(i = integer(0L), j = integer(0L), x = numeric(0L), dims = c(0L, w))
        }
      } else {
        blk <- matrix(0.0, nrow = n, ncol = w)
        if (n > 0L) {
          code <- .map_cat_codes(x[, j], K_keep, sel$keep_codes)
          blk[cbind(seq_len(n), code)] <- 1.0
        }
      }
      blocks[[length(blocks) + 1L]] <- blk
      col_group <- c(col_group, rep(j, w))
      out_names <- c(out_names, paste0(in_names[j], "__cat", seq_len(w)))
      cat_specs[[i]] <- list(orig_col = j, K_keep = K_keep, keep_codes = sel$keep_codes)
    }

    design <- do.call(cbind, blocks)
    if (ncol(design) > 0L) colnames(design) <- out_names
    if (!use_sparse) attr(design, "sanitized") <- TRUE

    return(list(
      matrix = design,
      state = list(
        p_in = p_in,
        in_names = in_names,
        num_cols = num_cols,
        num_means = num_means,
        cat_specs = cat_specs,
        col_group = col_group,
        out_names = out_names,
        use_sparse = use_sparse
      )
    ))
  }

  use_sparse <- isTRUE(state$use_sparse) && requireNamespace("Matrix", quietly = TRUE)
  blocks <- list()
  if (length(state$num_cols) > 0L) {
    x_num <- .impute_and_col_stats(
      x[, state$num_cols, drop = FALSE],
      means = state$num_means,
      compute_sd = FALSE,
      threads = threads
    )$mat
    blocks[[1L]] <- if (use_sparse) Matrix::Matrix(x_num, sparse = TRUE) else x_num
  }
  for (cs in state$cat_specs) {
    K_keep <- cs$K_keep
    w <- K_keep + 1L
    if (use_sparse) {
      blk <- if (n > 0L) {
        code <- .map_cat_codes(x[, cs$orig_col], K_keep, cs$keep_codes)
        Matrix::sparseMatrix(i = seq_len(n), j = code, x = 1.0, dims = c(n, w))
      } else {
        Matrix::sparseMatrix(i = integer(0L), j = integer(0L), x = numeric(0L), dims = c(0L, w))
      }
    } else {
      blk <- matrix(0.0, nrow = n, ncol = w)
      if (n > 0L) {
        code <- .map_cat_codes(x[, cs$orig_col], K_keep, cs$keep_codes)
        blk[cbind(seq_len(n), code)] <- 1.0
      }
    }
    blocks[[length(blocks) + 1L]] <- blk
  }
  design <- do.call(cbind, blocks)
  if (ncol(design) > 0L && length(state$out_names) == ncol(design)) {
    colnames(design) <- state$out_names
  }
  if (!use_sparse) attr(design, "sanitized") <- TRUE
  design
}

register_evaluator(
  "lm",
  train_func = function(x_train, y_train, x_val = NULL, task = "regression",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    extra_params <- list(...)
    threads <- max(1L, .resolve_eval_threads(extra_params, threads))

    if (inherits(x_train, "sparseMatrix")) {
      return(.glmnet_fit_core(
        x_train = x_train, y_train = y_train, x_val = x_val,
        task = task, threads = threads, num_class = num_class, nrounds = nrounds,
        ...
      ))
    }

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

    max_cat_levels <- as.integer(.pick_first_param(extra_params, "max_cat_levels", 64L))
    ohe_tr <- .build_lm_ohe_design(
      x_train,
      cat_schema = cs,
      max_cat_levels = max_cat_levels,
      threads = threads,
      extra_args = extra_params
    )
    if (is.null(ohe_tr)) {
      return(.glmnet_fit_core(
        x_train = x_train, y_train = y_train, x_val = x_val,
        task = task, threads = threads, num_class = num_class, nrounds = nrounds,
        ...
      ))
    }

    ohe_va <- if (!is.null(x_val)) {
      .build_lm_ohe_design(x_val, state = ohe_tr$state, threads = threads)
    } else {
      NULL
    }
    fit_res <- .glmnet_fit_core(
      x_train = ohe_tr$matrix, y_train = y_train, x_val = ohe_va,
      task = task, threads = threads, num_class = num_class, nrounds = nrounds,
      ...
    )
    importances <- if (!is.null(fit_res$importances)) {
      .aggregate_grouped_importances(
        fit_res$importances,
        ohe_tr$state$col_group,
        ncol(x_train),
        colnames(x_train)
      )
    } else {
      NULL
    }
    wrapped <- list(
      glmnet_model = fit_res$model,
      lm_ohe_state = ohe_tr$state,
      cat_schema = cs,
      feature_names = tr_feat_names,
      is_lm_ohe = TRUE,
      best_lambda = fit_res$best_lambda
    )
    list(
      model = wrapped,
      predictions = fit_res$predictions,
      importances = importances,
      col_means = fit_res$col_means,
      best_lambda = fit_res$best_lambda
    )
  },
  predict_func = function(model, x_new, task, ...) {
    if (is.list(model) && isTRUE(model$is_lm_ohe)) {
      extra_args <- list(...)
      th <- max(1L, .resolve_eval_threads(extra_args, default_threads()))
      x_san <- .sanitize_feature_matrix(x_new, threads = th, cat_schema = model$cat_schema, feature_names = model$feature_names)
      x_ohe <- .build_lm_ohe_design(x_san, state = model$lm_ohe_state, threads = th)
      return(.glmnet_predict_core(model = model$glmnet_model, x_new = x_ohe, task = task, ...))
    }
    .glmnet_predict_core(model = model, x_new = x_new, task = task, ...)
  },
  traits = list(is_tree = FALSE, iteration_param = NULL, scale_iterations_with_data = FALSE)
)

# 7. Spline-Basis Penalized Linear Evaluator (Python-free, sparse Matrix + glmnet + native offsets)
register_evaluator(
  "spline_lm",
  train_func = function(x_train, y_train, x_val = NULL, task = "regression",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    extra_params <- list(...)
    threads <- .resolve_eval_threads(extra_params, threads)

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

    n_knots <- as.integer(.pick_first_param(extra_params, "n_knots", 5L))
    degree <- as.integer(.pick_first_param(extra_params, "degree", 2L))
    include_linear <- .parse_bool_flag(.pick_first_param(extra_params, "include_linear", TRUE), default = TRUE)
    max_cat_levels <- as.integer(.pick_first_param(extra_params, "max_cat_levels", 64L))

    sp_tr <- .build_sparse_spline_design(
      x_train,
      cat_schema = cs,
      n_knots = n_knots,
      degree = degree,
      include_linear = include_linear,
      max_cat_levels = max_cat_levels
    )
    sp_va <- if (!is.null(x_val)) {
      .build_sparse_spline_design(x_val, state = sp_tr$state)
    } else {
      NULL
    }

    fit_res <- .glmnet_fit_core(
      x_train = sp_tr$matrix,
      y_train = y_train,
      x_val = sp_va,
      task = task,
      threads = threads,
      num_class = num_class,
      nrounds = nrounds,
      ...
    )

    importances <- if (!is.null(fit_res$importances)) {
      .aggregate_grouped_importances(
        fit_res$importances,
        sp_tr$state$col_group,
        ncol(x_train),
        colnames(x_train)
      )
    } else {
      NULL
    }

    wrapped <- list(
      glmnet_model = fit_res$model,
      spline_state = sp_tr$state,
      cat_schema = cs,
      feature_names = tr_feat_names
    )
    list(
      model = wrapped,
      predictions = fit_res$predictions,
      importances = importances,
      best_lambda = fit_res$best_lambda
    )
  },
  predict_func = function(model, x_new, task, ...) {
    x_san <- .sanitize_feature_matrix(x_new, cat_schema = model$cat_schema, feature_names = model$feature_names)
    x_sp <- .build_sparse_spline_design(x_san, state = model$spline_state)
    .glmnet_predict_core(model = model$glmnet_model, x_new = x_sp, task = task, ...)
  },
  traits = list(is_tree = FALSE, iteration_param = NULL, scale_iterations_with_data = FALSE)
)

.to_standardized_glm_matrix <- function(x_mat, means, sds, threads = default_threads()) {
  imp <- .impute_and_col_stats(x_mat, means = means, compute_sd = FALSE, threads = threads)$mat
  p <- ncol(imp)
  if (p > 0L && length(sds) == p) {
    for (j in seq_len(p)) {
      sj <- sds[j]
      if (is.finite(sj) && sj > 1e-12) {
        imp[, j] <- imp[, j] / sj
      }
    }
  }
  imp
}

.make_deterministic_cv_foldid <- function(y_int, n_folds) {
  n <- length(y_int)
  foldid <- integer(n)
  classes_u <- unique(y_int)
  for (cl in classes_u) {
    idx <- which(y_int == cl)
    foldid[idx] <- ((seq_along(idx) - 1L) %% n_folds) + 1L
  }
  foldid
}

.predict_glm_stage_offset <- function(glm_state, x_mat, task, threads = default_threads()) {
  if (is.null(glm_state) || !isTRUE(glm_state$active) || is.null(x_mat)) {
    return(NULL)
  }
  if (!is.null(glm_state$ohe_state)) {
    x_mat <- .build_categorical_ohe_or_matrix(x_mat, state = glm_state$ohe_state, threads = threads)
  }
  x_std <- .to_standardized_glm_matrix(x_mat, glm_state$col_means, glm_state$col_sds, threads = threads)
  p_raw <- stats::predict(glm_state$fit, newx = x_std, s = glm_state$lambda, type = "link")
  n <- nrow(x_mat)
  if (task == "multiclass") {
    k_obs <- length(glm_state$target_levels)
    if (length(dim(p_raw)) == 3L) {
      mat <- matrix(as.numeric(p_raw[, , 1L]), nrow = n, ncol = k_obs)
    } else {
      mat <- matrix(as.numeric(p_raw), nrow = n, ncol = k_obs)
    }
    cn <- glm_state$classnames
    if (!is.null(cn) && length(cn) == k_obs) {
      colnames(mat) <- as.character(cn)
      if (!is.null(glm_state$target_levels) && all(glm_state$target_levels %in% colnames(mat))) {
        mat <- mat[, glm_state$target_levels, drop = FALSE]
      }
    } else if (!is.null(glm_state$target_levels)) {
      colnames(mat) <- glm_state$target_levels
    }
    mat[!is.finite(mat)] <- 0.0
    mat <- pmin(pmax(mat, -12.0), 12.0)
    full_lv <- glm_state$full_levels
    if (!is.null(full_lv) && length(full_lv) > ncol(mat)) {
      pad_mat <- matrix(-12.0, nrow = n, ncol = length(full_lv), dimnames = list(NULL, full_lv))
      pos <- match(colnames(mat), full_lv)
      ok <- which(!is.na(pos))
      if (length(ok) > 0L) pad_mat[, pos[ok]] <- mat[, ok, drop = FALSE]
      mat <- pad_mat
    }
    return(mat)
  }
  vec <- as.numeric(p_raw[, 1L])
  if (task == "classification") {
    vec[!is.finite(vec)] <- 0.0
    return(pmin(pmax(vec, -12.0), 12.0))
  }
  fallback <- if (!is.null(glm_state$fallback_mean) && is.finite(glm_state$fallback_mean)) glm_state$fallback_mean else 0.0
  vec[!is.finite(vec)] <- fallback
  vec
}

.glm_lgb_fit_core <- function(x_train, y_train, x_val = NULL, task = "regression",
                              threads = default_threads(), num_class = NULL, nrounds = 150, ...) {
  extra_params <- list(...)
  threads <- .resolve_eval_threads(extra_params, threads)

  if (!isTRUE(extra_params$.pre_sanitized)) {
    x_train <- .sanitize_feature_matrix(x_train, threads = threads)
  }
  cs <- attr(x_train, "cat_schema", exact = TRUE)
  tr_feat_names <- colnames(x_train)
  if (!is.null(x_val) && !isTRUE(extra_params$.pre_sanitized)) {
    x_val <- .sanitize_feature_matrix(x_val, threads = threads, cat_schema = cs, feature_names = tr_feat_names)
  } else if (!is.null(x_val) && !is.null(tr_feat_names)) {
    x_val <- .align_feature_columns(x_val, tr_feat_names)
  }

  glm_alpha <- suppressWarnings(as.numeric(.pick_first_param(extra_params, c("glm_alpha"), 0.5)))
  if (!is.finite(glm_alpha)) glm_alpha <- 0.5
  glm_alpha <- min(max(glm_alpha, 0.0), 1.0)
  glm_s <- .pick_first_param(extra_params, c("glm_s"), "lambda.min")

  sw <- .resolve_sample_weights(extra_params, n_train = nrow(x_train))

  eff_task <- if (identical(task, "multiclass") || (!is.null(num_class) && as.integer(num_class) > 2L)) {
    "multiclass"
  } else {
    task
  }
  full_levels_mc <- if (eff_task == "multiclass") {
    if (is.factor(y_train)) {
      lv_f <- levels(y_train)
      if (!is.null(num_class) && length(lv_f) < as.integer(num_class)) {
        c(lv_f, paste0(".__missing_cls_", seq_len(as.integer(num_class) - length(lv_f))))
      } else {
        lv_f
      }
    } else if (!is.null(num_class) && is.numeric(y_train)) {
      as.character(seq(0L, as.integer(num_class) - 1L))
    } else {
      lv_c <- levels(as.factor(y_train))
      if (!is.null(num_class) && length(lv_c) < as.integer(num_class)) {
        c(lv_c, paste0(".__missing_cls_", seq_len(as.integer(num_class) - length(lv_c))))
      } else {
        lv_c
      }
    }
  } else {
    NULL
  }
  y_levels <- if (eff_task == "multiclass") levels(droplevels(factor(as.character(y_train), levels = full_levels_mc))) else NULL

  ext_offs <- .resolve_offset_args(
    extra_params,
    n_train = nrow(x_train),
    n_val = if (!is.null(x_val)) nrow(x_val) else NULL,
    task = eff_task,
    num_class = if (eff_task == "multiclass") length(full_levels_mc) else num_class,
    target_levels = full_levels_mc
  )

  glm_state <- list(active = FALSE)
  oof_offset <- NULL
  val_offset <- NULL

  can_try_glm <- requireNamespace("glmnet", quietly = TRUE) &&
    nrow(x_train) >= 12L && ncol(x_train) >= 2L

  if (can_try_glm) {
    ohe_tr <- .build_categorical_ohe_or_matrix(x_train, cat_schema = cs, max_cat_levels = 32L, threads = threads)
    x_glm_in <- ohe_tr$matrix
    tr_stats <- .impute_and_col_stats(x_glm_in, means = NULL, compute_sd = TRUE, threads = threads)
    x_glm_tr <- .to_standardized_glm_matrix(x_glm_in, tr_stats$col_means, tr_stats$col_sds, threads = threads)

    y_glm <- NULL
    fam <- NULL
    foldid <- NULL
    n_glm_folds <- 0L
    fallback_mean <- 0.0

    if (eff_task == "multiclass") {
      y_fac <- factor(as.character(y_train), levels = y_levels)
      y_idx <- as.integer(y_fac)
      if (!anyNA(y_idx)) {
        k <- length(y_levels)
        cnts <- tabulate(y_idx, nbins = k)
        min_c <- min(cnts)
        if (k >= 2L && min_c >= 3L) {
          n_glm_folds <- min(5L, max(3L, as.integer(min_c)))
          foldid <- .make_deterministic_cv_foldid(y_idx, n_glm_folds)
          y_glm <- y_fac
          fam <- "multinomial"
        }
      }
    } else if (eff_task == "classification") {
      y_num <- encode_binary_target(y_train)
      cnts <- tabulate(y_num + 1L, nbins = 2L)
      min_c <- min(cnts)
      if (length(cnts) == 2L && min_c >= 3L) {
        n_glm_folds <- min(5L, max(3L, as.integer(min_c)))
        foldid <- .make_deterministic_cv_foldid(y_num + 1L, n_glm_folds)
        y_glm <- y_num
        fam <- "binomial"
      }
    } else {
      y_num <- as.numeric(y_train)
      y_sd <- stats::sd(y_num, na.rm = TRUE)
      if (is.finite(y_sd) && y_sd > 1e-12) {
        n_glm_folds <- min(5L, max(3L, nrow(x_train) %/% 4L))
        foldid <- ((seq_len(nrow(x_train)) - 1L) %% n_glm_folds) + 1L
        y_glm <- y_num
        fam <- "gaussian"
        fallback_mean <- mean(y_num, na.rm = TRUE)
      }
    }

    if (!is.null(y_glm) && n_glm_folds >= 3L) {
      cv_args <- list(
        x = x_glm_tr,
        y = y_glm,
        family = fam,
        alpha = glm_alpha,
        nfolds = n_glm_folds,
        foldid = foldid,
        keep = TRUE,
        parallel = FALSE
      )
      if (!is.null(sw)) cv_args$weights <- sw
      cv_fit <- tryCatch(do.call(glmnet::cv.glmnet, cv_args), error = function(e) NULL)
      if (!is.null(cv_fit) && !is.null(cv_fit$fit.preval) && length(cv_fit$lambda) >= 1L) {
        idx_lam <- if (is.character(glm_s) && identical(glm_s, "lambda.1se")) {
          as.integer(cv_fit$index["1se", 1L])
        } else if (is.numeric(glm_s) && is.finite(glm_s)) {
          which.min(abs(cv_fit$lambda - as.numeric(glm_s)))
        } else {
          as.integer(cv_fit$index["min", 1L])
        }
        idx_lam <- max(1L, min(idx_lam, length(cv_fit$lambda)))
        lam_val <- cv_fit$lambda[idx_lam]
        fit_obj <- cv_fit$glmnet.fit
        fit_obj$call <- NULL

        if (eff_task == "multiclass") {
          preval_dims <- dim(cv_fit$fit.preval)
          if (length(preval_dims) == 3L && idx_lam <= preval_dims[3L]) {
            oof_raw <- matrix(as.numeric(cv_fit$fit.preval[, , idx_lam]), nrow = nrow(x_train), ncol = preval_dims[2L])
            cn <- fit_obj$classnames
            if (!is.null(cn) && length(cn) == ncol(oof_raw)) {
              colnames(oof_raw) <- as.character(cn)
              if (all(y_levels %in% colnames(oof_raw))) {
                oof_raw <- oof_raw[, y_levels, drop = FALSE]
              }
            } else if (!is.null(y_levels) && length(y_levels) == ncol(oof_raw)) {
              colnames(oof_raw) <- y_levels
            }
            oof_raw[!is.finite(oof_raw)] <- 0.0
            oof_offset <- pmin(pmax(oof_raw, -12.0), 12.0)
            if (!is.null(full_levels_mc) && length(full_levels_mc) > ncol(oof_offset)) {
              pad_oof <- matrix(-12.0, nrow = nrow(x_train), ncol = length(full_levels_mc), dimnames = list(NULL, full_levels_mc))
              pos <- match(colnames(oof_offset), full_levels_mc)
              ok <- which(!is.na(pos))
              if (length(ok) > 0L) pad_oof[, pos[ok]] <- oof_offset[, ok, drop = FALSE]
              oof_offset <- pad_oof
            }
          }
        } else if (!is.null(dim(cv_fit$fit.preval)) && idx_lam <= ncol(cv_fit$fit.preval)) {
          oof_raw <- as.numeric(cv_fit$fit.preval[, idx_lam])
          if (eff_task == "classification") {
            oof_raw[!is.finite(oof_raw)] <- 0.0
            oof_offset <- pmin(pmax(oof_raw, -12.0), 12.0)
          } else {
            oof_raw[!is.finite(oof_raw)] <- fallback_mean
            oof_offset <- oof_raw
          }
        }

        if (!is.null(oof_offset)) {
          glm_state <- list(
            active = TRUE,
            fit = fit_obj,
            lambda = lam_val,
            alpha = glm_alpha,
            col_means = tr_stats$col_means,
            col_sds = tr_stats$col_sds,
            ohe_state = ohe_tr$state,
            classnames = fit_obj$classnames,
            target_levels = y_levels,
            full_levels = full_levels_mc,
            fallback_mean = fallback_mean
          )
          if (!is.null(x_val)) {
            val_offset <- .predict_glm_stage_offset(glm_state, x_val, eff_task, threads = threads)
          }
        }
      }
    }
  }

  comb_tr_off <- if (!is.null(oof_offset) && !is.null(ext_offs$train)) {
    oof_offset + ext_offs$train
  } else if (!is.null(oof_offset)) {
    oof_offset
  } else {
    ext_offs$train
  }
  comb_va_off <- if (!is.null(val_offset) && !is.null(ext_offs$val)) {
    val_offset + ext_offs$val
  } else if (!is.null(val_offset)) {
    val_offset
  } else {
    ext_offs$val
  }
  lgb_forward_args <- extra_params[!names(extra_params) %in% c(.OFFSET_TRAIN_KEYS, .OFFSET_VAL_KEYS, "newoffset", "new_base_margin", ".pre_sanitized")]

  lgb_res <- do.call(.lightgbm_fit_core, c(
    list(
      x_train = x_train,
      y_train = y_train,
      x_val = x_val,
      task = eff_task,
      threads = threads,
      num_class = if (eff_task == "multiclass" && !is.null(full_levels_mc)) length(full_levels_mc) else num_class,
      nrounds = nrounds,
      default_params = list(
        learning_rate = 0.04,
        num_leaves = 7L,
        max_depth = 3L,
        min_data_in_leaf = 20L,
        feature_fraction = 0.75,
        bagging_fraction = 0.80,
        bagging_freq = 1L,
        lambda_l2 = 5.0
      ),
      .pre_sanitized = TRUE,
      offset = comb_tr_off,
      val_offset = comb_va_off
    ),
    lgb_forward_args
  ))

  merged_imp <- lgb_res$importances
  if (isTRUE(glm_state$active) && !is.null(lgb_res$importances) &&
      !is.null(colnames(x_train)) && exists("ohe_tr", inherits = FALSE) &&
      !is.null(ohe_tr$col_group)) {
    p_orig <- ncol(x_train)
    cn_orig <- colnames(x_train)
    glm_raw <- tryCatch({
      c_obj <- stats::coef(glm_state$fit, s = glm_state$lambda)
      if (is.list(c_obj)) {
        Reduce("+", lapply(c_obj, function(ck) abs(as.numeric(as.matrix(ck)[-1L, 1L]))))
      } else {
        abs(as.numeric(as.matrix(c_obj)[-1L, 1L]))
      }
    }, error = function(e) NULL)
    if (!is.null(glm_raw) && length(glm_raw) > 0L) {
      glm_orig <- numeric(p_orig)
      cg <- ohe_tr$col_group
      n_g <- min(length(glm_raw), length(cg))
      for (jj in seq_len(n_g)) {
        g <- cg[jj]
        if (!is.na(g) && g >= 1L && g <= p_orig && is.finite(glm_raw[jj])) {
          glm_orig[g] <- glm_orig[g] + glm_raw[jj]
        }
      }
      lgb_vec <- numeric(p_orig)
      names(lgb_vec) <- cn_orig
      imp_raw <- lgb_res$importances
      common_nm <- intersect(names(imp_raw), cn_orig)
      if (length(common_nm) > 0L) {
        lgb_vec[common_nm] <- as.numeric(imp_raw[common_nm])
      } else if (length(imp_raw) == p_orig) {
        lgb_vec[] <- as.numeric(imp_raw)
      }
      lgb_vec[!is.finite(lgb_vec) | lgb_vec < 0] <- 0.0
      s_glm <- sum(glm_orig)
      s_lgb <- sum(lgb_vec)
      blended <- if (s_glm > 0.0 && s_lgb > 0.0) {
        0.5 * (glm_orig / s_glm) + 0.5 * (lgb_vec / s_lgb)
      } else if (s_glm > 0.0) {
        glm_orig / s_glm
      } else if (s_lgb > 0.0) {
        lgb_vec / s_lgb
      } else {
        lgb_vec
      }
      names(blended) <- cn_orig
      merged_imp <- blended
    }
  }

  wrapped_model <- list(
    glm = glm_state,
    lgb_model = lgb_res$model,
    cat_schema = cs,
    feature_names = tr_feat_names
  )
  list(
    model = wrapped_model,
    predictions = lgb_res$predictions,
    importances = merged_imp,
    best_iteration = lgb_res$best_iteration
  )
}

.glm_lgb_predict_core <- function(model, x_new, task, ...) {
  extra_params <- list(...)
  threads <- .resolve_eval_threads(extra_params, default_threads())
  x_san <- .sanitize_feature_matrix(x_new, threads = threads, cat_schema = model$cat_schema, feature_names = model$feature_names)
  glm_off <- if (!is.null(model$glm) && isTRUE(model$glm$active)) {
    .predict_glm_stage_offset(model$glm, x_san, task, threads = threads)
  } else {
    NULL
  }
  nc_lgb <- attr(model$lgb_model, "evofe_num_class", exact = TRUE)
  if (is.null(nc_lgb) && identical(task, "multiclass")) nc_lgb <- model$lgb_model$params$num_class
  ext_new_off <- .resolve_offset_args(extra_params, n_new = nrow(x_san), task = task, num_class = nc_lgb)$new
  comb_new_off <- if (!is.null(glm_off) && !is.null(ext_new_off)) {
    glm_off + ext_new_off
  } else if (!is.null(glm_off)) {
    glm_off
  } else {
    ext_new_off
  }
  fwd_args <- extra_params[!names(extra_params) %in% c(.OFFSET_TRAIN_KEYS, .OFFSET_VAL_KEYS, "newoffset", "new_base_margin")]
  do.call(.lightgbm_predict_core, c(
    list(
      model = model$lgb_model,
      x_new = x_san,
      task = task,
      newoffset = comb_new_off
    ),
    fwd_args
  ))
}

# 8. GLM + Shallow Residual LightGBM Evaluator (S6E11 2nd-Place Winner Backbone)
register_evaluator(
  "glm_lgb",
  train_func = .glm_lgb_fit_core,
  predict_func = .glm_lgb_predict_core,
  cleanup_func = function(model) {
    if (is.list(model) && !is.null(model$lgb_model)) {
      .lightgbm_finalize_handle(model$lgb_model)
    } else {
      .lightgbm_finalize_handle(model)
    }
  },
  traits = list(is_tree = TRUE, iteration_param = "nrounds", scale_iterations_with_data = FALSE)
)
