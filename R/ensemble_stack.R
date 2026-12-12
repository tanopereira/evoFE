#' Convert Probabilities to Logit Margins
#'
#' Clamps probabilities to \code{[eps, 1 - eps]} (binary) or \code{[eps, 1]}
#' (multiclass, returning zero-sum centered log-probabilities).
#'
#' @keywords internal
#' @noRd
.prob_to_logit <- function(p, eps = 1e-6) {
  if (is.matrix(p)) {
    p[!is.finite(p)] <- eps
    p <- pmax(p, eps)
    lp <- log(p)
    out <- lp - rowMeans(lp)
    colnames(out) <- colnames(p)
    return(out)
  }
  p[!is.finite(p)] <- 0.5
  p <- pmin(pmax(p, eps), 1 - eps)
  stats::qlogis(p)
}

#' Convert Logit Margins Back to Probabilities
#'
#' @keywords internal
#' @noRd
.logit_to_prob <- function(z) {
  if (is.matrix(z)) {
    max_r <- z[cbind(seq_len(nrow(z)), max.col(z, ties.method = "first"))]
    ez <- exp(z - max_r)
    out <- ez / rowSums(ez)
    colnames(out) <- colnames(z)
    return(out)
  }
  stats::plogis(z)
}

#' Resolve Ensemble Blending Space
#'
#' Resolves \code{"prob"}, \code{"logit"}, or \code{"auto"} into a concrete
#' blending space (\code{"prob"} or \code{"logit"}).
#'
#' @keywords internal
#' @noRd
.resolve_stack_space <- function(stack_space = c("prob", "logit", "auto"),
                                 task = "classification",
                                 metric = NULL,
                                 rank_average = FALSE) {
  if (is.null(stack_space)) stack_space <- "prob"
  stack_space <- match.arg(stack_space, c("prob", "logit", "auto"))
  if (!identical(stack_space, "auto")) {
    return(stack_space)
  }
  if (task %in% c("classification", "multiclass") && !isTRUE(rank_average)) {
    "logit"
  } else {
    "prob"
  }
}

#' Blend Ensemble Candidate Predictions in Probability or Logit Space
#'
#' @keywords internal
#' @noRd
.blend_ensemble_preds <- function(preds_list, weights, stack_space = "prob") {
  is_mat <- is.matrix(preds_list[[1L]])
  use_logit <- identical(stack_space, "logit")
  w_names <- names(weights)
  p_names <- names(preds_list)
  out <- NULL

  for (j in seq_along(preds_list)) {
    nm <- if (!is.null(p_names)) p_names[j] else NULL
    wj <- if (!is.null(nm) && nzchar(nm) && !is.null(w_names) && nm %in% w_names) {
      weights[[nm]]
    } else {
      weights[j]
    }
    if (!is.finite(wj) || wj <= 0) next
    pj <- preds_list[[j]]
    if (use_logit) {
      pj <- .prob_to_logit(pj)
    } else {
      pj[!is.finite(pj)] <- 0
    }
    out <- if (is.null(out)) wj * pj else out + wj * pj
  }

  if (!is_mat) {
    if (is.null(out)) {
      return(numeric(length(preds_list[[1L]])))
    }
    return(if (use_logit) .logit_to_prob(out) else as.vector(out))
  }
  if (is.null(out)) return(NULL)
  if (use_logit) {
    return(.logit_to_prob(out))
  }
  rs <- rowSums(out)
  pos <- is.finite(rs) & rs > 0
  if (any(pos)) {
    out[pos, ] <- out[pos, , drop = FALSE] / rs[pos]
  }
  out
}

.compute_stack_penalty_factor <- function(preds_list, cor_threshold = 0.985) {
  k <- length(preds_list)
  if (k < 3L) return(rep(1.0, k))
  vecs <- lapply(preds_list, function(p) {
    v <- as.numeric(p)
    v[!is.finite(v)] <- 0.0
    v
  })
  len <- length(vecs[[1L]])
  if (len < 5L) return(rep(1.0, k))
  if (len > 10000L) {
    idx <- unique(as.integer(round(seq.int(1L, len, length.out = 10000L))))
    vecs <- lapply(vecs, function(v) v[idx])
  }
  mat <- do.call(cbind, vecs)
  sds <- apply(mat, 2L, stats::sd)
  const_cols <- !is.finite(sds) | sds <= 1e-12
  if (all(const_cols)) return(rep(1.0, k))
  cmat <- suppressWarnings(stats::cor(mat))
  cmat[!is.finite(cmat)] <- 0.0
  diag(cmat) <- 1.0
  group_sz <- vapply(seq_len(k), function(j) {
    if (const_cols[j]) return(1L)
    sum(cmat[j, ] >= cor_threshold)
  }, integer(1L))
  sqrt(as.numeric(group_sz))
}

#' Exact Analytical-Gradient Regularized Simplex Stacker
#'
#' Minimizes the empirical task loss (MSE or log-loss) over the unit simplex
#' with collinearity-weighted L2 shrinkage toward uniform weights, choosing the
#' regularization strength and checking uniform / single-best baselines via inner
#' cross-validation.
#'
#' @keywords internal
#' @noRd
.fit_simplex_loss_weights <- function(y_clean, raw_clean, work_clean, task,
                                      num_class = NULL, use_logit = FALSE,
                                      alpha = 0.5, foldid = NULL, seed = NULL) {
  M <- length(raw_clean)
  if (M <= 1L) return(rep(1.0, M))
  n_clean <- length(y_clean)
  u0 <- rep(1.0 / M, M)

  pen <- .compute_stack_penalty_factor(work_clean)
  if (length(pen) != M || any(!is.finite(pen))) pen <- rep(1.0, M)

  C <- if (identical(task, "multiclass")) {
    if (!is.null(num_class)) as.integer(num_class) else ncol(raw_clean[[1L]])
  } else {
    NULL
  }

  # Build task-specific evaluator + exact gradient closures on arbitrary row subsets
  if (identical(task, "regression")) {
    y_num <- as.numeric(y_clean)
    y_var <- max(1e-12, stats::var(y_num))
    P_mat <- do.call(cbind, lapply(work_clean, as.numeric))

    make_reg_stats <- function(idx) {
      Ps <- P_mat[idx, , drop = FALSE]
      ys <- y_num[idx]
      ns <- length(ys)
      list(G = crossprod(Ps) / ns, c = as.numeric(crossprod(Ps, ys)) / ns,
           syy = mean(ys * ys), n = ns)
    }
    eval_stats_mse <- function(st, w) {
      as.numeric(st$syy - 2.0 * sum(w * st$c) + crossprod(w, as.numeric(st$G %*% w)))
    }
    solve_gamma <- function(st, gamma) {
      sp <- gamma * y_var * pen
      fn <- function(u) {
        ew <- exp(u - max(u))
        w <- ew / sum(ew)
        eval_stats_mse(st, w) + sum(sp * (w - u0)^2)
      }
      gr <- function(u) {
        ew <- exp(u - max(u))
        w <- ew / sum(ew)
        gw <- 2.0 * (as.numeric(st$G %*% w) - st$c) + 2.0 * sp * (w - u0)
        w * (gw - sum(w * gw))
      }
      opt <- tryCatch(
        stats::optim(rep(0.0, M), fn = fn, gr = gr, method = "BFGS",
                     control = list(maxit = 200L, reltol = 1e-10)),
        error = function(e) NULL
      )
      if (!is.null(opt) && is.finite(opt$value) && all(is.finite(opt$par))) {
        ew <- exp(opt$par - max(opt$par))
        ew / sum(ew)
      } else {
        u0
      }
    }
    gamma_grid <- c(0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    full_st <- make_reg_stats(seq_len(n_clean))
    loss_on_rows <- function(w, idx = NULL) {
      if (is.null(idx)) return(eval_stats_mse(full_st, w))
      eval_stats_mse(make_reg_stats(idx), w)
    }
    fit_on_rows <- function(idx, gamma) {
      st <- if (is.null(idx)) full_st else make_reg_stats(idx)
      solve_gamma(st, gamma)
    }
  } else if (identical(task, "classification")) {
    y_num <- as.numeric(encode_binary_target(y_clean))
    if (isTRUE(use_logit)) {
      Z_mat <- do.call(cbind, lapply(work_clean, as.numeric))
      eval_loss <- function(idx, w) {
        eta <- as.numeric(Z_mat[idx, , drop = FALSE] %*% w)
        mean(log1p(exp(-abs(eta))) + pmax(eta, 0.0) - y_num[idx] * eta)
      }
      fit_on_rows <- function(idx, gamma) {
        Zs <- Z_mat[idx, , drop = FALSE]
        ys <- y_num[idx]
        ns <- length(ys)
        sp <- gamma * pen
        fn <- function(u) {
          ew <- exp(u - max(u))
          w <- ew / sum(ew)
          eta <- as.numeric(Zs %*% w)
          mean(log1p(exp(-abs(eta))) + pmax(eta, 0.0) - ys * eta) + sum(sp * (w - u0)^2)
        }
        gr <- function(u) {
          ew <- exp(u - max(u))
          w <- ew / sum(ew)
          eta <- pmin(pmax(as.numeric(Zs %*% w), -35.0), 35.0)
          p_hat <- stats::plogis(eta)
          gw <- as.numeric(crossprod(Zs, p_hat - ys)) / ns + 2.0 * sp * (w - u0)
          w * (gw - sum(w * gw))
        }
        opt <- tryCatch(
          stats::optim(rep(0.0, M), fn = fn, gr = gr, method = "BFGS",
                       control = list(maxit = 200L, reltol = 1e-10)),
          error = function(e) NULL
        )
        if (!is.null(opt) && is.finite(opt$value) && all(is.finite(opt$par))) {
          ew <- exp(opt$par - max(opt$par))
          ew / sum(ew)
        } else {
          u0
        }
      }
    } else {
      P_mat <- do.call(cbind, lapply(raw_clean, function(p) {
        pmin(pmax(as.numeric(p), 1e-7), 1.0 - 1e-7)
      }))
      eval_loss <- function(idx, w) {
        ys <- y_num[idx]
        ph <- pmin(pmax(as.numeric(P_mat[idx, , drop = FALSE] %*% w), 1e-7), 1.0 - 1e-7)
        -mean(ys * log(ph) + (1.0 - ys) * log(1.0 - ph))
      }
      fit_on_rows <- function(idx, gamma) {
        Ps <- P_mat[idx, , drop = FALSE]
        ys <- y_num[idx]
        ns <- length(ys)
        sp <- gamma * pen
        fn <- function(u) {
          ew <- exp(u - max(u))
          w <- ew / sum(ew)
          ph <- pmin(pmax(as.numeric(Ps %*% w), 1e-7), 1.0 - 1e-7)
          -mean(ys * log(ph) + (1.0 - ys) * log(1.0 - ph)) + sum(sp * (w - u0)^2)
        }
        gr <- function(u) {
          ew <- exp(u - max(u))
          w <- ew / sum(ew)
          ph <- pmin(pmax(as.numeric(Ps %*% w), 1e-7), 1.0 - 1e-7)
          r_vec <- (1.0 - ys) / (1.0 - ph) - ys / ph
          gw <- as.numeric(crossprod(Ps, r_vec)) / ns + 2.0 * sp * (w - u0)
          w * (gw - sum(w * gw))
        }
        opt <- tryCatch(
          stats::optim(rep(0.0, M), fn = fn, gr = gr, method = "BFGS",
                       control = list(maxit = 200L, reltol = 1e-10)),
          error = function(e) NULL
        )
        if (!is.null(opt) && is.finite(opt$value) && all(is.finite(opt$par))) {
          ew <- exp(opt$par - max(opt$par))
          ew / sum(ew)
        } else {
          u0
        }
      }
    }
    gamma_grid <- c(0.0, 1e-4, 1e-3, 1e-2, 1e-1)
    loss_on_rows <- function(w, idx = NULL) {
      eval_loss(if (is.null(idx)) seq_len(n_clean) else idx, w)
    }
  } else {
    y_col <- .encode_multiclass_zero_index(y_clean, C) + 1L
    if (!isTRUE(use_logit)) {
      T_mat <- matrix(1e-7, nrow = n_clean, ncol = M)
      row_id_all <- cbind(seq_len(n_clean), y_col)
      for (j in seq_len(M)) {
        Pj <- raw_clean[[j]]
        Pj <- pmax(Pj, 0.0)
        rs <- rowSums(Pj)
        pos <- is.finite(rs) & rs > 0.0
        if (any(pos)) Pj[pos, ] <- Pj[pos, , drop = FALSE] / rs[pos]
        if (any(!pos)) Pj[!pos, ] <- 1.0 / C
        T_mat[, j] <- pmin(pmax(Pj[row_id_all], 1e-7), 1.0)
      }
      eval_loss <- function(idx, w) {
        pt <- pmax(as.numeric(T_mat[idx, , drop = FALSE] %*% w), 1e-7)
        -mean(log(pt))
      }
      fit_on_rows <- function(idx, gamma) {
        Ts <- T_mat[idx, , drop = FALSE]
        ns <- nrow(Ts)
        sp <- gamma * pen
        fn <- function(u) {
          ew <- exp(u - max(u))
          w <- ew / sum(ew)
          pt <- pmax(as.numeric(Ts %*% w), 1e-7)
          -mean(log(pt)) + sum(sp * (w - u0)^2)
        }
        gr <- function(u) {
          ew <- exp(u - max(u))
          w <- ew / sum(ew)
          pt <- pmax(as.numeric(Ts %*% w), 1e-7)
          gw <- -as.numeric(crossprod(Ts, 1.0 / pt)) / ns + 2.0 * sp * (w - u0)
          w * (gw - sum(w * gw))
        }
        opt <- tryCatch(
          stats::optim(rep(0.0, M), fn = fn, gr = gr, method = "BFGS",
                       control = list(maxit = 200L, reltol = 1e-10)),
          error = function(e) NULL
        )
        if (!is.null(opt) && is.finite(opt$value) && all(is.finite(opt$par))) {
          ew <- exp(opt$par - max(opt$par))
          ew / sum(ew)
        } else {
          u0
        }
      }
    } else {
      Z_mats <- work_clean
      eval_loss <- function(idx, w) {
        ns <- length(idx)
        H <- matrix(0.0, nrow = ns, ncol = C)
        for (j in seq_len(M)) {
          if (w[j] > 0) H <- H + w[j] * Z_mats[[j]][idx, , drop = FALSE]
        }
        rmax <- H[cbind(seq_len(ns), max.col(H, ties.method = "first"))]
        eh <- exp(H - rmax)
        rs <- rowSums(eh)
        idx_mat <- cbind(seq_len(ns), y_col[idx])
        mean(rmax + log(rs) - H[idx_mat])
      }
      fit_on_rows <- function(idx, gamma) {
        ns <- length(idx)
        Z_flat <- vapply(Z_mats, function(Zm) as.numeric(Zm[idx, , drop = FALSE]), numeric(ns * C))
        idx_mat <- cbind(seq_len(ns), y_col[idx])
        sp <- gamma * pen
        eval_nll_grad <- function(w) {
          H <- matrix(as.numeric(Z_flat %*% w), nrow = ns, ncol = C)
          rmax <- H[cbind(seq_len(ns), max.col(H, ties.method = "first"))]
          eh <- exp(H - rmax)
          rs <- rowSums(eh)
          nll <- mean(rmax + log(rs) - H[idx_mat]) + sum(sp * (w - u0)^2)
          D <- eh / rs
          D[idx_mat] <- D[idx_mat] - 1.0
          gw <- as.numeric(crossprod(Z_flat, as.numeric(D))) / ns + 2.0 * sp * (w - u0)
          list(val = nll, gw = gw)
        }
        last_u <- NULL
        last_res <- NULL
        cache_u <- function(u) {
          if (!identical(u, last_u)) {
            ew <- exp(u - max(u))
            w <- ew / sum(ew)
            res <- eval_nll_grad(w)
            res$w <- w
            last_u <<- u
            last_res <<- res
          }
          last_res
        }
        opt <- tryCatch(
          stats::optim(
            rep(0.0, M),
            fn = function(u) cache_u(u)$val,
            gr = function(u) {
              cr <- cache_u(u)
              cr$w * (cr$gw - sum(cr$w * cr$gw))
            },
            method = "BFGS",
            control = list(maxit = 200L, reltol = 1e-10)
          ),
          error = function(e) NULL
        )
        if (!is.null(opt) && is.finite(opt$value) && all(is.finite(opt$par))) {
          ew <- exp(opt$par - max(opt$par))
          ew / sum(ew)
        } else {
          u0
        }
      }
    }
    gamma_grid <- c(0.0, 1e-4, 1e-3, 1e-2, 1e-1)
    loss_on_rows <- function(w, idx = NULL) {
      eval_loss(if (is.null(idx)) seq_len(n_clean) else idx, w)
    }
  }

  # Inner CV selection over regularization grid, uniform weights, and single-best corners
  u_folds <- if (!is.null(foldid) && length(foldid) == n_clean) sort(unique(foldid)) else integer(0)
  use_inner_cv <- length(u_folds) >= 2L && n_clean >= 6L

  if (!use_inner_cv) {
    w_best <- fit_on_rows(seq_len(n_clean), 1e-3)
  } else {
    fold_tr_idx <- lapply(u_folds, function(fk) which(foldid != fk))
    fold_va_idx <- lapply(u_folds, function(fk) which(foldid == fk))
    fold_wts <- vapply(fold_va_idx, length, integer(1L)) / n_clean

    gamma_cv <- vapply(gamma_grid, function(gam) {
      tot <- 0.0
      for (fi in seq_along(u_folds)) {
        wf <- fit_on_rows(fold_tr_idx[[fi]], gam)
        tot <- tot + fold_wts[fi] * loss_on_rows(wf, fold_va_idx[[fi]])
      }
      if (is.finite(tot)) tot else Inf
    }, numeric(1L))

    best_g_idx <- which.min(gamma_cv)
    best_gamma <- gamma_grid[best_g_idx]
    best_gam_loss <- gamma_cv[best_g_idx]

    # Compare directly against fixed uniform & single-best corners (zero variance)
    full_loss_u0 <- loss_on_rows(u0)
    solo_losses <- vapply(seq_len(M), function(j) {
      ej <- numeric(M); ej[j] <- 1.0
      loss_on_rows(ej)
    }, numeric(1L))
    best_solo_j <- which.min(solo_losses)
    best_solo_loss <- solo_losses[best_solo_j]

    if (is.finite(full_loss_u0) && full_loss_u0 <= best_gam_loss - 1e-12 && full_loss_u0 <= best_solo_loss) {
      w_best <- u0
    } else if (is.finite(best_solo_loss) && best_solo_loss < best_gam_loss - 1e-12 && best_solo_loss < full_loss_u0) {
      w_best <- numeric(M); w_best[best_solo_j] <- 1.0
    } else {
      w_best <- fit_on_rows(seq_len(n_clean), best_gamma)
    }
  }

  # Safe sparsity pruning of near-zero weights only when full-fit loss does not worsen
  prune_thr <- if (alpha >= 0.5) 5e-3 else 1e-4
  if (any(w_best > 0 & w_best < prune_thr) && any(w_best >= prune_thr)) {
    w_sp <- ifelse(w_best < prune_thr, 0.0, w_best)
    w_sp <- w_sp / sum(w_sp)
    if (loss_on_rows(w_sp) <= loss_on_rows(w_best) + 1e-7) {
      w_best <- w_sp
    }
  }
  w_best
}
#' Internal Regularized Simplex Stacking Engine
#'
#' Fits a non-negative convex-combination meta-learner over out-of-fold island
#' predictions and produces an honest nested cross-validated estimate of the
#' deployed stacking procedure.
#'
#' @keywords internal
#' @noRd
.stack_select <- function(y_true, val_preds_list, task, metric,
                          num_class = NULL, classes = NULL,
                          stack_folds = 5L, fold_partition = NULL,
                          alpha = 0.5, seed = NULL, rank_average = FALSE,
                          stack_space = "prob", verbose = FALSE) {
  n_candidates <- length(val_preds_list)
  candidate_names <- names(val_preds_list)
  n_obs <- if (is.matrix(val_preds_list[[1]])) nrow(val_preds_list[[1]]) else length(val_preds_list[[1]])

  if (isTRUE(rank_average)) {
    val_preds_list <- lapply(val_preds_list, rank_transform_predictions)
  }

  resolved_space <- .resolve_stack_space(stack_space, task, metric, rank_average)

  fam <- switch(task,
    regression = "gaussian",
    classification = "binomial",
    multiclass = "multinomial",
    stop(sprintf("Unsupported task '%s' for stacking.", task))
  )

  # Local seed wrapper preserving the user's global RNG state
  run_with_seed <- function(seed_val, code) {
    with_seed(seed_val, code)
  }

  # Metric helper (higher is better); NA predictions are masked out
  eval_fitness <- function(y, p) {
    if (is.null(p) || length(p) == 0) return(-Inf)
    if (is.matrix(p)) {
      mask <- !is.na(p[, 1]) & !is.na(y)
      if (!any(mask)) return(-Inf)
      res <- tryCatch(
        compute_metric(y[mask], p[mask, , drop = FALSE], task = task, metric = metric, num_class = num_class),
        error = function(e) -Inf
      )
      if (is.na(res) || is.nan(res)) -Inf else res
    } else {
      mask <- !is.na(p) & !is.na(y)
      if (!any(mask)) return(-Inf)
      res <- tryCatch(
        compute_metric(y[mask], p[mask], task = task, metric = metric),
        error = function(e) -Inf
      )
      if (is.na(res) || is.nan(res)) -Inf else res
    }
  }

  # Level-2 working predictions in prob or logit space
  preds_for_fit <- if (identical(resolved_space, "logit") && task %in% c("classification", "multiclass")) {
    lapply(val_preds_list, .prob_to_logit)
  } else {
    val_preds_list
  }

  # Nesting folds: reuse the evolution partition when provided, else internal balanced folds
  folds <- if (!is.null(fold_partition) && length(fold_partition) == n_obs && anyDuplicated(fold_partition) > 0 &&
               length(unique(fold_partition)) >= 2L) {
    as.integer(factor(fold_partition))
  } else {
    run_with_seed(if (!is.null(seed)) seed + 7919L else NULL, function() {
      sample(rep(seq_len(stack_folds), length.out = n_obs))
    })
  }
  nest_folds <- sort(unique(folds))
  k_fmt <- nchar(as.character(length(nest_folds)))

  blend_with <- function(w, rows = NULL) {
    preds_sub <- if (is.null(rows)) {
      val_preds_list
    } else {
      lapply(val_preds_list, function(p) {
        if (is.matrix(p)) p[rows, , drop = FALSE] else p[rows]
      })
    }
    .blend_ensemble_preds(preds_sub, w, stack_space = resolved_space)
  }

  fallback_weights <- function(rows = seq_len(n_obs)) {
    y_sub <- if (is.matrix(y_true)) y_true[rows, , drop = FALSE] else y_true[rows]
    solo <- vapply(candidate_names, function(nm) {
      p_sub <- if (is.matrix(val_preds_list[[nm]])) val_preds_list[[nm]][rows, , drop = FALSE] else val_preds_list[[nm]][rows]
      eval_fitness(y_sub, p_sub)
    }, double(1))
    best <- names(which.max(solo))[1]
    if (is.na(best) || length(best) == 0) {
      return(stats::setNames(rep(1 / n_candidates, n_candidates), candidate_names))
    }
    stats::setNames(ifelse(candidate_names == best, 1, 0), candidate_names)
  }

  # Class-balanced (or random, for regression) deterministic internal CV fold ids
  sample_counter <- 0L
  seeded_sample <- function(...) {
    sample_counter <<- sample_counter + 1L
    run_with_seed(if (!is.null(seed)) seed + 1000003L * sample_counter else NULL, function() {
      sample(...)
    })
  }

  make_foldid <- function(y_sub, k) {
    k <- max(2L, min(k, length(y_sub)))
    if (fam == "gaussian") {
      return(seeded_sample(rep(seq_len(k), length.out = length(y_sub))))
    }
    fid <- integer(length(y_sub))
    for (lv in levels(droplevels(factor(y_sub)))) {
      ids <- which(as.character(y_sub) == lv)
      if (length(ids) == 0) next
      fid[ids] <- seeded_sample(rep(seq_len(min(k, length(ids))), length.out = length(ids)))
    }
    un <- which(fid == 0)
    if (length(un) > 0) {
      fid[un] <- seeded_sample(rep(seq_len(k), length.out = length(un)))
    }
    if (length(unique(fid[fid > 0])) < min(2L, length(y_sub))) {
      fid <- seeded_sample(rep(seq_len(k), length.out = length(y_sub)))
    }
    fid
  }

  extract_clean_subset <- function(rows) {
    y_sub <- if (is.matrix(y_true)) y_true[rows, , drop = FALSE] else y_true[rows]
    raw_sub <- lapply(val_preds_list, function(p) {
      if (is.matrix(p)) p[rows, , drop = FALSE] else p[rows]
    })
    work_sub <- lapply(preds_for_fit, function(p) {
      if (is.matrix(p)) p[rows, , drop = FALSE] else p[rows]
    })
    valid_sub <- !is.na(y_sub)
    for (pv in work_sub) {
      valid_sub <- valid_sub & (if (is.matrix(pv)) apply(is.finite(pv), 1L, all) else is.finite(pv))
    }
    if (!any(valid_sub)) return(NULL)
    if (!all(valid_sub)) {
      list(
        y_clean = if (is.matrix(y_sub)) y_sub[valid_sub, , drop = FALSE] else y_sub[valid_sub],
        raw_clean = lapply(raw_sub, function(p) if (is.matrix(p)) p[valid_sub, , drop = FALSE] else p[valid_sub]),
        work_clean = lapply(work_sub, function(p) if (is.matrix(p)) p[valid_sub, , drop = FALSE] else p[valid_sub])
      )
    } else {
      list(y_clean = y_sub, raw_clean = raw_sub, work_clean = work_sub)
    }
  }

  cm <- if (is.character(metric) && length(metric) == 1L) canonical_metric_name(metric, task) else NULL
  use_metric_opt <- is.function(metric) || is.null(cm) ||
    !((task == "regression" && cm %in% c("rmse", "r2", "cal_rmse")) ||
      (task %in% c("classification", "multiclass") && cm %in% c("logloss", "ts_refinement")))

  fit_metric_weights <- function(rows, sub) {
    y_clean <- sub$y_clean
    raw_clean <- sub$raw_clean
    work_clean <- sub$work_clean

    w0 <- tryCatch({
      caruana_select(
        y_true = y_clean,
        val_preds_list = raw_clean,
        task = task,
        metric = metric,
        rounds = if (n_candidates >= 3L) 40L else 25L,
        patience = 12L,
        bag_samples = FALSE,
        pair_lookahead = (n_candidates >= 3L),
        seed = if (!is.null(seed)) seed + length(rows) else NULL,
        num_class = num_class,
        rank_average = FALSE,
        stack_space = resolved_space,
        verbose = FALSE
      )$weights
    }, error = function(e) fallback_weights(rows))
    w0 <- pmax(as.numeric(w0), 0.0)
    if (!any(is.finite(w0)) || sum(w0) <= 0) w0 <- rep(1.0 / n_candidates, n_candidates)
    w0 <- w0 / sum(w0)

    use_logit_fit <- identical(resolved_space, "logit") && task %in% c("classification", "multiclass")
    is_mat_sub <- is.matrix(work_clean[[1L]])
    work_mat <- if (!is_mat_sub) do.call(cbind, work_clean) else NULL
    eval_w <- function(w) {
      pred <- if (!is_mat_sub) {
        z <- as.numeric(work_mat %*% w)
        if (use_logit_fit) .logit_to_prob(z) else z
      } else {
        out_m <- matrix(0.0, nrow = nrow(work_clean[[1L]]), ncol = ncol(work_clean[[1L]]))
        for (j in seq_len(n_candidates)) {
          if (w[j] > 0) out_m <- out_m + w[j] * work_clean[[j]]
        }
        colnames(out_m) <- colnames(work_clean[[1L]])
        if (use_logit_fit) {
          .logit_to_prob(out_m)
        } else {
          rs <- rowSums(out_m)
          pos <- is.finite(rs) & rs > 0
          if (any(pos)) out_m[pos, ] <- out_m[pos, , drop = FALSE] / rs[pos]
          out_m
        }
      }
      sc <- tryCatch(
        if (is_mat_sub) compute_metric(y_clean, pred, task = task, metric = metric, num_class = num_class)
        else compute_metric(y_clean, pred, task = task, metric = metric),
        error = function(e) -Inf
      )
      if (length(sc) != 1L || !is.finite(sc)) -Inf else sc
    }

    s0 <- eval_w(w0)
    w_uni <- rep(1.0 / n_candidates, n_candidates)
    s_uni <- eval_w(w_uni)
    if (s_uni > s0) {
      w_best <- w_uni
      s_best <- s_uni
    } else {
      w_best <- w0
      s_best <- s0
    }

    if (n_candidates >= 2L) {
      u0 <- log(pmax(w_best, 1e-3))
      opt <- tryCatch(
        stats::optim(
          par = u0,
          fn = function(u) {
            um <- u - max(u)
            w <- exp(um)
            w <- w / sum(w)
            sc <- eval_w(w)
            if (is.finite(sc)) -sc else 1e12
          },
          method = "Nelder-Mead",
          control = list(maxit = min(150L, 30L * n_candidates))
        ),
        error = function(e) NULL
      )
      if (!is.null(opt) && is.finite(opt$value)) {
        u_opt <- opt$par - max(opt$par)
        w_opt <- exp(u_opt)
        w_opt <- w_opt / sum(w_opt)
        s_opt <- eval_w(w_opt)
        if (is.finite(s_opt) && s_opt > s_best + 1e-12) {
          w_best <- w_opt
          s_best <- s_opt
        }
      }
    }

    if (any(w_best < 1e-4) && any(w_best >= 1e-4)) {
      w_sp <- ifelse(w_best < 1e-4, 0.0, w_best)
      w_sp <- w_sp / sum(w_sp)
      s_sp <- eval_w(w_sp)
      if (is.finite(s_sp) && s_sp >= s_best - 1e-12) {
        w_best <- w_sp
      }
    }
    stats::setNames(w_best, candidate_names)
  }

  fit_weights_fold <- function(rows) {
    sub <- extract_clean_subset(rows)
    if (is.null(sub)) {
      return(fallback_weights(rows))
    }
    if (use_metric_opt) {
      return(fit_metric_weights(rows, sub))
    }
    n_c <- length(sub$y_clean)
    nf_in <- max(2L, min(5L, n_c %/% 4L))
    inner_fid <- if (n_c >= 6L) make_foldid(sub$y_clean, nf_in) else NULL
    w <- tryCatch(
      .fit_simplex_loss_weights(
        y_clean = sub$y_clean,
        raw_clean = sub$raw_clean,
        work_clean = sub$work_clean,
        task = task,
        num_class = num_class,
        use_logit = identical(resolved_space, "logit") && task %in% c("classification", "multiclass"),
        alpha = alpha,
        foldid = inner_fid,
        seed = seed
      ),
      error = function(e) NULL
    )
    if (is.null(w) || length(w) != n_candidates || !all(is.finite(w)) || sum(w) <= 0) {
      fallback_weights(rows)
    } else {
      stats::setNames(w / sum(w), candidate_names)
    }
  }

  if (verbose) {
    opt_label <- if (use_metric_opt) sprintf("metric-aware simplex (%s)", if (is.function(metric)) "custom" else metric) else sprintf("regularized simplex (space = %s)", resolved_space)
    message(sprintf("  Stacking %d island models with %s, nested over %d folds...",
                    n_candidates, opt_label, length(nest_folds)))
  }

  # Honest nested evaluation of the deployed procedure (scalar weights + weighted blending)
  pooled_preds <- NULL
  pooled_y <- NULL
  fold_fitnesses <- numeric(length(nest_folds))

  for (fi in seq_along(nest_folds)) {
    f <- nest_folds[fi]
    te <- which(folds == f)
    tr <- which(folds != f)

    w_f <- fit_weights_fold(tr)

    is_mat <- is.matrix(val_preds_list[[1]])
    preds_te <- blend_with(w_f, te)
    fold_fitnesses[fi] <- eval_fitness(y_true[te], preds_te)

    if (is.null(pooled_preds)) {
      pooled_preds <- if (is_mat) {
        matrix(NA_real_, nrow = n_obs, ncol = num_class)
      } else {
        rep(NA_real_, n_obs)
      }
      pooled_y <- y_true
    }
    if (is_mat) {
      pooled_preds[te, ] <- preds_te
    } else {
      pooled_preds[te] <- preds_te
    }

    if (verbose) {
      message(sprintf("  [Nest Fold %*d/%*d] Fitness: %.4f", k_fmt, fi, k_fmt, length(nest_folds), fold_fitnesses[fi]))
    }
  }

  stack_cv_fitness <- eval_fitness(pooled_y, pooled_preds)

  # Final weights on all level-2 rows
  final_w <- fit_weights_fold(seq_len(n_obs))
  final_fitness <- eval_fitness(y_true, blend_with(final_w))

  if (verbose) {
    message(sprintf("  Stack CV Fitness (honest): %.4f  |  Full-Fit Ensemble Fitness: %.4f", stack_cv_fitness, final_fitness))
  }

  list(
    weights = final_w,
    history = NULL,
    final_fitness = final_fitness,
    stack_cv_fitness = stack_cv_fitness,
    pooled_preds = pooled_preds
  )
}

#' Build Feature Matrix for Residual Blender
#'
#' Extracts the union of active recipe features on \code{data}, sanitizes and
#' median-imputes non-finite entries, and optionally expands numeric features
#' into B-spline bases when \code{mode = "spline_lm"}.
#'
#' @keywords internal
#' @noRd
.build_residual_design <- function(active_recipes, data, target_col = NULL,
                                   active_cat_schemas = NULL,
                                   mode = c("lm", "spline_lm"),
                                   fit_spec = NULL) {
  mode <- match.arg(mode)
  if (is.null(active_recipes) || length(active_recipes) == 0L) return(NULL)

  dt_base <- shallow_copy_dt(data.table::as.data.table(data))
  out_dt <- shallow_copy_dt(dt_base)
  all_features <- character(0)
  res_state_cache <- new.env(hash = TRUE, parent = emptyenv())
  res_preds_cache <- new.env(hash = TRUE, parent = emptyenv())

  for (name in names(active_recipes)) {
    ind_i <- active_recipes[[name]]
    if (is.null(fit_spec) && length(ind_i$genes) > 0L) {
      t_flags <- .classify_tainted_genes(ind_i$genes)$tainted
      if (any(t_flags)) {
        ind_i$genes <- ind_i$genes[!t_flags]
      }
    }
    dt_i <- shallow_copy_dt(out_dt)
    res_i <- apply_individual(
      ind_i, dt_i, val_data = NULL, target_col = NULL,
      allow_prune = TRUE, state_cache = res_state_cache, full_data = NULL,
      preds_cache_map = res_preds_cache
    )
    sub_dt <- res_i$train
    new_cols <- setdiff(names(sub_dt), names(out_dt))
    if (length(new_cols) > 0L) {
      for (col in new_cols) {
        data.table::set(out_dt, j = col, value = sub_dt[[col]])
      }
    }
    feats_i <- extract_individual_features(res_i$ind, target_col = target_col, unique = TRUE)
    all_features <- union(all_features, feats_i)
  }

  feature_names <- if (is.null(fit_spec)) {
    setdiff(all_features, target_col)
  } else {
    fit_spec$feature_names
  }
  if (length(feature_names) == 0L) return(NULL)

  missing_feats <- setdiff(feature_names, names(out_dt))
  if (length(missing_feats) > 0L) {
    for (mf in missing_feats) {
      out_dt[, (mf) := 0.0]
    }
  }

  feat_dt <- out_dt[, feature_names, with = FALSE]
  cs <- NULL
  if (!is.null(active_cat_schemas) && length(active_cat_schemas) > 0L) {
    merged_levels <- list()
    for (item in active_cat_schemas) {
      if (!is.null(item) && !is.null(item$levels)) {
        for (nm in names(item$levels)) {
          if (is.null(merged_levels[[nm]])) {
            merged_levels[[nm]] <- item$levels[[nm]]
          }
        }
      }
    }
    if (length(merged_levels) > 0L) {
      cs <- list(names = names(merged_levels), levels = merged_levels)
    }
  }
  x_mat <- .sanitize_feature_matrix(feat_dt, cat_schema = cs)
  if (is.null(x_mat) || ncol(x_mat) == 0L) return(NULL)
  cs_mat <- attr(x_mat, "cat_schema", exact = TRUE)

  col_means <- NULL
  spline_state <- NULL
  if (identical(mode, "spline_lm") &&
      requireNamespace("splines", quietly = TRUE) &&
      requireNamespace("Matrix", quietly = TRUE)) {
    if (is.null(fit_spec)) {
      sp <- .build_sparse_spline_design(
        x_mat,
        cat_schema = cs_mat,
        n_knots = 3L,
        degree = 3L,
        include_linear = TRUE,
        max_cat_levels = 32L
      )
      x_mat <- sp$matrix
      spline_state <- sp$state
    } else if (!is.null(fit_spec$spline_state)) {
      x_mat <- .build_sparse_spline_design(
        x_mat,
        cat_schema = cs_mat,
        state = fit_spec$spline_state
      )
      spline_state <- fit_spec$spline_state
    }
  } else {
    imp <- .impute_and_col_stats(
      x_mat,
      means = if (!is.null(fit_spec)) fit_spec$col_means else NULL,
      compute_sd = FALSE
    )
    x_mat <- imp$mat
    col_means <- imp$col_means
    if (requireNamespace("Matrix", quietly = TRUE)) {
      x_mat <- Matrix::Matrix(x_mat, sparse = TRUE)
    }
  }

  list(
    x = x_mat,
    spec = list(
      feature_names = feature_names,
      col_means = col_means,
      spline_state = spline_state,
      mode = mode
    )
  )
}

#' Fit Regularized Residual Blender on Top of Base Ensemble OOF Margin
#'
#' Fits a damped ridge (\code{alpha = 0}) \code{glmnet} model with
#' \code{offset = base_margin} over the union of active recipe features and
#' verifies via honest out-of-fold predictions that it improves over the base
#' ensemble. Returns \code{NULL} if no improvement is observed.
#'
#' @keywords internal
#' @noRd
.fit_residual_blender <- function(y_true, val_preds_list, weights,
                                  active_recipes, data, target_col,
                                  task, metric, num_class = NULL, classes = NULL,
                                  stack_space = "prob",
                                  residual_blender = c("none", "lm", "spline_lm"),
                                  fold_partition = NULL,
                                  active_cat_schemas = NULL,
                                  base_oof = NULL,
                                  rank_average = FALSE,
                                  seed = NULL, threads = NULL, verbose = FALSE) {
  residual_blender <- match.arg(residual_blender)
  if (identical(residual_blender, "none")) return(NULL)
  if (isTRUE(rank_average) && task %in% c("classification", "multiclass")) return(NULL)
  if (!requireNamespace("glmnet", quietly = TRUE)) {
    warning("Package 'glmnet' is required for residual_blender; skipping.")
    return(NULL)
  }

  n_y <- length(y_true)
  use_provided_oof <- !is.null(base_oof) &&
    (if (is.matrix(base_oof)) nrow(base_oof) == n_y && !any(!is.finite(base_oof)) else length(base_oof) == n_y && !any(!is.finite(base_oof)))
  if (!use_provided_oof) {
    base_oof <- .blend_ensemble_preds(val_preds_list, weights, stack_space = stack_space)
  }
  if (is.null(base_oof)) return(NULL)

  fam <- switch(task,
    regression = "gaussian",
    classification = "binomial",
    multiclass = "multinomial",
    return(NULL)
  )

  if (task == "regression") {
    y_fit <- as.numeric(y_true)
    base_margin <- as.numeric(base_oof)
  } else {
    lv <- if (!is.null(classes)) classes else sort(unique(as.character(y_true)))
    y_lab <- if (is.numeric(y_true) && length(lv) > 0L &&
                 all(stats::na.omit(y_true) %in% (seq_along(lv) - 1))) {
      lv[as.integer(y_true) + 1]
    } else {
      as.character(y_true)
    }
    y_fit <- factor(y_lab, levels = lv)
    if (task == "classification") {
      base_margin <- .prob_to_logit(as.numeric(base_oof))
    } else {
      base_margin <- .prob_to_logit(base_oof)
      colnames(base_margin) <- lv
    }
  }

  design <- .build_residual_design(
    active_recipes = active_recipes,
    data = data,
    target_col = target_col,
    active_cat_schemas = active_cat_schemas,
    mode = residual_blender
  )
  if (is.null(design) || ncol(design$x) == 0L || nrow(design$x) != length(y_fit)) {
    return(NULL)
  }

  n_obs <- length(y_fit)
  foldid <- if (!is.null(fold_partition) && length(fold_partition) == n_obs &&
                length(unique(fold_partition)) >= 2L) {
    as.integer(factor(fold_partition))
  } else {
    with_seed(if (!is.null(seed)) seed + 17919L else NULL, function() {
      sample(rep(seq_len(min(5L, max(2L, n_obs %/% 4L))), length.out = n_obs))
    })
  }

  fit <- tryCatch({
    glmnet::cv.glmnet(
      x = design$x,
      y = y_fit,
      family = fam,
      alpha = 0,
      offset = base_margin,
      foldid = foldid,
      keep = TRUE,
      standardize = TRUE
    )
  }, error = function(e) NULL)
  if (is.null(fit) || is.null(fit$fit.preval)) return(NULL)

  eval_fn <- function(y, p) {
    if (is.null(p) || length(p) == 0L) return(-Inf)
    mask <- if (is.matrix(p)) !is.na(p[, 1L]) & !is.na(y) else !is.na(p) & !is.na(y)
    if (!any(mask)) return(-Inf)
    res <- tryCatch(
      if (is.matrix(p)) compute_metric(y[mask], p[mask, , drop = FALSE], task = task, metric = metric, num_class = num_class)
      else compute_metric(y[mask], p[mask], task = task, metric = metric),
      error = function(e) -Inf
    )
    if (is.na(res) || is.nan(res)) -Inf else res
  }

  idx_min <- which.min(abs(fit$lambda - fit$lambda.min))
  oof_pred <- if (fam == "gaussian") {
    as.numeric(fit$fit.preval[, idx_min])
  } else if (fam == "binomial") {
    stats::plogis(as.numeric(fit$fit.preval[, idx_min]))
  } else {
    .logit_to_prob(fit$fit.preval[, , idx_min])
  }

  base_score <- eval_fn(y_true, base_oof)
  blend_score <- eval_fn(y_true, oof_pred)
  if (!is.finite(blend_score) || blend_score <= base_score + 1e-6) {
    if (verbose) {
      message(sprintf("  Residual blender (%s) did not improve OOF (%.4f <= %.4f); keeping base ensemble.",
                      residual_blender, blend_score, base_score))
    }
    return(NULL)
  }

  if (verbose) {
    message(sprintf("  Residual blender (%s) improved OOF: %.4f -> %.4f",
                    residual_blender, base_score, blend_score))
  }

  structure(
    list(
      fit = fit,
      spec = design$spec,
      active_recipes = active_recipes,
      active_cat_schemas = active_cat_schemas,
      target_col = target_col,
      task = task,
      classes = if (task == "multiclass") levels(y_fit) else classes,
      stack_space = stack_space,
      mode = residual_blender,
      base_score = base_score,
      blender_score = blend_score,
      oof_preds = oof_pred
    ),
    class = "evo_residual_blender"
  )
}

#' Predict with Fitted Residual Blender Using Base Ensemble Predictions as Offset
#'
#' @keywords internal
#' @noRd
.predict_residual_blender <- function(blender, base_preds, newdata) {
  if (is.null(blender) || is.null(blender$fit)) return(base_preds)

  design <- .build_residual_design(
    active_recipes = blender$active_recipes,
    data = newdata,
    target_col = blender$target_col,
    active_cat_schemas = blender$active_cat_schemas,
    mode = blender$mode,
    fit_spec = blender$spec
  )
  if (is.null(design)) return(base_preds)

  newoffset <- if (blender$task == "regression") {
    as.numeric(base_preds)
  } else if (blender$task == "classification") {
    .prob_to_logit(as.numeric(base_preds))
  } else {
    m <- .prob_to_logit(base_preds)
    if (!is.null(blender$classes)) colnames(m) <- blender$classes
    m
  }

  pred <- tryCatch({
    stats::predict(
      blender$fit,
      newx = design$x,
      s = "lambda.min",
      newoffset = newoffset,
      type = "response"
    )
  }, error = function(e) NULL)
  if (is.null(pred)) return(base_preds)

  if (blender$task == "multiclass") {
    p_mat <- pred[, , 1L, drop = TRUE]
    if (!is.matrix(p_mat)) {
      p_mat <- matrix(p_mat, nrow = nrow(design$x), ncol = length(blender$classes))
    }
    return(format_multiclass_predictions(p_mat, blender$classes))
  }
  as.numeric(pred)
}
