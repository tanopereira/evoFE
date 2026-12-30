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
#' Resolves \code{"prob"}, \code{"logit"}, \code{"rank"}, or \code{"auto"} into
#' a concrete blending space (\code{"prob"} or \code{"logit"}).
#'
#' @keywords internal
#' @noRd
.resolve_stack_space <- function(stack_space = c("prob", "logit", "rank", "auto"),
                                 task = "classification",
                                 metric = NULL,
                                 rank_average = FALSE) {
  if (is.null(stack_space)) stack_space <- "prob"
  stack_space <- match.arg(stack_space, c("prob", "logit", "rank", "auto"))
  if (identical(stack_space, "rank")) {
    return("prob")
  }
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
.blend_ensemble_preds <- function(preds_list, weights, stack_space = "prob", intercept = NULL) {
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
    if (!is.finite(wj) || abs(wj) <= 1e-15) next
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
      out <- numeric(length(preds_list[[1L]]))
    }
    if (!is.null(intercept) && length(intercept) == 1L && is.finite(intercept)) {
      out <- out + as.numeric(intercept)
    }
    return(if (use_logit) .logit_to_prob(out) else as.vector(out))
  }
  if (is.null(out)) return(NULL)
  if (!is.null(intercept) && length(intercept) == ncol(out) && all(is.finite(intercept))) {
    out <- sweep(out, 2L, as.numeric(intercept), "+")
  }
  if (use_logit) {
    return(.logit_to_prob(out))
  }
  out <- pmax(out, 0.0)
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
    R_mat <- P_mat - y_num
    rm(P_mat)

    prepare_rows <- function(idx) {
      Rs <- if (length(idx) == n_clean && identical(idx, seq_len(n_clean))) R_mat else R_mat[idx, , drop = FALSE]
      ns <- nrow(Rs)
      list(G = crossprod(Rs) / ns, n = ns)
    }
    eval_stats_mse <- function(st, w) {
      max(0.0, as.numeric(crossprod(w, as.numeric(st$G %*% w))))
    }
    solve_prepared <- function(prep, gamma, u_init = rep(0.0, M)) {
      sp <- gamma * y_var * pen
      last_u <- NULL
      last_res <- NULL
      cache_u <- function(u) {
        if (!identical(u, last_u)) {
          ew <- exp(u - max(u))
          w <- ew / sum(ew)
          Gw <- as.numeric(prep$G %*% w)
          val <- max(0.0, sum(w * Gw)) + sum(sp * (w - u0)^2)
          gw <- 2.0 * Gw + 2.0 * sp * (w - u0)
          last_u <<- u
          last_res <<- list(val = val, gw = gw, w = w)
        }
        last_res
      }
      opt <- tryCatch(
        stats::optim(
          u_init,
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
        par_c <- opt$par - mean(opt$par)
        ew <- exp(par_c - max(par_c))
        list(w = ew / sum(ew), par = par_c)
      } else {
        list(w = u0, par = rep(0.0, M))
      }
    }
    gamma_grid <- c(0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    full_prep <- prepare_rows(seq_len(n_clean))
    loss_on_rows <- function(w, idx = NULL) {
      if (is.null(idx)) return(eval_stats_mse(full_prep, w))
      eval_stats_mse(prepare_rows(idx), w)
    }
    loss_on_prep <- function(w, prep) eval_stats_mse(prep, w)
  } else if (identical(task, "classification")) {
    y_num <- as.numeric(encode_binary_target(y_clean))
    if (isTRUE(use_logit)) {
      Z_mat <- do.call(cbind, lapply(work_clean, as.numeric))
      prepare_rows <- function(idx) {
        Zs <- if (length(idx) == n_clean && identical(idx, seq_len(n_clean))) Z_mat else Z_mat[idx, , drop = FALSE]
        ys <- y_num[idx]
        list(Z = Zs, y = ys, n = length(ys))
      }
      loss_on_prep <- function(w, prep) {
        eta <- as.numeric(prep$Z %*% w)
        mean(log1p(exp(-abs(eta))) + pmax(eta, 0.0) - prep$y * eta)
      }
      solve_prepared <- function(prep, gamma, u_init = rep(0.0, M)) {
        Zs <- prep$Z
        ys <- prep$y
        ns <- prep$n
        sp <- gamma * pen
        last_u <- NULL
        last_res <- NULL
        cache_u <- function(u) {
          if (!identical(u, last_u)) {
            ew <- exp(u - max(u))
            w <- ew / sum(ew)
            eta <- as.numeric(Zs %*% w)
            val <- mean(log1p(exp(-abs(eta))) + pmax(eta, 0.0) - ys * eta) + sum(sp * (w - u0)^2)
            p_hat <- stats::plogis(pmin(pmax(eta, -35.0), 35.0))
            gw <- as.numeric(crossprod(Zs, p_hat - ys)) / ns + 2.0 * sp * (w - u0)
            last_u <<- u
            last_res <<- list(val = val, gw = gw, w = w)
          }
          last_res
        }
        opt <- tryCatch(
          stats::optim(
            u_init,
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
          par_c <- opt$par - mean(opt$par)
          ew <- exp(par_c - max(par_c))
          list(w = ew / sum(ew), par = par_c)
        } else {
          list(w = u0, par = rep(0.0, M))
        }
      }
    } else {
      P_mat <- do.call(cbind, lapply(raw_clean, function(p) {
        pmin(pmax(as.numeric(p), 1e-7), 1.0 - 1e-7)
      }))
      prepare_rows <- function(idx) {
        Ps <- if (length(idx) == n_clean && identical(idx, seq_len(n_clean))) P_mat else P_mat[idx, , drop = FALSE]
        ys <- y_num[idx]
        list(P = Ps, y = ys, n = length(ys))
      }
      loss_on_prep <- function(w, prep) {
        ys <- prep$y
        ph <- pmin(pmax(as.numeric(prep$P %*% w), 1e-7), 1.0 - 1e-7)
        -mean(ys * log(ph) + (1.0 - ys) * log(1.0 - ph))
      }
      solve_prepared <- function(prep, gamma, u_init = rep(0.0, M)) {
        Ps <- prep$P
        ys <- prep$y
        ns <- prep$n
        sp <- gamma * pen
        last_u <- NULL
        last_res <- NULL
        cache_u <- function(u) {
          if (!identical(u, last_u)) {
            ew <- exp(u - max(u))
            w <- ew / sum(ew)
            ph <- pmin(pmax(as.numeric(Ps %*% w), 1e-7), 1.0 - 1e-7)
            val <- -mean(ys * log(ph) + (1.0 - ys) * log(1.0 - ph)) + sum(sp * (w - u0)^2)
            r_vec <- (1.0 - ys) / (1.0 - ph) - ys / ph
            gw <- as.numeric(crossprod(Ps, r_vec)) / ns + 2.0 * sp * (w - u0)
            last_u <<- u
            last_res <<- list(val = val, gw = gw, w = w)
          }
          last_res
        }
        opt <- tryCatch(
          stats::optim(
            u_init,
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
          par_c <- opt$par - mean(opt$par)
          ew <- exp(par_c - max(par_c))
          list(w = ew / sum(ew), par = par_c)
        } else {
          list(w = u0, par = rep(0.0, M))
        }
      }
    }
    gamma_grid <- c(0.0, 1e-4, 1e-3, 1e-2, 1e-1)
    full_prep <- prepare_rows(seq_len(n_clean))
    loss_on_rows <- function(w, idx = NULL) {
      if (is.null(idx)) return(loss_on_prep(w, full_prep))
      loss_on_prep(w, prepare_rows(idx))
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
      prepare_rows <- function(idx) {
        Ts <- if (length(idx) == n_clean && identical(idx, seq_len(n_clean))) T_mat else T_mat[idx, , drop = FALSE]
        list(T = Ts, n = nrow(Ts))
      }
      loss_on_prep <- function(w, prep) {
        pt <- pmax(as.numeric(prep$T %*% w), 1e-7)
        -mean(log(pt))
      }
      solve_prepared <- function(prep, gamma, u_init = rep(0.0, M)) {
        Ts <- prep$T
        ns <- prep$n
        sp <- gamma * pen
        last_u <- NULL
        last_res <- NULL
        cache_u <- function(u) {
          if (!identical(u, last_u)) {
            ew <- exp(u - max(u))
            w <- ew / sum(ew)
            pt <- pmax(as.numeric(Ts %*% w), 1e-7)
            val <- -mean(log(pt)) + sum(sp * (w - u0)^2)
            gw <- -as.numeric(crossprod(Ts, 1.0 / pt)) / ns + 2.0 * sp * (w - u0)
            last_u <<- u
            last_res <<- list(val = val, gw = gw, w = w)
          }
          last_res
        }
        opt <- tryCatch(
          stats::optim(
            u_init,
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
          par_c <- opt$par - mean(opt$par)
          ew <- exp(par_c - max(par_c))
          list(w = ew / sum(ew), par = par_c)
        } else {
          list(w = u0, par = rep(0.0, M))
        }
      }
    } else {
      Z_mats <- work_clean
      prepare_rows <- function(idx) {
        ns <- length(idx)
        Z_flat <- vapply(Z_mats, function(Zm) {
          if (ns == n_clean && identical(idx, seq_len(n_clean))) as.numeric(Zm) else as.numeric(Zm[idx, , drop = FALSE])
        }, numeric(ns * C))
        if (!is.matrix(Z_flat)) Z_flat <- matrix(Z_flat, nrow = ns * C, ncol = M)
        list(Z_flat = Z_flat, idx_mat = cbind(seq_len(ns), y_col[idx]), n = ns)
      }
      loss_on_prep <- function(w, prep) {
        ns <- prep$n
        H <- matrix(as.numeric(prep$Z_flat %*% w), nrow = ns, ncol = C)
        rmax <- H[cbind(seq_len(ns), max.col(H, ties.method = "first"))]
        eh <- exp(H - rmax)
        rs <- rowSums(eh)
        mean(rmax + log(rs) - H[prep$idx_mat])
      }
      solve_prepared <- function(prep, gamma, u_init = rep(0.0, M)) {
        ns <- prep$n
        Z_flat <- prep$Z_flat
        idx_mat <- prep$idx_mat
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
            u_init,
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
          par_c <- opt$par - mean(opt$par)
          ew <- exp(par_c - max(par_c))
          list(w = ew / sum(ew), par = par_c)
        } else {
          list(w = u0, par = rep(0.0, M))
        }
      }
    }
    gamma_grid <- c(0.0, 1e-4, 1e-3, 1e-2, 1e-1)
    full_prep <- prepare_rows(seq_len(n_clean))
    loss_on_rows <- function(w, idx = NULL) {
      if (is.null(idx)) return(loss_on_prep(w, full_prep))
      loss_on_prep(w, prepare_rows(idx))
    }
  }

  # Inner CV selection over regularization grid, uniform weights, and single-best corners
  u_folds <- if (!is.null(foldid) && length(foldid) == n_clean) sort(unique(foldid)) else integer(0)
  use_inner_cv <- length(u_folds) >= 2L && n_clean >= 6L

  if (!use_inner_cv) {
    w_best <- solve_prepared(full_prep, 1e-3)$w
  } else {
    # For M-dimensional simplex gamma selection on massive N (>40k), subsample inner-CV rows
    # deterministically across folds/classes while keeping full-data baseline checks & final BFGS exact on 100% of rows
    max_inner_cv_rows <- 40000L
    if (!identical(task, "regression") && n_clean > max_inner_cv_rows) {
      cv_pool_idx <- with_seed(if (!is.null(seed)) as.integer(seed) + 31337L else 31337L, function() {
        per_fold <- lapply(u_folds, function(fk) {
          f_rows <- which(foldid == fk)
          take_k <- max(2L, as.integer(round(max_inner_cv_rows * (length(f_rows) / n_clean))))
          if (length(f_rows) <= take_k) f_rows else sort(sample(f_rows, take_k))
        })
        sort(unlist(per_fold, use.names = FALSE))
      })
      foldid_cv <- foldid[cv_pool_idx]
      fold_tr_idx <- lapply(u_folds, function(fk) cv_pool_idx[foldid_cv != fk])
      fold_va_idx <- lapply(u_folds, function(fk) cv_pool_idx[foldid_cv == fk])
      n_cv_tot <- length(cv_pool_idx)
    } else {
      fold_tr_idx <- lapply(u_folds, function(fk) which(foldid != fk))
      fold_va_idx <- lapply(u_folds, function(fk) which(foldid == fk))
      n_cv_tot <- n_clean
    }
    fold_wts <- vapply(fold_va_idx, length, integer(1L)) / n_cv_tot
    fold_tr_preps <- lapply(fold_tr_idx, prepare_rows)
    fold_va_preps <- lapply(fold_va_idx, prepare_rows)

    n_gam <- length(gamma_grid)
    gamma_cv <- rep(0.0, n_gam)
    par_by_gam <- vector("list", n_gam)
    for (gi in seq_len(n_gam)) par_by_gam[[gi]] <- matrix(0.0, nrow = M, ncol = length(u_folds))

    # Warm-start BFGS continuation from highest shrinkage (near uniform u=0) down to gamma=0
    for (fi in seq_along(u_folds)) {
      u_curr <- rep(0.0, M)
      tr_p <- fold_tr_preps[[fi]]
      va_p <- fold_va_preps[[fi]]
      wt_f <- fold_wts[fi]
      for (gi in rev(seq_len(n_gam))) {
        sol <- solve_prepared(tr_p, gamma_grid[gi], u_init = u_curr)
        u_curr <- sol$par
        par_by_gam[[gi]][, fi] <- u_curr
        l_va <- loss_on_prep(sol$w, va_p)
        gamma_cv[gi] <- gamma_cv[gi] + wt_f * l_va
      }
    }
    gamma_cv[!is.finite(gamma_cv)] <- Inf

    best_g_idx <- which.min(gamma_cv)
    best_gamma <- gamma_grid[best_g_idx]
    best_gam_loss <- gamma_cv[best_g_idx]
    u_warm <- rowMeans(par_by_gam[[best_g_idx]])
    if (any(!is.finite(u_warm))) u_warm <- rep(0.0, M)

    # Compare directly against fixed uniform & single-best corners on 100% of rows
    full_loss_u0 <- loss_on_rows(u0)
    solo_losses <- vapply(seq_len(M), function(j) {
      ej <- numeric(M); ej[j] <- 1.0
      loss_on_rows(ej)
    }, numeric(1L))
    best_solo_j <- which.min(solo_losses)
    best_solo_loss <- solo_losses[best_solo_j]

    # When inner CV was subsampled, evaluate best_gamma's full-data fit directly to avoid scale drift
    w_cand_full <- NULL
    if (n_cv_tot < n_clean) {
      w_cand_full <- solve_prepared(full_prep, best_gamma, u_init = u_warm)$w
      # Evaluate CV-selected shrinkage solution on the subsampled CV loss for baseline gating
      u0_cv_loss <- sum(vapply(seq_along(u_folds), function(fi) fold_wts[fi] * loss_on_prep(u0, fold_va_preps[[fi]]), numeric(1L)))
      ej_best <- numeric(M); ej_best[best_solo_j] <- 1.0
      solo_cv_loss <- sum(vapply(seq_along(u_folds), function(fi) fold_wts[fi] * loss_on_prep(ej_best, fold_va_preps[[fi]]), numeric(1L)))
      cmp_u0 <- u0_cv_loss
      cmp_solo <- solo_cv_loss
    } else {
      cmp_u0 <- full_loss_u0
      cmp_solo <- best_solo_loss
    }

    if (is.finite(cmp_u0) && cmp_u0 <= best_gam_loss - 1e-12 && cmp_u0 <= cmp_solo) {
      w_best <- u0
    } else if (is.finite(cmp_solo) && cmp_solo < best_gam_loss - 1e-12 && cmp_solo < cmp_u0) {
      w_best <- numeric(M); w_best[best_solo_j] <- 1.0
    } else {
      w_best <- if (!is.null(w_cand_full)) w_cand_full else solve_prepared(full_prep, best_gamma, u_init = u_warm)$w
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
    n_sub <- length(y_sub)
    k <- max(2L, min(k, n_sub))
    if (fam == "gaussian") {
      return(seeded_sample(rep(seq_len(k), length.out = n_sub)))
    }
    fid <- integer(n_sub)
    f_y <- if (is.factor(y_sub)) droplevels(y_sub) else factor(y_sub)
    grp_list <- split(seq_len(n_sub), f_y)
    for (ids in grp_list) {
      if (length(ids) == 0L) next
      fid[ids] <- seeded_sample(rep(seq_len(min(k, length(ids))), length.out = length(ids)))
    }
    un <- which(fid == 0L)
    if (length(un) > 0L) {
      fid[un] <- seeded_sample(rep(seq_len(k), length.out = length(un)))
    }
    if (length(unique(fid[fid > 0L])) < min(2L, n_sub)) {
      fid <- seeded_sample(rep(seq_len(k), length.out = n_sub))
    }
    fid
  }

  valid_all <- if (is.matrix(y_true)) rowSums(is.na(y_true)) == 0L else !is.na(y_true)
  for (pv in preds_for_fit) {
    valid_all <- valid_all & (if (is.matrix(pv)) rowSums(!is.finite(pv)) == 0L else is.finite(pv))
  }
  all_rows_clean <- all(valid_all)

  extract_clean_subset <- function(rows) {
    if (all_rows_clean && length(rows) == n_obs && identical(rows, seq_len(n_obs))) {
      return(list(y_clean = y_true, raw_clean = val_preds_list, work_clean = preds_for_fit))
    }
    keep_rows <- if (all_rows_clean) rows else rows[valid_all[rows]]
    if (length(keep_rows) == 0L) return(NULL)
    list(
      y_clean = if (is.matrix(y_true)) y_true[keep_rows, , drop = FALSE] else y_true[keep_rows],
      raw_clean = lapply(val_preds_list, function(p) if (is.matrix(p)) p[keep_rows, , drop = FALSE] else p[keep_rows]),
      work_clean = lapply(preds_for_fit, function(p) if (is.matrix(p)) p[keep_rows, , drop = FALSE] else p[keep_rows])
    )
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
      nm_eval_fn <- eval_w
      if (length(y_clean) > 50000L) {
        sub_nm_idx <- with_seed(if (!is.null(seed)) as.integer(seed) + 4242L else 4242L, function() {
          sort(sample.int(length(y_clean), 50000L))
        })
        y_nm <- if (is.matrix(y_clean)) y_clean[sub_nm_idx, , drop = FALSE] else y_clean[sub_nm_idx]
        work_mat_nm <- if (!is_mat_sub) work_mat[sub_nm_idx, , drop = FALSE] else NULL
        work_clean_nm <- if (is_mat_sub) lapply(work_clean, function(m) m[sub_nm_idx, , drop = FALSE]) else NULL
        nm_eval_fn <- function(w) {
          pred <- if (!is_mat_sub) {
            z <- as.numeric(work_mat_nm %*% w)
            if (use_logit_fit) .logit_to_prob(z) else z
          } else {
            out_m <- matrix(0.0, nrow = nrow(work_clean_nm[[1L]]), ncol = ncol(work_clean_nm[[1L]]))
            for (j in seq_len(n_candidates)) {
              if (w[j] > 0) out_m <- out_m + w[j] * work_clean_nm[[j]]
            }
            colnames(out_m) <- colnames(work_clean_nm[[1L]])
            if (use_logit_fit) .logit_to_prob(out_m) else {
              rs <- rowSums(out_m)
              pos <- is.finite(rs) & rs > 0
              if (any(pos)) out_m[pos, ] <- out_m[pos, , drop = FALSE] / rs[pos]
              out_m
            }
          }
          sc <- tryCatch(
            if (is_mat_sub) compute_metric(y_nm, pred, task = task, metric = metric, num_class = num_class)
            else compute_metric(y_nm, pred, task = task, metric = metric),
            error = function(e) -Inf
          )
          if (length(sc) != 1L || !is.finite(sc)) -Inf else sc
        }
      }
      u0 <- log(pmax(w_best, 1e-3))
      opt <- tryCatch(
        stats::optim(
          par = u0,
          fn = function(u) {
            um <- u - max(u)
            w <- exp(um)
            w <- w / sum(w)
            sc <- nm_eval_fn(w)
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

#' Fit Regularized Ridge Meta-Stacker Shrunk Toward Uniform Simplex With Intercept
#'
#' Allows bounded signed de-biasing weights and intercept correction (in raw space
#' for regression and logit space for classification/multiclass), selecting L2
#' shrinkage via inner CV and verifying honestly on outer nested folds.
#'
#' @keywords internal
#' @noRd
.fit_ridge_meta_weights <- function(y_clean, work_clean, task, num_class = NULL,
                                    foldid = NULL, seed = NULL) {
  M <- length(work_clean)
  u0 <- rep(1.0 / M, M)
  n_clean <- length(y_clean)
  if (M <= 1L || n_clean < 6L) {
    b0_def <- if (identical(task, "multiclass")) rep(0.0, if (!is.null(num_class)) as.integer(num_class) else ncol(work_clean[[1L]])) else 0.0
    return(list(weights = rep(1.0, M), intercept = b0_def))
  }

  pen <- .compute_stack_penalty_factor(work_clean)
  if (length(pen) != M || any(!is.finite(pen))) pen <- rep(1.0, M)
  lam_grid <- c(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)

  if (identical(task, "regression")) {
    y_num <- as.numeric(y_clean)
    y_var <- max(1e-12, stats::var(y_num))
    P_mat <- do.call(cbind, lapply(work_clean, as.numeric))
    X_full <- cbind(1.0, P_mat)
    r0_full <- y_num - as.numeric(P_mat %*% u0)

    prepare_rows <- function(idx) {
      Xs <- if (length(idx) == n_clean && identical(idx, seq_len(n_clean))) X_full else X_full[idx, , drop = FALSE]
      rs <- if (length(idx) == n_clean && identical(idx, seq_len(n_clean))) r0_full else r0_full[idx]
      ys <- y_num[idx]
      ns <- length(ys)
      list(XtX = crossprod(Xs) / ns, Xtr = as.numeric(crossprod(Xs, rs)) / ns, Xs = Xs, ys = ys, n = ns)
    }
    solve_prep <- function(prep, lam, par_init = NULL) {
      # Regularize delta = w - u0; intercept b0 gets tiny stabilizing ridge 1e-8
      reg_diag <- c(1e-8, lam * y_var * pen)
      A <- prep$XtX + diag(reg_diag, nrow = M + 1L, ncol = M + 1L)
      sol <- tryCatch(solve(A, prep$Xtr), error = function(e) NULL)
      if (is.null(sol) || any(!is.finite(sol))) {
        return(list(w = u0, b0 = 0.0))
      }
      w <- u0 + sol[-1L]
      # Safety cap on L1 weight norm to prevent extreme extrapolation
      if (sum(abs(w)) > 3.0) {
        sc <- 3.0 / sum(abs(w))
        w <- u0 + sc * (w - u0)
      }
      list(w = w, b0 = as.numeric(sol[1L]))
    }
    loss_prep <- function(fit, prep) {
      pred <- fit$b0 + as.numeric(prep$Xs[, -1L, drop = FALSE] %*% fit$w)
      mean((pred - prep$ys)^2)
    }
    full_prep <- prepare_rows(seq_len(n_clean))
    b0_zero <- 0.0
  } else if (identical(task, "classification")) {
    y_num <- as.numeric(encode_binary_target(y_clean))
    Z_mat <- do.call(cbind, lapply(work_clean, as.numeric))

    prepare_rows <- function(idx) {
      Zs <- if (length(idx) == n_clean && identical(idx, seq_len(n_clean))) Z_mat else Z_mat[idx, , drop = FALSE]
      ys <- y_num[idx]
      list(Z = Zs, y = ys, n = length(ys))
    }
    loss_prep <- function(fit, prep) {
      eta <- fit$b0 + as.numeric(prep$Z %*% fit$w)
      mean(log1p(exp(-abs(eta))) + pmax(eta, 0.0) - prep$y * eta)
    }
    solve_prep <- function(prep, lam, par_init = NULL) {
      if (is.null(par_init)) par_init <- c(0.0, u0)
      Zs <- prep$Z
      ys <- prep$y
      ns <- prep$n
      sp <- lam * pen
      last_p <- NULL
      last_r <- NULL
      cache_p <- function(par) {
        if (!identical(par, last_p)) {
          b0 <- par[1L]
          w <- par[-1L]
          eta <- b0 + as.numeric(Zs %*% w)
          val <- mean(log1p(exp(-abs(eta))) + pmax(eta, 0.0) - ys * eta) +
            sum(sp * (w - u0)^2) + 1e-6 * b0 * b0
          p_hat <- stats::plogis(pmin(pmax(eta, -35.0), 35.0))
          diff_y <- p_hat - ys
          gb0 <- mean(diff_y) + 2e-6 * b0
          gw <- as.numeric(crossprod(Zs, diff_y)) / ns + 2.0 * sp * (w - u0)
          last_p <<- par
          last_r <<- list(val = val, gr = c(gb0, gw))
        }
        last_r
      }
      opt <- tryCatch(
        stats::optim(
          par_init,
          fn = function(par) cache_p(par)$val,
          gr = function(par) cache_p(par)$gr,
          method = "BFGS",
          control = list(maxit = 150L, reltol = 1e-9)
        ),
        error = function(e) NULL
      )
      if (!is.null(opt) && is.finite(opt$value) && all(is.finite(opt$par))) {
        w <- opt$par[-1L]
        if (sum(abs(w)) > 3.0) {
          sc <- 3.0 / sum(abs(w))
          w <- u0 + sc * (w - u0)
        }
        list(w = w, b0 = as.numeric(opt$par[1L]), par = c(as.numeric(opt$par[1L]), w))
      } else {
        list(w = u0, b0 = 0.0, par = c(0.0, u0))
      }
    }
    full_prep <- prepare_rows(seq_len(n_clean))
    b0_zero <- 0.0
  } else {
    C <- if (!is.null(num_class)) as.integer(num_class) else ncol(work_clean[[1L]])
    y_col <- .encode_multiclass_zero_index(y_clean, C) + 1L
    Z_mats <- work_clean

    prepare_rows <- function(idx) {
      ns <- length(idx)
      Z_flat <- vapply(Z_mats, function(Zm) {
        if (ns == n_clean && identical(idx, seq_len(n_clean))) as.numeric(Zm) else as.numeric(Zm[idx, , drop = FALSE])
      }, numeric(ns * C))
      if (!is.matrix(Z_flat)) Z_flat <- matrix(Z_flat, nrow = ns * C, ncol = M)
      list(Z_flat = Z_flat, idx_mat = cbind(seq_len(ns), y_col[idx]), n = ns)
    }
    loss_prep <- function(fit, prep) {
      ns <- prep$n
      H <- matrix(as.numeric(prep$Z_flat %*% fit$w), nrow = ns, ncol = C)
      H <- sweep(H, 2L, fit$b0, "+")
      rmax <- H[cbind(seq_len(ns), max.col(H, ties.method = "first"))]
      eh <- exp(H - rmax)
      mean(rmax + log(rowSums(eh)) - H[prep$idx_mat])
    }
    solve_prep <- function(prep, lam, par_init = NULL) {
      if (is.null(par_init)) par_init <- c(rep(0.0, C), u0)
      ns <- prep$n
      Z_flat <- prep$Z_flat
      idx_mat <- prep$idx_mat
      sp <- lam * pen
      last_p <- NULL
      last_r <- NULL
      cache_p <- function(par) {
        if (!identical(par, last_p)) {
          b0 <- par[seq_len(C)]
          w <- par[(C + 1L):(C + M)]
          H <- matrix(as.numeric(Z_flat %*% w), nrow = ns, ncol = C)
          H <- sweep(H, 2L, b0, "+")
          rmax <- H[cbind(seq_len(ns), max.col(H, ties.method = "first"))]
          eh <- exp(H - rmax)
          rs <- rowSums(eh)
          val <- mean(rmax + log(rs) - H[idx_mat]) + sum(sp * (w - u0)^2) + 1e-4 * sum(b0 * b0)
          D <- eh / rs
          D[idx_mat] <- D[idx_mat] - 1.0
          gb0 <- colMeans(D) + 2e-4 * b0
          gw <- as.numeric(crossprod(Z_flat, as.numeric(D))) / ns + 2.0 * sp * (w - u0)
          last_p <<- par
          last_r <<- list(val = val, gr = c(gb0, gw))
        }
        last_r
      }
      opt <- tryCatch(
        stats::optim(
          par_init,
          fn = function(par) cache_p(par)$val,
          gr = function(par) cache_p(par)$gr,
          method = "BFGS",
          control = list(maxit = 150L, reltol = 1e-9)
        ),
        error = function(e) NULL
      )
      if (!is.null(opt) && is.finite(opt$value) && all(is.finite(opt$par))) {
        b0 <- opt$par[seq_len(C)]
        b0 <- b0 - mean(b0)
        w <- opt$par[(C + 1L):(C + M)]
        if (sum(abs(w)) > 3.0) {
          sc <- 3.0 / sum(abs(w))
          w <- u0 + sc * (w - u0)
        }
        list(w = w, b0 = b0, par = c(b0, w))
      } else {
        list(w = u0, b0 = rep(0.0, C), par = c(rep(0.0, C), u0))
      }
    }
    full_prep <- prepare_rows(seq_len(n_clean))
    b0_zero <- rep(0.0, C)
  }

  u_folds <- if (!is.null(foldid) && length(foldid) == n_clean) sort(unique(foldid)) else integer(0)
  use_inner_cv <- length(u_folds) >= 2L && n_clean >= 10L
  if (!use_inner_cv) {
    sol <- solve_prep(full_prep, 0.1)
    return(list(weights = sol$w, intercept = sol$b0))
  }

  max_inner_cv_rows <- 40000L
  if (!identical(task, "regression") && n_clean > max_inner_cv_rows) {
    cv_pool_idx <- with_seed(if (!is.null(seed)) as.integer(seed) + 41337L else 41337L, function() {
      per_fold <- lapply(u_folds, function(fk) {
        f_rows <- which(foldid == fk)
        take_k <- max(2L, as.integer(round(max_inner_cv_rows * (length(f_rows) / n_clean))))
        if (length(f_rows) <= take_k) f_rows else sort(sample(f_rows, take_k))
      })
      sort(unlist(per_fold, use.names = FALSE))
    })
    foldid_cv <- foldid[cv_pool_idx]
    fold_tr_idx <- lapply(u_folds, function(fk) cv_pool_idx[foldid_cv != fk])
    fold_va_idx <- lapply(u_folds, function(fk) cv_pool_idx[foldid_cv == fk])
    n_cv_tot <- length(cv_pool_idx)
  } else {
    fold_tr_idx <- lapply(u_folds, function(fk) which(foldid != fk))
    fold_va_idx <- lapply(u_folds, function(fk) which(foldid == fk))
    n_cv_tot <- n_clean
  }
  fold_wts <- vapply(fold_va_idx, length, integer(1L)) / n_cv_tot
  fold_tr_preps <- lapply(fold_tr_idx, prepare_rows)
  fold_va_preps <- lapply(fold_va_idx, prepare_rows)

  n_lam <- length(lam_grid)
  lam_cv <- rep(0.0, n_lam)
  for (fi in seq_along(u_folds)) {
    tr_p <- fold_tr_preps[[fi]]
    va_p <- fold_va_preps[[fi]]
    wt_f <- fold_wts[fi]
    par_curr <- NULL
    for (li in rev(seq_len(n_lam))) {
      sol <- if (identical(task, "regression") || is.null(par_curr)) {
        solve_prep(tr_p, lam_grid[li])
      } else {
        solve_prep(tr_p, lam_grid[li], par_init = par_curr)
      }
      if (!is.null(sol$par)) par_curr <- sol$par
      lam_cv[li] <- lam_cv[li] + wt_f * loss_prep(sol, va_p)
    }
  }
  lam_cv[!is.finite(lam_cv)] <- Inf
  best_li <- which.min(lam_cv)
  best_lam <- lam_grid[best_li]
  best_lam_loss <- lam_cv[best_li]

  u0_fit <- list(w = u0, b0 = b0_zero)
  u0_cv_loss <- sum(vapply(seq_along(u_folds), function(fi) fold_wts[fi] * loss_prep(u0_fit, fold_va_preps[[fi]]), numeric(1L)))
  if (is.finite(u0_cv_loss) && u0_cv_loss <= best_lam_loss - 1e-12) {
    return(list(weights = u0, intercept = b0_zero))
  }
  sol_full <- solve_prep(full_prep, best_lam)
  list(weights = sol_full$w, intercept = sol_full$b0)
}

#' Internal Regularized Ridge Meta-Stacking Engine (Signed Weights + Intercept)
#' @keywords internal
#' @noRd
.ridge_stack_select <- function(y_true, val_preds_list, task, metric,
                                num_class = NULL, classes = NULL,
                                stack_folds = 5L, fold_partition = NULL,
                                seed = NULL, rank_average = FALSE,
                                stack_space = "auto", verbose = FALSE) {
  n_candidates <- length(val_preds_list)
  candidate_names <- names(val_preds_list)
  n_obs <- if (is.matrix(val_preds_list[[1L]])) nrow(val_preds_list[[1L]]) else length(val_preds_list[[1L]])

  if (isTRUE(rank_average)) {
    val_preds_list <- lapply(val_preds_list, rank_transform_predictions)
  }

  # Always operate in logit space for classification/multiclass to guarantee valid probabilities
  resolved_space <- if (task %in% c("classification", "multiclass")) "logit" else "prob"
  preds_for_fit <- if (identical(resolved_space, "logit")) {
    lapply(val_preds_list, .prob_to_logit)
  } else {
    val_preds_list
  }

  eval_fitness <- function(y, p) {
    if (is.null(p) || length(p) == 0L) return(-Inf)
    mask <- if (is.matrix(p)) !is.na(p[, 1L]) & !is.na(y) else !is.na(p) & !is.na(y)
    if (!any(mask)) return(-Inf)
    res <- tryCatch(
      if (is.matrix(p)) compute_metric(y[mask], p[mask, , drop = FALSE], task = task, metric = metric, num_class = num_class)
      else compute_metric(y[mask], p[mask], task = task, metric = metric),
      error = function(e) -Inf
    )
    if (length(res) != 1L || !is.finite(res)) -Inf else res
  }

  folds <- if (!is.null(fold_partition) && length(fold_partition) == n_obs && anyDuplicated(fold_partition) > 0L &&
               length(unique(fold_partition)) >= 2L) {
    as.integer(factor(fold_partition))
  } else {
    with_seed(if (!is.null(seed)) seed + 7919L else NULL, function() {
      sample(rep(seq_len(stack_folds), length.out = n_obs))
    })
  }
  nest_folds <- sort(unique(folds))

  valid_all <- if (is.matrix(y_true)) rowSums(is.na(y_true)) == 0L else !is.na(y_true)
  for (pv in preds_for_fit) {
    valid_all <- valid_all & (if (is.matrix(pv)) rowSums(!is.finite(pv)) == 0L else is.finite(pv))
  }

  fit_fold <- function(rows) {
    keep_rows <- rows[valid_all[rows]]
    b0_def <- if (identical(task, "multiclass")) rep(0.0, if (!is.null(num_class)) as.integer(num_class) else ncol(preds_for_fit[[1L]])) else 0.0
    if (length(keep_rows) < 6L) {
      return(list(weights = stats::setNames(rep(1.0 / n_candidates, n_candidates), candidate_names), intercept = b0_def))
    }
    y_sub <- if (is.matrix(y_true)) y_true[keep_rows, , drop = FALSE] else y_true[keep_rows]
    w_sub <- lapply(preds_for_fit, function(p) if (is.matrix(p)) p[keep_rows, , drop = FALSE] else p[keep_rows])
    nf_in <- max(2L, min(5L, length(keep_rows) %/% 4L))
    in_fid <- with_seed(if (!is.null(seed)) as.integer(seed) + length(keep_rows) else NULL, function() {
      if (identical(task, "regression")) {
        sample(rep(seq_len(nf_in), length.out = length(keep_rows)))
      } else {
        stratified_kfold_ids(y_sub, nf_in, task = task)
      }
    })
    res_f <- tryCatch(
      .fit_ridge_meta_weights(y_clean = y_sub, work_clean = w_sub, task = task,
                              num_class = num_class, foldid = in_fid, seed = seed),
      error = function(e) list(weights = rep(1.0 / n_candidates, n_candidates), intercept = b0_def)
    )
    list(weights = stats::setNames(as.numeric(res_f$weights), candidate_names), intercept = res_f$intercept)
  }

  blend_with <- function(fit_obj, rows = NULL) {
    preds_sub <- if (is.null(rows)) {
      val_preds_list
    } else {
      lapply(val_preds_list, function(p) if (is.matrix(p)) p[rows, , drop = FALSE] else p[rows])
    }
    .blend_ensemble_preds(preds_sub, fit_obj$weights, stack_space = resolved_space, intercept = fit_obj$intercept)
  }

  is_mat <- is.matrix(val_preds_list[[1L]])
  pooled_preds <- if (is_mat) matrix(NA_real_, nrow = n_obs, ncol = num_class) else rep(NA_real_, n_obs)
  for (f in nest_folds) {
    te <- which(folds == f)
    tr <- which(folds != f)
    fit_f <- fit_fold(tr)
    preds_te <- blend_with(fit_f, te)
    if (is_mat) pooled_preds[te, ] <- preds_te else pooled_preds[te] <- preds_te
  }
  if (is_mat && !is.null(classes)) colnames(pooled_preds) <- classes

  stack_cv_fitness <- eval_fitness(y_true, pooled_preds)
  final_fit <- fit_fold(seq_len(n_obs))
  final_fitness <- eval_fitness(y_true, blend_with(final_fit))

  if (verbose) {
    message(sprintf("  Ridge-Stack CV Fitness (honest, space = %s): %.4f  |  Full-Fit Ensemble Fitness: %.4f",
                    resolved_space, stack_cv_fitness, final_fitness))
  }

  list(
    weights = final_fit$weights,
    intercept = final_fit$intercept,
    stack_space = resolved_space,
    history = NULL,
    final_fitness = final_fitness,
    stack_cv_fitness = stack_cv_fitness,
    pooled_preds = pooled_preds
  )
}

#' Compute Row-Wise Base-Model Disagreement Meta-Features for Residual Blending
#' @keywords internal
#' @noRd
.build_disagreement_meta_features <- function(preds_list, task, stack_space = "prob") {
  if (is.null(preds_list) || length(preds_list) < 2L) return(NULL)
  use_logit <- identical(stack_space, "logit") && task %in% c("classification", "multiclass")
  if (!is.matrix(preds_list[[1L]])) {
    M <- length(preds_list)
    n <- length(preds_list[[1L]])
    mat <- matrix(0.0, nrow = n, ncol = M)
    for (j in seq_len(M)) {
      v <- as.numeric(preds_list[[j]])
      if (use_logit) v <- .prob_to_logit(v)
      v[!is.finite(v)] <- 0.0
      mat[, j] <- v
    }
    rmean <- rowMeans(mat)
    # Vectorized unbiased row SD and range (zero per-row apply overhead)
    rsd <- sqrt(pmax(0.0, rowSums((mat - rmean)^2) / max(1.0, as.numeric(M - 1L))))
    rmin <- do.call(pmin, lapply(seq_len(M), function(j) mat[, j]))
    rmax <- do.call(pmax, lapply(seq_len(M), function(j) mat[, j]))
    out <- cbind(ens_disagree_sd = rsd, ens_disagree_range = rmax - rmin)
    return(out)
  }
  # Multiclass: per-row average across-class SD across base models + top-1 spread
  M <- length(preds_list)
  n <- nrow(preds_list[[1L]])
  C <- ncol(preds_list[[1L]])
  mean_m <- Reduce("+", preds_list) / M
  var_acc <- matrix(0.0, nrow = n, ncol = C)
  top1_mat <- matrix(0.0, nrow = n, ncol = M)
  for (j in seq_len(M)) {
    pj <- preds_list[[j]]
    pj[!is.finite(pj)] <- 1.0 / C
    var_acc <- var_acc + (pj - mean_m)^2
    top1_mat[, j] <- pj[cbind(seq_len(n), max.col(pj, ties.method = "first"))]
  }
  avg_sd <- rowMeans(sqrt(pmax(0.0, var_acc / max(1.0, as.numeric(M - 1L)))))
  t1_min <- do.call(pmin, lapply(seq_len(M), function(j) top1_mat[, j]))
  t1_max <- do.call(pmax, lapply(seq_len(M), function(j) top1_mat[, j]))
  cbind(ens_disagree_sd = avg_sd, ens_disagree_top1_range = t1_max - t1_min)
}

#' Build Feature Matrix for Residual Blender
#'
#' Extracts the union of active recipe features on \code{data}, sanitizes and
#' median-imputes non-finite entries, and optionally expands numeric features
#' into B-spline bases when \code{mode = "spline_lm"}.
#'
#' @keywords internal
#' @noRd
.strip_untainted_residual_recipes <- function(active_recipes) {
  if (is.null(active_recipes) || length(active_recipes) == 0L) return(active_recipes)
  out <- vector("list", length(active_recipes))
  names(out) <- names(active_recipes)
  for (i in seq_along(active_recipes)) {
    ind_i <- active_recipes[[i]]
    if (!is.null(ind_i) && !is.null(ind_i$genes) && length(ind_i$genes) > 0L) {
      t_flags <- .classify_tainted_genes(ind_i$genes)$tainted
      if (any(t_flags)) {
        ind_i$genes <- ind_i$genes[!t_flags]
      }
    }
    out[[i]] <- if (!is.null(ind_i)) strip_loo_state(ind_i) else ind_i
  }
  out
}

.build_residual_design <- function(active_recipes, data, target_col = NULL,
                                   active_cat_schemas = NULL,
                                   mode = c("lm", "spline_lm"),
                                   fit_spec = NULL) {
  mode <- match.arg(mode)
  if (is.null(active_recipes) || length(active_recipes) == 0L) return(NULL)

  active_recipes <- .strip_untainted_residual_recipes(active_recipes)

  dt_base <- shallow_copy_dt(data.table::as.data.table(data))
  out_dt <- shallow_copy_dt(dt_base)
  all_features <- character(0)
  res_state_cache <- new.env(hash = TRUE, parent = emptyenv())
  res_preds_cache <- new.env(hash = TRUE, parent = emptyenv())

  for (name in names(active_recipes)) {
    ind_i <- active_recipes[[name]]
    if (is.null(ind_i)) next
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

  cs <- if (!is.null(fit_spec) && !is.null(fit_spec$cat_schema)) {
    fit_spec$cat_schema
  } else if (!is.null(active_cat_schemas) && length(active_cat_schemas) > 0L) {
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
      list(names = names(merged_levels), levels = merged_levels)
    } else {
      NULL
    }
  } else {
    NULL
  }

  out_dt <- .fill_missing_features(out_dt, feature_names, cat_schema = cs)
  feat_dt <- .shallow_select_dt(out_dt, feature_names)
  x_mat <- .sanitize_feature_matrix(feat_dt, cat_schema = cs, feature_names = feature_names)
  if (is.null(x_mat) || ncol(x_mat) == 0L) return(NULL)
  cs_mat <- attr(x_mat, "cat_schema", exact = TRUE)
  if (is.null(cs_mat)) cs_mat <- cs

  col_means <- NULL
  spline_state <- NULL
  lm_ohe_state <- NULL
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
  } else if (!is.null(fit_spec) && !is.null(fit_spec$lm_ohe_state)) {
    x_mat <- .build_lm_ohe_design(
      x_mat,
      cat_schema = cs_mat,
      state = fit_spec$lm_ohe_state,
      max_cat_levels = 32L
    )
    lm_ohe_state <- fit_spec$lm_ohe_state
  } else if (is.null(fit_spec) && !is.null(cs_mat) && length(cs_mat$names) > 0L) {
    ohe <- .build_lm_ohe_design(
      x_mat,
      cat_schema = cs_mat,
      state = NULL,
      max_cat_levels = 32L
    )
    x_mat <- ohe$matrix
    lm_ohe_state <- ohe$state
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
      cat_schema = cs_mat,
      col_means = col_means,
      spline_state = spline_state,
      lm_ohe_state = lm_ohe_state,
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
#' Fit a tightly regularized shallow LightGBM residual booster on top of base_margin
#'
#' Strictly outer-fold out-of-fold evaluated on \code{foldid} with \code{init_score = base_margin}.
#' @keywords internal
#' @noRd
.fit_gbm_residual_candidate <- function(x_fit, y_true, base_margin, task, metric,
                                        foldid, eval_fn, threads = 1L) {
  if (!requireNamespace("lightgbm", quietly = TRUE)) return(NULL)
  if (!(task %in% c("regression", "classification"))) return(NULL)
  n_obs <- nrow(x_fit)
  if (is.null(n_obs) || n_obs < 60L) return(NULL)

  x_mat <- if (inherits(x_fit, "Matrix")) as.matrix(x_fit) else as.matrix(x_fit)
  storage.mode(x_mat) <- "double"
  if (ncol(x_mat) == 0L) return(NULL)
  keep_cols <- seq_len(ncol(x_mat))
  if (ncol(x_mat) > 64L) {
    # Prioritize disagreement meta-features (tail columns) plus highest-variance design cols
    v_sc <- apply(x_mat, 2L, function(v) {
      s <- stats::sd(v, na.rm = TRUE)
      if (is.finite(s)) s else 0.0
    })
    keep_cols <- sort(order(-v_sc)[seq_len(64L)])
    x_mat <- x_mat[, keep_cols, drop = FALSE]
  }
  x_mat[!is.finite(x_mat)] <- 0.0

  y_num <- if (identical(task, "classification")) as.numeric(encode_binary_target(y_true)) else as.numeric(y_true)
  u_f <- sort(unique(foldid))
  if (length(u_f) < 2L) return(NULL)

  n_th <- max(1L, as.integer(if (!is.null(threads)) threads else getOption("evoFE.threads", 1L)))
  lgb_params <- list(
    objective = if (identical(task, "classification")) "binary" else "regression",
    boosting_type = "gbdt",
    learning_rate = 0.03,
    max_depth = 2L,
    num_leaves = 4L,
    min_data_in_leaf = max(16L, min(128L, as.integer(n_obs %/% 40L))),
    lambda_l2 = 15.0,
    feature_fraction = 0.8,
    bagging_fraction = 0.8,
    bagging_freq = 1L,
    num_threads = n_th,
    verbose = -1L,
    deterministic = TRUE,
    seed = 42L,
    feature_fraction_seed = 42L,
    bagging_seed = 42L
  )

  oof_margin <- rep(NA_real_, n_obs)
  fold_boosters <- vector("list", length(u_f))
  fold_strs <- vector("list", length(u_f))
  for (fi in seq_along(u_f)) {
    fk <- u_f[fi]
    tr <- which(foldid != fk)
    va <- which(foldid == fk)
    if (length(tr) < 20L || length(va) < 1L) return(NULL)
    dtr <- lightgbm::lgb.Dataset(
      data = x_mat[tr, , drop = FALSE],
      label = y_num[tr],
      init_score = base_margin[tr],
      free_raw_data = TRUE
    )
    dva <- lightgbm::lgb.Dataset(
      data = x_mat[va, , drop = FALSE],
      label = y_num[va],
      init_score = base_margin[va],
      reference = dtr,
      free_raw_data = TRUE
    )
    mod_k <- tryCatch(
      lightgbm::lgb.train(
        params = lgb_params,
        data = dtr,
        nrounds = 80L,
        valids = list(val = dva),
        early_stopping_rounds = 12L,
        verbose = -1L
      ),
      error = function(e) NULL
    )
    if (is.null(mod_k)) return(NULL)
    bi <- tryCatch(as.integer(mod_k$best_iter), error = function(e) 0L)
    if (is.na(bi) || bi <= 0L) return(NULL)
    raw_delta <- tryCatch(
      as.numeric(stats::predict(mod_k, x_mat[va, , drop = FALSE], type = "raw", params = list(num_threads = n_th))),
      error = function(e) NULL
    )
    if (is.null(raw_delta) || length(raw_delta) != length(va) || any(!is.finite(raw_delta))) return(NULL)
    oof_margin[va] <- base_margin[va] + raw_delta
    fold_boosters[[fi]] <- mod_k
    fold_strs[[fi]] <- tryCatch(mod_k$save_model_to_string(), error = function(e) NULL)
  }

  if (any(!is.finite(oof_margin))) return(NULL)
  oof_pred <- if (identical(task, "classification")) stats::plogis(oof_margin) else oof_margin
  sc <- eval_fn(y_true, oof_pred)
  if (!is.finite(sc)) return(NULL)

  list(
    fold_boosters = fold_boosters,
    fold_strs = fold_strs,
    keep_cols = keep_cols,
    oof_pred = oof_pred,
    score = sc
  )
}

#' @keywords internal
#' @noRd
.fit_residual_blender <- function(y_true, val_preds_list, weights,
                                  active_recipes, data, target_col,
                                  task, metric, num_class = NULL, classes = NULL,
                                  stack_space = "prob",
                                  intercept = NULL,
                                  residual_blender = c("none", "auto", "lm", "spline_lm", "gbm"),
                                  fold_partition = NULL,
                                  active_cat_schemas = NULL,
                                  base_oof = NULL,
                                  rank_average = FALSE,
                                  seed = NULL, threads = NULL, verbose = FALSE) {
  residual_blender <- match.arg(residual_blender)
  if (identical(residual_blender, "none")) return(NULL)
  if (isTRUE(rank_average)) return(NULL)

  is_auto_rb <- identical(residual_blender, "auto")
  is_gbm_only <- identical(residual_blender, "gbm")
  if (!is_gbm_only && !requireNamespace("glmnet", quietly = TRUE)) {
    if (!is_auto_rb || !requireNamespace("lightgbm", quietly = TRUE)) {
      warning("Package 'glmnet' is required for residual_blender; skipping.")
      return(NULL)
    }
  }
  if (is_gbm_only && !requireNamespace("lightgbm", quietly = TRUE)) {
    warning("Package 'lightgbm' is required for residual_blender = 'gbm'; skipping.")
    return(NULL)
  }

  eff_mode <- if (is_auto_rb || is_gbm_only) "lm" else residual_blender

  n_y <- length(y_true)
  use_provided_oof <- !is.null(base_oof) &&
    (if (is.matrix(base_oof)) nrow(base_oof) == n_y && !any(!is.finite(base_oof)) else length(base_oof) == n_y && !any(!is.finite(base_oof)))
  if (!use_provided_oof) {
    base_oof <- .blend_ensemble_preds(val_preds_list, weights, stack_space = stack_space, intercept = intercept)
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

  clean_recipes <- .strip_untainted_residual_recipes(active_recipes)
  design <- .build_residual_design(
    active_recipes = clean_recipes,
    data = data,
    target_col = target_col,
    active_cat_schemas = active_cat_schemas,
    mode = eff_mode
  )
  if (is.null(design) || ncol(design$x) == 0L || nrow(design$x) != length(y_fit)) {
    return(NULL)
  }

  # Augment with base-model disagreement meta-features in "auto" and "gbm" modes
  use_disagreement <- (is_auto_rb || is_gbm_only) && length(val_preds_list) >= 2L
  x_fit <- design$x
  if (isTRUE(use_disagreement)) {
    dis_mat <- .build_disagreement_meta_features(val_preds_list, task = task, stack_space = stack_space)
    if (!is.null(dis_mat) && nrow(dis_mat) == nrow(x_fit)) {
      x_fit <- if (inherits(x_fit, "Matrix")) {
        cbind(x_fit, Matrix::Matrix(dis_mat, sparse = TRUE))
      } else {
        cbind(x_fit, dis_mat)
      }
    } else {
      use_disagreement <- FALSE
    }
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

  base_score <- eval_fn(y_true, base_oof)
  min_gain <- if (is_auto_rb) 1e-5 else 1e-6

  check_passes <- function(oof_cand, cand_sc) {
    if (!is.finite(cand_sc) || cand_sc <= base_score + min_gain) return(FALSE)
    if (is_auto_rb || is_gbm_only) {
      u_f <- sort(unique(foldid))
      if (length(u_f) >= 3L) {
        f_wins <- sum(vapply(u_f, function(fk) {
          idx_k <- which(foldid == fk)
          pb <- if (is.matrix(base_oof)) base_oof[idx_k, , drop = FALSE] else base_oof[idx_k]
          pr <- if (is.matrix(oof_cand)) oof_cand[idx_k, , drop = FALSE] else oof_cand[idx_k]
          eval_fn(y_true[idx_k], pr) > eval_fn(y_true[idx_k], pb)
        }, logical(1L)))
        if (f_wins <= (length(u_f) / 2.0)) return(FALSE)
      }
    }
    TRUE
  }

  # 1. Ridge / spline-ridge candidate
  best_kind <- NULL
  best_score <- -Inf
  best_oof <- NULL
  best_fit <- NULL
  best_gbm <- NULL
  sc_lm_tried <- NA_real_
  sc_gbm_tried <- NA_real_

  if (!is_gbm_only && requireNamespace("glmnet", quietly = TRUE)) {
    fit <- tryCatch({
      glmnet::cv.glmnet(
        x = x_fit,
        y = y_fit,
        family = fam,
        alpha = 0,
        offset = base_margin,
        foldid = foldid,
        keep = TRUE,
        standardize = TRUE
      )
    }, error = function(e) NULL)
    if (!is.null(fit) && !is.null(fit$fit.preval)) {
      idx_min <- which.min(abs(fit$lambda - fit$lambda.min))
      oof_pred <- if (fam == "gaussian") {
        as.numeric(fit$fit.preval[, idx_min])
      } else if (fam == "binomial") {
        stats::plogis(as.numeric(fit$fit.preval[, idx_min]))
      } else {
        .logit_to_prob(fit$fit.preval[, , idx_min])
      }
      fit$fit.preval <- NULL
      fit$foldid <- NULL
      fit$call <- call("cv.glmnet", alpha = 0)
      if (!is.null(fit$glmnet.fit)) {
        fit$glmnet.fit$call <- call("glmnet", alpha = 0)
      }
      sc_lm <- eval_fn(y_true, oof_pred)
      sc_lm_tried <- sc_lm
      if (check_passes(oof_pred, sc_lm)) {
        best_kind <- eff_mode
        best_score <- sc_lm
        best_oof <- oof_pred
        best_fit <- fit
      }
    }
  }

  # 2. Shallow depth-2 LightGBM regime-aware residual candidate (for "gbm" or "auto")
  if ((is_gbm_only || is_auto_rb) && task %in% c("regression", "classification") &&
      n_obs >= 80L && requireNamespace("lightgbm", quietly = TRUE)) {
    gbm_res <- .fit_gbm_residual_candidate(
      x_fit = x_fit,
      y_true = y_true,
      base_margin = base_margin,
      task = task,
      metric = metric,
      foldid = foldid,
      eval_fn = eval_fn,
      threads = threads
    )
    if (!is.null(gbm_res) && is.finite(gbm_res$score)) {
      sc_gbm_tried <- gbm_res$score
    }
    if (!is.null(gbm_res) && check_passes(gbm_res$oof_pred, gbm_res$score) &&
        gbm_res$score > best_score + 1e-6) {
      best_kind <- "gbm"
      best_score <- gbm_res$score
      best_oof <- gbm_res$oof_pred
      best_fit <- NULL
      best_gbm <- gbm_res
    }
  }

  cand_parts <- c(
    if (is.finite(sc_lm_tried)) sprintf("%s: %.5f", eff_mode, sc_lm_tried),
    if (is.finite(sc_gbm_tried)) sprintf("gbm: %.5f", sc_gbm_tried)
  )
  cand_str <- if (length(cand_parts) > 0L) paste0(" [", paste(cand_parts, collapse = " | "), "]") else ""

  if (is.null(best_kind)) {
    if (verbose) {
      message(sprintf("  [Residual Blender] (%s) did not improve OOF (base: %.5f%s); keeping base ensemble.",
                      residual_blender, base_score, cand_str))
    }
    return(NULL)
  }

  if (verbose) {
    message(sprintf("  [Residual Blender] (%s -> %s) improved OOF: %.5f -> %.5f%s",
                    residual_blender, best_kind, base_score, best_score, cand_str))
  }

  structure(
    list(
      fit = best_fit,
      gbm_fit = if (!is.null(best_gbm)) list(
        fold_boosters = best_gbm$fold_boosters,
        fold_strs = best_gbm$fold_strs,
        keep_cols = best_gbm$keep_cols
      ) else NULL,
      spec = design$spec,
      active_recipes = clean_recipes,
      active_cat_schemas = active_cat_schemas,
      target_col = target_col,
      task = task,
      classes = if (task == "multiclass") levels(y_fit) else classes,
      stack_space = stack_space,
      design_mode = eff_mode,
      mode = best_kind,
      use_disagreement = isTRUE(use_disagreement),
      base_score = base_score,
      blender_score = best_score,
      oof_preds = best_oof
    ),
    class = "evo_residual_blender"
  )
}

#' Predict with Fitted Residual Blender Using Base Ensemble Predictions as Offset
#'
#' @keywords internal
#' @noRd
.predict_residual_blender <- function(blender, base_preds, newdata, preds_list = NULL) {
  if (is.null(blender) || (is.null(blender$fit) && is.null(blender$gbm_fit))) return(base_preds)

  d_mode <- if (!is.null(blender$design_mode)) blender$design_mode else blender$mode
  if (identical(d_mode, "gbm")) d_mode <- "lm"
  design <- .build_residual_design(
    active_recipes = blender$active_recipes,
    data = newdata,
    target_col = blender$target_col,
    active_cat_schemas = blender$active_cat_schemas,
    mode = d_mode,
    fit_spec = blender$spec
  )
  if (is.null(design)) return(base_preds)

  x_new <- design$x
  if (isTRUE(blender$use_disagreement)) {
    dis_new <- .build_disagreement_meta_features(
      preds_list,
      task = blender$task,
      stack_space = blender$stack_space
    )
    if (is.null(dis_new) || nrow(dis_new) != nrow(x_new)) return(base_preds)
    x_new <- if (inherits(x_new, "Matrix")) {
      cbind(x_new, Matrix::Matrix(dis_new, sparse = TRUE))
    } else {
      cbind(x_new, dis_new)
    }
  }

  newoffset <- if (blender$task == "regression") {
    as.numeric(base_preds)
  } else if (blender$task == "classification") {
    .prob_to_logit(as.numeric(base_preds))
  } else {
    m <- .prob_to_logit(base_preds)
    if (!is.null(blender$classes)) colnames(m) <- blender$classes
    m
  }

  if (identical(blender$mode, "gbm") && !is.null(blender$gbm_fit)) {
    if (!requireNamespace("lightgbm", quietly = TRUE)) return(base_preds)
    x_mat <- as.matrix(x_new)
    storage.mode(x_mat) <- "double"
    kc <- blender$gbm_fit$keep_cols
    if (!is.null(kc) && max(kc) <= ncol(x_mat)) {
      x_mat <- x_mat[, kc, drop = FALSE]
    }
    x_mat[!is.finite(x_mat)] <- 0.0
    n_th <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
    boosters <- blender$gbm_fit$fold_boosters
    strs <- blender$gbm_fit$fold_strs
    delta_sum <- rep(0.0, nrow(x_mat))
    n_ok <- 0L
    for (bi in seq_along(boosters)) {
      p_k <- tryCatch(
        as.numeric(stats::predict(boosters[[bi]], x_mat, type = "raw", params = list(num_threads = n_th))),
        error = function(e) {
          if (!is.null(strs[[bi]]) && nzchar(strs[[bi]])) {
            m_r <- tryCatch(lightgbm::lgb.load(model_str = strs[[bi]]), error = function(e2) NULL)
            if (!is.null(m_r)) {
              return(as.numeric(stats::predict(m_r, x_mat, type = "raw", params = list(num_threads = n_th))))
            }
          }
          NULL
        }
      )
      if (!is.null(p_k) && length(p_k) == nrow(x_mat) && all(is.finite(p_k))) {
        delta_sum <- delta_sum + p_k
        n_ok <- n_ok + 1L
      }
    }
    if (n_ok == 0L) return(base_preds)
    comb_margin <- newoffset + (delta_sum / n_ok)
    return(if (identical(blender$task, "classification")) stats::plogis(comb_margin) else as.numeric(comb_margin))
  }

  pred <- tryCatch({
    stats::predict(
      blender$fit,
      newx = x_new,
      s = "lambda.min",
      newoffset = newoffset,
      type = "response"
    )
  }, error = function(e) NULL)
  if (is.null(pred)) return(base_preds)

  if (blender$task == "multiclass") {
    p_mat <- pred[, , 1L, drop = TRUE]
    if (!is.matrix(p_mat)) {
      p_mat <- matrix(p_mat, nrow = nrow(x_new), ncol = length(blender$classes))
    }
    return(format_multiclass_predictions(p_mat, blender$classes))
  }
  as.numeric(pred)
}
