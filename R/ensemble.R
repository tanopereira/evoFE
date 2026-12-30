#' Smooth Quantile-Interpolation Mapper with Exponential Tail Extrapolation
#'
#' Maps test-time predictions to strictly monotone (0, 1) percentile scores using
#' at most \code{max_knots} quantile knots and exponential tails beyond \code{[min, max]}.
#'
#' @keywords internal
#' @noRd
.make_smooth_rank_mapper <- function(vp, max_knots = 2048L) {
  vp_fin <- as.numeric(vp)
  vp_fin <- vp_fin[is.finite(vp_fin)]
  n <- length(vp_fin)
  if (n == 0L) {
    return(function(x) rep(0.5, length(x)))
  }
  v <- if (n >= 1024L) {
    sort.int(vp_fin, method = "radix")
  } else {
    sort.int(vp_fin, method = "shell")
  }
  if (n == 1L || v[1L] == v[n]) {
    v0 <- v[1L]
    rm(vp_fin, v)
    force(v0)
    return(function(x) {
      d <- as.numeric(x) - v0
      out <- 0.5 + 0.49 * tanh(d)
      out[!is.finite(out)] <- 0.5
      out
    })
  }
  # O(N) exact run-length midranks on sorted v (replaces O(N) factor tapply)
  is_new <- c(TRUE, v[-1L] != v[-n])
  starts <- which(is_new)
  ends <- c(starts[-1L] - 1L, n)
  u_x <- v[starts]
  u_p <- (0.5 * (as.numeric(starts) + as.numeric(ends)) - 0.5) / n
  if (length(u_x) > max_knots) {
    keep <- unique(as.integer(round(seq.int(1L, length(u_x), length.out = max_knots))))
    u_x <- u_x[keep]
    u_p <- u_p[keep]
  }
  x_min <- u_x[1L]
  x_max <- u_x[length(u_x)]
  y_min <- u_p[1L]
  y_max <- u_p[length(u_p)]
  # O(1) type-7 IQR directly on sorted v without re-sorting 500k floats
  idx_q <- 1.0 + (n - 1.0) * c(0.25, 0.75)
  lo_q <- as.integer(floor(idx_q))
  hi_q <- as.integer(ceiling(idx_q))
  h_q <- idx_q - lo_q
  q_vals <- (1.0 - h_q) * v[lo_q] + h_q * v[hi_q]
  iqr_s <- max(1e-8, q_vals[2L] - q_vals[1L], (x_max - x_min) * 0.1)
  rm(vp_fin, v, is_new, starts, ends, idx_q, lo_q, hi_q, h_q, q_vals)
  force(u_x); force(u_p); force(x_min); force(x_max); force(y_min); force(y_max); force(iqr_s)
  function(new_p) {
    xp <- as.numeric(new_p)
    out <- stats::approx(x = u_x, y = u_p, xout = xp, method = "linear", rule = 2L, ties = "ordered")$y
    lo <- is.finite(xp) & (xp < x_min)
    if (any(lo)) {
      out[lo] <- y_min * exp(-((x_min - xp[lo]) / iqr_s))
    }
    hi <- is.finite(xp) & (xp > x_max)
    if (any(hi)) {
      out[hi] <- 1.0 - (1.0 - y_max) * exp(-((xp[hi] - x_max) / iqr_s))
    }
    out[!is.finite(xp)] <- 0.5
    out
  }
}

#' Nested-CV Leave-One-Model-Out Copy-Control Pruning for Stage 5 Stacking
#'
#' Tests whether dropping any individual model from the candidate pool strictly
#' improves nested-CV D1 stacking fitness across both fold consensus (>= 60% folds)
#' and paired bootstrap confirmation (>= 90% of deterministic resamples).
#'
#' @keywords internal
#' @noRd
.prune_stage5_candidates_lomo <- function(y_true, val_preds_list, task, metric,
                                          num_class = NULL, classes = NULL,
                                          folds, stack_alpha = 0.5, seed = NULL,
                                          rank_average = FALSE, stack_space = "prob",
                                          eval_metric, base_st = NULL) {
  all_names <- names(val_preds_list)
  n_cands <- length(all_names)
  n_obs <- if (is.matrix(val_preds_list[[1L]])) nrow(val_preds_list[[1L]]) else length(val_preds_list[[1L]])
  if (n_cands < 4L || n_obs < 40L) return(NULL)

  u_folds <- sort(unique(folds))
  req_wins <- max(2L, as.integer(ceiling(0.6 * length(u_folds))))
  is_mat <- is.matrix(val_preds_list[[1L]])

  # Pre-generate deterministic bootstrap indices once (zero global RNG mutation)
  n_boot <- if (n_obs > 10000L) 40L else 80L
  boot_seed <- if (!is.null(seed)) as.integer(seed) + 31337L else 31337L
  boot_idx_list <- with_seed(boot_seed, function() {
    lapply(seq_len(n_boot), function(b) sample.int(n_obs, n_obs, replace = TRUE))
  })

  cur_names <- all_names
  cur_st <- if (!is.null(base_st)) {
    base_st
  } else {
    .stack_select(
      y_true = y_true, val_preds_list = val_preds_list[cur_names],
      task = task, metric = metric, num_class = num_class, classes = classes,
      stack_folds = length(u_folds), fold_partition = folds, alpha = stack_alpha,
      seed = seed, rank_average = rank_average, stack_space = stack_space, verbose = FALSE
    )
  }
  if (is.null(cur_st) || !is.finite(cur_st$stack_cv_fitness) || is.null(cur_st$pooled_preds)) {
    return(NULL)
  }

  dropped <- character(0L)
  max_drops <- min(3L, n_cands - 2L)

  for (step_i in seq_len(max_drops)) {
    if (length(cur_names) <= 2L) break
    base_sc <- cur_st$stack_cv_fitness
    base_oof <- cur_st$pooled_preds
    base_f_sc <- vapply(u_folds, function(f) {
      te <- which(folds == f)
      p_te <- if (is_mat) base_oof[te, , drop = FALSE] else base_oof[te]
      y_te <- if (is.matrix(y_true)) y_true[te, , drop = FALSE] else y_true[te]
      eval_metric(y_te, p_te)
    }, numeric(1L))

    # Screen at most 12 candidates (prioritizing lowest-weight members when M > 12)
    check_order <- if (length(cur_names) > 12L && !is.null(cur_st$weights)) {
      w_c <- cur_st$weights[cur_names]
      w_c[is.na(w_c)] <- 0.0
      cur_names[order(w_c)][seq_len(12L)]
    } else {
      cur_names
    }

    best_drop_nm <- NULL
    best_drop_gain <- 1e-6
    best_drop_st <- NULL

    for (cand_nm in check_order) {
      sub_nms <- setdiff(cur_names, cand_nm)
      st_m <- tryCatch(
        .stack_select(
          y_true = y_true, val_preds_list = val_preds_list[sub_nms],
          task = task, metric = metric, num_class = num_class, classes = classes,
          stack_folds = length(u_folds), fold_partition = folds, alpha = stack_alpha,
          seed = seed, rank_average = rank_average, stack_space = stack_space, verbose = FALSE
        ),
        error = function(e) NULL
      )
      if (is.null(st_m) || !is.finite(st_m$stack_cv_fitness) || is.null(st_m$pooled_preds)) next
      gain <- st_m$stack_cv_fitness - base_sc
      if (gain <= best_drop_gain) next

      drop_oof <- st_m$pooled_preds
      f_wins <- sum(vapply(seq_along(u_folds), function(fi) {
        te <- which(folds == u_folds[fi])
        p_te <- if (is_mat) drop_oof[te, , drop = FALSE] else drop_oof[te]
        y_te <- if (is.matrix(y_true)) y_true[te, , drop = FALSE] else y_true[te]
        eval_metric(y_te, p_te) > base_f_sc[fi] + 1e-12
      }, logical(1L)))
      if (f_wins < req_wins) next

      # Paired bootstrap confirmation (>= 90% positive resamples)
      b_wins <- 0L
      for (b in seq_len(n_boot)) {
        bi <- boot_idx_list[[b]]
        yb <- if (is.matrix(y_true)) y_true[bi, , drop = FALSE] else y_true[bi]
        pb_base <- if (is_mat) base_oof[bi, , drop = FALSE] else base_oof[bi]
        pb_drop <- if (is_mat) drop_oof[bi, , drop = FALSE] else drop_oof[bi]
        if (eval_metric(yb, pb_drop) > eval_metric(yb, pb_base)) {
          b_wins <- b_wins + 1L
        }
      }
      if ((b_wins / n_boot) < 0.90) next

      best_drop_gain <- gain
      best_drop_nm <- cand_nm
      best_drop_st <- st_m
    }

    if (is.null(best_drop_nm)) break
    dropped <- c(dropped, best_drop_nm)
    cur_names <- setdiff(cur_names, best_drop_nm)
    cur_st <- best_drop_st
  }

  if (length(dropped) == 0L) return(NULL)

  # Expand pruned weights back to the full candidate vector (0.0 for pruned members)
  full_w <- stats::setNames(rep(0.0, n_cands), all_names)
  full_w[names(cur_st$weights)] <- cur_st$weights
  cur_st$weights <- full_w
  cur_st$pruned_candidates <- dropped

  list(
    keep_names = cur_names,
    dropped_names = dropped,
    st_pruned = cur_st
  )
}

.select_nested_stage5_method <- function(y_true, val_preds_list, task, metric,
                                        num_class = NULL, classes = NULL,
                                        fold_partition = NULL,
                                        rank_average = FALSE,
                                        stack_space_opt = "auto",
                                        stack_alpha = 0.5,
                                        seed = NULL,
                                        threads = NULL,
                                        allow_rank_auto = FALSE) {
  n_obs <- if (is.matrix(val_preds_list[[1L]])) nrow(val_preds_list[[1L]]) else length(val_preds_list[[1L]])
  n_cands <- length(val_preds_list)

  if (isTRUE(rank_average) && !isTRUE(allow_rank_auto) &&
      !metric_is_rank_invariant(metric, task) &&
      task %in% c("classification", "multiclass")) {
    metric <- "auc"
  }

  if (task == "classification") {
    y_true <- encode_binary_target(y_true)
  } else if (task == "multiclass") {
    for (nm in names(val_preds_list)) {
      p <- val_preds_list[[nm]]
      if (!is.matrix(p)) val_preds_list[[nm]] <- matrix(p, ncol = num_class, byrow = FALSE)
    }
    if (!is.numeric(y_true) || any(y_true >= num_class) || any(y_true < 0)) {
      y_true <- as.integer(factor(y_true, levels = classes)) - 1L
    }
  }

  folds <- if (!is.null(fold_partition) && length(fold_partition) == n_obs &&
               anyDuplicated(fold_partition) > 0L && length(unique(fold_partition)) >= 2L) {
    as.integer(factor(fold_partition))
  } else {
    with_seed(if (!is.null(seed)) seed + 7919L else NULL, function() {
      sample(rep(seq_len(max(2L, min(5L, n_obs - 1L))), length.out = n_obs))
    })
  }
  u_folds <- sort(unique(folds))

  eval_metric <- function(y, p) {
    if (is.null(p) || length(p) == 0L) return(-Inf)
    mask <- if (is.matrix(p)) !is.na(p[, 1L]) & !is.na(y) else !is.na(p) & !is.na(y)
    if (!any(mask)) return(-Inf)
    res <- tryCatch(
      if (is.matrix(p)) compute_metric(y[mask], p[mask, , drop = FALSE], task = task, metric = metric, num_class = num_class, threads = threads)
      else compute_metric(y[mask], p[mask], task = task, metric = metric, threads = threads),
      error = function(e) -Inf
    )
    if (length(res) != 1L || !is.finite(res)) -Inf else res
  }

  default_rank <- isTRUE(rank_average)
  default_space <- .resolve_stack_space(stack_space_opt, task, metric, default_rank)
  rank_modes <- if (isTRUE(allow_rank_auto) && metric_is_rank_invariant(metric, task)) {
    c(FALSE, TRUE)
  } else {
    default_rank
  }

  rows_tbl <- list()
  cand_res_list <- list()

  for (rm_flag in rank_modes) {
    cand_spaces <- if (identical(stack_space_opt, "auto") && task %in% c("classification", "multiclass")) {
      if (isTRUE(rm_flag)) c("prob", "logit") else c("logit", "prob")
    } else {
      .resolve_stack_space(stack_space_opt, task, metric, rm_flag)
    }

    preds_work <- if (isTRUE(rm_flag)) {
      lapply(val_preds_list, rank_transform_predictions)
    } else {
      val_preds_list
    }
    is_mat <- is.matrix(preds_work[[1L]])

    primary_st_for_lomo <- NULL
    primary_sp_for_lomo <- cand_spaces[1L]

    for (sp in cand_spaces) {
      sp_label <- if (isTRUE(rm_flag)) {
        if (identical(sp, "logit")) "rank_logit" else "rank"
      } else {
        sp
      }

      st_res <- .stack_select(
        y_true = y_true,
        val_preds_list = val_preds_list,
        task = task,
        metric = metric,
        num_class = num_class,
        classes = classes,
        stack_folds = length(u_folds),
        fold_partition = folds,
        alpha = stack_alpha,
        seed = seed,
        rank_average = rm_flag,
        stack_space = sp,
        verbose = FALSE
      )
      if (identical(sp, primary_sp_for_lomo)) {
        primary_st_for_lomo <- st_res
      }
      rows_tbl[[length(rows_tbl) + 1L]] <- list(
        method = "stack",
        stack_space = sp,
        space_label = sp_label,
        rank_average = rm_flag,
        nested_cv_fitness = st_res$stack_cv_fitness
      )
      cand_res_list[[length(cand_res_list) + 1L]] <- st_res

      laps_oof <- if (is_mat) matrix(NA_real_, nrow = n_obs, ncol = ncol(preds_work[[1L]])) else rep(NA_real_, n_obs)
      laps_rounds <- 16L
      laps_bags <- if (n_obs > 5000L) 3L else 6L
      laps_pair <- (n_cands <= 8L && n_obs <= 5000L)
      for (f in u_folds) {
        tr <- which(folds != f)
        te <- which(folds == f)
        c_res <- tryCatch(
          caruana_select(
            y_true = if (is.matrix(y_true)) y_true[tr, , drop = FALSE] else y_true[tr],
            val_preds_list = lapply(preds_work, function(p) if (is.matrix(p)) p[tr, , drop = FALSE] else p[tr]),
            task = task,
            metric = metric,
            rounds = laps_rounds,
            patience = 6L,
            bag_samples = TRUE,
            bag_bags = laps_bags,
            pair_lookahead = laps_pair,
            seed = seed,
            num_class = num_class,
            rank_average = FALSE,
            stack_space = sp,
            verbose = FALSE
          ),
          error = function(e) NULL
        )
        wf <- if (!is.null(c_res)) c_res$weights else stats::setNames(rep(1.0 / n_cands, n_cands), names(preds_work))
        te_preds <- .blend_ensemble_preds(
          lapply(preds_work, function(p) if (is.matrix(p)) p[te, , drop = FALSE] else p[te]),
          wf,
          stack_space = sp
        )
        if (is_mat) laps_oof[te, ] <- te_preds else laps_oof[te] <- te_preds
      }
      laps_cv_sc <- eval_metric(y_true, laps_oof)
      rows_tbl[[length(rows_tbl) + 1L]] <- list(
        method = "laps",
        stack_space = sp,
        space_label = sp_label,
        rank_average = rm_flag,
        nested_cv_fitness = laps_cv_sc
      )
      cand_res_list[[length(cand_res_list) + 1L]] <- list(
        method_deferred = "laps",
        stack_space = sp,
        rank_average = rm_flag,
        stack_cv_fitness = laps_cv_sc,
        pooled_preds = laps_oof
      )

      # Hybrid D1 + LAPS nested convex blend (S6E11 architecture; zero extra base fits)
      if (n_cands >= 3L && !is.null(st_res$pooled_preds) &&
          is.finite(st_res$stack_cv_fitness) && is.finite(laps_cv_sc)) {
        lam_grid <- c(0.35, 0.50, 0.65, 0.80)
        hyb_oof <- if (is_mat) matrix(NA_real_, nrow = n_obs, ncol = ncol(preds_work[[1L]])) else rep(NA_real_, n_obs)
        st_oof_all <- st_res$pooled_preds
        for (f in u_folds) {
          tr <- which(folds != f)
          te <- which(folds == f)
          st_tr <- if (is_mat) st_oof_all[tr, , drop = FALSE] else st_oof_all[tr]
          lp_tr <- if (is_mat) laps_oof[tr, , drop = FALSE] else laps_oof[tr]
          y_tr <- if (is.matrix(y_true)) y_true[tr, , drop = FALSE] else y_true[tr]
          best_lam <- 0.65
          best_tr_sc <- -Inf
          for (lam in lam_grid) {
            bl_tr <- .blend_ensemble_preds(list(st_tr, lp_tr), c(lam, 1.0 - lam), stack_space = sp)
            sc_tr <- eval_metric(y_tr, bl_tr)
            if (is.finite(sc_tr) && sc_tr > best_tr_sc) {
              best_tr_sc <- sc_tr
              best_lam <- lam
            }
          }
          st_te <- if (is_mat) st_oof_all[te, , drop = FALSE] else st_oof_all[te]
          lp_te <- if (is_mat) laps_oof[te, , drop = FALSE] else laps_oof[te]
          bl_te <- .blend_ensemble_preds(list(st_te, lp_te), c(best_lam, 1.0 - best_lam), stack_space = sp)
          if (is_mat) hyb_oof[te, ] <- bl_te else hyb_oof[te] <- bl_te
        }
        hyb_cv_sc <- eval_metric(y_true, hyb_oof)
        best_single_oof <- if (st_res$stack_cv_fitness >= laps_cv_sc) st_oof_all else laps_oof
        best_single_sc <- max(st_res$stack_cv_fitness, laps_cv_sc)
        fold_wins_hyb <- 0L
        for (f in u_folds) {
          te <- which(folds == f)
          p_h_te <- if (is_mat) hyb_oof[te, , drop = FALSE] else hyb_oof[te]
          p_s_te <- if (is_mat) best_single_oof[te, , drop = FALSE] else best_single_oof[te]
          y_te <- if (is.matrix(y_true)) y_true[te, , drop = FALSE] else y_true[te]
          if (eval_metric(y_te, p_h_te) > eval_metric(y_te, p_s_te) + 1e-12) {
            fold_wins_hyb <- fold_wins_hyb + 1L
          }
        }
        req_hyb_wins <- max(1L, as.integer(ceiling(0.6 * length(u_folds))))
        if (is.finite(hyb_cv_sc) && hyb_cv_sc > best_single_sc + 1e-7 && fold_wins_hyb >= req_hyb_wins) {
          rows_tbl[[length(rows_tbl) + 1L]] <- list(
            method = "stack_laps",
            stack_space = sp,
            space_label = sp_label,
            rank_average = rm_flag,
            nested_cv_fitness = hyb_cv_sc
          )
          cand_res_list[[length(cand_res_list) + 1L]] <- list(
            method_deferred = "stack_laps",
            stack_space = sp,
            rank_average = rm_flag,
            stack_cv_fitness = hyb_cv_sc,
            pooled_preds = hyb_oof,
            st_res = st_res,
            laps_oof = laps_oof
          )
        }
      }

      w_eq <- stats::setNames(rep(1.0 / n_cands, n_cands), names(preds_work))
      eq_oof <- .blend_ensemble_preds(preds_work, w_eq, stack_space = sp)
      eq_sc <- eval_metric(y_true, eq_oof)
      rows_tbl[[length(rows_tbl) + 1L]] <- list(
        method = "equal",
        stack_space = sp,
        space_label = sp_label,
        rank_average = rm_flag,
        nested_cv_fitness = eq_sc
      )
      cand_res_list[[length(cand_res_list) + 1L]] <- list(
        weights = w_eq,
        intercept = NULL,
        history = NULL,
        final_fitness = eq_sc,
        stack_cv_fitness = eq_sc,
        pooled_preds = eq_oof
      )
    }

    # Nested-CV copy-control LOMO candidate pruning (when M >= 4)
    if (n_cands >= 4L && !is.null(primary_st_for_lomo)) {
      lomo_res <- .prune_stage5_candidates_lomo(
        y_true = y_true,
        val_preds_list = val_preds_list,
        task = task,
        metric = metric,
        num_class = num_class,
        classes = classes,
        folds = folds,
        stack_alpha = stack_alpha,
        seed = seed,
        rank_average = rm_flag,
        stack_space = primary_sp_for_lomo,
        eval_metric = eval_metric,
        base_st = primary_st_for_lomo
      )
      if (!is.null(lomo_res) && !is.null(lomo_res$st_pruned) && is.finite(lomo_res$st_pruned$stack_cv_fitness)) {
        sp_lomo_lbl <- if (isTRUE(rm_flag)) {
          if (identical(primary_sp_for_lomo, "logit")) "rank_logit" else "rank"
        } else {
          primary_sp_for_lomo
        }
        rows_tbl[[length(rows_tbl) + 1L]] <- list(
          method = "stack",
          stack_space = primary_sp_for_lomo,
          space_label = paste0(sp_lomo_lbl, "_pruned"),
          rank_average = rm_flag,
          nested_cv_fitness = lomo_res$st_pruned$stack_cv_fitness
        )
        cand_res_list[[length(cand_res_list) + 1L]] <- lomo_res$st_pruned
      }
    }

    # Regularized signed-weight + intercept ridge meta-stacker (also runs on ranks -> S6E11 Stacker 1)
    if (n_cands >= 2L) {
      ridge_sp <- if (task %in% c("classification", "multiclass")) "logit" else "prob"
      if (identical(stack_space_opt, "auto") || identical(stack_space_opt, ridge_sp) ||
          (isTRUE(rm_flag) && identical(stack_space_opt, "rank"))) {
        rs_res <- tryCatch(
          .ridge_stack_select(
            y_true = y_true,
            val_preds_list = val_preds_list,
            task = task,
            metric = metric,
            num_class = num_class,
            classes = classes,
            stack_folds = length(u_folds),
            fold_partition = folds,
            seed = seed,
            rank_average = rm_flag,
            stack_space = ridge_sp,
            verbose = FALSE
          ),
          error = function(e) NULL
        )
        if (!is.null(rs_res) && is.finite(rs_res$stack_cv_fitness)) {
          rs_lbl <- if (isTRUE(rm_flag)) {
            if (identical(rs_res$stack_space, "logit")) "rank_logit" else "rank"
          } else {
            rs_res$stack_space
          }
          rows_tbl[[length(rows_tbl) + 1L]] <- list(
            method = "ridge_stack",
            stack_space = rs_res$stack_space,
            space_label = rs_lbl,
            rank_average = rm_flag,
            nested_cv_fitness = rs_res$stack_cv_fitness
          )
          cand_res_list[[length(cand_res_list) + 1L]] <- rs_res
        }
      }
    }
  }

  tbl <- data.frame(
    method = vapply(rows_tbl, function(r) r$method, character(1L)),
    stack_space = vapply(rows_tbl, function(r) r$stack_space, character(1L)),
    space_label = vapply(rows_tbl, function(r) r$space_label, character(1L)),
    rank_average = vapply(rows_tbl, function(r) isTRUE(r$rank_average), logical(1L)),
    nested_cv_fitness = vapply(rows_tbl, function(r) r$nested_cv_fitness, numeric(1L)),
    stringsAsFactors = FALSE
  )

  # Tie-break within 1e-6 by simplicity: equal > stack > ridge_stack > stack_laps > laps, default_space & default_rank first
  parsimony_rank <- c(equal = 5L, stack = 4L, ridge_stack = 3L, stack_laps = 2L, laps = 1L)
  fin_idx <- which(is.finite(tbl$nested_cv_fitness))
  if (length(fin_idx) == 0L) {
    return(list(method = "stack", stack_space = default_space, rank_average = default_rank,
                pruned_candidates = character(0L), nested_cv_fitness = NA_real_, table = tbl, selection_res = NULL))
  }
  max_sc <- max(tbl$nested_cv_fitness[fin_idx])
  near_best <- fin_idx[tbl$nested_cv_fitness[fin_idx] >= max_sc - 1e-6]
  if (length(near_best) > 1L) {
    pr <- parsimony_rank[tbl$method[near_best]]
    sp_pref <- as.integer(tbl$stack_space[near_best] == default_space & tbl$rank_average[near_best] == default_rank)
    ord_t <- order(pr, sp_pref, tbl$nested_cv_fitness[near_best], decreasing = TRUE)
    pick <- near_best[ord_t[1L]]
  } else {
    pick <- near_best[1L]
  }

  picked_res <- cand_res_list[[pick]]
  win_rank <- isTRUE(tbl$rank_average[pick])
  win_preds_work <- if (win_rank) lapply(val_preds_list, rank_transform_predictions) else val_preds_list

  # Finalize full-data LAPS weights only if LAPS or stack_laps won
  if (!is.null(picked_res) && identical(picked_res$method_deferred, "laps")) {
    laps_full <- caruana_select(
      y_true = y_true,
      val_preds_list = win_preds_work,
      task = task,
      metric = metric,
      rounds = 16L,
      patience = 6L,
      bag_samples = TRUE,
      bag_bags = if (n_obs > 5000L) 3L else 6L,
      pair_lookahead = (n_cands <= 8L && n_obs <= 5000L),
      seed = seed,
      num_class = num_class,
      rank_average = FALSE,
      stack_space = picked_res$stack_space,
      verbose = FALSE
    )
    picked_res <- list(
      weights = laps_full$weights,
      intercept = NULL,
      history = laps_full$history,
      final_fitness = laps_full$final_fitness,
      stack_cv_fitness = picked_res$stack_cv_fitness,
      pooled_preds = picked_res$pooled_preds
    )
  } else if (!is.null(picked_res) && identical(picked_res$method_deferred, "stack_laps")) {
    laps_full <- caruana_select(
      y_true = y_true,
      val_preds_list = win_preds_work,
      task = task,
      metric = metric,
      rounds = 16L,
      patience = 6L,
      bag_samples = TRUE,
      bag_bags = if (n_obs > 5000L) 3L else 6L,
      pair_lookahead = (n_cands <= 8L && n_obs <= 5000L),
      seed = seed,
      num_class = num_class,
      rank_average = FALSE,
      stack_space = picked_res$stack_space,
      verbose = FALSE
    )
    lam_grid <- c(0.35, 0.50, 0.65, 0.80)
    lam_full <- 0.65
    best_full_sc <- -Inf
    for (lam in lam_grid) {
      bl_f <- .blend_ensemble_preds(
        list(picked_res$st_res$pooled_preds, picked_res$laps_oof),
        c(lam, 1.0 - lam),
        stack_space = picked_res$stack_space
      )
      sc_f <- eval_metric(y_true, bl_f)
      if (is.finite(sc_f) && sc_f > best_full_sc) {
        best_full_sc <- sc_f
        lam_full <- lam
      }
    }
    w_st <- picked_res$st_res$weights
    w_lp <- laps_full$weights[names(w_st)]
    w_lp[is.na(w_lp)] <- 0.0
    w_hyb <- lam_full * w_st + (1.0 - lam_full) * w_lp
    w_hyb <- w_hyb / sum(w_hyb)
    final_fit_hyb <- eval_metric(
      y_true,
      .blend_ensemble_preds(win_preds_work, w_hyb, stack_space = picked_res$stack_space)
    )
    picked_res <- list(
      weights = w_hyb,
      intercept = NULL,
      history = laps_full$history,
      final_fitness = final_fit_hyb,
      stack_cv_fitness = picked_res$stack_cv_fitness,
      pooled_preds = picked_res$pooled_preds,
      hybrid_lambda = lam_full
    )
  }

  pruned_out <- if (!is.null(picked_res$pruned_candidates)) picked_res$pruned_candidates else character(0L)

  list(
    method = tbl$method[pick],
    stack_space = tbl$stack_space[pick],
    rank_average = win_rank,
    pruned_candidates = pruned_out,
    nested_cv_fitness = tbl$nested_cv_fitness[pick],
    table = tbl,
    selection_res = picked_res
  )
}

#' Caruana, Stacked, and Equal-Weight Island Ensembling
#'
#' Performs ensemble selection over the validation/out-of-fold predictions from evolved
#' islands, creating an optimal multi-model ensemble. Three methods are available:
#' Caruana greedy forward selection with replacement (default), non-negative
#' elastic-net stacking with an honest nested cross-validated performance estimate,
#' or equal/uniform weighting ($w_j = 1/K$).
#'
#' @param recipe An \code{evo_recipe} object produced by \code{\link{evolve_features}}.
#' @param data A data.frame or data.table containing the original training data used
#'   during evolution. Required for lazy final model training of surviving islands.
#' @param target_col Character string. Name of the target column. If \code{NULL},
#'   it is inferred from the recipe or data.
#' @param method Character string. Ensembling strategy: \code{"caruana"} (greedy forward
#'   selection with replacement), \code{"stack"} (non-negative simplex stacking of
#'   out-of-fold island predictions with an honest nested cross-validated performance
#'   estimate), \code{"ridge_stack"} (L2-regularized signed-weight + intercept meta-stacker
#'   shrunk toward uniform weights), \code{"laps"} (16-bagged look-ahead pair selection),
#'   \code{"equal"} (uniform weighting across all islands; aliases \code{"uniform"},
#'   \code{"average"}), or \code{"auto"} (honest nested-CV tournament across
#'   \code{"stack"}, \code{"ridge_stack"}, \code{"laps"}, and \code{"equal"}).
#'   Default: \code{"caruana"}.
#' @param caruana_rounds Positive integer. Number of greedy selection rounds (default: 50).
#'   Only used when \code{method = "caruana"}.
#' @param bag_samples Logical. If \code{TRUE}, uses multi-bag bootstrap sampling of validation
#'   predictions during selection rounds to prevent validation set overfitting (default: \code{FALSE}).
#' @param sample_ratio Numeric between 0 and 1. Fraction of validation samples used when
#'   \code{bag_samples = TRUE} (default: 0.8). Only used when \code{method = "caruana"}.
#' @param stack_folds Positive integer. Number of folds for the honest nested evaluation
#'   of the stacked ensemble (default: \code{min(5, cv_folds)} in cv mode when fold
#'   assignments are available, otherwise 5). Only used when \code{method = "stack"}.
#' @param stack_alpha Numeric in \code{[0, 1]}. Elastic-net mixing parameter of the
#'   stacking meta-learner (\code{1} = lasso, \code{0} = ridge). Default: \code{0.5}.
#' @param metric Optional evaluation metric name or function to override the metric
#'   inherited from the recipes (e.g. \code{"auc"} when ensembling models trained on
#'   calibration metrics like \code{"ts_refinement"}).
#' @param rank_average Logical, \code{"auto"}, or \code{NULL}. If \code{TRUE},
#'   ranks predictions to uniform quantiles in [0, 1] before computing ensemble
#'   weights and predictions. If \code{"auto"} alongside \code{method = "auto"},
#'   competes unranked and rank-transformed stacking spaces honestly via nested CV
#'   for rank-invariant metrics. If \code{NULL} (default), automatically defaults
#'   to \code{TRUE} for rank-invariant metrics such as \code{"auc"}.
#' @param stack_space Character string. Blending space for ensemble weights and
#'   predictions: \code{"prob"} (default, linear probability averaging),
#'   \code{"logit"} (linear log-odds averaging for classification/multiclass),
#'   \code{"rank"} (uniform rank-quantile averaging), or \code{"auto"} (competes
#'   blending spaces via nested CV in \code{method = "auto"}).
#' @param residual_blender Character string. Optional second-stage residual model
#'   fit on top of base ensemble out-of-fold margins: \code{"none"} (default),
#'   \code{"auto"} (nested-CV gated competition between ridge and shallow depth-2
#'   LightGBM residual models with base-model disagreement meta-features),
#'   \code{"lm"} (ridge-regularized linear residual), \code{"spline_lm"}
#'   (ridge-regularized B-spline residual), or \code{"gbm"} (shallow depth-2
#'   regularized LightGBM residual booster).
#' @param bag_folds Logical or \code{NULL}. Whether to train and retain per-fold
#'   models (\code{fold_models}) during out-of-fold evaluation for bagged prediction.
#'   If \code{NULL} (default), inferred from candidate recipes.
#' @param seed Optional integer seed for reproducible bagged sampling. Does not mutate
#'   the user's global RNG state.
#' @param threads Integer. Number of threads to use for model training.
#' @param verbose Logical. Whether to print progress messages.
#' @param train_models Logical (default \code{TRUE}). When \code{FALSE}, skips
#'   lazy final model fitting, fold-model bagging, post-calibration, and residual
#'   blending, while keeping \code{active_recipes} with fitted feature states
#'   ready for \code{predict()} feature extraction.
#' @param ... Additional arguments passed to \code{train_model}.
#'
#' @return An \code{evo_ensemble} object containing:
#'   \item{active_recipes}{Named list of feature engineering recipes for surviving islands.}
#'   \item{active_models}{Named list of trained models for surviving islands.}
#'   \item{weights}{Named numeric vector of ensemble weights (summing to 1).}
#'   \item{caruana_history}{Data frame of validation loss trajectory across selection rounds
#'     (only for \code{method = "caruana"}).}
#'   \item{single_best_fitness}{Unpenalized validation fitness of the single best island model.}
#'   \item{ensemble_val_fitness}{Validation fitness achieved by the ensemble.}
#'   \item{method}{The ensembling method used.}
#'   \item{rank_average}{Logical indicating whether rank averaging was used.}
#'   \item{stack_cv_fitness}{Honest nested cross-validated fitness of the stacking procedure
#'     (only for \code{method = "stack"}).}
#'   \item{task}{The learning task ("classification", "regression", or "multiclass").}
#'   \item{evaluator}{The evaluator model engine used.}
#'   \item{classes}{Target class levels (for multiclass classification).}
#'   \item{metric}{Evaluation metric used.}
#'
#' @examples
#' \donttest{
#' data(mtcars)
#' df <- mtcars
#' df$am <- as.integer(df$am)
#'
#' # Evolve features across 3 islands
#' recipe <- evolve_features(
#'   data = df,
#'   target_col = "am",
#'   task = "classification",
#'   evaluator = "xgboost",
#'   generations = 2,
#'   pop_size = 2,
#'   islands = 3,
#'   cv_folds = 2,
#'   verbose = FALSE
#' )
#'
#' # Build Caruana ensemble from island predictions
#' ens <- ensemble_islands(recipe, data = df, caruana_rounds = 20, verbose = FALSE)
#' print(ens)
#' }
#' @export
ensemble_islands <- function(recipe, data, target_col = NULL,
                             method = c("caruana", "stack", "ridge_stack", "laps", "equal", "auto"),
                             caruana_rounds = 50,
                             bag_samples = FALSE,
                             sample_ratio = 0.8,
                             stack_folds = NULL,
                             stack_alpha = 0.5,
                             metric = NULL,
                             rank_average = NULL,
                             stack_space = c("prob", "logit", "rank", "auto"),
                             residual_blender = c("none", "auto", "lm", "spline_lm", "gbm"),
                             bag_folds = NULL,
                             seed = NULL,
                             threads = NULL,
                             verbose = TRUE,
                             train_models = TRUE, ...) {
  # Normalize recipe input: single evo_recipe or list of evo_recipe objects
  if (inherits(recipe, "evo_recipe")) {
    recipe_list <- list(recipe1 = recipe)
  } else if (is.list(recipe)) {
    recipe_list <- recipe
    for (idx in seq_along(recipe_list)) {
      if (!inherits(recipe_list[[idx]], "evo_recipe")) {
        stop(sprintf("Element %d in 'recipe' list is not an object of class 'evo_recipe'.", idx))
      }
    }
  } else {
    stop("Input 'recipe' must be an object of class 'evo_recipe' or a list of 'evo_recipe' objects.")
  }

  if (missing(data) || is.null(data)) {
    stop("Argument 'data' (full training dataset) is required for lazy final model fitting.")
  }

  first_recipe <- recipe_list[[1]]

  # Thread resolution:
  # 1. Thread alias passed via ... (e.g. nthreads, num_threads, threads)
  # 2. Explicitly supplied threads argument (if not NULL)
  # 3. Inherited threads from first_recipe$threads
  # 4. Fallback to physical core count
  user_args_top <- list(...)
  resolved_user_threads <- resolve_param_aliases(user_args_top)$threads
  if (!is.null(resolved_user_threads)) {
    threads <- resolved_user_threads
  } else if (is.null(threads)) {
    if (!is.null(first_recipe$threads)) {
      threads <- as.integer(first_recipe$threads)
    } else {
      threads <- default_threads()
    }
  } else {
    threads <- as.integer(threads)
  }

  # Handle positional method passed in 3rd argument (e.g. ensemble_islands(rec, data, "equal"))
  valid_methods <- c("caruana", "stack", "ridge_stack", "laps", "equal", "auto", "uniform", "average")
  if (is.character(target_col) && length(target_col) == 1 &&
      target_col %in% valid_methods && !target_col %in% names(data)) {
    method <- target_col
    target_col <- NULL
  }
  if (is.character(method) && length(method) > 1) {
    method <- method[1]
  }
  method <- match.arg(method, valid_methods)
  if (method %in% c("uniform", "average")) method <- "equal"
  stack_space_requested <- match.arg(stack_space)
  stack_space <- stack_space_requested
  residual_blender <- match.arg(residual_blender)
  old_threads <- getOption("evoFE.threads")
  on.exit(options(evoFE.threads = old_threads), add = TRUE)
  options(evoFE.threads = threads)

  if (!is.numeric(caruana_rounds) || caruana_rounds < 1) {
    stop("'caruana_rounds' must be a positive integer >= 1.")
  }
  caruana_rounds <- as.integer(caruana_rounds)

  # Infer target_col
  if (is.null(target_col)) {
    if (!is.null(first_recipe$target_col)) {
      target_col <- first_recipe$target_col
    } else {
      ind <- first_recipe$best_individual
      all_known <- unique(c(ind$all_numeric_cols, ind$all_categorical_cols, ind$all_datetime_cols))
      cand <- setdiff(names(data), all_known)
      if (length(cand) == 1) {
        target_col <- cand
      } else {
        stop("Could not automatically infer 'target_col'. Please specify target_col explicitly.")
      }
    }
  }

  if (!target_col %in% names(data)) {
    stop(sprintf("Target column '%s' not found in 'data'.", target_col))
  }

  # Exclude holdout rows when ensembling a 3-way split recipe so final models never leak holdout data
  if (length(recipe_list) == 1L && identical(first_recipe$evaluation_strategy, "split") &&
      !is.null(first_recipe$split_ids) && length(first_recipe$split_ids) == nrow(data) &&
      "holdout" %in% first_recipe$split_ids) {
    data <- data[first_recipe$split_ids != "holdout", , drop = FALSE]
  }

  task <- first_recipe$task
  metric <- if (!is.null(metric)) metric else if (!is.null(first_recipe$metric)) first_recipe$metric else "default"
  if (!is.null(task)) {
    validate_metric(metric, task)
    metric <- canonical_metric_name(metric, task)
  }
  classes <- first_recipe$classes
  num_class <- if (!is.null(classes)) length(classes) else NULL

  # Determine rank_average: default to TRUE if metric is rank-invariant, otherwise FALSE
  allow_rank_auto <- FALSE
  if (identical(stack_space_requested, "rank")) {
    rank_average <- TRUE
  } else if (is.null(rank_average)) {
    rank_average <- metric_is_rank_invariant(metric, task)
  } else if (is.character(rank_average) && length(rank_average) == 1L && identical(rank_average, "auto")) {
    allow_rank_auto <- metric_is_rank_invariant(metric, task)
    rank_average <- allow_rank_auto
  } else if (!is.logical(rank_average) || length(rank_average) != 1L) {
    stop("'rank_average' must be a logical scalar (TRUE or FALSE), 'auto', or NULL.")
  }

  # If rank averaging is active with a probability metric (e.g. ts_refinement or logloss),
  # evaluating that metric on uniform percentile ranks is mathematically meaningless.
  # Automatically switch the ensembling evaluation metric to AUC for classification so that
  # the reported ensemble fitness reflects the true rank-concordance (AUC).
  if (isTRUE(rank_average) && !metric_is_rank_invariant(metric, task) && task %in% c("classification", "multiclass")) {
    metric <- "auc"
  }
  eff_space <- .resolve_stack_space(stack_space, task, metric, rank_average)

  # Collect validation prediction vectors, targets, and evaluators across all recipes
  val_preds_list <- list()
  cand_metadata <- list()
  y_val <- NULL

  for (r_idx in seq_along(recipe_list)) {
    rec <- recipe_list[[r_idx]]
    rec_prefix <- if (!is.null(names(recipe_list)) && names(recipe_list)[r_idx] != "") {
      names(recipe_list)[r_idx]
    } else if (length(recipe_list) > 1) {
      paste0("recipe_", r_idx)
    } else {
      ""
    }

    if (is.null(rec$island_bests) || length(rec$island_bests) == 0) {
      next
    }

    for (i in seq_along(rec$island_bests)) {
      ind_i <- rec$island_bests[[i]]
      if (!is.null(ind_i) && !is.null(ind_i$val_preds)) {
        cand_name <- if (nchar(rec_prefix) > 0) paste0(rec_prefix, "_island_", i) else paste0("island_", i)
        cand_eval <- if (!is.null(ind_i$evaluator)) ind_i$evaluator else rec$evaluator

        val_preds_list[[cand_name]] <- ind_i$val_preds
        cand_metadata[[cand_name]] <- list(
          recipe = rec,
          ind = ind_i,
          evaluator = cand_eval
        )
      }
    }
  }

  if (length(val_preds_list) == 0) {
    stop("No valid validation prediction vectors found across the provided recipe(s).")
  }

  if (length(val_preds_list) < 2) {
    warning("Only 1 candidate island prediction vector available. Ensembling requires >= 2 candidate islands.")
  }

  # Validate and align candidate validation predictions across recipes
  cand_row_counts <- vapply(val_preds_list, function(p) {
    if (is.matrix(p)) nrow(p) else length(p)
  }, integer(1))

  cand_has_na <- any(vapply(val_preds_list, anyNA, logical(1)))

  # Check if row counts are inhomogeneous, contain NAs, or don't cover the expected OOF partition
  is_metacv_equal <- (method == "equal" &&
                      identical(first_recipe$evaluation_strategy, "metacv") &&
                      !is.null(first_recipe$metacv_island_oof_preds) &&
                      length(recipe_list) == 1L)

  expected_oof_rows <- if (!is.null(first_recipe$fold_ids)) length(first_recipe$fold_ids) else nrow(data)
  y_vals_aligned <- length(unique(lapply(cand_metadata, function(m) {
    yv_m <- m$ind$y_val
    if (is.numeric(yv_m)) as.numeric(yv_m) else yv_m
  }))) <= 1L
  fold_ids_list <- Filter(Negate(is.null), lapply(seq_along(recipe_list), function(idx_r) {
    r <- recipe_list[[idx_r]]
    if (idx_r == 1L || !identical(r$evaluator, "precomputed_oof")) r$fold_ids else NULL
  }))
  folds_aligned <- length(unique(lapply(fold_ids_list, as.integer))) <= 1L
  skip_harm_equal <- identical(method, "equal") && !isTRUE(train_models)

  for (nm_chk in names(cand_metadata)) {
    if (identical(cand_metadata[[nm_chk]]$evaluator, "precomputed_oof") &&
        cand_row_counts[[nm_chk]] != expected_oof_rows) {
      stop(sprintf("Precomputed OOF member '%s' has %d predictions, expected %d.",
                   nm_chk, cand_row_counts[[nm_chk]], expected_oof_rows), call. = FALSE)
    }
  }

  needs_harmonization <- !is_metacv_equal && !skip_harm_equal && (
    cand_has_na ||
    length(unique(cand_row_counts)) > 1L ||
    !y_vals_aligned ||
    !folds_aligned ||
    (length(recipe_list) > 1L && any(cand_row_counts != expected_oof_rows)) ||
    (identical(first_recipe$evaluation_strategy, "metacv") && any(cand_row_counts != expected_oof_rows))
  )

  stored_folds <- first_recipe$fold_ids

  # Persistent in-place alignment caching
  alignment_cache <- first_recipe$alignment_cache
  if (is.null(alignment_cache) || !is.environment(alignment_cache)) {
    alignment_cache <- new.env(hash = TRUE, parent = emptyenv())
    first_recipe$alignment_cache <- alignment_cache
  }

  cand_keys <- vapply(cand_metadata, function(m) {
    paste0(m$evaluator, "::", individual_to_cache_key(m$ind))
  }, character(1))
  cache_key <- digest::digest(list(dim(data), target_col, task, metric, names(val_preds_list), cand_keys, list(...)), algo = "xxhash64")

  if (needs_harmonization && exists(cache_key, envir = alignment_cache, inherits = FALSE)) {
    if (verbose) {
      message("  [Cache Hit] Using cached aligned out-of-fold validation predictions (0.000 s)...")
    }
    cached <- get(cache_key, envir = alignment_cache, inherits = FALSE)
    val_preds_list <- cached$val_preds_list
    cand_metadata <- cached$cand_metadata
    stored_folds <- cached$stored_folds
    y_val <- cached$y_val
    needs_harmonization <- FALSE
  }

  if (needs_harmonization) {
    if (verbose) {
      message("  Aligning out-of-fold validation predictions across candidate models on the training dataset...")
    }
    eff_cv_strat <- if (!is.null(first_recipe$cv_strategy)) first_recipe$cv_strategy else "random"
    eff_grp_col <- first_recipe$group_col
    eff_time_col <- first_recipe$time_col
    if (!is.null(stored_folds) && length(stored_folds) == nrow(data) && !any(is.na(stored_folds))) {
      common_fold_ids <- stored_folds
      common_folds <- length(unique(stored_folds))
    } else {
      common_folds <- min(5L, max(2L, nrow(data) %/% 4L))
      common_fold_ids <- .build_cv_folds(
        data, common_folds, strategy = eff_cv_strat,
        time_col = eff_time_col, group_col = eff_grp_col,
        target_col = target_col, task = task
      )
    }

    harm_full <- shallow_copy_dt(data.table::as.data.table(data))
    harm_folds <- .build_shared_folds(harm_full, common_fold_ids)
    harm_state_cache <- new.env(hash = TRUE, parent = emptyenv())

    for (nm in names(val_preds_list)) {
      if (identical(cand_metadata[[nm]]$evaluator, "precomputed_oof")) next
      ind_re <- cand_metadata[[nm]]$ind
      rec_re <- cand_metadata[[nm]]$recipe
      ind_re$fitness <- NA_real_
      ind_re$fold_models <- NULL
      cand_eval <- cand_metadata[[nm]]$evaluator

      cand_extra <- if (!is.null(ind_re$extra_args) && length(ind_re$extra_args) > 0) {
        ind_re$extra_args
      } else if (!is.null(rec_re$extra_args) && length(rec_re$extra_args) > 0) {
        rec_re$extra_args
      } else if (!is.null(first_recipe$extra_args) && length(first_recipe$extra_args) > 0) {
        first_recipe$extra_args
      } else {
        list()
      }
      eval_extra <- utils::modifyList(cand_extra, list(...))
      resolved_re <- resolve_tuned_evaluator(cand_eval, ind_re$best_params, eval_extra)

      cand_threads_eval <- if (!is.null(threads)) {
        threads
      } else if (!is.null(ind_re$threads)) {
        ind_re$threads
      } else if (!is.null(rec_re$threads)) {
        rec_re$threads
      } else {
        first_recipe$threads
      }
      if (is.null(cand_threads_eval)) cand_threads_eval <- default_threads()
      resolved_re$extra_args$compute_importances <- FALSE
      re_tt <- if (!is.null(rec_re$target_transform)) rec_re$target_transform else if (!is.null(first_recipe$target_transform)) first_recipe$target_transform else "none"
      re_cv_strat <- if (!is.null(rec_re$cv_strategy)) rec_re$cv_strategy else eff_cv_strat
      re_grp_col <- if (!is.null(rec_re$group_col)) rec_re$group_col else eff_grp_col
      re_time_col <- if (!is.null(rec_re$time_col)) rec_re$time_col else eff_time_col

      ind_re <- do.call(evaluate_fitness, .merge_call_args(
        list(
          ind_re, data = data, target_col = target_col,
          task = task, cv_folds = common_folds,
          evaluation_strategy = "cv", fold_ids = common_fold_ids,
          shared_folds = harm_folds, shared_full = harm_full,
          state_cache = harm_state_cache,
          evaluator = resolved_re$evaluator, threads = cand_threads_eval,
          metric = metric, verbose = FALSE, allow_prune = TRUE,
          cv_strategy = re_cv_strat, time_col = re_time_col, group_col = re_grp_col,
          target_transform = re_tt
        ),
        resolved_re$extra_args
      ))
      val_preds_list[[nm]] <- ind_re$val_preds
      cand_metadata[[nm]]$ind <- ind_re
    }
    stored_folds <- common_fold_ids
    y_val <- cand_metadata[[1]]$ind$y_val
    if (is.null(y_val) || any(is.na(y_val))) {
      y_val <- if (task == "multiclass") {
        as.integer(factor(data[[target_col]], levels = classes)) - 1
      } else {
        data[[target_col]]
      }
    }

    # Store aligned results in alignment_cache by reference
    assign(cache_key, list(
      val_preds_list = val_preds_list,
      cand_metadata = cand_metadata,
      stored_folds = stored_folds,
      y_val = y_val
    ), envir = alignment_cache)
  } else if (is.null(y_val)) {
    y_val <- if (is_metacv_equal) {
      if (task == "multiclass") {
        as.integer(factor(data[[target_col]], levels = classes)) - 1
      } else {
        data[[target_col]]
      }
    } else {
      y_cand <- cand_metadata[[1]]$ind$y_val
      if (is.null(y_cand) || any(is.na(y_cand))) {
        if (task == "multiclass") {
          as.integer(factor(data[[target_col]], levels = classes)) - 1
        } else {
          data[[target_col]]
        }
      } else {
        y_cand
      }
    }
  }

  # Ensure targets and predictions are normalized
  if (task == "classification") {
    y_val <- encode_binary_target(y_val)
  } else if (task == "multiclass") {
    for (nm in names(val_preds_list)) {
      p <- val_preds_list[[nm]]
      if (!is.matrix(p)) {
        val_preds_list[[nm]] <- matrix(p, ncol = num_class, byrow = FALSE)
      }
    }
    if (!is.numeric(y_val) || any(y_val >= num_class) || any(y_val < 0)) {
      y_val <- as.integer(factor(y_val, levels = classes)) - 1
    }
  }

  if (verbose) {
    method_title <- if (method == "caruana") {
      "Caruana"
    } else if (method == "laps") {
      "LAPS"
    } else if (method == "stack") {
      "stacked"
    } else if (method == "ridge_stack") {
      "ridge-stacked"
    } else if (method == "auto") {
      "nested auto-selected"
    } else {
      "equal-weight"
    }
    message(sprintf("\nStarting %s ensemble selection across %d candidate island models...",
                    method_title, length(val_preds_list)))
  }

  n_obs <- if (is.matrix(val_preds_list[[1]])) nrow(val_preds_list[[1]]) else length(val_preds_list[[1]])

  selection_res <- NULL
  selection_table <- NULL
  pruned_candidates <- character(0L)
  if (method == "auto") {
    fold_partition_auto <- if (!is.null(stored_folds) && is.atomic(stored_folds) &&
                               length(stored_folds) == n_obs && !all(is.na(stored_folds))) {
      as.integer(stored_folds)
    } else NULL
    auto_sel <- .select_nested_stage5_method(
      y_true = y_val,
      val_preds_list = val_preds_list,
      task = task,
      metric = metric,
      num_class = num_class,
      classes = classes,
      fold_partition = fold_partition_auto,
      rank_average = rank_average,
      stack_space_opt = stack_space_requested,
      stack_alpha = stack_alpha,
      seed = seed,
      threads = threads,
      allow_rank_auto = allow_rank_auto
    )
    method <- auto_sel$method
    eff_space <- auto_sel$stack_space
    rank_average <- isTRUE(auto_sel$rank_average)
    pruned_candidates <- if (!is.null(auto_sel$pruned_candidates)) auto_sel$pruned_candidates else character(0L)
    selection_table <- auto_sel$table
    selection_res <- auto_sel$selection_res
    if (verbose) {
      if (!is.null(selection_table) && nrow(selection_table) > 0L) {
        fin_rows <- which(is.finite(selection_table$nested_cv_fitness))
        if (length(fin_rows) > 0L) {
          ord_r <- fin_rows[order(selection_table$nested_cv_fitness[fin_rows], decreasing = TRUE)]
          show_r <- ord_r[seq_len(min(6L, length(ord_r)))]
          tbl_parts <- vapply(show_r, function(ri) {
            sprintf("%s[%s]: %.5f",
                    selection_table$method[ri],
                    selection_table$space_label[ri],
                    selection_table$nested_cv_fitness[ri])
          }, character(1L))
          more_tag <- if (length(ord_r) > length(show_r)) sprintf(" (+%d more)", length(ord_r) - length(show_r)) else ""
          message(sprintf("  [Auto Tournament] %s%s", paste(tbl_parts, collapse = " | "), more_tag))
        }
      }
      if (length(pruned_candidates) > 0L) {
        message(sprintf("  [Stage 5 LOMO] Pruned %d harmful/redundant candidate(s): %s",
                        length(pruned_candidates), paste(pruned_candidates, collapse = ", ")))
      }
      rk_tag <- if (isTRUE(rank_average)) " [rank]" else ""
      pr_tag <- if (length(pruned_candidates) > 0L) sprintf(" [pruned %d]", length(pruned_candidates)) else ""
      message(sprintf("  [Auto Select] Winner: %s (space = %s%s%s) -> Honest Nested CV: %.5f",
                      method, eff_space, rk_tag, pr_tag, auto_sel$nested_cv_fitness))
    }
  }
  if (is.null(selection_res) && method == "caruana") {
    selection_res <- caruana_select(
      y_true = y_val,
      val_preds_list = val_preds_list,
      task = task,
      metric = metric,
      rounds = caruana_rounds,
      bag_samples = bag_samples,
      sample_ratio = sample_ratio,
      seed = seed,
      num_class = num_class,
      rank_average = rank_average,
      stack_space = eff_space,
      verbose = verbose
    )
  } else if (is.null(selection_res) && method == "laps") {
    laps_rounds <- if (missing(caruana_rounds)) 40L else caruana_rounds
    selection_res <- caruana_select(
      y_true = y_val,
      val_preds_list = val_preds_list,
      task = task,
      metric = metric,
      rounds = laps_rounds,
      bag_samples = TRUE,
      bag_bags = 16L,
      sample_ratio = sample_ratio,
      pair_lookahead = TRUE,
      seed = seed,
      num_class = num_class,
      rank_average = rank_average,
      stack_space = eff_space,
      verbose = verbose
    )
  } else if (is.null(selection_res) && method %in% c("stack", "ridge_stack")) {
    fold_partition <- NULL
    stack_k <- stack_folds
    if (!is.null(stored_folds) && is.atomic(stored_folds) &&
        length(stored_folds) == n_obs && !all(is.na(stored_folds))) {
      fold_partition <- as.integer(stored_folds)
      k_avail <- length(unique(fold_partition))
      if (is.null(stack_k)) stack_k <- min(5L, k_avail)
    } else {
      if (verbose) {
        message("  No stored CV fold assignments matching the out-of-fold predictions; using internal folds for the nested estimate.")
      }
      if (is.null(stack_k)) stack_k <- 5L
    }
    stack_k <- max(2L, min(as.integer(stack_k), length(y_val) - 1L))

    if (identical(method, "ridge_stack")) {
      selection_res <- .ridge_stack_select(
        y_true = y_val,
        val_preds_list = val_preds_list,
        task = task,
        metric = metric,
        num_class = num_class,
        classes = classes,
        stack_folds = stack_k,
        fold_partition = fold_partition,
        seed = seed,
        rank_average = rank_average,
        stack_space = eff_space,
        verbose = verbose
      )
      if (!is.null(selection_res$stack_space)) eff_space <- selection_res$stack_space
    } else {
      selection_res <- .stack_select(
        y_true = y_val,
        val_preds_list = val_preds_list,
        task = task,
        metric = metric,
        num_class = num_class,
        classes = classes,
        stack_folds = stack_k,
        fold_partition = fold_partition,
        alpha = stack_alpha,
        seed = seed,
        rank_average = rank_average,
        stack_space = eff_space,
        verbose = verbose
      )
    }
  } else if (is.null(selection_res) && method == "equal") {
    weights <- rep(1 / length(val_preds_list), length(val_preds_list))
    names(weights) <- names(val_preds_list)
    can_score_equal <- !(skip_harm_equal && (
      cand_has_na ||
      length(unique(cand_row_counts)) > 1L ||
      is.null(y_val) ||
      any(cand_row_counts != length(y_val))
    ))
    if (can_score_equal) {
      preds_for_blend <- if (isTRUE(rank_average)) {
        lapply(val_preds_list, rank_transform_predictions)
      } else {
        val_preds_list
      }
      ens_preds <- if (is_metacv_equal && !isTRUE(rank_average) && identical(eff_space, "prob")) {
        first_recipe$metacv_island_oof_preds
      } else {
        .blend_ensemble_preds(preds_for_blend, weights, stack_space = eff_space)
      }
      final_fitness <- if (task == "multiclass") {
        compute_metric(y_val, ens_preds, task, metric, num_class, threads = threads)
      } else {
        compute_metric(y_val, ens_preds, task, metric, threads = threads)
      }
    } else {
      final_fitness <- NA_real_
    }
    selection_res <- list(
      weights = weights,
      final_fitness = final_fitness,
      pooled_preds = if (can_score_equal) ens_preds else NULL
    )
  }

  weights <- selection_res$weights
  ens_intercept <- selection_res$intercept
  active_names <- names(weights[abs(weights) > 1e-12])

  # Apples-to-apples comparison: ensemble fitness is an unpenalized validation
  # metric, so compare against the island's raw (unpenalized) validation score
  # evaluated under the same ensembling metric.
  vp_row_counts <- vapply(val_preds_list, function(p) {
    if (is.matrix(p)) nrow(p) else length(p)
  }, integer(1))
  single_best_fitness <- if (!is.null(y_val) && length(val_preds_list) > 0L && all(vp_row_counts == length(y_val))) {
    max(vapply(val_preds_list, function(vp) {
      if (is.null(vp) || length(vp) == 0L) return(-Inf)
      mask <- if (is.matrix(vp)) !is.na(vp[, 1]) & !is.na(y_val) else !is.na(vp) & !is.na(y_val)
      if (!any(mask)) return(-Inf)
      res <- tryCatch(
        if (is.matrix(vp)) compute_metric(y_val[mask], vp[mask, , drop = FALSE], task = task, metric = metric, num_class = num_class)
        else compute_metric(y_val[mask], vp[mask], task = task, metric = metric),
        error = function(e) -Inf
      )
      if (is.na(res) || is.nan(res)) -Inf else res
    }, double(1)))
  } else {
    max(vapply(cand_metadata, function(m) {
      ind_i <- m$ind
      if (is.null(ind_i)) return(-Inf)
      if (!is.null(ind_i$raw_fitness) && is.finite(ind_i$raw_fitness)) {
        ind_i$raw_fitness
      } else if (!is.null(ind_i$fitness) && !is.na(ind_i$fitness)) {
        ind_i$fitness
      } else {
        -Inf
      }
    }, double(1)))
  }

  if (verbose) {
    message(sprintf("\nEnsemble Selection Complete: %d / %d island models active.", length(active_names), length(val_preds_list)))
    if (!is.null(selection_res$stack_cv_fitness) && is.finite(selection_res$stack_cv_fitness)) {
      message(sprintf("  Single Best Fitness: %.4f  |  Ensemble Fitness: %.4f  |  Honest CV Fitness: %.4f",
                      single_best_fitness, selection_res$final_fitness, selection_res$stack_cv_fitness))
    } else {
      message(sprintf("  Single Best Fitness: %.4f  |  Ensemble Fitness: %.4f", single_best_fitness, selection_res$final_fitness))
    }
  }

  active_recipes <- list()
  active_models <- list()
  active_fold_models <- list()
  active_target_transforms <- list()
  active_evaluators <- list()
  active_cat_schemas <- list()

  if (is.null(bag_folds)) {
    bag_folds <- any(vapply(recipe_list, function(r) isTRUE(r$bag_folds) || !is.null(r$fold_models), logical(1)))
  }

  # Shared state and prediction caches for dataset transformation
  state_cache <- new.env(hash = TRUE, parent = emptyenv())
  ens_preds_cache <- new.env(hash = TRUE, parent = emptyenv())
  dt_full <- shallow_copy_dt(data.table::as.data.table(data))

  # Lazy training: Reuse best_model for matching global best island, fit remaining active islands
  for (name in active_names) {
    meta <- cand_metadata[[name]]
    ind_i <- meta$ind
    rec_i <- meta$recipe
    eval_i <- meta$evaluator
    ind_str <- individual_to_cache_key(ind_i)
    best_ind_str <- individual_to_cache_key(rec_i$best_individual)

    active_evaluators[[name]] <- eval_i

    if (identical(eval_i, "precomputed_oof")) {
      active_recipes[[name]] <- ind_i
      if (isTRUE(train_models)) {
        active_models[[name]] <- if (!is.null(ind_i$precomputed_model)) ind_i$precomputed_model else rec_i$best_model
      }
      next
    }

    if (!isTRUE(train_models)) {
      if (.individual_needs_state_fit(ind_i)) {
        dt_i <- shallow_copy_dt(dt_full)
        res_full <- apply_individual(ind_i, dt_i, NULL, target_col, state_cache = state_cache,
                                     allow_prune = TRUE, full_data = dt_full, validate_genes = FALSE,
                                     preds_cache_map = ens_preds_cache)
        if (!is.null(res_full$full)) dt_full <- res_full$full
        active_recipes[[name]] <- strip_loo_state(res_full$ind)
      } else {
        active_recipes[[name]] <- strip_loo_state(ind_i)
      }
      next
    }

    user_args_passed <- list(...)
    has_user_override <- length(user_args_passed) > 0 ||
      (!is.null(threads) && !is.null(rec_i$threads) && as.integer(threads) != as.integer(rec_i$threads))

    ind_has_own_folds <- isTRUE(bag_folds) && !is.null(ind_i$fold_models) && length(ind_i$fold_models) > 0L
    same_as_best <- identical(ind_str, best_ind_str) &&
      identical(ind_i$best_params, rec_i$best_individual$best_params) &&
      identical(ind_i$evaluator, rec_i$best_individual$evaluator)
    can_reuse_fold <- isTRUE(bag_folds) && !is.null(rec_i$fold_models) && length(rec_i$fold_models) > 0L

    if (!has_user_override && ind_has_own_folds) {
      if (verbose) {
        message(sprintf("  [%s] Evaluator: %s | Weight: %5.1f%% | Reusing pre-trained portfolio fold models (zero retraining).", name, eval_i, weights[[name]] * 100))
      }
      active_recipes[[name]] <- strip_loo_state(ind_i)
      active_fold_models[[name]] <- ind_i$fold_models
      cs_own <- if (!is.null(ind_i$fold_models[[1L]]$cat_schema)) ind_i$fold_models[[1L]]$cat_schema else ind_i$cat_schema
      if (!is.null(cs_own)) {
        active_cat_schemas[[name]] <- cs_own
      }
      if (!is.null(rec_i$target_transform_state)) {
        active_target_transforms[[name]] <- list(
          state = rec_i$target_transform_state,
          use_smearing = !identical(rec_i$use_smearing, FALSE)
        )
      }
    } else if (!has_user_override && same_as_best && (!is.null(rec_i$best_model) || can_reuse_fold)) {
      if (verbose) {
        message(sprintf("  [%s] Evaluator: %s | Weight: %5.1f%% | Reusing existing global best model (zero retraining).", name, eval_i, weights[[name]] * 100))
      }
      active_recipes[[name]] <- rec_i$best_individual
      if (!is.null(rec_i$best_model)) {
        active_models[[name]] <- rec_i$best_model
      }
      cs_reuse <- if (!is.null(rec_i$cat_schema)) rec_i$cat_schema else ind_i$cat_schema
      if (!is.null(cs_reuse)) {
        active_cat_schemas[[name]] <- cs_reuse
      }
      if (!is.null(rec_i$target_transform_state)) {
        active_target_transforms[[name]] <- list(
          state = rec_i$target_transform_state,
          use_smearing = !identical(rec_i$use_smearing, FALSE)
        )
      }
      if (isTRUE(bag_folds)) {
        if (!is.null(rec_i$fold_models) && length(rec_i$fold_models) > 0) {
          active_fold_models[[name]] <- rec_i$fold_models
        } else {
          folds_i <- if (!is.null(rec_i$fold_ids) && length(rec_i$fold_ids) == nrow(dt_full)) rec_i$fold_ids else stored_folds
          if (!is.null(folds_i) && length(folds_i) == nrow(dt_full)) {
            base_extra <- if (!is.null(rec_i$extra_args)) rec_i$extra_args else list()
            tt_mode_i <- if (!is.null(rec_i$target_transform)) rec_i$target_transform else "none"
            active_fold_models[[name]] <- .fit_fold_models_bag(
              ind = rec_i$best_individual, data_dt = dt_full, fold_ids = folds_i,
              target_col = target_col, task = task, classes = classes,
              num_class = num_class, metric = metric, evaluator = eval_i,
              best_params = rec_i$best_individual$best_params,
              extra_args = base_extra, threads = threads, seed = seed,
              state_cache = state_cache, shared_full = dt_full,
              target_transform = tt_mode_i, verbose = verbose
            )
          }
        }
      }
    } else {
      if (verbose) {
        message(sprintf("  [%s] Evaluator: %s | Weight: %5.1f%% | Lazily training final model on full dataset...", name, eval_i, weights[[name]] * 100))
      }

      cand_info <- cand_metadata[[name]]
      rec_i <- cand_info$recipe
      cand_threads <- if (!is.null(threads)) {
        threads
      } else if (!is.null(ind_i$threads)) {
        ind_i$threads
      } else if (!is.null(rec_i$threads)) {
        rec_i$threads
      } else {
        first_recipe$threads
      }
      if (is.null(cand_threads)) cand_threads <- default_threads()

      dt_i <- shallow_copy_dt(dt_full)
      res_full <- apply_individual(ind_i, dt_i, NULL, target_col, state_cache = state_cache,
                                   allow_prune = TRUE, full_data = dt_full, validate_genes = FALSE,
                                   preds_cache_map = ens_preds_cache)
      if (!is.null(res_full$full)) dt_full <- res_full$full
      applied_ind <- strip_loo_state(res_full$ind)
      active_recipes[[name]] <- applied_ind

      tt_mode_i <- if (!is.null(rec_i$target_transform)) rec_i$target_transform else "none"
      base_extra <- if (!is.null(ind_i$extra_args) && length(ind_i$extra_args) > 0) {
        ind_i$extra_args
      } else if (!is.null(rec_i$extra_args) && length(rec_i$extra_args) > 0) {
        rec_i$extra_args
      } else if (!is.null(first_recipe$extra_args) && length(first_recipe$extra_args) > 0) {
        first_recipe$extra_args
      } else {
        list()
      }
      final_args_i <- utils::modifyList(base_extra, list(...))
      training_size_i <- if (!is.null(ind_i$train_size) && is.numeric(ind_i$train_size) && ind_i$train_size > 0) {
        as.numeric(ind_i$train_size)
      } else if (!is.null(rec_i$best_individual$train_size) && is.numeric(rec_i$best_individual$train_size) && rec_i$best_individual$train_size > 0) {
        as.numeric(rec_i$best_individual$train_size)
      } else {
        nrow(res_full$train)
      }
      has_own_oof_trans <- !is.null(ind_i$y_val) && !is.null(ind_i$val_preds_trans) &&
        length(ind_i$y_val) == NROW(ind_i$val_preds_trans)
      oof_y_i <- if (has_own_oof_trans) ind_i$y_val else NULL
      oof_pt_i <- if (has_own_oof_trans) ind_i$val_preds_trans else NULL

      fit_res_i <- .fit_final_individual_model(
        ind = applied_ind, train_dt = res_full$train, target_col = target_col,
        task = task, classes = classes, num_class = num_class,
        metric = metric, evaluator = eval_i,
        best_params = ind_i$best_params, extra_args = final_args_i,
        threads = cand_threads, target_transform = tt_mode_i,
        training_size = training_size_i,
        oof_y = oof_y_i, oof_preds_trans = oof_pt_i,
        verbose = verbose, log_iterations = FALSE
      )
      if (!is.null(fit_res_i$cat_schema)) {
        active_cat_schemas[[name]] <- fit_res_i$cat_schema
      }
      active_models[[name]] <- fit_res_i$model
      if (!is.null(fit_res_i$target_transform_state)) {
        active_target_transforms[[name]] <- list(
          state = fit_res_i$target_transform_state,
          use_smearing = fit_res_i$use_smearing
        )
      }
      if (isTRUE(bag_folds)) {
        folds_i <- if (!is.null(rec_i$fold_ids) && length(rec_i$fold_ids) == nrow(dt_full)) rec_i$fold_ids else stored_folds
        if (!is.null(folds_i) && length(folds_i) == nrow(dt_full)) {
          active_fold_models[[name]] <- .fit_fold_models_bag(
            ind = applied_ind, data_dt = dt_full, fold_ids = folds_i,
            target_col = target_col, task = task, classes = classes,
            num_class = num_class, metric = metric, evaluator = eval_i,
            best_params = ind_i$best_params,
            extra_args = utils::modifyList(base_extra, list(...)),
            threads = cand_threads, seed = seed,
            state_cache = state_cache, shared_full = dt_full,
            target_transform = tt_mode_i, verbose = verbose
          )
        }
      }
    }
  }

  # Pre-compute presentation metrics for evo_ensemble using calculate_headroom()
  base_fit <- if (!is.null(first_recipe$baseline_fitness) && is.finite(first_recipe$baseline_fitness)) {
    first_recipe$baseline_fitness
  } else {
    NULL
  }

  ens_hr <- if (!is.null(base_fit)) {
    calculate_headroom(selection_res$final_fitness, base_fit, task, metric = metric)
  } else {
    NULL
  }

  # Propagate or pre-compute island breakdown metrics
  isl_baselines <- first_recipe$island_baselines
  isl_improvements <- first_recipe$island_improvements
  isl_headroom_closed <- first_recipe$island_headroom_closed

  if (!is.null(isl_baselines) && (is.null(isl_improvements) || is.null(isl_headroom_closed))) {
    if (!is.null(first_recipe$island_bests) && length(first_recipe$island_bests) == length(isl_baselines)) {
      isl_fits <- vapply(first_recipe$island_bests, function(ind) ind$fitness, numeric(1))
      isl_hr <- calculate_headroom(isl_fits, isl_baselines, task, metric = metric)
      if (is.null(isl_improvements)) isl_improvements <- isl_hr$improvement
      if (is.null(isl_headroom_closed)) isl_headroom_closed <- isl_hr$headroom_closed
    }
  }

  # Compute smooth quantile-interpolation mappers per island for calibrated test-time rank transformation
  rank_ecdfs <- NULL
  if (isTRUE(rank_average)) {
    rank_ecdfs <- list()
    for (i in seq_along(val_preds_list)) {
      nm <- names(val_preds_list)[i]
      vp <- val_preds_list[[i]]
      ecdf_item <- if (is.matrix(vp)) {
        lapply(seq_len(ncol(vp)), function(j) {
          .make_smooth_rank_mapper(vp[, j])
        })
      } else {
        .make_smooth_rank_mapper(vp)
      }
      key_nm <- if (!is.null(nm) && nzchar(nm)) as.character(nm) else as.character(i)
      rank_ecdfs[[key_nm]] <- ecdf_item
    }
  }

  res_blender <- NULL
  if (isTRUE(train_models) && !identical(residual_blender, "none") && length(active_names) > 0L) {
    preds_for_rb <- if (isTRUE(rank_average)) {
      lapply(val_preds_list[active_names], rank_transform_predictions)
    } else {
      val_preds_list[active_names]
    }
    res_blender <- .fit_residual_blender(
      y_true = y_val,
      val_preds_list = preds_for_rb,
      weights = weights[active_names],
      active_recipes = active_recipes,
      data = dt_full,
      target_col = target_col,
      task = task,
      metric = metric,
      num_class = num_class,
      classes = classes,
      stack_space = eff_space,
      intercept = ens_intercept,
      residual_blender = residual_blender,
      fold_partition = stored_folds,
      active_cat_schemas = if (length(active_cat_schemas) > 0L) active_cat_schemas else NULL,
      base_oof = selection_res$pooled_preds,
      rank_average = rank_average,
      seed = seed,
      threads = threads,
      verbose = verbose
    )
  }

  # Track honest OOF predictions and CV fitness through base ensemble -> residual blender -> calibrator
  final_oof_preds <- if (!is.null(res_blender) && !is.null(res_blender$oof_preds)) {
    res_blender$oof_preds
  } else if (!is.null(selection_res$pooled_preds) &&
             NROW(selection_res$pooled_preds) == n_obs &&
             !anyNA(selection_res$pooled_preds)) {
    selection_res$pooled_preds
  } else if (!is.null(y_val) && length(y_val) > 0L && length(active_names) > 0L &&
             all(vapply(val_preds_list[active_names], function(p) {
               !is.null(p) && NROW(p) == length(y_val) && !anyNA(p)
             }, logical(1L)))) {
    preds_blend_in <- if (isTRUE(rank_average)) {
      lapply(val_preds_list[active_names], rank_transform_predictions)
    } else {
      val_preds_list[active_names]
    }
    .blend_ensemble_preds(
      preds_blend_in,
      weights[active_names],
      stack_space = eff_space,
      intercept = ens_intercept
    )
  } else {
    NULL
  }

  honest_cv_fitness <- if (!is.null(res_blender) && is.finite(res_blender$blender_score)) {
    res_blender$blender_score
  } else if (!is.null(selection_res$stack_cv_fitness) && is.finite(selection_res$stack_cv_fitness)) {
    selection_res$stack_cv_fitness
  } else {
    NULL
  }

  calibrator <- NULL
  direct_cal_metrics <- c("ts_refinement", "cal_rmse", "cal_mae", "f1", "mcc", "balanced_accuracy", "accuracy", "qwk")
  nested_only_metrics <- c("logloss", "macro_f1", "rmse", "mae", "rmsle", "r2", "mape", "smape")
  cm_cal <- if (is.character(metric) && length(metric) == 1L) canonical_metric_name(metric, task) else ""
  is_direct_cal <- cm_cal %in% direct_cal_metrics && !(identical(task, "multiclass") && cm_cal %in% c("accuracy", "qwk")) && !(identical(task, "regression") && identical(cm_cal, "qwk"))
  allow_cal <- isTRUE(train_models) && !isTRUE(rank_average) && nzchar(cm_cal) &&
    length(active_names) > 0L &&
    (is_direct_cal || ((cm_cal %in% c(nested_only_metrics, "accuracy", "qwk")) && (length(val_preds_list) >= 2L || !is.null(res_blender))))
  if (allow_cal && !is.null(final_oof_preds)) {
    calibrator <- .fit_nested_gated_calibrator(
      y_true = y_val,
      oof_preds = final_oof_preds,
      task = task,
      metric = cm_cal,
      num_class = num_class,
      fold_partition = stored_folds,
      threads = threads
    )
    if (!is.null(calibrator)) {
      if (!is.null(calibrator$nested_oof) && NROW(calibrator$nested_oof) == n_obs && !anyNA(calibrator$nested_oof)) {
        final_oof_preds <- calibrator$nested_oof
      }
      if (!is.null(calibrator$nested_score) && is.finite(calibrator$nested_score)) {
        honest_cv_fitness <- calibrator$nested_score
      }
      if (verbose) {
        if (!is.null(calibrator$nested_score) && is.finite(calibrator$nested_score) &&
            !is.null(calibrator$nested_improvement) && is.finite(calibrator$nested_improvement)) {
          message(sprintf("  [Stage 5 Calibrator] Applied %s calibration (Honest CV: %.5f -> %.5f, %+.5f).",
                          calibrator$type, calibrator$nested_score - calibrator$nested_improvement,
                          calibrator$nested_score, calibrator$nested_improvement))
        } else {
          message(sprintf("  [Stage 5 Calibrator] Applied %s post-calibration.", calibrator$type))
        }
      }
      calibrator$nested_oof <- NULL
    } else if (verbose) {
      message("  [Stage 5 Calibrator] Nested CV post-calibration did not improve metric; skipped.")
    }
  }
  if (!is.null(res_blender)) {
    res_blender$oof_preds <- NULL
  }

  structure(
    list(
      active_recipes = active_recipes,
      active_models = active_models,
      active_fold_models = if (length(active_fold_models) > 0) active_fold_models else NULL,
      active_target_transforms = if (length(active_target_transforms) > 0) active_target_transforms else NULL,
      active_cat_schemas = if (length(active_cat_schemas) > 0) active_cat_schemas else NULL,
      bag_folds = isTRUE(bag_folds),
      active_evaluators = active_evaluators,
      weights = weights,
      intercept = ens_intercept,
      caruana_history = selection_res$history,
      selection_table = selection_table,
      pruned_candidates = pruned_candidates,
      single_best_fitness = single_best_fitness,
      ensemble_val_fitness = selection_res$final_fitness,
      baseline_fitness = base_fit,
      improvement = if (!is.null(ens_hr)) ens_hr$improvement else NULL,
      headroom_closed = if (!is.null(ens_hr)) ens_hr$headroom_closed else NULL,
      ensemble_headroom_closed = if (!is.null(ens_hr)) ens_hr$headroom_closed else NULL,
      island_baselines = isl_baselines,
      island_improvements = isl_improvements,
      island_headroom_closed = isl_headroom_closed,
      method = method,
      stack_space = eff_space,
      residual_blender = res_blender,
      rank_average = isTRUE(rank_average),
      rank_ecdfs = rank_ecdfs,
      calibrator = calibrator,
      oof_predictions = final_oof_preds,
      stack_cv_fitness = honest_cv_fitness,
      task = task,
      evaluator = first_recipe$evaluator,
      target_col = target_col,
      classes = classes,
      metric = metric,
      threads = threads,
      extra_args = list(...)
    ),
    class = "evo_ensemble"
  )
}
# caruana_select moved to R/ensemble_caruana.R
# .stack_select moved to R/ensemble_stack.R

#' Wrap Precomputed Out-of-Fold and Test Predictions as a Stackable Recipe
#'
#' Packages an external model's aligned out-of-fold validation predictions and optional
#' test predictions into an \code{evo_recipe} backed by the \code{"precomputed_oof"}
#' evaluator so it can be passed directly to \code{\link{ensemble_islands}} or
#' \code{\link{run_competition_pipeline}(external_oof = ...)} without retraining.
#'
#' @param oof_preds Numeric vector (regression or binary classification probabilities) or
#'   numeric matrix of class probabilities (multiclass) aligned row-for-row with \code{y_true}.
#' @param y_true Ground-truth target vector aligned with \code{oof_preds}.
#' @param test_preds Optional numeric vector or matrix of test predictions matching \code{oof_preds}.
#' @param task Modeling task: \code{"auto"} (default), \code{"classification"},
#'   \code{"multiclass"}, or \code{"regression"}.
#' @param metric Evaluation metric name (default \code{"auto"}).
#' @param classes Optional character vector of class names (for multiclass classification).
#' @param fold_ids Optional integer vector of canonical cross-validation fold assignments.
#' @param name Optional label identifying the external model.
#' @param target_col Target column name used if inspected standalone (default \code{".target"}).
#' @return An object of class \code{"evo_recipe"} compatible with \code{\link{ensemble_islands}}.
#' @export
as_oof_recipe <- function(oof_preds, y_true, test_preds = NULL,
                          task = c("auto", "classification", "multiclass", "regression"),
                          metric = "auto", classes = NULL, fold_ids = NULL,
                          name = NULL, target_col = ".target") {
  task <- match.arg(task)
  if (missing(oof_preds) || is.null(oof_preds) || missing(y_true) || is.null(y_true)) {
    stop("Both 'oof_preds' and 'y_true' are required in as_oof_recipe().", call. = FALSE)
  }
  if (identical(task, "auto")) {
    task <- if (is.matrix(oof_preds) && ncol(oof_preds) > 2L) {
      "multiclass"
    } else if (is.matrix(oof_preds) && ncol(oof_preds) == 2L &&
               (!is.null(classes) && length(classes) == 2L && length(unique(y_true[!is.na(y_true)])) > 2L)) {
      "multiclass"
    } else {
      .infer_task_type(y_true, "auto")
    }
  }

  extract_binary_prob_vec <- function(p, arg_label) {
    if (is.matrix(p) || is.data.frame(p)) {
      pm <- as.matrix(p)
      storage.mode(pm) <- "double"
      if (ncol(pm) == 1L) {
        return(as.numeric(pm[, 1L]))
      }
      if (ncol(pm) == 2L) {
        pos_col <- 2L
        cn <- colnames(pm)
        if (!is.null(cn) && all(nzchar(cn))) {
          y_lvls <- if (is.factor(y_true)) levels(y_true) else sort(unique(as.character(y_true[!is.na(y_true)])))
          if (length(y_lvls) == 2L && y_lvls[2L] %in% cn) {
            pos_col <- match(y_lvls[2L], cn)
          } else if ("1" %in% cn) {
            pos_col <- match("1", cn)
          } else if ("TRUE" %in% cn) {
            pos_col <- match("TRUE", cn)
          }
        }
        return(as.numeric(pm[, pos_col]))
      }
      stop(sprintf("Binary classification '%s' has %d columns; expected a numeric vector or 1/2-column probability matrix.",
                   arg_label, ncol(pm)), call. = FALSE)
    }
    as.numeric(p)
  }

  if (task == "multiclass") {
    oof_mat <- as.matrix(oof_preds)
    storage.mode(oof_mat) <- "double"
    if (is.null(classes)) {
      classes <- if (!is.null(colnames(oof_mat)) && all(nzchar(colnames(oof_mat)))) {
        colnames(oof_mat)
      } else {
        sort(unique(as.character(y_true[!is.na(y_true)])))
      }
    }
    classes <- as.character(classes)
    if (ncol(oof_mat) != length(classes)) {
      stop(sprintf("Multiclass oof_preds has %d columns, expected %d classes.", ncol(oof_mat), length(classes)), call. = FALSE)
    }
    if (!is.null(colnames(oof_mat)) && all(nzchar(colnames(oof_mat))) && all(classes %in% colnames(oof_mat))) {
      oof_mat <- oof_mat[, classes, drop = FALSE]
    }
    oof_mat <- .normalize_multiclass_probs(oof_mat, n_rows = nrow(oof_mat), num_class = length(classes), col_names = classes)
    y_val <- if (is.numeric(y_true) && all(y_true %in% (seq_along(classes) - 1L))) {
      as.integer(y_true)
    } else {
      as.integer(factor(as.character(y_true), levels = classes)) - 1L
    }
    oof_clean <- oof_mat
    test_clean <- if (!is.null(test_preds)) {
      tm <- as.matrix(test_preds)
      storage.mode(tm) <- "double"
      if (ncol(tm) != length(classes)) {
        stop(sprintf("Multiclass test_preds has %d columns, expected %d classes.", ncol(tm), length(classes)), call. = FALSE)
      }
      if (!is.null(colnames(tm)) && all(nzchar(colnames(tm))) && all(classes %in% colnames(tm))) {
        tm <- tm[, classes, drop = FALSE]
      }
      .normalize_multiclass_probs(tm, n_rows = nrow(tm), num_class = length(classes), col_names = classes)
    } else {
      NULL
    }
    n_oof <- nrow(oof_clean)
  } else if (task == "classification") {
    y_val <- encode_binary_target(y_true)
    oof_clean <- extract_binary_prob_vec(oof_preds, "oof_preds")
    test_clean <- if (!is.null(test_preds)) extract_binary_prob_vec(test_preds, "test_preds") else NULL
    classes <- NULL
    n_oof <- length(oof_clean)
  } else {
    y_val <- as.numeric(y_true)
    if (is.matrix(oof_preds) && ncol(oof_preds) > 1L) {
      stop(sprintf("Regression 'oof_preds' must be a 1D vector (got %d-column matrix).", ncol(oof_preds)), call. = FALSE)
    }
    if (!is.null(test_preds) && is.matrix(test_preds) && ncol(test_preds) > 1L) {
      stop(sprintf("Regression 'test_preds' must be a 1D vector (got %d-column matrix).", ncol(test_preds)), call. = FALSE)
    }
    oof_clean <- as.numeric(oof_preds)
    test_clean <- if (!is.null(test_preds)) as.numeric(test_preds) else NULL
    classes <- NULL
    n_oof <- length(oof_clean)
  }

  if (n_oof != length(y_val)) {
    stop(sprintf("Length of 'oof_preds' (%d) does not match 'y_true' (%d).", n_oof, length(y_val)), call. = FALSE)
  }
  if (!is.null(fold_ids) && length(fold_ids) != n_oof) {
    stop(sprintf("Length of 'fold_ids' (%d) must match 'oof_preds' (%d).", length(fold_ids), n_oof), call. = FALSE)
  }

  resolved_metric <- if (identical(metric, "auto")) {
    canonical_metric_name("default", task)
  } else {
    validate_metric(metric, task)
    canonical_metric_name(metric, task)
  }

  num_class <- if (!is.null(classes)) length(classes) else NULL
  score <- tryCatch({
    if (task == "multiclass") {
      compute_metric(y_val, oof_clean, task = task, metric = resolved_metric, num_class = num_class)
    } else {
      compute_metric(y_val, oof_clean, task = task, metric = resolved_metric)
    }
  }, error = function(e) NA_real_)
  if (!is.finite(score)) score <- NA_real_

  pre_model <- list(
    test_preds = test_clean,
    name = name,
    task = task,
    classes = classes
  )

  ind <- create_individual(genes = list())
  ind$evaluator <- "precomputed_oof"
  ind$val_preds <- oof_clean
  ind$y_val <- y_val
  ind$fitness <- score
  ind$raw_fitness <- score
  ind$train_size <- n_oof
  ind$precomputed_model <- pre_model
  ind$fold_ids <- fold_ids

  structure(
    list(
      best_individual = ind,
      best_model = pre_model,
      island_bests = list(ind),
      target_col = target_col,
      task = task,
      classes = classes,
      evaluator = "precomputed_oof",
      metric = resolved_metric,
      fold_ids = fold_ids,
      evaluation_strategy = "cv",
      baseline_fitness = NA_real_,
      extra_args = list(precomputed_model = pre_model, val_preds = oof_clean)
    ),
    class = "evo_recipe"
  )
}

