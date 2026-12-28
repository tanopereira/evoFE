# Resampling utilities: stratified splitting, quantile-stratified regression folds,
# stratified group K-fold, and adversarial covariate-shift holdout weighting.

#' Construct discrete target strata for classification or continuous regression
#'
#' For categorical or low-cardinality numeric targets (\code{<= 10} unique values),
#' returns \code{as.factor(y)}. For continuous numeric targets, partitions \code{y}
#' into \code{n_bins} empirical rank-quantile strata so ties or point-masses never
#' cause non-unique quantile break errors.
#'
#' @param y Target vector.
#' @param n_bins Integer maximum number of quantile bins for continuous targets.
#' @return Factor vector of length \code{length(y)} representing stratum membership.
#' @keywords internal
#' @noRd
.target_strata <- function(y, n_bins = 10L) {
  n <- length(y)
  if (n <= 1L) return(factor(rep(1L, n)))

  if (is.factor(y)) {
    has_na <- anyNA(y)
    tab <- tabulate(as.integer(y), nbins = nlevels(y))
    n_present <- sum(tab > 0L)
    if (n_present <= 1L && !has_na) return(factor(rep(1L, n)))
    if (n_present < nlevels(y)) y <- droplevels(y)
    if (has_na) {
      yf <- addNA(y, ifany = TRUE)
      lv <- levels(yf)
      lv[is.na(lv)] <- ".NA_STRATUM"
      levels(yf) <- lv
      return(yf)
    }
    return(y)
  }

  if (!is.numeric(y)) {
    u_vals <- unique(y[!is.na(y)])
    if (length(u_vals) <= 1L) return(factor(rep(1L, n)))
    fac <- as.character(y)
    if (anyNA(fac)) fac[is.na(fac)] <- ".NA_STRATUM"
    return(as.factor(fac))
  }

  # Numeric target: fast prefix probe avoids hashing 500k+ continuous doubles
  is_low_card <- TRUE
  if (n > 256L) {
    head_v <- y[seq_len(256L)]
    if (length(unique(head_v[!is.na(head_v)])) > 10L) {
      is_low_card <- FALSE
    }
  }
  if (is_low_card) {
    u_vals <- unique(y[!is.na(y)])
    if (length(u_vals) <= 1L) return(factor(rep(1L, n)))
    if (length(u_vals) <= 10L) {
      fac <- as.character(y)
      if (anyNA(fac)) fac[is.na(fac)] <- ".NA_STRATUM"
      return(as.factor(fac))
    }
  }

  valid <- !is.na(y) & is.finite(y)
  n_valid <- sum(valid)
  b <- as.integer(min(as.integer(n_bins), max(2L, floor(n_valid / 5L))))
  if (b <= 1L || n_valid <= 2L) return(factor(rep(1L, n)))

  y_val <- if (n_valid == n) y else y[valid]
  ord <- order(y_val, method = "radix")
  r <- integer(n_valid)
  r[ord] <- seq_len(n_valid)
  bins_v <- as.integer(ceiling(r / n_valid * b))
  bins_v[bins_v < 1L] <- 1L
  bins_v[bins_v > b] <- b

  if (n_valid == n) {
    structure(bins_v, levels = as.character(seq_len(b)), class = "factor")
  } else {
    bins <- integer(n)
    bins[valid] <- bins_v
    bins[!valid] <- b + 1L
    structure(bins, levels = as.character(seq_len(b + 1L)), class = "factor")
  }
}

#' Allocate integer counts across strata using Hamilton's largest-remainder method
#' @keywords internal
#' @noRd
.hamilton_quota <- function(stratum_sizes, target_total) {
  total_n <- sum(stratum_sizes)
  if (total_n <= 0L || target_total <= 0L) return(integer(length(stratum_sizes)))
  if (target_total >= total_n) return(as.integer(stratum_sizes))
  exact <- stratum_sizes * (as.numeric(target_total) / as.numeric(total_n))
  quotas <- as.integer(floor(exact))
  quotas <- pmin(quotas, as.integer(stratum_sizes))
  rem_needed <- as.integer(target_total) - sum(quotas)
  if (rem_needed > 0L) {
    frac <- exact - quotas
    frac[quotas >= stratum_sizes] <- -1.0
    ord <- order(frac, decreasing = TRUE)
    for (idx in ord) {
      if (rem_needed <= 0L) break
      if (quotas[idx] < stratum_sizes[idx]) {
        quotas[idx] <- quotas[idx] + 1L
        rem_needed <- rem_needed - 1L
      }
    }
  }
  quotas
}

#' Stratified, group-aware, and importance-weighted splitting helper
#'
#' @param y Target vector.
#' @param ratio Numeric vector of length 2 (\code{c(train, val)}) or 3 (\code{c(train, val, holdout)}).
#' @param group Optional vector of group IDs. When provided, all rows sharing a group ID
#'   are placed in the same split partition.
#' @param weights Optional numeric vector of positive sampling weights for selecting
#'   validation/holdout rows (e.g. adversarial test-to-train density ratios).
#' @return Character vector of length \code{length(y)} with labels \code{"train"}, \code{"val"},
#'   and optionally \code{"holdout"}.
#' @keywords internal
stratified_split <- function(y, ratio, group = NULL, weights = NULL) {
  n <- length(y)
  if (n == 0L) return(character(0))
  ratios <- ratio / sum(ratio)
  is_three_way <- (length(ratios) >= 3L)

  # Group-intact stratified splitting when group is provided
  if (!is.null(group) && length(group) == n) {
    ux <- unique(group)
    n_g <- length(ux)
    if (n_g >= 2L) {
      g_match <- match(group, ux)
      gsizes <- tabulate(g_match, nbins = n_g)
      strata <- .target_strata(y, n_bins = min(10L, max(2L, floor(n_g / 3L))))
      n_s <- nlevels(strata)
      s_int <- as.integer(strata)

      # Build group x stratum count matrix
      g_strata <- matrix(
        as.numeric(tabulate((s_int - 1L) * n_g + g_match, nbins = n_g * n_s)),
        nrow = n_g, ncol = n_s
      )

      n_parts <- if (is_three_way) 3L else 2L
      part_names <- if (is_three_way) c("train", "val", "holdout") else c("train", "val")
      part_ratios <- ratios[seq_len(n_parts)]
      target_loads <- pmax(1.0, n * part_ratios)
      target_strata <- outer(part_ratios, colSums(g_strata))
      target_strata[target_strata < 1e-6] <- 1.0

      part_load <- numeric(n_parts)
      part_strata <- matrix(0, nrow = n_parts, ncol = n_s)
      g_part <- integer(n_g)

      # Shuffle ties randomly before sorting by group size descending
      perm <- sample.int(n_g)
      ord <- perm[order(gsizes[perm], decreasing = TRUE)]

      for (gi in ord) {
        sz <- gsizes[gi]
        gs <- g_strata[gi, ]
        best_p <- 1L
        best_cost <- Inf
        for (p in seq_len(n_parts)) {
          # Ensure each non-empty partition gets at least 1 group first if possible
          load_rel <- (part_load[p] + sz) / target_loads[p]
          strata_rel <- (part_strata[p, ] + gs) / target_strata[p, ]
          cost <- load_rel^2 + mean(strata_rel^2)
          if (cost < best_cost) {
            best_cost <- cost
            best_p <- p
          }
        }
        g_part[gi] <- best_p
        part_load[best_p] <- part_load[best_p] + sz
        part_strata[best_p, ] <- part_strata[best_p, ] + gs
      }

      # Ensure both train and val have at least 1 group
      if (!any(g_part == 1L) && n_g >= 2L) g_part[ord[1L]] <- 1L
      if (!any(g_part == 2L) && n_g >= 2L) g_part[ord[n_g]] <- 2L

      return(part_names[g_part[g_match]])
    }
  }

  # Target-total sizes matching exact overall rounding
  n_train_total <- round(n * ratios[1])
  if (n_train_total < 1L && n >= 1L) n_train_total <- 1L
  if (n_train_total > n) n_train_total <- n

  n_val_total <- if (!is_three_way) {
    n - n_train_total
  } else {
    nv <- round(n * ratios[2])
    if (nv < 1L && (n - n_train_total) >= 1L) nv <- 1L
    if (n_train_total + nv > n) nv <- max(0L, n - n_train_total)
    nv
  }

  strata <- .target_strata(y, n_bins = 10L)
  levels_y <- levels(strata)
  lvl_indices <- split(seq_len(n), strata)
  lvl_sizes <- lengths(lvl_indices)

  train_quotas <- .hamilton_quota(lvl_sizes, n_train_total)
  rem_sizes <- lvl_sizes - train_quotas
  val_quotas <- if (!is_three_way) rem_sizes else .hamilton_quota(rem_sizes, n_val_total)

  use_weights <- !is.null(weights) && is.numeric(weights) && length(weights) == n &&
    all(is.finite(weights)) && any(weights > 0) && stats::sd(weights) > 1e-9

  res <- character(n)
  for (s_idx in seq_along(levels_y)) {
    lvl_idx <- lvl_indices[[s_idx]]
    n_lvl <- length(lvl_idx)
    if (n_lvl == 0L) next

    n_tr <- train_quotas[s_idx]
    n_va <- val_quotas[s_idx]
    n_non_tr <- n_lvl - n_tr

    if (use_weights && n_non_tr > 0L && n_tr > 0L) {
      # Sample validation/holdout rows proportional to adversarial test weights
      w_sub <- pmax(1e-9, weights[lvl_idx])
      non_tr_idx <- if (n_lvl == 1L) {
        lvl_idx
      } else {
        sample(lvl_idx, size = n_non_tr, replace = FALSE, prob = w_sub)
      }
      train_idx <- setdiff(lvl_idx, non_tr_idx)
      shuffled_non_tr <- sample(non_tr_idx)
    } else {
      shuffled_lvl_idx <- if (n_lvl == 1L) lvl_idx else sample(lvl_idx)
      train_idx <- if (n_tr > 0L) shuffled_lvl_idx[seq_len(n_tr)] else integer(0)
      shuffled_non_tr <- if (n_non_tr > 0L) shuffled_lvl_idx[(n_tr + 1L):n_lvl] else integer(0)
    }

    if (!is_three_way) {
      res[train_idx] <- "train"
      res[shuffled_non_tr] <- "val"
    } else {
      val_idx <- if (n_va > 0L && length(shuffled_non_tr) >= n_va) {
        shuffled_non_tr[seq_len(n_va)]
      } else {
        integer(0)
      }
      holdout_idx <- setdiff(shuffled_non_tr, val_idx)
      res[train_idx] <- "train"
      res[val_idx] <- "val"
      res[holdout_idx] <- "holdout"
    }
  }

  res[res == ""] <- "train"
  res
}

#' Build cross-validation fold assignments
#'
#' Internal helper supporting four strategies:
#' \itemize{
#'   \item \code{random}: target-stratified folds (class-stratified for classification/multiclass,
#'     quantile-stratified for regression).
#'   \item \code{time}: rows ordered by \code{time_col} and split into k
#'     contiguous chronological blocks (blocked CV; each block is held out once).
#'     Rows with missing time values sort last.
#'   \item \code{group} / \code{stratified_group}: all rows of a group (\code{group_col})
#'     are assigned to a single fold via greedy largest-first balancing while
#'     simultaneously balancing target strata when \code{target_col} is provided.
#' }
#' @noRd
.build_cv_folds <- function(data, cv_folds, strategy = "random",
                            time_col = NULL, group_col = NULL,
                            target_col = NULL, task = NULL,
                            shuffle_groups = FALSE) {
  n <- nrow(data)
  if (n == 0L) return(integer(0))
  k_eff <- min(as.integer(cv_folds), n)
  if (k_eff <= 1L) return(rep(1L, n))
  if (strategy == "time") {
    t_vec <- data[[time_col]]
    if (inherits(t_vec, "POSIXlt")) t_vec <- as.POSIXct(t_vec)
    ord <- order(t_vec, method = "radix")
    f <- integer(n)
    f[ord] <- as.integer(cut(seq_len(n), breaks = k_eff, labels = FALSE))
    return(f)
  }
  if (strategy %in% c("group", "stratified_group")) {
    g <- data[[group_col]]
    ux <- unique(g)
    n_g <- length(ux)
    g_match <- match(g, ux)
    gsizes <- tabulate(g_match, nbins = n_g)
    fold_load <- integer(cv_folds)
    gfold <- integer(n_g)
    g_order <- if (isTRUE(shuffle_groups) && n_g > 1L) {
      # Jitter ordering across distinct group sizes while keeping min-load placement
      # so confirm_top_k Split-2 creates genuinely independent group folds
      order(gsizes * stats::runif(n_g, 0.75, 1.25), sample.int(n_g), decreasing = TRUE)
    } else {
      order(gsizes, decreasing = TRUE)
    }

    has_target <- !is.null(target_col) && target_col %in% names(data)
    if (has_target && (strategy == "stratified_group" || length(unique(data[[target_col]])) > 1L)) {
      strata <- .target_strata(data[[target_col]], n_bins = min(10L, max(2L, floor(n_g / cv_folds))))
      n_s <- nlevels(strata)
      s_int <- as.integer(strata)
      g_strata <- matrix(
        tabulate((s_int - 1L) * n_g + g_match, nbins = n_g * n_s),
        nrow = n_g, ncol = n_s
      )
      fold_strata <- matrix(0, nrow = cv_folds, ncol = n_s)
      strata_totals <- pmax(1.0, colSums(g_strata) / cv_folds)

      for (gi in g_order) {
        sz <- gsizes[gi]
        gs <- g_strata[gi, ]
        # Restrict candidate folds to those with minimum current load (or within 10% of min load
        # for stratified_group) so max(fold_totals) - min(fold_totals) <= max(gsizes) always holds
        min_load <- min(fold_load)
        load_tol <- if (strategy == "stratified_group") max(1L, as.integer(floor(0.05 * (n / cv_folds)))) else 0L
        cand_folds <- which(fold_load <= min_load + load_tol)
        if (length(cand_folds) == 1L) {
          best_f <- cand_folds
        } else {
          if (isTRUE(shuffle_groups)) {
            cand_folds <- sample(cand_folds)
          }
          best_f <- cand_folds[1L]
          best_cost <- Inf
          for (cf in cand_folds) {
            s_cost <- sum(((fold_strata[cf, ] + gs) / strata_totals)^2)
            l_cost <- ((fold_load[cf] + sz) / max(1.0, n / cv_folds))^2
            cost <- s_cost + l_cost
            if (cost < best_cost) {
              best_cost <- cost
              best_f <- cf
            }
          }
        }
        gfold[gi] <- best_f
        fold_load[best_f] <- fold_load[best_f] + sz
        fold_strata[best_f, ] <- fold_strata[best_f, ] + gs
      }
      return(gfold[g_match])
    }

    for (gi in g_order) {
      if (isTRUE(shuffle_groups)) {
        min_f <- which(fold_load == min(fold_load))
        f <- if (length(min_f) > 1L) sample(min_f, 1L) else min_f
      } else {
        f <- which.min(fold_load)
      }
      gfold[gi] <- f
      fold_load[f] <- fold_load[f] + gsizes[gi]
    }
    return(gfold[g_match])
  }
  if (!is.null(target_col) && target_col %in% names(data)) {
    return(stratified_kfold_ids(data[[target_col]], cv_folds, task = if (!is.null(task)) task else "regression"))
  }
  f <- cut(seq_len(n), breaks = cv_folds, labels = FALSE)
  sample(f)
}

#' Attach existing CV/MetaCV fold IDs onto a training slice for downstream OOF encodings
#' @keywords internal
#' @noRd
.attach_oof_folds <- function(dt, sub_folds) {
  if (!is.null(sub_folds) && length(sub_folds) == nrow(dt) &&
      !anyNA(sub_folds) && length(unique(sub_folds)) >= 2L) {
    data.table::setattr(dt, ".oof_folds", as.integer(sub_folds))
  }
  dt
}

#' Materialize pre-sliced train/val data.tables with .row_id tags from fold_ids
#' @keywords internal
#' @noRd
.build_shared_folds <- function(data, fold_ids) {
  u_folds <- sort(unique(fold_ids[!is.na(fold_ids)]))
  shared_folds <- vector("list", length(u_folds))
  for (idx in seq_along(u_folds)) {
    f <- u_folds[idx]
    tr_idx <- which(fold_ids != f)
    va_idx <- which(fold_ids == f)
    tr_dt <- data.table::as.data.table(data[tr_idx, ])
    va_dt <- data.table::as.data.table(data[va_idx, ])
    data.table::setattr(tr_dt, ".row_id", tr_idx)
    .attach_oof_folds(tr_dt, fold_ids[tr_idx])
    data.table::setattr(va_dt, ".row_id", va_idx)
    shared_folds[[idx]] <- list(train = tr_dt, val = va_dt)
  }
  shared_folds
}

#' Build stratified K-fold indices for classification, multiclass, and regression
#'
#' Stratifies fold assignments by class level for classification/multiclass tasks,
#' and by empirical target quantile bins for continuous regression tasks.
#'
#' @param y Target vector.
#' @param k Integer number of folds.
#' @param task Task type ("classification", "multiclass", or "regression").
#' @return Integer vector of fold assignments in \code{1:k} of length \code{length(y)}.
#' @keywords internal
#' @noRd
stratified_kfold_ids <- function(y, k, task = "regression") {
  n <- length(y)
  if (k <= 1L || n <= 1L) return(rep(1L, n))
  strata <- if (task %in% c("classification", "multiclass")) {
    if (is.factor(y) && !anyNA(y)) y else .target_strata(y, n_bins = 10L)
  } else {
    .target_strata(y, n_bins = min(20L, max(2L, floor(n / max(5L, 2L * k)))))
  }
  fid <- integer(n)
  lvl_indices <- split(seq_len(n), strata)
  # Advance fold offset per stratum so strata whose size is not divisible by k
  # distribute remainder items evenly across all k folds
  rem_offset <- 0L
  for (ids in lvl_indices) {
    m <- length(ids)
    if (m > 0L) {
      shuffled <- if (m == 1L) ids else sample(ids)
      fold_seq <- ((seq_len(m) - 1L + rem_offset) %% k) + 1L
      fid[shuffled] <- fold_seq
      rem_offset <- (rem_offset + m) %% k
    }
  }
  un <- which(fid == 0L)
  if (length(un) > 0L) fid[un] <- sample(rep(seq_len(k), length.out = length(un)))
  fid
}

#' Compute Adversarial Validation Propensity Weights & Feature Drift Diagnostics
#'
#' Fits a fast 3-fold L2-regularized linear probability model to distinguish
#' \code{train_data} (\code{is_test = 0}) from \code{test_data} (\code{is_test = 1})
#' using shared numeric and frequency-encoded categorical features.
#'
#' @param train_data Training \code{data.frame} or \code{data.table}.
#' @param test_data Test \code{data.frame} or \code{data.table}.
#' @param target_col Optional target column name to exclude from features.
#' @param drift_auc_threshold Single-feature AUC threshold above which a feature is flagged as drifting.
#' @return A list with \code{weights} (test-to-train odds ratio for each training row),
#'   \code{adversarial_auc} (out-of-fold ROC-AUC), \code{feature_auc} (named numeric vector of
#'   per-feature train-vs-test AUCs), and \code{drifting_features} (character vector).
#' @export
compute_adversarial_weights <- function(train_data, test_data, target_col = NULL,
                                        drift_auc_threshold = 0.80) {
  n_tr <- nrow(train_data)
  n_te <- if (!is.null(test_data)) nrow(test_data) else 0L
  if (n_tr < 10L || n_te < 5L) {
    return(list(
      weights = rep(1.0, n_tr),
      adversarial_auc = 0.5,
      feature_auc = numeric(0),
      drifting_features = character(0)
    ))
  }

  shared_cols <- intersect(names(train_data), names(test_data))
  if (!is.null(target_col)) shared_cols <- setdiff(shared_cols, target_col)
  if (length(shared_cols) == 0L) {
    return(list(
      weights = rep(1.0, n_tr),
      adversarial_auc = 0.5,
      feature_auc = numeric(0),
      drifting_features = character(0)
    ))
  }

  is_sub <- (n_tr > 50000L || n_te > 50000L)
  if (is_sub) {
    n_tr_sub <- min(n_tr, 50000L)
    n_te_sub <- min(n_te, 50000L)
    tr_sub_idx <- if (n_tr > n_tr_sub) as.integer(round(seq.int(1, n_tr, length.out = n_tr_sub))) else seq_len(n_tr)
    te_sub_idx <- if (n_te > n_te_sub) as.integer(round(seq.int(1, n_te, length.out = n_te_sub))) else seq_len(n_te)
    tr_work <- if (data.table::is.data.table(train_data)) {
      train_data[tr_sub_idx, shared_cols, with = FALSE]
    } else {
      train_data[tr_sub_idx, shared_cols, drop = FALSE]
    }
    te_work <- if (data.table::is.data.table(test_data)) {
      test_data[te_sub_idx, shared_cols, with = FALSE]
    } else {
      test_data[te_sub_idx, shared_cols, drop = FALSE]
    }
  } else {
    tr_work <- train_data
    te_work <- test_data
  }

  n_w_tr <- nrow(tr_work)
  n_w_te <- nrow(te_work)
  n_tot <- n_w_tr + n_w_te
  is_test <- c(rep(0.0, n_w_tr), rep(1.0, n_w_te))
  prior_te <- n_w_te / n_tot
  folds <- stratified_kfold_ids(is_test, k = 3L, task = "classification")
  tr_mask_f <- lapply(1:3, function(f) which(folds != f))
  va_mask_f <- lapply(1:3, function(f) which(folds == f))
  m_smooth <- 10.0

  x_list <- vector("list", length(shared_cols))
  names(x_list) <- shared_cols
  q_list <- vector("list", length(shared_cols))
  names(q_list) <- shared_cols
  col_specs <- vector("list", length(shared_cols))
  names(col_specs) <- shared_cols
  feat_aucs <- numeric(length(shared_cols))
  names(feat_aucs) <- shared_cols

  calc_rank_auc <- function(score_vec) {
    r_sum <- sum(data.table::frankv(score_vec, ties.method = "average")[(n_w_tr + 1L):n_tot])
    u_stat <- r_sum - (as.numeric(n_w_te) * (as.numeric(n_w_te) + 1.0)) / 2.0
    auc_raw <- u_stat / (as.numeric(n_w_tr) * as.numeric(n_w_te))
    if (!is.finite(auc_raw)) 0.5 else max(auc_raw, 1.0 - auc_raw)
  }

  for (col in shared_cols) {
    v_tr <- tr_work[[col]]
    v_te <- te_work[[col]]
    is_num_col <- is.numeric(v_tr) || is.numeric(v_te) ||
      (is.logical(v_tr) && is.logical(v_te)) ||
      inherits(v_tr, c("Date", "POSIXt"))
    if (is_num_col) {
      vec <- c(suppressWarnings(as.numeric(v_tr)), suppressWarnings(as.numeric(v_te)))
      cat_keys <- NULL
      cat_rates <- NULL
    } else {
      if (is.factor(v_tr) && is.factor(v_te)) {
        lv_tr <- levels(v_tr)
        lv_te <- levels(v_te)
        u_lv <- unique(c(lv_tr, lv_te))
        has_na_cat <- anyNA(v_tr) || anyNA(v_te)
        u_c <- if (has_na_cat) c(u_lv, ".NA") else u_lv
        K_u <- length(u_c)
        map_tr <- match(lv_tr, u_c)[as.integer(v_tr)]
        map_te <- match(lv_te, u_c)[as.integer(v_te)]
        if (has_na_cat) {
          if (anyNA(map_tr)) map_tr[is.na(map_tr)] <- K_u
          if (anyNA(map_te)) map_te[is.na(map_te)] <- K_u
        }
        m_c <- c(map_tr, map_te)
      } else {
        c_all <- c(as.character(v_tr), as.character(v_te))
        c_all[is.na(c_all)] <- ".NA"
        u_c <- unique(c_all)
        m_c <- match(c_all, u_c)
        K_u <- length(u_c)
      }
      vec <- numeric(n_tot)
      for (f in 1:3) {
        tr_f <- tr_mask_f[[f]]
        va_f <- va_mask_f[[f]]
        m_tr <- m_c[tr_f]
        cnt_f <- tabulate(m_tr, nbins = K_u)
        te_f <- tabulate(m_tr[is_test[tr_f] > 0.5], nbins = K_u)
        rate_f <- (te_f + m_smooth * prior_te) / (cnt_f + m_smooth)
        vec[va_f] <- rate_f[m_c[va_f]]
      }
      cnt_all <- tabulate(m_c, nbins = K_u)
      te_all <- tabulate(m_c[is_test > 0.5], nbins = K_u)
      cat_keys <- u_c
      cat_rates <- (te_all + m_smooth * prior_te) / (cnt_all + m_smooth)
    }
    fin <- is.finite(vec)
    mu <- if (any(fin)) mean(vec[fin]) else 0.0
    vec[!fin] <- mu
    s <- stats::sd(vec)
    if (is.na(s) || s < 1e-12) {
      x_list[[col]] <- rep(0.0, n_tot)
      feat_aucs[[col]] <- 0.5
      col_specs[[col]] <- list(active = FALSE)
    } else {
      z <- pmin(pmax((vec - mu) / s, -10.0), 10.0)
      x_list[[col]] <- z
      auc_lin <- calc_rank_auc(z)
      has_quad <- FALSE
      mu2 <- 0.0
      s2 <- 1.0
      auc_quad <- 0.5
      if (is_num_col) {
        z2_raw <- z * z
        mu2 <- mean(z2_raw)
        s2 <- stats::sd(z2_raw)
        if (!is.na(s2) && is.finite(s2) && s2 >= 1e-12) {
          z2 <- pmin(pmax((z2_raw - mu2) / s2, -10.0), 10.0)
          q_list[[col]] <- z2
          has_quad <- TRUE
          auc_quad <- calc_rank_auc(z2)
        }
      }
      feat_aucs[[col]] <- max(auc_lin, auc_quad)
      col_specs[[col]] <- list(
        active = TRUE, is_num = is_num_col, mu = mu, s = s,
        has_quad = has_quad, mu2 = mu2, s2 = s2,
        cat_keys = cat_keys, cat_rates = cat_rates
      )
    }
  }

  X <- do.call(cbind, x_list)
  keep_cols <- which(colSums(abs(X)) > 0)
  if (length(keep_cols) == 0L) {
    return(list(
      weights = rep(1.0, n_tr),
      adversarial_auc = 0.5,
      feature_auc = feat_aucs,
      drifting_features = character(0)
    ))
  }
  active_cols <- shared_cols[keep_cols]
  quad_cols <- active_cols[vapply(active_cols, function(cn) isTRUE(col_specs[[cn]]$has_quad), logical(1L))]
  if (length(quad_cols) > 0L) {
    X_quad <- do.call(cbind, q_list[quad_cols])
    X <- cbind(1.0, X[, keep_cols, drop = FALSE], X_quad)
  } else {
    X <- cbind(1.0, X[, keep_cols, drop = FALSE])
  }
  p_dim <- ncol(X)

  # 3-fold stratified OOF ridge propensity scoring with n-scaled regularization
  oof_pred <- numeric(n_tot)
  lam <- max(10.0, 0.01 * n_tot)
  pen_diag <- diag(c(0.0, rep(lam, p_dim - 1L)), nrow = p_dim, ncol = p_dim)

  for (f in 1:3) {
    tr_f <- tr_mask_f[[f]]
    va_f <- va_mask_f[[f]]
    X_tr <- X[tr_f, , drop = FALSE]
    y_tr <- is_test[tr_f]
    xtx <- crossprod(X_tr) + pen_diag
    xty <- crossprod(X_tr, y_tr)
    beta <- tryCatch(solve(xtx, xty), error = function(e) rep(0.0, p_dim))
    oof_pred[va_f] <- as.numeric(X[va_f, , drop = FALSE] %*% beta)
  }

  # Compute OOF adversarial ROC-AUC via C radix rank
  r_all <- data.table::frankv(oof_pred, ties.method = "average")
  u_oof <- sum(r_all[(n_w_tr + 1L):n_tot]) - (as.numeric(n_w_te) * (as.numeric(n_w_te) + 1.0)) / 2.0
  adv_auc <- u_oof / (as.numeric(n_w_tr) * as.numeric(n_w_te))
  if (!is.finite(adv_auc)) adv_auc <- 0.5

  # Score full train_data in streaming fashion when subsampled, else reuse OOF scores directly
  train_scores <- if (is_sub) {
    beta_full <- tryCatch(solve(crossprod(X) + pen_diag, crossprod(X, is_test)), error = function(e) rep(0.0, p_dim))
    lin_score <- rep(beta_full[1L], n_tr)
    quad_pos_map <- if (length(quad_cols) > 0L) {
      stats::setNames(1L + length(active_cols) + seq_along(quad_cols), quad_cols)
    } else {
      integer(0)
    }
    for (k in seq_along(active_cols)) {
      col <- active_cols[k]
      sp <- col_specs[[col]]
      raw_c <- train_data[[col]]
      if (sp$is_num) {
        v_full <- suppressWarnings(as.numeric(raw_c))
      } else if (is.factor(raw_c)) {
        lvl_rates <- sp$cat_rates[match(levels(raw_c), sp$cat_keys)]
        v_full <- lvl_rates[as.integer(raw_c)]
        if (anyNA(raw_c)) {
          na_pos <- match(".NA", sp$cat_keys)
          na_rate <- if (!is.na(na_pos)) sp$cat_rates[na_pos] else sp$mu
          v_full[is.na(raw_c)] <- na_rate
        }
      } else {
        ch_full <- as.character(raw_c)
        ch_full[is.na(ch_full)] <- ".NA"
        v_full <- sp$cat_rates[match(ch_full, sp$cat_keys)]
      }
      bad_f <- !is.finite(v_full)
      if (any(bad_f)) v_full[bad_f] <- sp$mu
      z_full <- pmin(pmax((v_full - sp$mu) / sp$s, -10.0), 10.0)
      lin_score <- lin_score + beta_full[k + 1L] * z_full
      if (isTRUE(sp$has_quad) && col %in% names(quad_pos_map)) {
        z2_full <- pmin(pmax((z_full * z_full - sp$mu2) / sp$s2, -10.0), 10.0)
        lin_score <- lin_score + beta_full[quad_pos_map[[col]]] * z2_full
      }
    }
    lin_score
  } else {
    oof_pred[seq_len(n_w_tr)]
  }

  p_tr <- pmin(pmax(train_scores, 0.05 * prior_te), 1.0 - 0.05 * (1.0 - prior_te))
  odds <- (p_tr / (1.0 - p_tr)) * (as.numeric(n_w_tr) / as.numeric(n_w_te))
  weights <- pmin(pmax(odds, 0.2), 5.0)
  weights <- weights / mean(weights)

  drifting <- names(feat_aucs)[feat_aucs >= drift_auc_threshold]

  list(
    weights = weights,
    adversarial_auc = adv_auc,
    feature_auc = sort(feat_aucs, decreasing = TRUE),
    drifting_features = drifting
  )
}

#' Smart Structure-Preserving Subsampling for Phase-1 Feature Discovery
#'
#' Downsamples large training tables specifically for Phase-1 unsupervised feature
#' discovery while enforcing four competition-critical invariants:
#' \enumerate{
#'   \item \strong{Temporal contiguity} (\code{cv_strategy = "time"}): retains the most
#'     recent trailing \code{max_rows} observations ordered by \code{time_col}.
#'   \item \strong{Group integrity} (\code{cv_strategy = "group"} or \code{"stratified_group"}):
#'     samples whole groups without splitting cohorts across kept vs. dropped rows.
#'   \item \strong{Rare-event preservation} (\code{classification} / \code{multiclass}):
#'     protects minority classes up to \code{min_minority_count} rows before downsampling
#'     majority strata so split gains on rare events do not vanish.
#'   \item \strong{Covariate-shift propensity weighting}: when \code{test_data} exhibits
#'     measurable covariate shift (\code{adversarial_auc >= 0.60}) or \code{adv_weights}
#'     are supplied, biases within-stratum sampling toward test-like rows.
#' }
#'
#' @param data Training \code{data.frame} or \code{data.table}.
#' @param target_col Name of the target column in \code{data}.
#' @param max_rows Maximum rows to retain (\code{NULL}, \code{<= 0}, or \code{Inf} disables subsampling).
#' @param task Modeling task: \code{"auto"}, \code{"classification"}, \code{"multiclass"}, or \code{"regression"}.
#' @param cv_strategy Validation split structure: \code{"random"}, \code{"stratified_group"},
#'   \code{"group"}, or \code{"time"}.
#' @param group_col Optional group column name for grouped data.
#' @param time_col Optional timestamp/order column name when \code{cv_strategy = "time"}.
#' @param test_data Optional unlabeled test table used to compute propensity weights when \code{adv_weights} is \code{NULL}.
#' @param adv_weights Optional numeric vector of positive row weights of length \code{nrow(data)}.
#' @param min_minority_count Minimum count floor for rare classes during classification subsampling (default \code{3000L}).
#' @param seed Optional integer RNG seed (restores caller's \code{.Random.seed} on exit).
#' @return A \code{data.table} subset with attributes \code{"subsampled"} (\code{TRUE}/\code{FALSE})
#'   and \code{"selected_indices"} (integer row indices into \code{data}).
#' @export
subsample_for_discovery <- function(data, target_col, max_rows = 200000L,
                                    task = c("auto", "classification", "multiclass", "regression"),
                                    cv_strategy = c("random", "stratified_group", "group", "time"),
                                    group_col = NULL, time_col = NULL,
                                    test_data = NULL, adv_weights = NULL,
                                    min_minority_count = 3000L,
                                    seed = NULL) {
  if (!is.data.frame(data)) stop("'data' must be a data.frame or data.table.")
  if (!is.character(target_col) || length(target_col) != 1L || !target_col %in% names(data)) {
    stop(sprintf("Target column '%s' not found in 'data'.", as.character(target_col)[1L]))
  }

  n <- nrow(data)
  if (is.null(max_rows) || length(max_rows) != 1L || is.na(max_rows) ||
      !is.finite(max_rows) || max_rows <= 0 || n <= as.integer(max_rows)) {
    out <- shallow_copy_dt(data.table::as.data.table(data))
    data.table::setattr(out, "subsampled", FALSE)
    data.table::setattr(out, "selected_indices", seq_len(n))
    return(out)
  }

  max_rows <- as.integer(max_rows)
  cv_strategy <- match.arg(cv_strategy, c("random", "stratified_group", "group", "time"))
  y <- data[[target_col]]
  task <- .infer_task_type(y, task)

  sel_idx <- with_seed(seed, function() {
    # Rule 1: Temporal contiguity -> keep trailing chronological window
    if (cv_strategy == "time") {
      if (is.null(time_col) || length(time_col) != 1L || !time_col %in% names(data)) {
        stop("'cv_strategy = \"time\"' requires 'time_col' to name an existing column in 'data'.")
      }
      t_vec <- data[[time_col]]
      if (inherits(t_vec, "POSIXlt")) t_vec <- as.POSIXct(t_vec)
      ord <- order(t_vec, method = "radix")
      return(utils::tail(ord, max_rows))
    }

    # Rule 2: Group integrity -> sample whole cohorts without splitting groups
    has_group <- (!is.null(group_col) && length(group_col) == 1L && group_col %in% names(data))
    if (cv_strategy %in% c("group", "stratified_group") && !has_group) {
      stop(sprintf("'cv_strategy = \"%s\"' requires 'group_col' to name an existing column in 'data'.", cv_strategy))
    }

    eff_w <- adv_weights
    if (is.null(eff_w) && !is.null(test_data) && is.data.frame(test_data)) {
      adv <- compute_adversarial_weights(data, test_data, target_col = target_col)
      if (is.finite(adv$adversarial_auc) && adv$adversarial_auc >= 0.60) {
        eff_w <- adv$weights
      }
    }
    use_w <- !is.null(eff_w) && is.numeric(eff_w) && length(eff_w) == n &&
      all(is.finite(eff_w)) && any(eff_w > 0) && stats::sd(eff_w) > 1e-9

    if (cv_strategy %in% c("group", "stratified_group") || has_group) {
      g_raw <- data[[group_col]]
      ux_g <- unique(g_raw)
      g_id <- match(g_raw, ux_g)
      n_grp <- length(ux_g)
      grp_sz <- tabulate(g_id, nbins = n_grp)
      grp_w <- if (use_w) {
        as.numeric(rowsum(pmax(1e-9, eff_w), g_id, reorder = FALSE)) / pmax(1L, grp_sz)
      } else {
        rep(1.0, n_grp)
      }

      chosen_grp <- logical(n_grp)
      kept_rows <- 0L

      order_cands <- function(cands) {
        if (length(cands) <= 1L) return(cands)
        if (use_w) {
          cands[sample.int(length(cands), size = length(cands), replace = FALSE, prob = pmax(1e-9, grp_w[cands]))]
        } else {
          cands[sample.int(length(cands), size = length(cands), replace = FALSE)]
        }
      }

      # Precompute integer class mapping & group x class count matrix in a single C tabulate pass
      u_cls <- NULL
      cls_idx <- NULL
      grp_cls_cnt <- NULL
      if (task %in% c("classification", "multiclass")) {
        if (is.factor(y) && !anyNA(y)) {
          u_cls <- levels(y)
          cls_idx <- as.integer(y)
        } else {
          y_chr <- as.character(y)
          if (anyNA(y_chr)) y_chr[is.na(y_chr)] <- ".NA_STRATUM"
          u_cls <- unique(y_chr)
          cls_idx <- match(y_chr, u_cls)
        }
        n_cls <- length(u_cls)
        grp_cls_cnt <- matrix(
          tabulate((cls_idx - 1L) * n_grp + g_id, nbins = n_grp * n_cls),
          nrow = n_grp, ncol = n_cls
        )
      }

      # Preserve rare minority classes up to min_minority_count using whole groups
      if (task %in% c("classification", "multiclass") &&
          is.numeric(min_minority_count) && length(min_minority_count) == 1L &&
          !is.na(min_minority_count) && min_minority_count > 0) {
        cls_cnt <- colSums(grp_cls_cnt)
        min_req <- pmin(cls_cnt, as.integer(min_minority_count))
        rare_cls_ids <- which((cls_cnt * (max_rows / n)) < min_req)
        if (length(rare_cls_ids) > 0L) {
          rare_cls_ids <- rare_cls_ids[order(cls_cnt[rare_cls_ids])]
          cur_cnt <- integer(length(u_cls))
          rare_cap <- as.integer(floor(0.5 * max_rows))
          for (rc in rare_cls_ids) {
            if (cur_cnt[rc] >= min_req[rc] || kept_rows >= rare_cap) next
            rc_cands <- which(!chosen_grp & grp_cls_cnt[, rc] > 0L)
            if (length(rc_cands) == 0L) next
            rc_ord <- if (use_w) {
              rc_cands[sample.int(length(rc_cands), size = length(rc_cands), replace = FALSE,
                                  prob = pmax(1e-9, grp_w[rc_cands] * grp_cls_cnt[rc_cands, rc]))]
            } else {
              order_cands(rc_cands)
            }
            for (g in rc_ord) {
              if (cur_cnt[rc] >= min_req[rc] || kept_rows >= rare_cap) break
              if (kept_rows == 0L || kept_rows + grp_sz[g] <= max_rows) {
                chosen_grp[g] <- TRUE
                kept_rows <- kept_rows + grp_sz[g]
                cur_cnt <- cur_cnt + grp_cls_cnt[g, ]
              }
            }
          }
        }
      }

      # Fill remaining budget across whole groups using vectorized dominant group stratum + adversarial weights
      rem_cands <- which(!chosen_grp)
      if (length(rem_cands) > 0L && kept_rows < max_rows) {
        if (task %in% c("classification", "multiclass")) {
          dom_col <- max.col(grp_cls_cnt[rem_cands, , drop = FALSE], ties.method = "first")
          grp_st <- u_cls[dom_col]
        } else {
          y_num <- suppressWarnings(as.numeric(y))
          fin <- is.finite(y_num)
          y_clean <- ifelse(fin, y_num, 0.0)
          g_sum <- as.numeric(rowsum(y_clean, g_id, reorder = FALSE))
          g_cnt <- tabulate(g_id[fin], nbins = n_grp)
          grp_means_all <- ifelse(g_cnt > 0L, g_sum / g_cnt, 0.0)
          grp_means <- grp_means_all[rem_cands]
          qs <- unique(stats::quantile(grp_means, probs = seq(0, 1, length.out = 6L), na.rm = TRUE, names = FALSE))
          grp_st <- if (length(qs) >= 2L) {
            as.character(cut(grp_means, breaks = qs, include.lowest = TRUE, labels = FALSE))
          } else {
            rep("1", length(rem_cands))
          }
        }
        st_levels <- unique(grp_st)
        st_grps <- lapply(st_levels, function(sl) rem_cands[grp_st == sl])
        st_rows <- vapply(st_grps, function(gs) sum(grp_sz[gs]), integer(1L))
        st_quotas <- .hamilton_quota(st_rows, max(0L, max_rows - kept_rows))

        for (si in seq_along(st_grps)) {
          q_s <- st_quotas[si]
          if (q_s <= 0L) next
          ord_g <- order_cands(st_grps[[si]])
          s_added <- 0L
          for (g in ord_g) {
            if (s_added >= q_s) break
            if (kept_rows == 0L || kept_rows + grp_sz[g] <= max_rows) {
              chosen_grp[g] <- TRUE
              kept_rows <- kept_rows + grp_sz[g]
              s_added <- s_added + grp_sz[g]
            }
          }
        }
        # Second pass for leftover small groups that fit inside remaining budget
        if (kept_rows < max_rows) {
          leftover <- order_cands(which(!chosen_grp))
          for (g in leftover) {
            if (kept_rows >= max_rows) break
            if (kept_rows == 0L || kept_rows + grp_sz[g] <= max_rows) {
              chosen_grp[g] <- TRUE
              kept_rows <- kept_rows + grp_sz[g]
            }
          }
        }
      }

      if (!any(chosen_grp)) {
        chosen_grp[sample.int(n_grp, 1L, prob = if (use_w) pmax(1e-9, grp_w) else NULL)] <- TRUE
      }
      return(which(chosen_grp[g_id]))
    }

    # Rule 3 & 4: Stratified / quantile sampling + rare-class floor + adversarial shift weights
    strata <- if (task %in% c("classification", "multiclass")) {
      .target_strata(y, n_bins = 10L)
    } else {
      .target_strata(y, n_bins = 10L)
    }

    levels_y <- levels(strata)
    lvl_indices <- split(seq_len(n), strata)
    lvl_sizes <- lengths(lvl_indices)
    quotas <- .hamilton_quota(lvl_sizes, max_rows)

    if (task %in% c("classification", "multiclass") &&
        is.numeric(min_minority_count) && length(min_minority_count) == 1L &&
        !is.na(min_minority_count) && min_minority_count > 0) {
      min_floor <- pmin(lvl_sizes, as.integer(min_minority_count))
      deficit <- pmax(0L, min_floor - quotas)
      surplus <- pmax(0L, quotas - min_floor)
      rare_cap <- as.integer(floor(0.5 * max_rows))
      transfer <- min(sum(deficit), sum(surplus), rare_cap)
      if (transfer > 0L) {
        r_idx <- which(deficit > 0L)
        q_r <- quotas[r_idx]
        cap_r <- min_floor[r_idx]
        add_q <- integer(length(quotas))
        if (transfer >= sum(deficit[r_idx])) {
          add_q[r_idx] <- deficit[r_idx]
        } else {
          lo <- as.numeric(min(q_r))
          hi <- as.numeric(max(cap_r))
          for (it in 1:40) {
            mid <- 0.5 * (lo + hi)
            if (sum(pmin(cap_r, pmax(q_r, mid)) - q_r) < transfer) lo <- mid else hi <- mid
          }
          exact_add <- pmin(cap_r, pmax(q_r, 0.5 * (lo + hi))) - q_r
          add_r <- pmin(cap_r - q_r, as.integer(floor(exact_add)))
          rem <- as.integer(transfer - sum(add_r))
          if (rem > 0L) {
            frac <- exact_add - add_r
            frac[add_r >= (cap_r - q_r)] <- -1.0
            ord_r <- order(-frac, q_r + add_r)
            for (oi in ord_r) {
              if (rem <= 0L) break
              if (add_r[oi] < (cap_r[oi] - q_r[oi])) {
                add_r[oi] <- add_r[oi] + 1L
                rem <- rem - 1L
              }
            }
          }
          add_q[r_idx] <- add_r
        }
        sub_q <- .hamilton_quota(surplus, sum(add_q))
        quotas <- quotas + add_q - sub_q
      }
    }

    chosen <- vector("list", length(levels_y))
    for (s_idx in seq_along(levels_y)) {
      q <- quotas[s_idx]
      if (q <= 0L) next
      idx_s <- lvl_indices[[s_idx]]
      if (q >= length(idx_s)) {
        chosen[[s_idx]] <- idx_s
      } else if (use_w) {
        chosen[[s_idx]] <- sample(idx_s, size = q, replace = FALSE, prob = pmax(1e-9, eff_w[idx_s]))
      } else {
        chosen[[s_idx]] <- sample(idx_s, size = q, replace = FALSE)
      }
    }
    sort(unlist(chosen, use.names = FALSE))
  })

  out <- data.table::as.data.table(data[sel_idx, , drop = FALSE])
  data.table::setattr(out, "subsampled", TRUE)
  data.table::setattr(out, "selected_indices", sel_idx)
  out
}


