.CLUSTERING_MANIFOLD_TRANSFORMERS <- c(
  "genie", "genie_centroid_dist", "lumbermark", "lumbermark_centroid_dist",
  "mst_score", "deadwood", "umap", "pacmap", "random_projection", "truncated_svd",
  "pca", "umap_genie", "umap_lumbermark", "pacmap_genie", "pacmap_lumbermark",
  "claris", "claris_score", "mca", "famd", "between_group_pca"
)

#' Check whether a transformer requires untainted (unsupervised) inputs
#'
#' Global clustering, manifold, and projection transformers fit once on full
#' input features under \code{global_unsupervised = TRUE} and must never
#' consume target-encoded or downstream tainted columns.
#'
#' @param t_name Character scalar transformer name.
#' @return Logical scalar.
#' @keywords internal
#' @noRd
.requires_unsupervised_inputs <- function(t_name) {
  is.character(t_name) && length(t_name) == 1L &&
    t_name %in% c(.CLUSTERING_MANIFOLD_TRANSFORMERS, "similarity_encode", "minhash_encode", "gap_encode")
}

#' Resolve allowed transformers against registry
#'
#' @param at Vector of transformer names or preset keyword ("all", "basic", "clustering", "robust")
#' @param all_t Vector of all registered transformer names, defaults to names(evo_transformers)
#' @return Character vector of validated transformer names
#' @noRd
resolve_allowed_transformers <- function(at, all_t = names(evo_transformers)) {
  if (is.null(at)) at <- "all"
  if (length(at) == 1) {
    if (at == "all") {
      at <- all_t
    } else if (at == "basic") {
      at <- intersect(all_t, c(
        "add", "subtract", "multiply", "divide",
        "log", "signed_log", "sqrt", "reciprocal", "power", "displaced_log", "fourier_basis",
        "normalized_difference", "frequency_encode", "numeric_freq", "pair_freq_encode",
        "row_min", "row_max", "row_sd", "row_na_count", "is_na",
        "relative_rating", "geometric_mean", "harmonic_mean", "pythagorean_imbalance",
        "one_hot_encode", "target_encode", "pooled_target_encode", "target_sd_encode", "target_encode_multiclass",
        "numeric_target_encode", "pair_target_encode",
        "knn_target_encode", "ridge_oof_encode", "feature_hash",
        "rank_transform", "robust_scale", "smooth_clip", "yeo_johnson", "box_cox",
        "round_transform", "decimal_digit", "frac_part",
        "datetime_extract", "datetime_cyclic", "date_diff",
        "groupby_mean", "groupby_min", "groupby_max", "groupby_diff", "groupby_nunique", "groupby_count", "concat"
      ))
    } else if (at == "clustering") {
      at <- intersect(all_t, .CLUSTERING_MANIFOLD_TRANSFORMERS)
    } else if (at == "robust") {
      at <- intersect(all_t, c(
        "log", "signed_log", "sqrt", "reciprocal", "power", "displaced_log", "rank_transform",
        "robust_scale", "smooth_clip", "yeo_johnson", "box_cox", "fourier_basis",
        "add", "subtract", "multiply", "divide",
        "normalized_difference", "log_ratio",
        "row_min", "row_max", "row_sd", "row_na_count", "is_na",
        "relative_rating", "geometric_mean", "harmonic_mean", "pythagorean_imbalance",
        "target_encode", "pooled_target_encode", "target_sd_encode", "target_encode_multiclass", "woe_encode",
        "frequency_encode", "numeric_freq", "pair_freq_encode",
        "numeric_target_encode", "pair_target_encode",
        "knn_target_encode", "ridge_oof_encode", "round_transform", "decimal_digit", "frac_part",
        "feature_hash",
        "datetime_extract", "datetime_cyclic", "date_diff",
        "groupby_mean", "groupby_median", "groupby_sd",
        "groupby_zscore", "groupby_ratio", "groupby_quantile",
        "groupby_min", "groupby_max", "groupby_signed_log",
        "groupby_diff", "groupby_median_diff", "groupby_range_pos", "groupby_rank", "groupby_nunique", "groupby_count",
        "quantile_binning", "pca", "concat", "mca", "famd", "between_group_pca"
      ))
    }
  }
  at <- intersect(at, all_t)
  if (length(at) == 0) {
    warning("No valid transformers found in 'allowed_transformers'. Falling back to 'all'.")
    at <- all_t
  }
  at
}

.resolve_allowed_transformers <- resolve_allowed_transformers

#' Map registered transformer names to semantic families for adaptive selection
#'
#' @param all_t Character vector of transformer names.
#' @return Named character vector mapping each transformer name to a family string.
#' @keywords internal
#' @noRd
.transformer_family_map <- function(all_t = names(evo_transformers)) {
  fams <- list(
    unary_monotonic = c(
      "log", "signed_log", "sqrt", "reciprocal", "power", "displaced_log",
      "fourier_basis", "rank_transform", "robust_scale", "smooth_clip",
      "yeo_johnson", "box_cox"
    ),
    binary_arith = c(
      "add", "subtract", "multiply", "divide", "normalized_difference", "log_ratio"
    ),
    row_agg = c(
      "row_min", "row_max", "row_sd", "row_na_count", "is_na",
      "relative_rating", "geometric_mean", "harmonic_mean", "pythagorean_imbalance"
    ),
    digit_freq = c(
      "round_transform", "decimal_digit", "frac_part",
      "quantile_binning", "log_binning", "quantile_binning_cat", "log_binning_cat",
      "frequency_encode", "numeric_freq", "pair_freq_encode"
    ),
    groupby = c(
      "groupby_mean", "groupby_sd", "groupby_max", "groupby_min",
      "groupby_ratio", "groupby_zscore", "groupby_median", "groupby_quantile",
      "groupby_signed_log", "groupby_diff", "groupby_median_diff",
      "groupby_range_pos", "groupby_rank", "groupby_nunique", "groupby_count"
    ),
    target_enc = c(
      "target_encode", "pooled_target_encode", "target_encode_multiclass",
      "target_quantile_encode", "cat_interaction_target_encode",
      "numeric_target_encode", "pair_target_encode", "target_sd_encode",
      "knn_target_encode", "ridge_oof_encode", "woe_encode"
    ),
    linear_proj = c(
      "pca", "truncated_svd", "random_projection", "mca", "famd",
      "between_group_pca", "supervised_bgpca", "supervised_mca", "supervised_famd"
    ),
    manifold_clust = c(
      "mst_score", "genie", "umap_genie", "umap_lumbermark",
      "pacmap_genie", "pacmap_lumbermark", "claris", "claris_score",
      "lumbermark", "deadwood", "genie_centroid_dist", "lumbermark_centroid_dist",
      "umap", "pacmap"
    ),
    cat_text = c(
      "one_hot_encode", "concat", "feature_hash",
      "similarity_encode", "minhash_encode", "gap_encode"
    ),
    datetime = c(
      "datetime_extract", "date_diff", "datetime_cyclic"
    )
  )
  out <- stats::setNames(rep("custom", length(all_t)), all_t)
  for (fnm in names(fams)) {
    hits <- intersect(fams[[fnm]], all_t)
    if (length(hits) > 0L) out[hits] <- fnm
  }
  out
}

#' Deterministic O(P) data-DNA scan for transformer sampling priors (zero RNG draws)
#'
#' @param data Training data.frame or data.table.
#' @param target_col Target column name to exclude.
#' @return List with \code{has_na}, \code{frac_repeated_num},
#'   \code{frac_skewed_num}, and \code{has_high_card_cat}.
#' @keywords internal
#' @noRd
.profile_data_for_priors <- function(data, target_col = NULL) {
  if (is.null(data) || nrow(data) == 0L) {
    return(list(has_na = FALSE, frac_repeated_num = 0.0, frac_skewed_num = 0.0, has_high_card_cat = FALSE))
  }
  n <- nrow(data)
  sub_idx <- if (n > 10000L) unique(as.integer(round(seq.int(1L, n, length.out = 10000L)))) else seq_len(n)
  feat_cols <- setdiff(names(data), target_col)
  if (length(feat_cols) == 0L) {
    return(list(has_na = FALSE, frac_repeated_num = 0.0, frac_skewed_num = 0.0, has_high_card_cat = FALSE))
  }

  has_na <- FALSE
  n_num <- 0L
  n_rep <- 0L
  n_skew <- 0L
  has_high_card_cat <- FALSE

  for (col in feat_cols) {
    v <- data[[col]]
    if (length(sub_idx) < n) v <- v[sub_idx]
    if (!has_na && anyNA(v)) has_na <- TRUE

    if (inherits(v, c("POSIXt", "Date"))) {
      next
    } else if (is.numeric(v)) {
      n_num <- n_num + 1L
      fin <- v[is.finite(v)]
      nf <- length(fin)
      if (nf >= 10L) {
        nu <- length(unique(fin))
        if (nu <= 20L || (nu / nf) < 0.05) {
          n_rep <- n_rep + 1L
        }
        sd_v <- stats::sd(fin)
        if (is.finite(sd_v) && sd_v > 1e-8) {
          sk <- abs(mean(fin) - stats::median(fin)) / sd_v
          if (is.finite(sk) && sk > 0.35) {
            n_skew <- n_skew + 1L
          }
        }
      }
    } else {
      u_cat <- length(unique(v[!is.na(v)]))
      if (u_cat >= 12L) has_high_card_cat <- TRUE
    }
  }

  list(
    has_na = has_na,
    frac_repeated_num = if (n_num > 0L) n_rep / n_num else 0.0,
    frac_skewed_num = if (n_num > 0L) n_skew / n_num else 0.0,
    has_high_card_cat = has_high_card_cat
  )
}

#' Compute model-family and data-DNA prior weights over allowed transformers
#'
#' @keywords internal
#' @noRd
.compute_data_transformer_priors <- function(data, target_col = NULL, evaluator = "lightgbm",
                                             allowed_t = names(evo_transformers),
                                             data_profile = NULL) {
  allowed_t <- .resolve_allowed_transformers(allowed_t)
  if (length(allowed_t) == 0L) return(numeric(0))

  prof <- if (!is.null(data_profile)) data_profile else .profile_data_for_priors(data, target_col)
  fam_map <- .transformer_family_map(allowed_t)
  w <- stats::setNames(rep(1.0, length(allowed_t)), allowed_t)

  base_ev <- tryCatch(unwrap_evaluator(evaluator), error = function(e) as.character(evaluator)[1L])
  is_pure_tree <- base_ev %in% c("lightgbm", "lightgbm_rf", "xgboost", "catboost", "ranger")

  if (is_pure_tree) {
    w[fam_map == "unary_monotonic"] <- 0.25
    w[fam_map == "groupby"] <- 1.35
    w[fam_map == "binary_arith"] <- 1.30
    w[fam_map == "target_enc"] <- 1.30
    w[fam_map == "digit_freq"] <- 1.20
  } else {
    w[fam_map == "unary_monotonic"] <- 1.30
    w[fam_map == "binary_arith"] <- 1.25
    w[fam_map == "linear_proj"] <- 1.20
    w[fam_map == "target_enc"] <- 1.25
  }

  # Data-DNA adjustments (no wall-time penalties; pure predictive relevance)
  if (!isTRUE(prof$has_na)) {
    na_ops <- intersect(c("is_na", "row_na_count"), allowed_t)
    if (length(na_ops) > 0L) w[na_ops] <- 0.01
  }
  if (is.numeric(prof$frac_repeated_num) && prof$frac_repeated_num >= 0.25) {
    rep_ops <- intersect(c("numeric_freq", "numeric_target_encode", "decimal_digit", "frac_part", "round_transform"), allowed_t)
    if (length(rep_ops) > 0L) w[rep_ops] <- w[rep_ops] * 1.45
  }
  if (!is_pure_tree && is.numeric(prof$frac_skewed_num) && prof$frac_skewed_num >= 0.30) {
    skew_ops <- intersect(c("log", "signed_log", "yeo_johnson", "rank_transform", "smooth_clip"), allowed_t)
    if (length(skew_ops) > 0L) w[skew_ops] <- w[skew_ops] * 1.35
  }
  if (isTRUE(prof$has_high_card_cat)) {
    hc_mask <- fam_map %in% c("target_enc", "groupby") | (allowed_t == "frequency_encode")
    if (any(hc_mask)) w[hc_mask] <- w[hc_mask] * 1.30
  }

  m_w <- mean(w)
  if (is.finite(m_w) && m_w > 0) w <- w / m_w
  w
}

#' Initialize per-island pure-fitness adaptive transformer bandit
#'
#' @keywords internal
#' @noRd
.init_transformer_bandit <- function(data, target_col = NULL, evaluator = "lightgbm",
                                     allowed_t = "all", data_profile = NULL) {
  resolved_t <- .resolve_allowed_transformers(allowed_t)
  fam_map <- .transformer_family_map(resolved_t)
  u_fams <- unique(unname(fam_map))
  prior_w <- .compute_data_transformer_priors(
    data = data,
    target_col = target_col,
    evaluator = evaluator,
    allowed_t = resolved_t,
    data_profile = data_profile
  )
  list(
    allowed_t = resolved_t,
    fam_map = fam_map,
    prior_w = prior_w,
    fam_pulls = stats::setNames(numeric(length(u_fams)), u_fams),
    fam_rewards = stats::setNames(numeric(length(u_fams)), u_fams),
    op_pulls = stats::setNames(numeric(length(resolved_t)), resolved_t),
    op_rewards = stats::setNames(numeric(length(resolved_t)), resolved_t),
    total_pulls = 0.0,
    gamma = 0.85
  )
}

#' Sample a transformer from allowed_t using hierarchical empirical-Bayes bandit weights
#'
#' Consumes exactly one RNG draw (matching \code{.sample_one}).
#'
#' @keywords internal
#' @noRd
.sample_bandit_transformer <- function(allowed_t, bandit = NULL, stagnation_ratio = 0.0) {
  k <- length(allowed_t)
  if (k == 0L) stop("allowed_t must be non-empty.")
  if (k == 1L) return(allowed_t[1L])
  if (is.null(bandit)) return(.sample_one(allowed_t))

  stag <- if (is.numeric(stagnation_ratio) && length(stagnation_ratio) == 1L && is.finite(stagnation_ratio)) {
    min(1.0, max(0.0, stagnation_ratio))
  } else {
    0.0
  }

  fams <- unname(bandit$fam_map[allowed_t])
  missing_f <- is.na(fams)
  if (any(missing_f)) fams[missing_f] <- "custom"

  priors <- unname(bandit$prior_w[allowed_t])
  priors[is.na(priors) | !is.finite(priors) | priors <= 0] <- 1.0

  fp <- unname(bandit$fam_pulls[fams]); fp[is.na(fp)] <- 0.0
  fr <- unname(bandit$fam_rewards[fams]); fr[is.na(fr)] <- 0.0
  op_p <- unname(bandit$op_pulls[allowed_t]); op_p[is.na(op_p)] <- 0.0
  op_r <- unname(bandit$op_rewards[allowed_t]); op_r[is.na(op_r)] <- 0.0

  # Hierarchical empirical-Bayes mean: shrink op mean toward its family mean
  mu_fam <- (fr + 0.5) / (fp + 1.0)
  mu_op <- (op_r + 2.0 * mu_fam) / (op_p + 2.0)

  # Soft UCB exploration bonus (widens smoothly under stagnation)
  ucb_scale <- 0.35 + 0.65 * stag
  log_tot <- log(2.0 + max(0.0, bandit$total_pulls))
  bonus <- ucb_scale * sqrt(log_tot / (1.0 + op_p))

  raw_w <- priors * (mu_op + bonus)
  raw_w[!is.finite(raw_w) | raw_w < 0] <- 0.0
  sum_w <- sum(raw_w)
  if (!is.finite(sum_w) || sum_w <= 0) {
    return(.sample_one(allowed_t))
  }
  p_bandit <- raw_w / sum_w

  # Minimum uniform exploration floor (rises with stagnation so no op is permanently starved)
  floor_frac <- min(0.45, 0.12 + 0.28 * stag)
  probs <- (1.0 - floor_frac) * p_bandit + floor_frac * (1.0 / k)
  sample(allowed_t, 1L, prob = probs)
}

#' Update pure-fitness transformer bandit from evaluated offspring and strip transient metadata
#'
#' @keywords internal
#' @noRd
.update_transformer_bandit <- function(bandit, pop) {
  if (length(pop) == 0L) {
    return(list(bandit = bandit, pop = pop))
  }
  if (is.null(bandit)) {
    for (i in seq_along(pop)) {
      if (!is.null(attr(pop[[i]], "evo_mut_meta", exact = TRUE))) {
        attr(pop[[i]], "evo_mut_meta") <- NULL
      }
    }
    return(list(bandit = NULL, pop = pop))
  }

  has_any_meta <- any(vapply(pop, function(ind) !is.null(attr(ind, "evo_mut_meta", exact = TRUE)), logical(1L)))
  if (!has_any_meta) {
    return(list(bandit = bandit, pop = pop))
  }

  fits <- vapply(pop, function(ind) {
    if (!is.null(ind$fitness) && is.finite(ind$fitness)) as.numeric(ind$fitness) else NA_real_
  }, numeric(1L))
  fin_fits <- fits[is.finite(fits)]
  fit_sd <- if (length(fin_fits) >= 2L) stats::sd(fin_fits) else 1.0
  if (!is.finite(fit_sd) || fit_sd < 1e-6) fit_sd <- 1e-6
  med_fit <- if (length(fin_fits) >= 1L) stats::median(fin_fits) else -Inf

  # Discount historical stats once per generation so bandit adapts as recipe matures
  g <- if (!is.null(bandit$gamma) && is.finite(bandit$gamma)) bandit$gamma else 0.85
  bandit$fam_pulls <- bandit$fam_pulls * g
  bandit$fam_rewards <- bandit$fam_rewards * g
  bandit$op_pulls <- bandit$op_pulls * g
  bandit$op_rewards <- bandit$op_rewards * g
  bandit$total_pulls <- bandit$total_pulls * g

  for (i in seq_along(pop)) {
    meta <- attr(pop[[i]], "evo_mut_meta", exact = TRUE)
    if (is.null(meta)) next
    attr(pop[[i]], "evo_mut_meta") <- NULL

    op <- meta$op
    p_fit <- meta$parent_fitness
    c_fit <- pop[[i]]$fitness
    if (is.null(op) || !nzchar(op) || is.null(c_fit) || !is.finite(c_fit) || is.null(p_fit) || !is.finite(p_fit)) {
      next
    }

    delta <- as.numeric(c_fit) - as.numeric(p_fit)
    rew <- if (delta > 1e-7) {
      min(2.0, 0.5 + 0.5 * (delta / fit_sd))
    } else {
      imp <- pop[[i]]$importances
      added <- meta$added_cols
      has_imp <- FALSE
      if (!is.null(imp) && length(imp) > 0L && length(added) > 0L && c_fit >= med_fit) {
        imp_pos <- imp[is.finite(imp) & imp > 0]
        imp_tot <- sum(imp_pos)
        if (imp_tot > 0) {
          hit_cols <- intersect(added, names(imp_pos))
          if (length(hit_cols) > 0L && sum(imp_pos[hit_cols]) / imp_tot > 0.01) {
            has_imp <- TRUE
          }
        }
      }
      if (has_imp) 0.25 else 0.0
    }

    fam <- unname(bandit$fam_map[op])
    if (length(fam) == 0L || is.na(fam)) fam <- "custom"

    if (op %in% names(bandit$op_pulls)) {
      bandit$op_pulls[[op]] <- bandit$op_pulls[[op]] + 1.0
      bandit$op_rewards[[op]] <- bandit$op_rewards[[op]] + rew
    } else {
      bandit$op_pulls[[op]] <- 1.0
      bandit$op_rewards[[op]] <- rew
    }
    if (fam %in% names(bandit$fam_pulls)) {
      bandit$fam_pulls[[fam]] <- bandit$fam_pulls[[fam]] + 1.0
      bandit$fam_rewards[[fam]] <- bandit$fam_rewards[[fam]] + rew
    } else {
      bandit$fam_pulls[[fam]] <- 1.0
      bandit$fam_rewards[[fam]] <- rew
    }
    bandit$total_pulls <- bandit$total_pulls + 1.0
  }

  list(bandit = bandit, pop = pop)
}
