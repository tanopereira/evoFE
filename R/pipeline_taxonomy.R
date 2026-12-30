.CLUSTERING_MANIFOLD_TRANSFORMERS <- c(
  "genie", "genie_centroid_dist", "lumbermark", "lumbermark_centroid_dist",
  "mst_score", "deadwood", "umap", "pacmap", "random_projection", "truncated_svd",
  "pca", "umap_genie", "umap_lumbermark", "pacmap_genie", "pacmap_lumbermark",
  "claris", "claris_score", "dae_embed", "mahalanobis_dist", "mca", "famd", "between_group_pca"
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
        "row_min", "row_max", "row_sd", "row_na_count", "row_zero_count", "row_skew", "is_na",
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
        "row_min", "row_max", "row_sd", "row_na_count", "row_zero_count", "row_skew", "is_na",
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
      "log", "signed_log", "sqrt", "rank_transform", "robust_scale",
      "smooth_clip", "yeo_johnson", "box_cox"
    ),
    unary_nonlinear = c(
      "reciprocal", "power", "displaced_log", "fourier_basis"
    ),
    binary_arith = c(
      "add", "subtract", "multiply", "divide", "normalized_difference", "log_ratio"
    ),
    row_agg = c(
      "row_min", "row_max", "row_sd", "row_na_count", "row_zero_count", "row_skew", "is_na",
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
      "knn_target_encode", "ridge_oof_encode", "lgb_oof_encode", "woe_encode"
    ),
    linear_proj = c(
      "pca", "truncated_svd", "random_projection", "mca", "famd",
      "between_group_pca", "supervised_bgpca", "supervised_mca", "supervised_famd"
    ),
    manifold_clust = c(
      "mst_score", "genie", "umap_genie", "umap_lumbermark",
      "pacmap_genie", "pacmap_lumbermark", "claris", "claris_score",
      "lumbermark", "deadwood", "genie_centroid_dist", "lumbermark_centroid_dist",
      "umap", "pacmap", "dae_embed", "mahalanobis_dist"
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

#' Compute objective data-degeneracy mask over allowed transformers
#'
#' Starts completely neutral (\code{1.0}) across all evaluators (pure trees, neural,
#' linear, hybrids such as \code{tabweave}/\code{glm_lgb}/\code{glt}, and custom
#' evaluators) without hardcoded model-family guesses. Only mathematically
#' degenerate all-zero missingness indicators (\code{is_na}, \code{row_na_count})
#' are gated when the dataset contains zero \code{NA} values.
#'
#' @keywords internal
#' @noRd
.compute_data_transformer_priors <- function(data, target_col = NULL, evaluator = "lightgbm",
                                             allowed_t = names(evo_transformers),
                                             data_profile = NULL) {
  allowed_t <- .resolve_allowed_transformers(allowed_t)
  if (length(allowed_t) == 0L) return(numeric(0))

  prof <- if (!is.null(data_profile)) data_profile else .profile_data_for_priors(data, target_col)
  w <- stats::setNames(rep(1.0, length(allowed_t)), allowed_t)

  # Objective mathematical degeneracy gate: with zero NAs, is_na/row_na_count are constant zeros
  if (!isTRUE(prof$has_na)) {
    na_ops <- intersect(c("is_na", "row_na_count"), allowed_t)
    if (length(na_ops) > 0L) w[na_ops] <- 0.01
  }
  w
}

#' Deterministic micro-probe seeding of family Beta posteriors for a specific evaluator & dataset
#'
#' Evaluates 1 compact representative feature bundle per fast transformer family on a
#' tiny deterministic stratified 80/20 subsample (zero RNG draws, time-bounded, runs
#' once per unique evaluator before Generation 1) and returns weak conjugate Beta
#' pseudo-counts \code{(alpha_add, beta_add)} so every evaluator's initial family
#' preferences come from empirical CV evidence rather than hardcoded guesses.
#' Slow manifold families (\code{manifold_clust}) are not probed and remain neutral.
#'
#' @keywords internal
#' @noRd
.probe_evaluator_family_priors <- function(data, target_col, task, metric, evaluator,
                                           allowed_t, threads = 1L, max_probe_sec = 6.0,
                                           verbose = FALSE) {
  show_msg <- isTRUE(verbose) || (is.numeric(verbose) && length(verbose) == 1L && is.finite(verbose) && verbose >= 1L)
  if (is.null(data) || is.null(target_col) || !(target_col %in% names(data))) return(NULL)
  n_all <- nrow(data)
  if (is.null(n_all) || n_all < 250L) return(NULL)

  resolved_t <- .resolve_allowed_transformers(allowed_t)
  resolved_t <- filter_transformers_for_task(resolved_t, task)
  if (length(resolved_t) < 3L) return(NULL)

  probe_ev <- tryCatch(unwrap_evaluator(evaluator), error = function(e) as.character(evaluator)[1L])
  if (!has_evaluator(probe_ev)) return(NULL)

  # Deterministic stratified subsample (0 RNG draws)
  is_heavy <- probe_ev %in% c("tabweave", "glt")
  n_cap <- if (is_heavy) min(n_all, 600L) else min(n_all, 1500L)
  y_all <- data[[target_col]]
  sub_idx <- if (n_all <= n_cap) {
    seq_len(n_all)
  } else if (task %in% c("classification", "multiclass")) {
    u_cls <- unique(y_all[!is.na(y_all)])
    idx_parts <- lapply(u_cls, function(cl) {
      w_c <- which(y_all == cl)
      k_c <- max(10L, as.integer(round(length(w_c) * (n_cap / n_all))))
      k_c <- min(length(w_c), k_c)
      w_c[as.integer(round(seq.int(1L, length(w_c), length.out = k_c)))]
    })
    sort(unique(unlist(idx_parts, use.names = FALSE)))
  } else {
    as.integer(round(seq.int(1L, n_all, length.out = n_cap)))
  }
  if (length(sub_idx) < 50L) return(NULL)

  probe_dt <- data.table::as.data.table(data[sub_idx, , drop = FALSE])
  n_p <- nrow(probe_dt)
  # Deterministic 80/20 split (every 5th row within class / order is validation)
  val_flag <- rep(FALSE, n_p)
  if (task %in% c("classification", "multiclass")) {
    y_p <- probe_dt[[target_col]]
    for (cl in unique(y_p[!is.na(y_p)])) {
      wc <- which(y_p == cl)
      if (length(wc) >= 5L) val_flag[wc[seq.int(5L, length(wc), by = 5L)]] <- TRUE
    }
  } else {
    val_flag[seq.int(5L, n_p, by = 5L)] <- TRUE
  }
  tr_idx <- which(!val_flag)
  va_idx <- which(val_flag)
  if (length(tr_idx) < 25L || length(va_idx) < 10L) return(NULL)
  if (task %in% c("classification", "multiclass")) {
    if (length(unique(probe_dt[[target_col]][tr_idx])) < 2L ||
        length(unique(probe_dt[[target_col]][va_idx])) < 2L) {
      return(NULL)
    }
  }

  sp_ids <- ifelse(val_flag, "val", "train")
  tr_dt <- shallow_copy_dt(probe_dt[tr_idx, ])
  va_dt <- shallow_copy_dt(probe_dt[va_idx, ])
  data.table::setattr(tr_dt, ".row_id", tr_idx)
  data.table::setattr(va_dt, ".row_id", va_idx)
  shared_sp <- list(train = tr_dt, val = va_dt)
  probe_cache <- new.env(hash = TRUE, parent = emptyenv())

  feat_cols <- setdiff(names(probe_dt), target_col)
  dt_cols <- feat_cols[vapply(feat_cols, function(cn) .is_datetime_col(probe_dt[[cn]]), logical(1L))]
  num_cols <- setdiff(feat_cols[vapply(feat_cols, function(cn) is.numeric(probe_dt[[cn]]), logical(1L))], dt_cols)
  cat_cols <- setdiff(feat_cols, c(num_cols, dt_cols))

  # Deterministic column ranking by non-zero SD (zero RNG draws, zero target peeking)
  num_sds <- vapply(num_cols, function(cn) {
    v <- probe_dt[[cn]]
    fin <- v[is.finite(v)]
    if (length(fin) >= 5L) stats::sd(fin) else 0.0
  }, numeric(1L))
  top_num <- num_cols[order(-num_sds, seq_along(num_cols))]
  top_num <- top_num[num_sds[order(-num_sds, seq_along(num_cols))] > 1e-8]

  cat_cards <- vapply(cat_cols, function(cn) length(unique(probe_dt[[cn]][!is.na(probe_dt[[cn]])])), integer(1L))
  top_cat <- cat_cols[cat_cards >= 2L & cat_cards <= 100L]

  # Fast capped evaluator arguments for known backends
  probe_extra <- list()
  if (probe_ev %in% c("lightgbm", "lightgbm_rf", "xgboost", "glm_lgb")) {
    probe_extra$nrounds <- 30L
  } else if (identical(probe_ev, "catboost")) {
    probe_extra$iterations <- 30L
  } else if (probe_ev %in% c("realmlp", "tabm")) {
    probe_extra$epochs <- 8L
    probe_extra$hidden_dim <- 64L
  } else if (identical(probe_ev, "tabweave")) {
    probe_extra$tabweave_preset <- "fast"
  }

  eval_probe_genes <- function(genes_list) {
    ind <- create_individual(
      genes = genes_list,
      numeric_cols = num_cols,
      categorical_cols = cat_cols,
      datetime_cols = dt_cols,
      all_numeric_cols = num_cols,
      all_categorical_cols = cat_cols,
      all_datetime_cols = dt_cols
    )
    args_call <- c(
      list(
        ind = ind,
        data = probe_dt,
        target_col = target_col,
        task = task,
        cv_folds = 1L,
        evaluation_strategy = "split",
        split_ids = sp_ids,
        shared_splits = shared_sp,
        evaluator = probe_ev,
        shared_full = probe_dt,
        state_cache = probe_cache,
        threads = max(1L, as.integer(threads)),
        metric = metric,
        verbose = FALSE,
        allow_prune = TRUE,
        complexity_penalty = 0,
        sd_penalty = 0,
        compute_importances = FALSE,
        n_samples = n_p
      ),
      probe_extra
    )
    ev_ind <- tryCatch(do.call(evaluate_fitness, args_call), error = function(e) NULL)
    if (is.null(ev_ind)) return(NA_real_)
    sc <- if (!is.null(ev_ind$raw_fitness) && is.finite(ev_ind$raw_fitness)) ev_ind$raw_fitness else ev_ind$fitness
    if (is.null(sc) || !is.finite(sc)) NA_real_ else as.numeric(sc)
  }

  t0 <- proc.time()[["elapsed"]]
  base_sc <- eval_probe_genes(list())
  t_base <- proc.time()[["elapsed"]] - t0
  if (!is.finite(base_sc) || t_base > 2.5) {
    if (show_msg && t_base > 2.5) {
      message(sprintf(
        "  [Prior Micro-Probe] '%s': baseline took %.2fs (>2.5s); keeping neutral Beta(1,1) family priors.",
        probe_ev, t_base
      ))
    }
    return(NULL)
  }

  make_det_gene <- function(t_nm, cols, params_list = list()) {
    if (!(t_nm %in% resolved_t) || is.null(evo_transformers[[t_nm]])) return(NULL)
    g <- list(transformer_name = t_nm, input_cols = cols, params = params_list, state = NULL)
    g$output_col <- evo_transformers[[t_nm]]$name_generator(g)
    g
  }

  # Deterministic representative probe bundles per fast family (skip slow manifold_clust)
  bundles <- list()
  if (length(top_num) >= 1L) {
    u_mono <- Filter(Negate(is.null), list(
      make_det_gene("yeo_johnson", top_num[1L]),
      if (length(top_num) >= 2L) make_det_gene("rank_transform", top_num[2L]) else make_det_gene("signed_log", top_num[1L])
    ))
    if (length(u_mono) > 0L) bundles$unary_monotonic <- u_mono

    u_nl <- Filter(Negate(is.null), list(
      make_det_gene("power", top_num[1L], list(p = 2)),
      make_det_gene("fourier_basis", top_num[1L], list(comp_idx = 1L, scale = 1.0, phase = 0))
    ))
    if (length(u_nl) > 0L) bundles$unary_nonlinear <- u_nl

    df_b <- Filter(Negate(is.null), list(
      make_det_gene("numeric_freq", top_num[1L]),
      make_det_gene("quantile_binning", top_num[1L], list(Q = 5L))
    ))
    if (length(df_b) > 0L) bundles$digit_freq <- df_b
  }
  if (length(top_num) >= 2L) {
    ba_b <- Filter(Negate(is.null), list(
      make_det_gene("multiply", top_num[1:2]),
      make_det_gene("divide", top_num[1:2])
    ))
    if (length(ba_b) > 0L) bundles$binary_arith <- ba_b

    ra_cols <- top_num[seq_len(min(4L, length(top_num)))]
    ra_b <- Filter(Negate(is.null), list(
      make_det_gene("row_sd", ra_cols),
      make_det_gene("row_min", ra_cols)
    ))
    if (length(ra_b) > 0L) bundles$row_agg <- ra_b

    lp_cols <- top_num[seq_len(min(5L, length(top_num)))]
    lp_b <- Filter(Negate(is.null), list(
      make_det_gene("pca", lp_cols, list(comp_idx = 1L)),
      make_det_gene("pca", lp_cols, list(comp_idx = 2L))
    ))
    if (length(lp_b) > 0L) bundles$linear_proj <- lp_b
  }
  if (length(top_cat) >= 1L && length(top_num) >= 1L) {
    gb_b <- Filter(Negate(is.null), list(
      make_det_gene("groupby_mean", c(top_cat[1L], top_num[1L])),
      make_det_gene("groupby_diff", c(top_cat[1L], top_num[1L]))
    ))
    if (length(gb_b) > 0L) bundles$groupby <- gb_b
  }
  if (length(top_cat) >= 1L && !identical(task, "multiclass")) {
    te_b <- Filter(Negate(is.null), list(
      make_det_gene("target_encode", top_cat[1L], list(smoothing = 10))
    ))
    if (length(te_b) > 0L) bundles$target_enc <- te_b
  }

  if (length(bundles) == 0L) return(NULL)

  deltas <- stats::setNames(rep(NA_real_, length(bundles)), names(bundles))
  for (fnm in names(bundles)) {
    if ((proc.time()[["elapsed"]] - t0) > max_probe_sec) break
    sc_f <- eval_probe_genes(bundles[[fnm]])
    if (is.finite(sc_f)) {
      deltas[[fnm]] <- sc_f - base_sc
    }
  }

  fin_d <- deltas[is.finite(deltas)]
  if (length(fin_d) == 0L) return(NULL)

  t_tot <- proc.time()[["elapsed"]] - t0
  if (show_msg) {
    ord_d <- sort(fin_d, decreasing = TRUE)
    d_str <- paste(sprintf("%s(%+.4f)", names(ord_d), ord_d), collapse = ", ")
    trunc_tag <- if (length(fin_d) < length(bundles)) {
      sprintf(", %d/%d families within %.1fs cap", length(fin_d), length(bundles), max_probe_sec)
    } else {
      ""
    }
    message(sprintf(
      "  [Prior Micro-Probe] '%s' (%d rows, base %.4f, %.2fs%s): %s",
      probe_ev, n_p, base_sc, t_tot, trunc_tag, d_str
    ))
  }

  # Convert measured empirical deltas into weak conjugate Beta pseudo-observations (total weight 1.5/family)
  s_scale <- max(1e-4, if (length(fin_d) >= 2L) stats::sd(fin_d) else 0.0, max(abs(fin_d)) * 0.5)
  if (!is.finite(s_scale) || s_scale <= 0) s_scale <- 1e-3
  w_probe <- 1.5
  p_fam <- pmin(0.85, pmax(0.25, 0.50 + 0.35 * tanh(fin_d / s_scale)))

  list(
    alpha_add = stats::setNames(w_probe * p_fam, names(fin_d)),
    beta_add = stats::setNames(w_probe * (1.0 - p_fam), names(fin_d)),
    deltas = fin_d,
    base_score = base_sc,
    n_probe_rows = n_p,
    elapsed_sec = t_tot
  )
}

#' Format top transformer families by conjugate Beta posterior mean for concise logging
#' @keywords internal
#' @noRd
.format_bandit_top_families <- function(bandit, top_n = 3L) {
  if (is.null(bandit) || length(bandit$fam_alpha) == 0L) return("")
  fa <- bandit$fam_alpha
  fb <- bandit$fam_beta[names(fa)]
  mu <- fa / pmax(1e-12, fa + fb)
  mu <- mu[is.finite(mu)]
  if (length(mu) == 0L) return("")
  ord <- order(mu, decreasing = TRUE)
  take <- ord[seq_len(min(as.integer(top_n), length(ord)))]
  paste(sprintf("%s(%.2f)", names(mu)[take], mu[take]), collapse = ", ")
}

#' Format top C++ residual-guided gene proposals for concise logging
#' @keywords internal
#' @noRd
.format_residual_proposals <- function(proposals, top_n = 3L) {
  if (is.null(proposals) || length(proposals) == 0L) return("")
  take <- seq_len(min(as.integer(top_n), length(proposals)))
  parts <- vapply(take, function(i) {
    p <- proposals[[i]]
    sprintf("%s(%s): %.4f", p$op, paste(p$input_cols, collapse = ","), as.numeric(p$score))
  }, character(1L))
  paste(parts, collapse = ", ")
}

#' Compute hierarchical Beta-bandit posterior mean & SD for requested operators
#' @keywords internal
#' @noRd
.bandit_posterior_stats <- function(bandit, ops) {
  fams <- unname(bandit$fam_map[ops])
  missing_f <- is.na(fams)
  if (any(missing_f)) fams[missing_f] <- "custom"

  fa <- unname(bandit$fam_alpha[fams]); fa[is.na(fa) | !is.finite(fa) | fa <= 0] <- 1.0
  fb <- unname(bandit$fam_beta[fams]);  fb[is.na(fb) | !is.finite(fb) | fb <= 0] <- 1.0
  mu_fam <- fa / (fa + fb)

  oa <- unname(bandit$op_alpha[ops]); oa[is.na(oa) | !is.finite(oa) | oa < 0] <- 0.0
  ob <- unname(bandit$op_beta[ops]);  ob[is.na(ob) | !is.finite(ob) | ob < 0] <- 0.0

  # Hierarchical empirical-Bayes shrinkage toward family Beta posterior (kappa = 2.0)
  kappa <- 2.0
  a_post <- oa + kappa * mu_fam
  b_post <- ob + kappa * (1.0 - mu_fam)
  n_post <- a_post + b_post
  mu_op <- a_post / n_post
  sd_op <- sqrt(pmax(0.0, mu_op * (1.0 - mu_op)) / (n_post + 1.0))

  mask <- unname(bandit$degen_mask[ops])
  mask[is.na(mask) | !is.finite(mask) | mask <= 0] <- 1.0

  list(mu = mu_op, sd = sd_op, mask = mask)
}

#' Initialize per-island pure-fitness hierarchical conjugate Beta transformer bandit
#'
#' @keywords internal
#' @noRd
.init_transformer_bandit <- function(data, target_col = NULL, evaluator = "lightgbm",
                                     allowed_t = "all", data_profile = NULL,
                                     probe_seed = NULL) {
  resolved_t <- .resolve_allowed_transformers(allowed_t)
  fam_map <- .transformer_family_map(resolved_t)
  u_fams <- unique(unname(fam_map))
  degen_mask <- .compute_data_transformer_priors(
    data = data,
    target_col = target_col,
    evaluator = evaluator,
    allowed_t = resolved_t,
    data_profile = data_profile
  )

  # Uninformative neutral Beta(1, 1) prior per family; optionally seeded with weak empirical micro-probe counts
  fam_alpha <- stats::setNames(rep(1.0, length(u_fams)), u_fams)
  fam_beta  <- stats::setNames(rep(1.0, length(u_fams)), u_fams)
  probe_deltas <- numeric(0)
  if (!is.null(probe_seed) && is.list(probe_seed) && length(probe_seed$alpha_add) > 0L) {
    hit_f <- intersect(names(probe_seed$alpha_add), u_fams)
    if (length(hit_f) > 0L) {
      fam_alpha[hit_f] <- fam_alpha[hit_f] + as.numeric(probe_seed$alpha_add[hit_f])
      fam_beta[hit_f]  <- fam_beta[hit_f] + as.numeric(probe_seed$beta_add[hit_f])
    }
    if (!is.null(probe_seed$deltas)) probe_deltas <- probe_seed$deltas
  }

  list(
    allowed_t = resolved_t,
    fam_map = fam_map,
    degen_mask = degen_mask,
    prior_w = degen_mask,
    fam_alpha = fam_alpha,
    fam_beta = fam_beta,
    op_alpha = stats::setNames(numeric(length(resolved_t)), resolved_t),
    op_beta = stats::setNames(numeric(length(resolved_t)), resolved_t),
    probe_deltas = probe_deltas,
    total_pulls = 0.0,
    gamma = 0.85
  )
}

#' Sample a transformer from allowed_t using hierarchical conjugate Beta Bayes-UCB
#'
#' Consumes exactly one RNG draw (matching \code{.sample_one}). No permanent hardcoded
#' prior multipliers distort non-degenerate operators; empirical CV rewards dominate
#' smoothly as generations progress.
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

  st <- .bandit_posterior_stats(bandit, allowed_t)
  # Bayes-UCB exploration width scales smoothly with stagnation
  ucb_mult <- 0.60 + 1.40 * stag
  raw_w <- st$mask * (st$mu + ucb_mult * st$sd)
  raw_w[!is.finite(raw_w) | raw_w < 0] <- 0.0
  sum_w <- sum(raw_w)
  if (!is.finite(sum_w) || sum_w <= 0) {
    return(.sample_one(allowed_t))
  }
  p_bandit <- raw_w / sum_w

  # Exploration floor respects mathematical degeneracy mask so constant zero-NA ops stay gated
  floor_w <- st$mask
  floor_sum <- sum(floor_w)
  p_floor <- if (is.finite(floor_sum) && floor_sum > 0) floor_w / floor_sum else rep(1.0 / k, k)
  floor_frac <- min(0.45, 0.12 + 0.28 * stag)
  probs <- (1.0 - floor_frac) * p_bandit + floor_frac * p_floor
  sample(allowed_t, 1L, prob = probs)
}

#' Update conjugate Beta transformer bandit from evaluated offspring and strip transient metadata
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

  # Discount historical pseudo-counts toward uninformative Beta(1, 1) so initial probe priors wash out
  g <- if (!is.null(bandit$gamma) && is.finite(bandit$gamma)) bandit$gamma else 0.85
  bandit$fam_alpha <- 1.0 + g * (bandit$fam_alpha - 1.0)
  bandit$fam_beta  <- 1.0 + g * (bandit$fam_beta - 1.0)
  bandit$op_alpha  <- g * bandit$op_alpha
  bandit$op_beta   <- g * bandit$op_beta
  bandit$total_pulls <- g * bandit$total_pulls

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
      min(1.0, 0.55 + 0.45 * (delta / fit_sd))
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
      if (has_imp) 0.35 else 0.0
    }

    fam <- unname(bandit$fam_map[op])
    if (length(fam) == 0L || is.na(fam)) fam <- "custom"

    if (op %in% names(bandit$op_alpha)) {
      bandit$op_alpha[[op]] <- bandit$op_alpha[[op]] + rew
      bandit$op_beta[[op]]  <- bandit$op_beta[[op]] + (1.0 - rew)
    } else {
      bandit$op_alpha[[op]] <- rew
      bandit$op_beta[[op]]  <- 1.0 - rew
    }
    if (fam %in% names(bandit$fam_alpha)) {
      bandit$fam_alpha[[fam]] <- bandit$fam_alpha[[fam]] + rew
      bandit$fam_beta[[fam]]  <- bandit$fam_beta[[fam]] + (1.0 - rew)
    } else {
      bandit$fam_alpha[[fam]] <- 1.0 + rew
      bandit$fam_beta[[fam]]  <- 1.0 + (1.0 - rew)
    }
    bandit$total_pulls <- bandit$total_pulls + 1.0
  }

  list(bandit = bandit, pop = pop)
}

#' Build deterministic C++ residual-guided gene proposals from current best individual OOF errors
#'
#' Computes out-of-fold / validation residuals for \code{best_ind} aligned to \code{ref_dt}
#' (zero RNG consumption) and invokes \code{rcpp_score_residual_proposals()} to rank unary
#' numeric transforms, pairwise numeric interactions, residual-explaining categoricals, and
#' mixed (cat x num) groupby transforms by marginal excess residual R^2.
#'
#' @keywords internal
#' @noRd
.build_residual_proposals <- function(best_ind, ref_dt, target_col = NULL, task = "regression",
                                      importances = numeric(0), threads = 1L,
                                      max_rows = 8192L, max_num = 24L, max_cat = 12L,
                                      top_k = 24L, min_score = 1e-4) {
  if (is.null(best_ind) || is.null(ref_dt) || !is.data.frame(ref_dt)) return(NULL)
  preds <- best_ind$val_preds
  y_val <- best_ind$y_val
  if (is.null(preds) || is.null(y_val)) return(NULL)

  n_ref <- nrow(ref_dt)
  if (is.null(n_ref) || n_ref < 30L) return(NULL)

  resid <- NULL
  if (identical(task, "multiclass")) {
    if (!is.matrix(preds) || nrow(preds) != n_ref || ncol(preds) < 2L || length(y_val) != n_ref) {
      return(NULL)
    }
    y_int <- as.integer(y_val)
    k_cls <- ncol(preds)
    best_e <- -1.0
    for (k in seq_len(k_cls)) {
      pk <- as.numeric(preds[, k])
      rk <- as.numeric(y_int == (k - 1L)) - pk
      fin_k <- is.finite(rk)
      if (sum(fin_k) >= 30L) {
        ek <- sum(rk[fin_k]^2)
        if (is.finite(ek) && ek > best_e) {
          best_e <- ek
          resid <- rk
        }
      }
    }
  } else if (identical(task, "classification")) {
    if (length(preds) != n_ref || length(y_val) != n_ref) return(NULL)
    y_num <- if (is.factor(y_val) || is.character(y_val)) {
      as.numeric(as.integer(factor(y_val)) - 1L)
    } else {
      as.numeric(y_val)
    }
    fin_y <- y_num[is.finite(y_num)]
    if (length(fin_y) < 30L) return(NULL)
    rng_y <- range(fin_y)
    if (rng_y[2L] > rng_y[1L] && (rng_y[1L] < 0.0 || rng_y[2L] > 1.0)) {
      y_num <- (y_num - rng_y[1L]) / (rng_y[2L] - rng_y[1L])
    }
    resid <- y_num - as.numeric(preds)
  } else {
    if (length(preds) != n_ref || length(y_val) != n_ref) return(NULL)
    resid <- as.numeric(y_val) - as.numeric(preds)
  }

  if (is.null(resid)) return(NULL)
  fin_idx <- which(is.finite(resid))
  if (length(fin_idx) < 30L) return(NULL)

  sub_idx <- if (length(fin_idx) > max_rows) {
    fin_idx[as.integer(round(seq.int(1L, length(fin_idx), length.out = max_rows)))]
  } else {
    fin_idx
  }
  resid_sub <- as.numeric(resid[sub_idx])
  if (stats::sd(resid_sub) <= 1e-12) return(NULL)

  ref_names <- setdiff(names(ref_dt), target_col)
  cand_num <- intersect(unique(c(best_ind$all_numeric_cols, best_ind$numeric_cols)), ref_names)
  cand_num <- cand_num[vapply(cand_num, function(cn) {
    v <- ref_dt[[cn]]
    is.numeric(v) && !.is_datetime_col(v)
  }, logical(1L))]

  cand_cat <- intersect(unique(c(best_ind$all_categorical_cols, best_ind$categorical_cols)), ref_names)
  cand_cat <- cand_cat[vapply(cand_cat, function(cn) {
    v <- ref_dt[[cn]]
    !is.numeric(v) && !.is_datetime_col(v)
  }, logical(1L))]

  if (length(cand_num) == 0L && length(cand_cat) == 0L) return(NULL)

  rank_by_imp <- function(cols, limit) {
    if (length(cols) <= limit) return(cols)
    if (length(importances) > 0L) {
      vals <- unname(importances[cols])
      vals[is.na(vals) | !is.finite(vals)] <- 0.0
      cols[order(-vals, seq_along(cols))][seq_len(limit)]
    } else {
      cols[seq_len(limit)]
    }
  }
  cand_num <- rank_by_imp(cand_num, max_num)
  cand_cat <- rank_by_imp(cand_cat, max_cat)

  num_list <- lapply(cand_num, function(cn) as.numeric(ref_dt[[cn]][sub_idx]))
  kept_cat <- character(0L)
  cat_list <- list()
  cat_cards <- integer(0L)
  for (cn in cand_cat) {
    fv <- factor(ref_dt[[cn]][sub_idx])
    nl <- nlevels(fv)
    if (nl >= 2L && nl <= 4096L) {
      kept_cat <- c(kept_cat, cn)
      cat_list[[length(cat_list) + 1L]] <- as.integer(fv)
      cat_cards <- c(cat_cards, as.integer(nl))
    }
  }

  if (length(num_list) == 0L && length(cat_list) == 0L) return(NULL)

  raw_res <- tryCatch(
    rcpp_score_residual_proposals(
      resid = resid_sub,
      num_cols = num_list,
      cat_cols = cat_list,
      cat_cardinalities = cat_cards,
      top_k = as.integer(top_k),
      min_score = as.numeric(min_score),
      threads = max(1L, as.integer(threads))
    ),
    error = function(e) NULL
  )
  if (is.null(raw_res) || length(raw_res$op) == 0L) return(NULL)

  n_p <- length(raw_res$op)
  props <- vector("list", n_p)
  n_keep <- 0L
  for (i in seq_len(n_p)) {
    op_i <- raw_res$op[i]
    c1 <- raw_res$col1[i]
    c2 <- raw_res$col2[i]
    is_cat1 <- isTRUE(raw_res$col1_is_cat[i])
    is_cat2 <- !is.null(raw_res$col2_is_cat) && isTRUE(raw_res$col2_is_cat[i])
    sc <- raw_res$score[i]
    if (!is.finite(sc) || sc <= 0.0) next

    cols_i <- if (is_cat1) {
      if (c1 < 1L || c1 > length(kept_cat)) next
      if (c2 > 0L) {
        if (is_cat2) {
          if (c2 > length(kept_cat)) next
          c(kept_cat[c1], kept_cat[c2])
        } else {
          if (c2 > length(cand_num)) next
          c(kept_cat[c1], cand_num[c2])
        }
      } else {
        kept_cat[c1]
      }
    } else {
      if (c1 < 1L || c1 > length(cand_num)) next
      if (identical(op_i, "square")) {
        c(cand_num[c1], cand_num[c1])
      } else if (c2 > 0L) {
        if (c2 > length(cand_num)) next
        c(cand_num[c1], cand_num[c2])
      } else {
        cand_num[c1]
      }
    }

    n_keep <- n_keep + 1L
    props[[n_keep]] <- list(
      op = op_i,
      input_cols = cols_i,
      col1_is_cat = is_cat1,
      col2_is_cat = is_cat2,
      score = sc
    )
  }
  if (n_keep == 0L) return(NULL)
  props[seq_len(n_keep)]
}

#' Sample a valid residual-guided gene specification compatible with current individual & allowed ops
#'
#' @keywords internal
#' @noRd
.sample_residual_proposal <- function(residual_proposals, allowed_t, task,
                                      avail_num, avail_cat, tainted_cols,
                                      existing_genes, transformer_bandit = NULL,
                                      temperature = 1.0) {
  if (is.null(residual_proposals) || length(residual_proposals) == 0L || length(allowed_t) == 0L) {
    return(NULL)
  }

  existing_sigs <- if (length(existing_genes) > 0L) {
    vapply(existing_genes, function(g) {
      paste0(g$transformer_name, "::", paste(g$input_cols, collapse = "|"))
    }, character(1L))
  } else {
    character(0L)
  }

  cat_pref <- if (identical(task, "multiclass")) {
    c("target_encode_multiclass", "frequency_encode")
  } else if (identical(task, "classification")) {
    c("target_encode", "woe_encode", "frequency_encode")
  } else {
    c("target_encode", "frequency_encode")
  }
  pick_best_allowed <- function(pref_ops) {
    al <- intersect(pref_ops, allowed_t)
    if (length(al) == 0L) return(NULL)
    if (!is.null(transformer_bandit) && length(al) > 1L) {
      st <- .bandit_posterior_stats(transformer_bandit, al)
      return(al[which.max(st$mask * st$mu)])
    }
    al[1L]
  }
  best_cat_op <- pick_best_allowed(cat_pref)
  best_cat_pair_op <- pick_best_allowed(if (identical(task, "multiclass")) {
    c("pair_freq_encode", "concat")
  } else {
    c("cat_interaction_target_encode", "pair_target_encode", "pair_freq_encode")
  })
  best_num_cat_op <- pick_best_allowed(if (identical(task, "multiclass")) {
    "pair_freq_encode"
  } else {
    c("pair_target_encode", "pair_freq_encode")
  })

  valid_cands <- list()
  for (p in residual_proposals) {
    op_raw <- p$op
    params_override <- NULL
    t_name <- if (identical(op_raw, "cat_encode")) {
      best_cat_op
    } else if (identical(op_raw, "cat_pair_encode")) {
      best_cat_pair_op
    } else if (identical(op_raw, "num_cat_pair_encode")) {
      best_num_cat_op
    } else if (identical(op_raw, "square")) {
      "multiply"
    } else if (identical(op_raw, "power2")) {
      params_override <- list(p = 2)
      "power"
    } else {
      op_raw
    }
    if (is.null(t_name) || !(t_name %in% allowed_t) || is.null(evo_transformers[[t_name]])) next

    cols <- p$input_cols
    if (length(cols) == 0L) next
    if (isTRUE(p$col1_is_cat)) {
      if (!(cols[1L] %in% avail_cat)) next
      if (length(cols) >= 2L) {
        if (isTRUE(p$col2_is_cat)) {
          if (!(cols[2L] %in% avail_cat)) next
        } else {
          if (!(cols[2L] %in% avail_num)) next
        }
      }
    } else {
      if (!all(cols %in% avail_num)) next
    }
    if (.requires_unsupervised_inputs(t_name) && length(tainted_cols) > 0L && any(cols %in% tainted_cols)) {
      next
    }

    sig <- paste0(t_name, "::", paste(cols, collapse = "|"))
    if (sig %in% existing_sigs) next

    valid_cands[[length(valid_cands) + 1L]] <- list(
      transformer_name = t_name,
      input_cols = cols,
      params_override = params_override,
      score = p$score
    )
  }

  n_v <- length(valid_cands)
  if (n_v == 0L) return(NULL)
  if (n_v == 1L) return(valid_cands[[1L]])

  sc <- vapply(valid_cands, function(x) as.numeric(x$score), numeric(1L))
  sc_max <- max(sc)
  eff_temp <- max(0.15, min(1.0, as.numeric(temperature))) * max(1e-6, sc_max)
  w <- exp((sc - sc_max) / eff_temp)
  w[!is.finite(w) | w < 0.0] <- 0.0
  if (sum(w) <= 0.0) w <- rep(1.0, n_v)
  valid_cands[[sample.int(n_v, 1L, prob = w)]]
}
