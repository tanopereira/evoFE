# Supervised (target-based) encoders: mean/WoE/quantile target encodings.
# Split out of transformers.R; loaded after it (alphabetical file order).

.make_oof_folds <- function(y, data = NULL, n_folds = 5L) {
  n <- length(y)
  if (n <= 1L) return(rep(1L, n))
  if (!is.null(data)) {
    preset <- attr(data, ".oof_folds", exact = TRUE)
    if (!is.null(preset) && length(preset) == n && !anyNA(preset) && length(unique(preset)) >= 2L) {
      return(as.integer(preset))
    }
  }
  k <- min(as.integer(n_folds), n)
  if (k < 2L) return(rep(1L, n))
  idx <- seq_len(n)
  tie <- (as.numeric(idx) * 2654435761.0) %% 4294967296.0
  ord <- if (is.numeric(y) || is.logical(y)) {
    order(as.numeric(y), tie, method = "radix", na.last = TRUE)
  } else {
    order(as.character(y), tie, method = "radix", na.last = TRUE)
  }
  folds <- integer(n)
  folds[ord] <- ((seq_len(n) - 1L) %% k) + 1L
  folds
}

# Encode categorical (factor or character) column into dense 1..G codes + seen character keys.
# Avoids allocating N-length character vectors when raw_x is already a factor.
.encode_cat_codes <- function(raw_x) {
  n <- length(raw_x)
  if (n == 0L) return(list(codes = integer(0), keys = character(0)))
  if (is.factor(raw_x)) {
    lvls <- levels(raw_x)
    L <- length(lvls)
    f_codes <- as.integer(raw_x)
    if (anyNA(f_codes)) {
      f_codes[is.na(f_codes)] <- L + 1L
      all_keys <- c(lvls, ".__NA__")
      max_code <- L + 1L
    } else {
      all_keys <- lvls
      max_code <- L
    }
    if (max_code == 0L) {
      return(list(codes = rep.int(1L, n), keys = ".__NA__"))
    }
    cnt <- tabulate(f_codes, nbins = max_code)
    present <- which(cnt > 0L)
    if (length(present) == max_code) {
      return(list(codes = f_codes, keys = all_keys))
    }
    remap <- integer(max_code)
    remap[present] <- seq_along(present)
    return(list(codes = remap[f_codes], keys = all_keys[present]))
  }
  xc <- if (is.character(raw_x)) raw_x else as.character(raw_x)
  if (anyNA(xc)) {
    xc[is.na(xc)] <- ".__NA__"
  }
  keys <- unique(xc)
  list(codes = match(xc, keys), keys = keys)
}

# Fast factor-aware category -> numeric lookup for fitted target/frequency mappings.
.apply_cat_mapping_lookup <- function(raw_x, mapping, val_col = "smoothed", default_val = 0.0, key_col = "x") {
  n <- length(raw_x)
  if (n == 0L) return(numeric(0))
  def_num <- if (length(default_val) == 1L && is.finite(default_val)) as.numeric(default_val) else 0.0
  if (is.null(mapping) || nrow(mapping) == 0L) return(rep.int(def_num, n))

  map_keys <- mapping[[key_col]]
  map_vals <- as.numeric(mapping[[val_col]])

  if (is.factor(raw_x) && is.character(map_keys)) {
    lvls <- levels(raw_x)
    idx_lvl <- match(lvls, map_keys)
    lvl_vals <- map_vals[idx_lvl]
    bad_lvl <- is.na(lvl_vals) | !is.finite(lvl_vals)
    if (any(bad_lvl)) lvl_vals[bad_lvl] <- def_num
    codes <- as.integer(raw_x)
    res <- lvl_vals[codes]
    if (anyNA(codes)) {
      na_idx <- match(".__NA__", map_keys)
      na_val <- if (!is.na(na_idx) && is.finite(map_vals[na_idx])) map_vals[na_idx] else def_num
      res[is.na(codes)] <- na_val
    }
    return(as.numeric(res))
  }

  if (is.character(map_keys)) {
    xc <- if (is.character(raw_x)) raw_x else as.character(raw_x)
    if (anyNA(xc)) {
      xc[is.na(xc)] <- ".__NA__"
    }
    idx <- match(xc, map_keys)
  } else {
    xn <- if (is.numeric(raw_x)) as.numeric(raw_x) else suppressWarnings(as.numeric(raw_x))
    xn[!is.finite(xn)] <- NA_real_
    idx <- match(xn, map_keys)
  }
  res <- map_vals[idx]
  bad <- is.na(res) | !is.finite(res)
  if (any(bad)) res[bad] <- def_num
  as.numeric(res)
}

# Compute smoothed category sums, counts, and strict out-of-fold training vector on dense integer codes 1..G.
# Never returns NULL for valid finite smoothing: constant OOF vectors (e.g. singleton ID columns)
# must be returned intact so apply_gene never falls back to in-sample state$mapping (zero target leakage).
.fit_codes_oof_mean <- function(codes, G, y, smoothing, global_mean, folds) {
  n_rows <- length(codes)
  has_y <- !is.na(y) & is.finite(y)
  y_clean <- if (all(has_y)) as.numeric(y) else {
     tmp <- as.numeric(y)
     tmp[!has_y] <- 0.0
     tmp
  }

  cat_n <- if (all(has_y)) {
    as.numeric(tabulate(codes, nbins = G))
  } else {
    as.numeric(tabulate(codes[has_y], nbins = G))
  }
  cat_sum <- numeric(G)
  if (any(has_y)) {
    c_obs <- if (all(has_y)) codes else codes[has_y]
    y_obs_v <- if (all(has_y)) y_clean else y_clean[has_y]
    nz_cat <- which(cat_n > 0.0)
    rs_cat <- rowsum.default(y_obs_v, c_obs, reorder = TRUE)
    cat_sum[nz_cat] <- rs_cat[, 1L]
  }

  u_f <- sort(unique(folds))
  K <- length(u_f)
  f_dense <- if (identical(u_f, seq_len(K))) folds else match(folds, u_f)

  fg_n <- if (all(has_y)) {
    as.numeric(tabulate(f_dense, nbins = K))
  } else {
    as.numeric(tabulate(f_dense[has_y], nbins = K))
  }
  fg_sum <- numeric(K)
  if (any(has_y)) {
    f_obs <- if (all(has_y)) f_dense else f_dense[has_y]
    y_obs_v <- if (all(has_y)) y_clean else y_clean[has_y]
    nz_f <- which(fg_n > 0.0)
    rs_f <- rowsum.default(y_obs_v, f_obs, reorder = TRUE)
    fg_sum[nz_f] <- rs_f[, 1L]
  }

  tot_n <- sum(fg_n)
  tot_sum <- sum(fg_sum)
  g_oof <- ifelse(tot_n - fg_n > 0.0, (tot_sum - fg_sum) / (tot_n - fg_n), global_mean)
  g_oof[!is.finite(g_oof)] <- global_mean

  if (!is.finite(smoothing)) {
    oof_vals <- if (K >= 2L) g_oof[f_dense] else rep.int(global_mean, n_rows)
    oof_vals[!is.finite(oof_vals)] <- global_mean
    return(list(cat_sum = cat_sum, cat_n = cat_n, loo_train = oof_vals))
  }

  if (K < 2L) {
    return(list(cat_sum = cat_sum, cat_n = cat_n, loo_train = rep.int(global_mean, n_rows)))
  }

  # Any group appearing on only 1 row total in train_data has exact oof_n == 0 -> oof_val == g_oof[f]
  tot_app <- tabulate(codes, nbins = G)
  rep_groups <- which(tot_app >= 2L)
  oof_vals <- g_oof[f_dense]

  if (length(rep_groups) > 0L) {
    G_rep <- length(rep_groups)
    rep_map <- integer(G)
    rep_map[rep_groups] <- seq_len(G_rep)
    rc_all <- rep_map[codes]
    in_rep <- which(rc_all > 0L)
    rc_sub <- rc_all[in_rep]
    fd_sub <- f_dense[in_rep]
    hy_sub <- has_y[in_rep]

    if (as.double(G_rep) * as.double(K) <= 1000000.0) {
      cell <- (fd_sub - 1L) * G_rep + rc_sub
      cell_obs <- if (all(hy_sub)) cell else cell[hy_sub]
      M_n <- matrix(as.numeric(tabulate(cell_obs, nbins = G_rep * K)), nrow = G_rep, ncol = K)
      M_sum <- matrix(0.0, nrow = G_rep, ncol = K)
      if (length(cell_obs) > 0L) {
        y_sub_obs <- if (all(hy_sub)) y_clean[in_rep] else y_clean[in_rep][hy_sub]
        nz_c <- which(M_n > 0.0)
        rs_c <- rowsum.default(y_sub_obs, cell_obs, reorder = TRUE)
        M_sum[nz_c] <- rs_c[, 1L]
      }
      rep_cat_n <- cat_n[rep_groups]
      rep_cat_sum <- cat_sum[rep_groups]
      oof_n <- pmax(0.0, rep_cat_n - M_n)
      oof_sum <- rep_cat_sum - M_sum
      g_mat <- matrix(rep(g_oof, each = G_rep), nrow = G_rep, ncol = K)
      denom <- oof_n + smoothing
      oof_mat <- ifelse(oof_n > 0.0 & denom > 0.0, (oof_sum + smoothing * g_mat) / denom, g_mat)
      oof_vals[in_rep] <- oof_mat[cell]
    } else {
      dt_f <- data.table::data.table(
        g = rc_sub,
        f = fd_sub,
        y_clean = y_clean[in_rep],
        y_obs = as.integer(hy_sub)
      )
      f_stats <- dt_f[, .(f_sum = sum(y_clean), f_n = sum(y_obs)), by = .(g, f)]
      rep_cat_n <- cat_n[rep_groups]
      rep_cat_sum <- cat_sum[rep_groups]
      f_stats[, `:=`(
        oof_sum = rep_cat_sum[g] - f_sum,
        oof_n   = pmax(0.0, rep_cat_n[g] - f_n),
        g_oof   = g_oof[f]
      )]
      f_stats[, oof_val := ifelse(
        oof_n > 0.0 & (oof_n + smoothing) > 0.0,
        (oof_sum + smoothing * g_oof) / (oof_n + smoothing),
        g_oof
      )]
      oof_vals[in_rep] <- f_stats[dt_f[, .(g, f)], on = .(g, f)]$oof_val
    }
  }

  oof_vals[!is.finite(oof_vals)] <- global_mean
  list(cat_sum = cat_sum, cat_n = cat_n, loo_train = oof_vals)
}

.fit_smoothed_mean_te <- function(x_raw, y_raw, smoothing = 10, key_col = "x", folds = NULL, data = NULL) {
  y <- .normalize_target_for_encoding(y_raw)
  if (is.null(y) || sum(!is.na(y) & is.finite(y)) == 0L) {
    return(list(mapping = NULL, global_mean = 0, valid = FALSE))
  }

  global_mean <- mean(y[is.finite(y)])
  if (!is.finite(global_mean)) global_mean <- 0.0
  enc <- .encode_cat_codes(x_raw)
  G <- length(enc$keys)
  if (G == 0L) {
    return(list(mapping = NULL, global_mean = global_mean, valid = FALSE))
  }

  if (is.null(folds)) folds <- .make_oof_folds(y, data = data)
  oof_res <- .fit_codes_oof_mean(enc$codes, G, y, smoothing, global_mean, folds)

  denom <- oof_res$cat_n + smoothing
  smoothed_vals <- ifelse(
    oof_res$cat_n > 0.0 & denom > 0.0,
    (oof_res$cat_sum + smoothing * global_mean) / denom,
    global_mean
  )
  smoothed_vals[!is.finite(smoothed_vals)] <- global_mean

  mapping <- data.table::data.table(x = enc$keys, smoothed = smoothed_vals)
  if (!identical(key_col, "x")) {
    data.table::setnames(mapping, "x", key_col)
  }
  data.table::setkeyv(mapping, key_col)

  list(mapping = mapping, global_mean = global_mean, loo_train = oof_res$loo_train)
}

.apply_smoothed_mean_te <- function(x_raw, state, key_col = "x") {
  if (is.null(state) || isTRUE(state$valid == FALSE) || is.null(state$mapping)) {
    return(rep(0, length(x_raw)))
  }
  .apply_cat_mapping_lookup(x_raw, state$mapping, val_col = "smoothed", default_val = state$global_mean, key_col = key_col)
}

# Fast integer-code column discretizer for joint pairwise target and frequency encodings.
# Maps training levels / quantile bins to codes 1..M (with M reserved for NA/non-finite)
# and unseen test categories to 0L, completely avoiding N-row paste0 string allocations.
.fit_col_discretizer <- function(x, n_bins = 20L) {
  if (!is.numeric(x)) {
    if (is.factor(x)) {
      lvls <- levels(x)
      return(list(mode = "cat_code", levels = lvls, M = length(lvls) + 1L))
    }
    xc <- if (is.character(x)) x else as.character(x)
    non_na <- !is.na(xc)
    lvls <- unique(xc[non_na])
    return(list(mode = "cat_code", levels = lvls, M = length(lvls) + 1L))
  }
  x_num <- as.numeric(x)
  fin <- is.finite(x_num)
  u_fin <- sort(unique(x_num[fin]))
  if (length(u_fin) == 0L) {
    return(list(mode = "empty_code", M = 1L))
  }
  if (length(u_fin) <= n_bins) {
    mids <- if (length(u_fin) > 1L) 0.5 * (u_fin[-length(u_fin)] + u_fin[-1L]) else numeric(0)
    return(list(
      mode = "num_exact_code",
      levels = u_fin,
      mids = mids,
      keys = paste0("v_", seq_along(u_fin)),
      M = length(u_fin) + 1L
    ))
  }
  breaks <- unique(stats::quantile(x_num[fin], probs = seq(0, 1, length.out = n_bins + 1L), na.rm = TRUE, names = FALSE))
  if (length(breaks) < 2L) {
    mids <- if (length(u_fin) > 1L) 0.5 * (u_fin[-length(u_fin)] + u_fin[-1L]) else numeric(0)
    return(list(
      mode = "num_exact_code",
      levels = u_fin,
      mids = mids,
      keys = paste0("v_", seq_along(u_fin)),
      M = length(u_fin) + 1L
    ))
  }
  list(mode = "num_bins_code", breaks = breaks, M = length(breaks) + 1L)
}

# Returns integer codes in 1..state$M for seen levels/bins/NA, and 0L for unseen test categories.
.apply_col_code_discretizer <- function(x, state) {
  if (is.null(x)) return(integer(0))
  n_rows <- length(x)
  if (n_rows == 0L) return(integer(0))
  mode <- if (!is.null(state)) state$mode else NULL

  if (is.null(mode) || identical(mode, "cat_code") || identical(mode, "cat")) {
    lvls <- if (!is.null(state) && !is.null(state$levels)) state$levels else character(0)
    na_code <- if (!is.null(state) && !is.null(state$M)) as.integer(state$M) else (length(lvls) + 1L)
    if (is.factor(x)) {
      f_lvls <- levels(x)
      fc <- as.integer(x)
      if (identical(f_lvls, lvls)) {
        if (anyNA(fc)) fc[is.na(fc)] <- na_code
        return(fc)
      }
      lvl_map <- match(f_lvls, lvls)
      lvl_map[is.na(lvl_map)] <- 0L
      out <- lvl_map[fc]
      if (anyNA(fc)) out[is.na(fc)] <- na_code
      return(as.integer(out))
    }
    xc <- if (is.character(x)) x else as.character(x)
    non_na <- !is.na(xc)
    out <- rep.int(na_code, n_rows)
    if (any(non_na)) {
      m <- match(xc[non_na], lvls)
      m[is.na(m)] <- 0L
      out[non_na] <- m
    }
    return(as.integer(out))
  }

  if (identical(mode, "empty_code") || identical(mode, "empty")) {
    return(rep.int(1L, n_rows))
  }

  x_num <- if (is.numeric(x)) as.numeric(x) else suppressWarnings(as.numeric(as.character(x)))
  na_code <- if (!is.null(state$M)) as.integer(state$M) else 1L
  out <- rep.int(na_code, n_rows)
  fin <- is.finite(x_num)
  if (!any(fin)) return(out)

  if (identical(mode, "num_exact_code") || identical(mode, "num_exact")) {
    lvls <- state$levels
    if (length(lvls) <= 1L) {
      out[fin] <- 1L
    } else {
      mids <- if (!is.null(state$mids)) state$mids else (0.5 * (lvls[-length(lvls)] + lvls[-1L]))
      out[fin] <- findInterval(x_num[fin], mids) + 1L
    }
    return(as.integer(out))
  }

  if (length(state$breaks) < 2L) {
    out[fin] <- 1L
    return(as.integer(out))
  }
  out[fin] <- findInterval(x_num[fin], state$breaks, all.inside = TRUE)
  as.integer(out)
}

# Legacy character discretizer fallback for backward-compatible deserialization of pre-existing states
.apply_col_discretizer <- function(x, state) {
  if (is.null(x)) return(character(0))
  n_rows <- length(x)
  if (n_rows == 0L) return(character(0))
  if (is.null(state) || identical(state$mode, "cat")) {
    out <- as.character(x)
    out[is.na(out)] <- ".__NA__"
    return(out)
  }
  if (identical(state$mode, "cat_code")) {
    out <- as.character(x)
    out[is.na(out)] <- ".__NA__"
    return(out)
  }
  if (identical(state$mode, "empty") || identical(state$mode, "empty_code")) {
    return(rep(".__NA__", n_rows))
  }
  x_num <- if (is.numeric(x)) as.numeric(x) else suppressWarnings(as.numeric(as.character(x)))
  out <- rep(".__NA__", n_rows)
  fin <- is.finite(x_num)
  if (!any(fin)) return(out)
  if (identical(state$mode, "num_exact") || identical(state$mode, "num_exact_code")) {
    lvls <- state$levels
    keys <- if (!is.null(state$keys)) state$keys else paste0("v_", seq_along(lvls))
    if (length(lvls) <= 1L) {
      out[fin] <- keys[1L]
    } else {
      mids <- if (!is.null(state$mids)) state$mids else (0.5 * (lvls[-length(lvls)] + lvls[-1L]))
      idx <- findInterval(x_num[fin], mids) + 1L
      out[fin] <- keys[idx]
    }
    return(out)
  }
  if (length(state$breaks) < 2L) {
    out[fin] <- "b_1"
    return(out)
  }
  bin_labels <- paste0("b_", seq_len(length(state$breaks)))
  idx <- findInterval(x_num[fin], state$breaks, all.inside = TRUE)
  out[fin] <- bin_labels[idx]
  out
}

# Fit smoothed mean target encoding on bijective numeric joint pair IDs (zero string concatenation)
.fit_joint_codes_mean_te <- function(c1, c2, m2, y_raw, smoothing = 10.0, folds = NULL, data = NULL) {
  y <- .normalize_target_for_encoding(y_raw)
  if (is.null(y) || sum(!is.na(y) & is.finite(y)) == 0L) {
    return(list(mapping = NULL, global_mean = 0, valid = FALSE, loo_train = NULL))
  }
  global_mean <- mean(y[is.finite(y)])
  if (!is.finite(global_mean)) global_mean <- 0.0

  j_id <- (as.double(c1) - 1.0) * as.double(m2) + as.double(c2)
  u_j <- unique(j_id)
  G <- length(u_j)
  if (G == 0L) {
    return(list(mapping = NULL, global_mean = global_mean, valid = FALSE, loo_train = NULL))
  }
  j_codes <- match(j_id, u_j)
  if (is.null(folds)) folds <- .make_oof_folds(y, data = data)
  oof_res <- .fit_codes_oof_mean(j_codes, G, y, smoothing, global_mean, folds)

  denom <- oof_res$cat_n + smoothing
  smoothed_vals <- ifelse(
    oof_res$cat_n > 0.0 & denom > 0.0,
    (oof_res$cat_sum + smoothing * global_mean) / denom,
    global_mean
  )
  smoothed_vals[!is.finite(smoothed_vals)] <- global_mean

  mapping <- data.table::data.table(j_id = u_j, smoothed = smoothed_vals)
  data.table::setkey(mapping, j_id)

  list(mapping = mapping, m2 = as.double(m2), global_mean = global_mean, valid = TRUE, loo_train = oof_res$loo_train)
}

.apply_joint_codes_mean_te <- function(c1, c2, te_state) {
  n_out <- length(c1)
  if (n_out == 0L) return(numeric(0))
  g_mean <- if (!is.null(te_state) && !is.null(te_state$global_mean) && is.finite(te_state$global_mean)) te_state$global_mean else 0.0
  if (is.null(te_state) || isTRUE(te_state$valid == FALSE) || is.null(te_state$mapping)) {
    return(rep.int(g_mean, n_out))
  }
  res <- rep.int(g_mean, n_out)
  ok <- (c1 > 0L) & (c2 > 0L)
  if (!any(ok)) return(res)
  j_id <- (as.double(c1[ok]) - 1.0) * as.double(te_state$m2) + as.double(c2[ok])
  idx <- match(j_id, te_state$mapping$j_id)
  found <- !is.na(idx)
  if (any(found)) {
    vals <- te_state$mapping$smoothed[idx[found]]
    vals[!is.finite(vals)] <- g_mean
    ok_idx <- which(ok)
    res[ok_idx[found]] <- vals
  }
  as.numeric(res)
}

.resolve_te_smoothing <- function(gene, default = 10.0) {
  val <- suppressWarnings(as.numeric(gene$params$smoothing))
  if (length(val) == 1L && is.finite(val) && val > 0) val else default
}

evo_transformers$target_encode <- create_transformer(
  name = "target_encode",
  type = "supervised_unary",
  input_type = "categorical",
  fit_func = function(data, gene, target_col) {
    .fit_smoothed_mean_te(
      data[[gene$input_cols[1]]],
      data[[target_col]],
      smoothing = .resolve_te_smoothing(gene, 10.0),
      key_col = "x",
      data = data
    )
  },
  apply_func = function(data, gene, state) {
    if (is.null(state) || isTRUE(state$valid == FALSE) || is.null(state$mapping)) {
      return(rep(0, nrow(data)))
    }
    .apply_smoothed_mean_te(data[[gene$input_cols[1]]], state, key_col = "x")
  },
  name_generator = function(gene) .gene_col_name(gene, "te")
)

# Pooled Target Encoding (Empirical Bayes Shrinkage)
evo_transformers$pooled_target_encode <- create_transformer(
  name = "pooled_target_encode",
  type = "supervised_unary",
  input_type = "categorical",
  fit_func = function(data, gene, target_col) {
    y <- .normalize_target_for_encoding(data[[target_col]])
    has_y <- if (!is.null(y)) (!is.na(y) & is.finite(y)) else logical(0)
    if (is.null(y) || !any(has_y)) {
      return(list(mapping = NULL, global_mean = 0, valid = FALSE))
    }

    y_fin <- y[has_y]
    global_mean <- mean(y_fin)
    if (!is.finite(global_mean)) global_mean <- 0.0
    var_y <- if (length(y_fin) > 1L) stats::var(y_fin) else 0.0
    if (is.na(var_y) || !is.finite(var_y)) var_y <- 0.0

    enc <- .encode_cat_codes(data[[gene$input_cols[1]]])
    G_tot <- length(enc$keys)
    if (G_tot == 0L) {
      return(list(mapping = NULL, global_mean = global_mean, valid = FALSE))
    }

    # Single-pass category moments -> dynamic EB k -> single OOF pass
    c_obs <- enc$codes[has_y]
    yc_obs <- y_fin - global_mean
    cat_n <- as.numeric(tabulate(c_obs, nbins = G_tot))
    nz <- which(cat_n > 0.0)
    cat_sum <- numeric(G_tot)
    cat_s2 <- numeric(G_tot)
    if (length(nz) > 0L) {
      rs <- rowsum.default(cbind(y_fin, yc_obs * yc_obs), c_obs, reorder = TRUE)
      cat_sum[nz] <- rs[, 1L]
      cat_s2[nz] <- rs[, 2L]
    }
    cat_s1 <- cat_sum - cat_n * global_mean

    cat_mean <- ifelse(cat_n > 0.0, cat_sum / cat_n, global_mean)
    ge2 <- which(cat_n >= 2.0)
    df_sum <- sum(pmax(0.0, cat_n - 1.0))
    var_within <- if (df_sum > 0.0 && length(ge2) > 0L) {
      ss_within <- sum(pmax(0.0, cat_s2[ge2] - (cat_s1[ge2] * cat_s1[ge2]) / cat_n[ge2]))
      ss_within / df_sum
    } else {
      var_y
    }
    if (is.na(var_within) || !is.finite(var_within)) var_within <- var_y

    # Bias-corrected between-group variance (unbalanced one-way ANOVA moments on categories with n > 0)
    G_obs <- length(nz)
    N_tot <- sum(cat_n[nz])
    if (G_obs > 1L && N_tot > G_obs) {
      n_pos <- cat_n[nz]
      m_pos <- cat_mean[nz]
      y_bar <- sum(n_pos * m_pos) / N_tot
      ssb <- sum(n_pos * (m_pos - y_bar)^2)
      msb <- ssb / (G_obs - 1.0)
      n0 <- (N_tot - sum(n_pos * n_pos) / N_tot) / (G_obs - 1.0)
      var_between <- if (is.finite(n0) && n0 > 0.0) max(0.0, (msb - var_within) / n0) else 0.0
    } else {
      var_between <- 0.0
    }

    k <- if (var_between > 0.0) var_within / var_between else Inf
    smoothed_vals <- if (is.infinite(k)) {
      rep.int(global_mean, G_tot)
    } else {
      denom <- cat_n + k
      ifelse(cat_n > 0.0 & denom > 0.0, (cat_sum + k * global_mean) / denom, global_mean)
    }
    smoothed_vals[!is.finite(smoothed_vals)] <- global_mean

    mapping <- data.table::data.table(x = enc$keys, smoothed = smoothed_vals)
    data.table::setkey(mapping, x)

    folds <- .make_oof_folds(y, data = data)
    loo_train <- .fit_codes_oof_mean(enc$codes, G_tot, y, k, global_mean, folds)$loo_train

    list(mapping = mapping, global_mean = global_mean, loo_train = loo_train)
  },
  apply_func = function(data, gene, state) {
    if (is.null(state) || isTRUE(state$valid == FALSE) || is.null(state$mapping)) {
      return(rep(0, nrow(data)))
    }
    .apply_cat_mapping_lookup(data[[gene$input_cols[1]]], state$mapping, val_col = "smoothed", default_val = state$global_mean, key_col = "x")
  },
  name_generator = function(gene) .gene_col_name(gene, "pte")
)

# Multiclass Target Encoding
evo_transformers$target_encode_multiclass <- create_transformer(
  name = "target_encode_multiclass",
  type = "supervised_unary",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col) {
    y <- data[[target_col]]
    classes <- if (is.factor(y)) levels(y) else sort(unique(y[!is.na(y)]))
    if (length(classes) == 0L) {
      return(list(mappings = list(), global_means = list(), classes = classes, loo_train_list = list()))
    }

    enc <- .encode_cat_codes(data[[gene$input_cols[1]]])
    G <- length(enc$keys)
    n_rows <- length(y)
    has_y <- !is.na(y)
    n_obs <- sum(has_y)
    if (G == 0L || n_obs == 0L) {
      return(list(mappings = list(), global_means = list(), classes = classes, loo_train_list = list()))
    }

    smoothing <- .resolve_te_smoothing(gene, 10.0)
    folds <- .make_oof_folds(y, data = data)
    u_f <- sort(unique(folds))
    K <- length(u_f)
    f_dense <- if (identical(u_f, seq_len(K))) folds else match(folds, u_f)

    # Precompute shared category and fold observation denominators once across all classes
    cat_n <- if (all(has_y)) as.numeric(tabulate(enc$codes, nbins = G)) else as.numeric(tabulate(enc$codes[has_y], nbins = G))
    fg_n <- if (all(has_y)) as.numeric(tabulate(f_dense, nbins = K)) else as.numeric(tabulate(f_dense[has_y], nbins = K))
    tot_n <- sum(fg_n)

    use_cell_mat <- (K >= 2L) && (as.double(G) * as.double(K) <= 1000000.0)
    if (use_cell_mat) {
      cell <- (f_dense - 1L) * G + enc$codes
      cell_obs <- if (all(has_y)) cell else cell[has_y]
      M_n <- matrix(as.numeric(tabulate(cell_obs, nbins = G * K)), nrow = G, ncol = K)
      oof_n <- pmax(0.0, cat_n - M_n)
    }

    y_idx <- if (is.factor(y)) as.integer(y) else match(y, classes)

    mappings <- vector("list", length(classes))
    global_means <- vector("list", length(classes))
    loo_train_list <- vector("list", length(classes))

    for (k in seq_along(classes)) {
      is_cls <- which(!is.na(y_idx) & y_idx == k)
      tot_cls <- as.numeric(length(is_cls))
      g_mean <- tot_cls / n_obs
      global_means[[k]] <- g_mean

      cat_ev <- as.numeric(tabulate(enc$codes[is_cls], nbins = G))
      smoothed_k <- ifelse(
        cat_n > 0.0,
        (cat_ev + smoothing * g_mean) / (cat_n + smoothing),
        g_mean
      )
      mapping <- data.table::data.table(x = enc$keys, smoothed = smoothed_k)
      data.table::setkey(mapping, x)
      mappings[[k]] <- mapping

      if (K < 2L) {
        loo_train_list[[k]] <- rep.int(g_mean, n_rows)
      } else if (use_cell_mat) {
        fg_ev <- as.numeric(tabulate(f_dense[is_cls], nbins = K))
        g_oof <- ifelse(tot_n - fg_n > 0.0, (tot_cls - fg_ev) / (tot_n - fg_n), g_mean)
        g_oof[!is.finite(g_oof)] <- g_mean
        M_ev <- matrix(as.numeric(tabulate(cell[is_cls], nbins = G * K)), nrow = G, ncol = K)
        oof_ev <- pmax(0.0, cat_ev - M_ev)
        g_mat <- matrix(rep(g_oof, each = G), nrow = G, ncol = K)
        oof_mat <- ifelse(oof_n > 0.0, (oof_ev + smoothing * g_mat) / (oof_n + smoothing), g_mat)
        oof_v <- oof_mat[cell]
        oof_v[!is.finite(oof_v)] <- g_mean
        loo_train_list[[k]] <- oof_v
      } else {
        y_bin <- ifelse(has_y, as.numeric(!is.na(y_idx) & y_idx == k), NA_real_)
        loo_train_list[[k]] <- .fit_codes_oof_mean(enc$codes, G, y_bin, smoothing, g_mean, folds)$loo_train
      }
    }

    list(mappings = mappings, global_means = global_means, classes = classes, loo_train_list = loo_train_list)
  },
  apply_func = function(data, gene, state) {
    n_rows <- nrow(data)
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || is.null(state$mappings) || comp_idx > length(state$mappings)) {
      return(rep(0, n_rows))
    }
    .apply_cat_mapping_lookup(
      data[[gene$input_cols[1]]],
      state$mappings[[comp_idx]],
      val_col = "smoothed",
      default_val = state$global_means[[comp_idx]],
      key_col = "x"
    )
  },
  name_generator = function(gene) .gene_col_name(gene, "temc")
)

# Weight of Evidence Encoding (binary classification only)
evo_transformers$woe_encode <- create_transformer(
  name = "woe_encode",
  type = "supervised_unary",
  input_type = "categorical",
  fit_func = function(data, gene, target_col) {
    y <- data[[target_col]]
    y_vals <- sort(unique(y[!is.na(y)]))
    if (length(y_vals) != 2L) {
      return(list(mapping = NULL, global_woe = 0))
    }

    has_y <- !is.na(y)
    is_ev <- has_y & (y == y_vals[2L])
    is_nev <- has_y & !is_ev
    total_events <- as.numeric(sum(is_ev))
    total_nonevents <- as.numeric(sum(is_nev))

    if (total_events == 0.0 || total_nonevents == 0.0) {
      return(list(mapping = NULL, global_woe = 0))
    }

    enc <- .encode_cat_codes(data[[gene$input_cols[1]]])
    G <- length(enc$keys)
    if (G == 0L) {
      return(list(mapping = NULL, global_woe = 0))
    }

    # Strictly count observed events and observed non-events (never miscount NA targets as non-events)
    ev_idx <- which(is_ev)
    nev_idx <- which(is_nev)
    cat_ev <- as.numeric(tabulate(enc$codes[ev_idx], nbins = G))
    cat_nev <- as.numeric(tabulate(enc$codes[nev_idx], nbins = G))

    eps <- 0.5
    dist_ev <- (cat_ev + eps) / (total_events + 2.0 * eps)
    dist_nev <- (cat_nev + eps) / (total_nonevents + 2.0 * eps)
    woe_vals <- log(dist_ev / dist_nev)
    woe_vals[cat_ev == 0.0 & cat_nev == 0.0] <- 0.0
    woe_vals[!is.finite(woe_vals)] <- 0.0

    mapping <- data.table::data.table(x = enc$keys, woe = woe_vals)
    data.table::setkey(mapping, x)

    y_bin <- rep(NA_real_, length(y))
    y_bin[ev_idx] <- 1.0
    y_bin[nev_idx] <- 0.0
    folds <- .make_oof_folds(y_bin, data = data)
    u_f <- sort(unique(folds))
    K <- length(u_f)
    f_dense <- if (identical(u_f, seq_len(K))) folds else match(folds, u_f)

    if (K < 2L) {
      loo_woe <- rep.int(0.0, length(y))
    } else {
      f_tot_ev <- as.numeric(tabulate(f_dense[ev_idx], nbins = K))
      f_tot_nev <- as.numeric(tabulate(f_dense[nev_idx], nbins = K))
      oof_tot_ev <- pmax(1.0, total_events - f_tot_ev)
      oof_tot_nev <- pmax(1.0, total_nonevents - f_tot_nev)

      tot_app <- tabulate(enc$codes, nbins = G)
      rep_groups <- which(tot_app >= 2L)
      # For singleton categories (oof_ev == 0, oof_nev == 0), Laplace-smoothed OOF WoE is exact log((eps/(oof_tot_ev+1)) / (eps/(oof_tot_nev+1)))
      sing_woe_f <- log((eps / (oof_tot_ev + 2.0 * eps)) / (eps / (oof_tot_nev + 2.0 * eps)))
      sing_woe_f[!is.finite(sing_woe_f)] <- 0.0
      loo_woe <- sing_woe_f[f_dense]

      if (length(rep_groups) > 0L) {
        G_rep <- length(rep_groups)
        rep_map <- integer(G)
        rep_map[rep_groups] <- seq_len(G_rep)
        rc_all <- rep_map[enc$codes]
        in_rep <- which(rc_all > 0L)

        if (as.double(G_rep) * as.double(K) <= 1000000.0) {
          cell_all <- (f_dense - 1L) * G_rep + rc_all
          ev_rep <- ev_idx[rc_all[ev_idx] > 0L]
          nev_rep <- nev_idx[rc_all[nev_idx] > 0L]
          M_ev <- matrix(as.numeric(tabulate(cell_all[ev_rep], nbins = G_rep * K)), nrow = G_rep, ncol = K)
          M_nev <- matrix(as.numeric(tabulate(cell_all[nev_rep], nbins = G_rep * K)), nrow = G_rep, ncol = K)
          oof_ev <- pmax(0.0, cat_ev[rep_groups] - M_ev)
          oof_nev <- pmax(0.0, cat_nev[rep_groups] - M_nev)
          denom_ev <- matrix(rep(oof_tot_ev + 2.0 * eps, each = G_rep), nrow = G_rep, ncol = K)
          denom_nev <- matrix(rep(oof_tot_nev + 2.0 * eps, each = G_rep), nrow = G_rep, ncol = K)
          woe_mat <- log(((oof_ev + eps) / denom_ev) / ((oof_nev + eps) / denom_nev))
          woe_mat[!is.finite(woe_mat)] <- 0.0
          loo_woe[in_rep] <- woe_mat[cell_all[in_rep]]
        } else {
          dt_f <- data.table::data.table(
            g = rc_all[in_rep],
            f = f_dense[in_rep],
            ev = as.numeric(is_ev[in_rep]),
            nev = as.numeric(is_nev[in_rep])
          )
          f_stats <- dt_f[, .(f_ev = sum(ev), f_nev = sum(nev)), by = .(g, f)]
          rep_ev <- cat_ev[rep_groups]
          rep_nev <- cat_nev[rep_groups]
          f_stats[, `:=`(
            oof_ev = pmax(0.0, rep_ev[g] - f_ev),
            oof_nev = pmax(0.0, rep_nev[g] - f_nev),
            ote = oof_tot_ev[f],
            otn = oof_tot_nev[f]
          )]
          f_stats[, oof_woe := log(((oof_ev + eps) / (ote + 2.0 * eps)) / ((oof_nev + eps) / (otn + 2.0 * eps)))]
          f_stats[!is.finite(oof_woe), oof_woe := 0.0]
          loo_woe[in_rep] <- f_stats[dt_f[, .(g, f)], on = .(g, f)]$oof_woe
        }
      }
      loo_woe[!is.finite(loo_woe)] <- 0.0
    }

    list(mapping = mapping, global_woe = 0, loo_train = loo_woe)
  },
  apply_func = function(data, gene, state) {
    if (is.null(state) || is.null(state$mapping)) {
      return(rep(0, nrow(data)))
    }
    .apply_cat_mapping_lookup(data[[gene$input_cols[1]]], state$mapping, val_col = "woe", default_val = state$global_woe, key_col = "x")
  },
  name_generator = function(gene) .gene_col_name(gene, "woe")
)

# Helper: normalize target y into a mathematically valid numeric vector for single-column target encoding
.normalize_target_for_encoding <- function(y) {
  if (is.null(y)) return(NULL)
  if (is.numeric(y)) return(y)
  y_clean <- y[!is.na(y)]
  u_vals <- sort(unique(y_clean))

  if (length(u_vals) == 2) {
    return(as.numeric(y == u_vals[2]))
  } else if (length(u_vals) == 1) {
    return(as.numeric(y == u_vals[1]))
  } else {
    return(NULL)
  }
}

# Helper: discretize a target vector into group labels (preserving NA as NA_character_)
.target_to_groups <- function(y) {
  if (is.numeric(y)) {
    fin <- !is.na(y) & is.finite(y)
    if (!any(fin)) return(rep(NA_character_, length(y)))
    breaks <- unique(stats::quantile(y[fin], probs = c(0, 0.25, 0.5, 0.75, 1), na.rm = TRUE, names = FALSE))
    if (length(breaks) < 2L) {
      out <- rep(NA_character_, length(y))
      out[fin] <- "q1"
      return(out)
    }
    out <- rep(NA_character_, length(y))
    out[fin] <- as.character(findInterval(y[fin], breaks, all.inside = TRUE))
    out
  } else {
    as.character(y)
  }
}

# Exact Type-7 quantile (identical to stats::quantile(..., type = 7, names = FALSE)) on a pre-sorted numeric vector
.type7_quantile_sorted <- function(ys, prob) {
  m <- length(ys)
  if (m == 0L) return(NA_real_)
  if (m == 1L) return(ys[1L])
  idx <- 1.0 + (m - 1.0) * prob
  lo <- as.integer(floor(idx))
  hi <- as.integer(ceiling(idx))
  ql <- ys[lo]
  qh <- ys[hi]
  if (idx > lo && qh != ql) (1.0 - (idx - lo)) * ql + (idx - lo) * qh else ql
}

# Vectorized Type-7 group quantiles on observations pre-sorted by (group_code, y)
.sorted_group_type7_quantiles <- function(c_sorted, y_sorted, G, prob) {
  cnt <- tabulate(c_sorted, nbins = G)
  out_q <- rep(NA_real_, G)
  present <- which(cnt > 0L)
  if (length(present) > 0L) {
    m_vec <- cnt[present]
    ends <- cumsum(m_vec)
    starts <- ends - m_vec + 1L
    idx_f <- 1.0 + (m_vec - 1.0) * prob
    fl <- floor(idx_f)
    cl <- ceiling(idx_f)
    lo <- starts + as.integer(fl) - 1L
    hi <- starts + as.integer(cl) - 1L
    h <- idx_f - fl
    ql <- y_sorted[lo]
    qh <- y_sorted[hi]
    out_q[present] <- ifelse(h > 0.0 & qh != ql, (1.0 - h) * ql + h * qh, ql)
  }
  list(q = out_q, n = as.numeric(cnt))
}

# Target Quantile Encoding
evo_transformers$target_quantile_encode <- create_transformer(
  name = "target_quantile_encode",
  type = "supervised_unary",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col) {
    y <- .normalize_target_for_encoding(data[[target_col]])
    has_y <- if (!is.null(y)) (!is.na(y) & is.finite(y)) else logical(0)
    if (is.null(y) || !any(has_y)) {
      return(list(mapping = NULL, global_q = 0, valid = FALSE))
    }

    q <- if (!is.null(gene$params$q)) as.numeric(gene$params$q) else 0.5
    smoothing <- .resolve_te_smoothing(gene, 10.0)

    enc <- .encode_cat_codes(data[[gene$input_cols[1]]])
    G <- length(enc$keys)
    if (G == 0L) {
      return(list(mapping = NULL, global_q = 0, valid = FALSE))
    }

    folds <- .make_oof_folds(y, data = data)
    y_obs <- as.numeric(y[has_y])
    c_obs <- enc$codes[has_y]
    f_obs <- folds[has_y]

    # Sort globally once and by (category, y) once — subsets stay sorted across all K OOF folds!
    ord_y <- order(y_obs, method = "radix")
    y_glob_s <- y_obs[ord_y]
    f_glob_s <- f_obs[ord_y]
    global_q <- .type7_quantile_sorted(y_glob_s, q)
    if (!is.finite(global_q)) global_q <- 0.0

    ord_cy <- order(c_obs, y_obs, method = "radix")
    c_sorted <- c_obs[ord_cy]
    y_sorted <- y_obs[ord_cy]
    f_sorted <- f_obs[ord_cy]

    full_st <- .sorted_group_type7_quantiles(c_sorted, y_sorted, G, q)
    smoothed_vals <- ifelse(
      full_st$n > 0.0 & is.finite(full_st$q),
      (full_st$n * full_st$q + smoothing * global_q) / (full_st$n + smoothing),
      global_q
    )
    smoothed_vals[!is.finite(smoothed_vals)] <- global_q

    mapping <- data.table::data.table(x = enc$keys, smoothed = smoothed_vals)
    data.table::setkey(mapping, x)

    u_f <- sort(unique(folds))
    loo_vals <- rep.int(global_q, length(y))
    if (length(u_f) >= 2L) {
      for (fk in u_f) {
        in_fk <- which(folds == fk)
        g_q_oof <- .type7_quantile_sorted(y_glob_s[f_glob_s != fk], q)
        if (length(g_q_oof) != 1L || !is.finite(g_q_oof)) g_q_oof <- global_q
        keep_k <- (f_sorted != fk)
        oof_st <- .sorted_group_type7_quantiles(c_sorted[keep_k], y_sorted[keep_k], G, q)
        oof_cat <- ifelse(
          oof_st$n > 0.0 & is.finite(oof_st$q),
          (oof_st$n * oof_st$q + smoothing * g_q_oof) / (oof_st$n + smoothing),
          g_q_oof
        )
        oof_cat[!is.finite(oof_cat)] <- g_q_oof
        loo_vals[in_fk] <- oof_cat[enc$codes[in_fk]]
      }
    }
    loo_vals[!is.finite(loo_vals)] <- global_q

    list(mapping = mapping, global_q = global_q, loo_train = loo_vals)
  },
  apply_func = function(data, gene, state) {
    if (is.null(state) || isTRUE(state$valid == FALSE) || is.null(state$mapping)) {
      return(rep(0, nrow(data)))
    }
    .apply_cat_mapping_lookup(data[[gene$input_cols[1]]], state$mapping, val_col = "smoothed", default_val = state$global_q, key_col = "x")
  },
  name_generator = function(gene) .gene_col_name(gene, "tqe")
)

# Categorical Interaction Target Encoding
evo_transformers$cat_interaction_target_encode <- create_transformer(
  name = "cat_interaction_target_encode",
  type = "supervised_binary",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col) {
    cols <- gene$input_cols
    d1 <- .fit_col_discretizer(data[[cols[1L]]])
    d2 <- .fit_col_discretizer(data[[cols[2L]]])
    c1 <- .apply_col_code_discretizer(data[[cols[1L]]], d1)
    c2 <- .apply_col_code_discretizer(data[[cols[2L]]], d2)
    te_state <- .fit_joint_codes_mean_te(
      c1, c2, d2$M, data[[target_col]],
      smoothing = .resolve_te_smoothing(gene, 10.0),
      data = data
    )
    list(
      d1 = d1,
      d2 = d2,
      mapping = te_state$mapping,
      m2 = te_state$m2,
      global_mean = te_state$global_mean,
      valid = te_state$valid,
      loo_train = te_state$loo_train
    )
  },
  apply_func = function(data, gene, state) {
    if (is.null(state) || isTRUE(state$valid == FALSE) || is.null(state$mapping)) {
      return(rep(0, nrow(data)))
    }
    cols <- gene$input_cols
    # Support both fast integer-code joint state and legacy character-keyed x_joint state
    if (!is.null(state$d1) && !is.null(state$d2) && !is.null(state$m2)) {
      c1 <- .apply_col_code_discretizer(data[[cols[1L]]], state$d1)
      c2 <- .apply_col_code_discretizer(data[[cols[2L]]], state$d2)
      return(.apply_joint_codes_mean_te(c1, c2, state))
    }
    x1 <- as.character(data[[cols[1L]]]); x1[is.na(x1)] <- ".__NA__"
    x2 <- as.character(data[[cols[2L]]]); x2[is.na(x2)] <- ".__NA__"
    .apply_smoothed_mean_te(paste0(x1, "___", x2), state, key_col = "x_joint")
  },
  name_generator = function(gene) .gene_col_name(gene, "cite")
)

# Hierarchical Exact-Value + Quantile-Bin Empirical-Bayes Target Encoding for Numerics
evo_transformers$numeric_target_encode <- create_transformer(
  name = "numeric_target_encode",
  type = "supervised_unary",
  input_type = "numeric",
  output_type = "numeric",
  fit_func = function(data, gene, target_col) {
    raw_x <- data[[gene$input_cols[1L]]]
    x <- if (is.numeric(raw_x)) as.numeric(raw_x) else suppressWarnings(as.numeric(as.character(raw_x)))
    y <- .normalize_target_for_encoding(data[[target_col]])
    has_y <- if (!is.null(y)) (!is.na(y) & is.finite(y)) else logical(0)
    if (is.null(y) || !any(has_y)) {
      return(list(mapping = NULL, breaks = NULL, bin_smoothed = NULL, global_mean = 0, valid = FALSE, loo_train = NULL))
    }

    global_mean <- mean(y[has_y])
    if (!is.finite(global_mean)) global_mean <- 0.0
    smoothing <- .resolve_te_smoothing(gene, 10.0)
    fin_x <- is.finite(x)
    if (!any(fin_x)) {
      return(list(mapping = NULL, breaks = NULL, bin_smoothed = global_mean, global_mean = global_mean, valid = FALSE, loo_train = NULL))
    }

    n_rows <- length(x)
    u_fin_x <- unique(x[fin_x])
    breaks <- NULL
    b_idx <- integer(n_rows) # 0 for non-finite x, 1..B for finite x
    if (length(u_fin_x) >= 2L) {
      breaks <- unique(stats::quantile(x[fin_x], probs = seq(0, 1, length.out = 33L), na.rm = TRUE, names = FALSE))
      if (length(breaks) >= 2L) {
        b_idx[fin_x] <- findInterval(x[fin_x], breaks, all.inside = TRUE)
      } else {
        b_idx[fin_x] <- 1L
      }
    } else {
      b_idx[fin_x] <- 1L
    }

    y_clean <- as.numeric(y)
    y_clean[!has_y] <- 0.0

    b_slot_all <- b_idx + 1L
    max_b0 <- max(b_slot_all)
    bin_n <- as.numeric(tabulate(b_slot_all[has_y], nbins = max_b0))
    bin_sum <- numeric(max_b0)
    nz_b <- which(bin_n > 0.0)
    if (length(nz_b) > 0L) {
      rs_b <- rowsum.default(y_clean[has_y], b_slot_all[has_y], reorder = TRUE)
      bin_sum[nz_b] <- rs_b[, 1L]
    }

    bin_smoothed <- ifelse(
      bin_n > 0.0,
      (bin_sum + smoothing * global_mean) / (bin_n + smoothing),
      global_mean
    )

    # Numeric IEEE-754 exact keys (+ 0.0 normalizes -0.0): zero dtoa string conversions, immune to options(scipen)
    xv_all <- rep(NA_real_, n_rows)
    xv_all[fin_x] <- signif(x[fin_x], 12) + 0.0
    u_xv <- unique(xv_all)
    G_ex <- length(u_xv)
    ex_codes <- match(xv_all, u_xv)

    b_for_ex <- integer(G_ex)
    b_for_ex[ex_codes] <- b_slot_all

    ex_n <- as.numeric(tabulate(ex_codes[has_y], nbins = G_ex))
    ex_sum <- numeric(G_ex)
    nz_ex <- which(ex_n > 0.0)
    if (length(nz_ex) > 0L) {
      rs_ex <- rowsum.default(y_clean[has_y], ex_codes[has_y], reorder = TRUE)
      ex_sum[nz_ex] <- rs_ex[, 1L]
    }
    ex_prior <- bin_smoothed[b_for_ex]
    ex_smoothed <- (ex_sum + smoothing * ex_prior) / (ex_n + smoothing)

    na_code <- match(NA_real_, u_xv)
    na_smoothed <- if (!is.na(na_code)) ex_smoothed[na_code] else bin_smoothed[1L]

    fin_codes_mask <- !is.na(u_xv)
    if (G_ex > 5000L) {
      keep_mask <- fin_codes_mask & (ex_n >= 2.0)
    } else {
      keep_mask <- fin_codes_mask
    }
    mapping <- data.table::data.table(
      x_num = u_xv[keep_mask],
      smoothed = ex_smoothed[keep_mask]
    )
    data.table::setkey(mapping, x_num)

    # Strict out-of-fold hierarchical exact -> bin -> fold-global target encoding
    folds <- .make_oof_folds(y, data = data)
    u_f <- sort(unique(folds))
    K <- length(u_f)
    f_dense <- if (identical(u_f, seq_len(K))) folds else match(folds, u_f)

    if (K < 2L) {
      loo_vals <- rep.int(global_mean, n_rows)
    } else {
      fg_n <- as.numeric(tabulate(f_dense[has_y], nbins = K))
      fg_sum <- numeric(K)
      nz_f <- which(fg_n > 0.0)
      if (length(nz_f) > 0L) {
        rs_f <- rowsum.default(y_clean[has_y], f_dense[has_y], reorder = TRUE)
        fg_sum[nz_f] <- rs_f[, 1L]
      }
      tot_n <- sum(fg_n)
      tot_sum <- sum(fg_sum)
      g_oof <- ifelse(tot_n - fg_n > 0.0, (tot_sum - fg_sum) / (tot_n - fg_n), global_mean)
      g_oof[!is.finite(g_oof)] <- global_mean

      # Bin-level OOF matrix [max_b0 x K] (max_b0 <= 33)
      b_cell <- (f_dense - 1L) * max_b0 + b_slot_all
      b_cell_obs <- b_cell[has_y]
      Mb_n <- matrix(as.numeric(tabulate(b_cell_obs, nbins = max_b0 * K)), nrow = max_b0, ncol = K)
      Mb_sum <- matrix(0.0, nrow = max_b0, ncol = K)
      nz_bc <- which(Mb_n > 0.0)
      if (length(nz_bc) > 0L) {
        rs_bc <- rowsum.default(y_clean[has_y], b_cell_obs, reorder = TRUE)
        Mb_sum[nz_bc] <- rs_bc[, 1L]
      }
      oof_b_n <- pmax(0.0, bin_n - Mb_n)
      oof_b_sum <- bin_sum - Mb_sum
      gb_mat <- matrix(rep(g_oof, each = max_b0), nrow = max_b0, ncol = K)
      bin_oof_mat <- ifelse(
        oof_b_n > 0.0,
        (oof_b_sum + smoothing * gb_mat) / (oof_b_n + smoothing),
        gb_mat
      )
      bin_oof_mat[!is.finite(bin_oof_mat)] <- gb_mat[!is.finite(bin_oof_mat)]

      # Singleton exact values (tot_app == 1) have exact oof_n == 0 -> oof_val == bin_oof!
      row_bin_oof <- bin_oof_mat[b_cell]
      loo_vals <- row_bin_oof

      tot_app <- tabulate(ex_codes, nbins = G_ex)
      rep_groups <- which(tot_app >= 2L)
      if (length(rep_groups) > 0L) {
        G_rep <- length(rep_groups)
        rep_map <- integer(G_ex)
        rep_map[rep_groups] <- seq_len(G_rep)
        rc_all <- rep_map[ex_codes]
        in_rep <- which(rc_all > 0L)
        rc_sub <- rc_all[in_rep]
        fd_sub <- f_dense[in_rep]
        hy_sub <- has_y[in_rep]

        if (as.double(G_rep) * as.double(K) <= 1000000.0) {
          ecell <- (fd_sub - 1L) * G_rep + rc_sub
          ecell_obs <- if (all(hy_sub)) ecell else ecell[hy_sub]
          Me_n <- matrix(as.numeric(tabulate(ecell_obs, nbins = G_rep * K)), nrow = G_rep, ncol = K)
          Me_sum <- matrix(0.0, nrow = G_rep, ncol = K)
          nz_ec <- which(Me_n > 0.0)
          if (length(nz_ec) > 0L) {
            y_sub_obs <- if (all(hy_sub)) y_clean[in_rep] else y_clean[in_rep][hy_sub]
            rs_ec <- rowsum.default(y_sub_obs, ecell_obs, reorder = TRUE)
            Me_sum[nz_ec] <- rs_ec[, 1L]
          }
          oof_e_n <- pmax(0.0, ex_n[rep_groups] - Me_n)
          oof_e_sum <- ex_sum[rep_groups] - Me_sum
          row_oe_n <- oof_e_n[ecell]
          row_oe_sum <- oof_e_sum[ecell]
          loo_vals[in_rep] <- (row_oe_sum + smoothing * row_bin_oof[in_rep]) / (row_oe_n + smoothing)
        } else {
          dt_e <- data.table::data.table(
            g = rc_sub,
            f = fd_sub,
            y_clean = y_clean[in_rep],
            y_obs = as.integer(hy_sub)
          )
          ef_st <- dt_e[, .(fe_sum = sum(y_clean), fe_n = sum(y_obs)), by = .(g, f)]
          rep_ex_n <- ex_n[rep_groups]
          rep_ex_sum <- ex_sum[rep_groups]
          ef_st[, `:=`(
            oof_sum = rep_ex_sum[g] - fe_sum,
            oof_n   = pmax(0.0, rep_ex_n[g] - fe_n)
          )]
          joined <- ef_st[dt_e[, .(g, f)], on = .(g, f)]
          loo_vals[in_rep] <- (joined$oof_sum + smoothing * row_bin_oof[in_rep]) / (joined$oof_n + smoothing)
        }
      }
    }
    loo_vals[!is.finite(loo_vals)] <- global_mean

    list(
      mapping = mapping,
      na_smoothed = na_smoothed,
      breaks = breaks,
      bin_smoothed = bin_smoothed,
      global_mean = global_mean,
      valid = TRUE,
      loo_train = loo_vals
    )
  },
  apply_func = function(data, gene, state) {
    n_out <- nrow(data)
    if (n_out == 0L) return(numeric(0))
    g_mean <- if (!is.null(state) && !is.null(state$global_mean) && is.finite(state$global_mean)) state$global_mean else 0.0
    if (is.null(state) || !isTRUE(state$valid) || is.null(state$bin_smoothed)) {
      return(rep(g_mean, n_out))
    }

    raw_x <- data[[gene$input_cols[1L]]]
    x <- if (is.numeric(raw_x)) as.numeric(raw_x) else suppressWarnings(as.numeric(as.character(raw_x)))
    fin_x <- is.finite(x)

    b_idx <- integer(n_out)
    if (any(fin_x)) {
      if (!is.null(state$breaks) && length(state$breaks) >= 2L) {
        b_idx[fin_x] <- findInterval(x[fin_x], state$breaks, all.inside = TRUE)
      } else {
        b_idx[fin_x] <- 1L
      }
    }
    slots <- pmin(pmax(b_idx + 1L, 1L), length(state$bin_smoothed))
    res <- as.numeric(state$bin_smoothed[slots])
    if (!is.null(state$na_smoothed) && is.finite(state$na_smoothed) && !all(fin_x)) {
      res[!fin_x] <- state$na_smoothed
    }
    res[!is.finite(res)] <- g_mean

    if (is.null(state$mapping) || nrow(state$mapping) == 0L) {
      return(res)
    }

    # Numeric-keyed lookup (with legacy character x_key fallback for old serialized states)
    if ("x_num" %in% names(state$mapping)) {
      if (any(fin_x)) {
        xv_fin <- signif(x[fin_x], 12) + 0.0
        idx <- match(xv_fin, state$mapping$x_num)
        hit <- !is.na(idx)
        if (any(hit)) {
          mapped_v <- state$mapping$smoothed[idx[hit]]
          ok_v <- is.finite(mapped_v)
          if (any(ok_v)) {
            fin_pos <- which(fin_x)
            res[fin_pos[hit][ok_v]] <- mapped_v[ok_v]
          }
        }
      }
      return(as.numeric(res))
    }

    x_key <- rep(".__NA__", n_out)
    if (any(fin_x)) {
      x_key[fin_x] <- as.character(signif(x[fin_x], 12))
    }
    idx_leg <- match(x_key, state$mapping$x_key)
    hit_leg <- !is.na(idx_leg)
    if (any(hit_leg)) {
      mv <- state$mapping$smoothed[idx_leg[hit_leg]]
      ok_v <- is.finite(mv)
      if (any(ok_v)) res[which(hit_leg)[ok_v]] <- mv[ok_v]
    }
    as.numeric(res)
  },
  name_generator = function(gene) .gene_col_name(gene, "nte")
)

# Mixed-Type Pairwise Joint Target Encoding (cat x cat, cat x num, num x num)
evo_transformers$pair_target_encode <- create_transformer(
  name = "pair_target_encode",
  type = "supervised_binary",
  input_type = "any",
  output_type = "numeric",
  fit_func = function(data, gene, target_col) {
    cols <- gene$input_cols
    if (length(cols) < 2L) {
      return(list(valid = FALSE, global_mean = 0, loo_train = NULL))
    }
    d1 <- .fit_col_discretizer(data[[cols[1L]]])
    d2 <- .fit_col_discretizer(data[[cols[2L]]])
    c1 <- .apply_col_code_discretizer(data[[cols[1L]]], d1)
    c2 <- .apply_col_code_discretizer(data[[cols[2L]]], d2)
    te_state <- .fit_joint_codes_mean_te(
      c1, c2, d2$M, data[[target_col]],
      smoothing = .resolve_te_smoothing(gene, 10.0),
      data = data
    )
    loo_train <- te_state$loo_train
    te_state$loo_train <- NULL
    list(
      d1 = d1,
      d2 = d2,
      te = te_state,
      valid = !isTRUE(te_state$valid == FALSE),
      global_mean = te_state$global_mean,
      loo_train = loo_train
    )
  },
  apply_func = function(data, gene, state) {
    n_out <- nrow(data)
    if (n_out == 0L) return(numeric(0))
    if (is.null(state) || !isTRUE(state$valid) || is.null(state$te) || length(gene$input_cols) < 2L) {
      g_mean <- if (!is.null(state) && !is.null(state$global_mean) && is.finite(state$global_mean)) state$global_mean else 0.0
      return(rep(g_mean, n_out))
    }
    cols <- gene$input_cols
    if (!is.null(state$te$m2) && "j_id" %in% names(state$te$mapping)) {
      c1 <- .apply_col_code_discretizer(data[[cols[1L]]], state$d1)
      c2 <- .apply_col_code_discretizer(data[[cols[2L]]], state$d2)
      return(.apply_joint_codes_mean_te(c1, c2, state$te))
    }
    k1 <- .apply_col_discretizer(data[[cols[1L]]], state$d1)
    k2 <- .apply_col_discretizer(data[[cols[2L]]], state$d2)
    .apply_smoothed_mean_te(paste0(k1, "___", k2), state$te, key_col = "x_joint")
  },
  name_generator = function(gene) .gene_col_name(gene, "pte2")
)

# Target Standard Deviation Encoding (with out-of-fold SD on training data)
evo_transformers$target_sd_encode <- create_transformer(
  name = "target_sd_encode",
  type = "supervised_unary",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col) {
    y <- .normalize_target_for_encoding(data[[target_col]])
    has_y <- if (!is.null(y)) (!is.na(y) & is.finite(y)) else logical(0)
    if (is.null(y) || !any(has_y)) {
      return(list(mapping = NULL, global_sd = 0, valid = FALSE))
    }

    y_fin <- y[has_y]
    global_mean <- mean(y_fin)
    if (!is.finite(global_mean)) global_mean <- 0.0
    global_sd <- .safe_sd(y_fin)

    enc <- .encode_cat_codes(data[[gene$input_cols[1]]])
    G <- length(enc$keys)
    if (G == 0L) {
      return(list(mapping = NULL, global_sd = global_sd, valid = FALSE))
    }

    smoothing <- .resolve_te_smoothing(gene, 10.0)
    y_c <- as.numeric(y) - global_mean
    y_c[!has_y] <- 0.0
    y_c2 <- y_c * y_c

    c_obs <- enc$codes[has_y]
    cat_n <- as.numeric(tabulate(c_obs, nbins = G))
    cat_s1 <- numeric(G)
    cat_s2 <- numeric(G)
    nz <- which(cat_n > 0.0)
    if (length(nz) > 0L) {
      rs <- rowsum.default(cbind(y_c[has_y], y_c2[has_y]), c_obs, reorder = TRUE)
      cat_s1[nz] <- rs[, 1L]
      cat_s2[nz] <- rs[, 2L]
    }

    raw_sd <- ifelse(
      cat_n >= 2.0,
      sqrt(pmax(0.0, (cat_s2 - (cat_s1 * cat_s1) / pmax(1.0, cat_n)) / pmax(1.0, cat_n - 1.0))),
      global_sd
    )
    smoothed_vals <- (cat_n * raw_sd + smoothing * global_sd) / (cat_n + smoothing)
    smoothed_vals[!is.finite(smoothed_vals)] <- global_sd

    mapping <- data.table::data.table(x = enc$keys, smoothed = smoothed_vals)
    data.table::setkey(mapping, x)

    folds <- .make_oof_folds(y, data = data)
    u_f <- sort(unique(folds))
    K <- length(u_f)
    f_dense <- if (identical(u_f, seq_len(K))) folds else match(folds, u_f)

    if (K < 2L) {
      loo_vals <- rep.int(global_sd, length(y))
    } else {
      # O(K) exact out-of-fold global SD from shifted moments (zero N-length fold vector copies)
      fg_n <- as.numeric(tabulate(f_dense[has_y], nbins = K))
      fg_s1 <- numeric(K)
      fg_s2 <- numeric(K)
      nz_f <- which(fg_n > 0.0)
      if (length(nz_f) > 0L) {
        rs_f <- rowsum.default(cbind(y_c[has_y], y_c2[has_y]), f_dense[has_y], reorder = TRUE)
        fg_s1[nz_f] <- rs_f[, 1L]
        fg_s2[nz_f] <- rs_f[, 2L]
      }
      tot_n <- sum(fg_n)
      tot_s1 <- sum(fg_s1)
      tot_s2 <- sum(fg_s2)
      gn_oof <- tot_n - fg_n
      gs1_oof <- tot_s1 - fg_s1
      gs2_oof <- tot_s2 - fg_s2
      g_sd_oof <- ifelse(
        gn_oof >= 2.0,
        sqrt(pmax(0.0, (gs2_oof - (gs1_oof * gs1_oof) / pmax(1.0, gn_oof)) / pmax(1.0, gn_oof - 1.0))),
        global_sd
      )
      g_sd_oof[!is.finite(g_sd_oof)] <- global_sd

      tot_app <- tabulate(enc$codes, nbins = G)
      rep_groups <- which(tot_app >= 2L)
      loo_vals <- g_sd_oof[f_dense]

      if (length(rep_groups) > 0L) {
        G_rep <- length(rep_groups)
        rep_map <- integer(G)
        rep_map[rep_groups] <- seq_len(G_rep)
        rc_all <- rep_map[enc$codes]
        in_rep <- which(rc_all > 0L)
        rc_sub <- rc_all[in_rep]
        fd_sub <- f_dense[in_rep]
        hy_sub <- has_y[in_rep]

        if (as.double(G_rep) * as.double(K) <= 1000000.0) {
          cell <- (fd_sub - 1L) * G_rep + rc_sub
          cell_obs <- if (all(hy_sub)) cell else cell[hy_sub]
          M_n <- matrix(as.numeric(tabulate(cell_obs, nbins = G_rep * K)), nrow = G_rep, ncol = K)
          M_s1 <- matrix(0.0, nrow = G_rep, ncol = K)
          M_s2 <- matrix(0.0, nrow = G_rep, ncol = K)
          nz_c <- which(M_n > 0.0)
          if (length(nz_c) > 0L) {
            yc_sub <- if (all(hy_sub)) y_c[in_rep] else y_c[in_rep][hy_sub]
            yc2_sub <- if (all(hy_sub)) y_c2[in_rep] else y_c2[in_rep][hy_sub]
            rs_c <- rowsum.default(cbind(yc_sub, yc2_sub), cell_obs, reorder = TRUE)
            M_s1[nz_c] <- rs_c[, 1L]
            M_s2[nz_c] <- rs_c[, 2L]
          }
          oof_n <- pmax(0.0, cat_n[rep_groups] - M_n)
          oof_s1 <- cat_s1[rep_groups] - M_s1
          oof_s2 <- cat_s2[rep_groups] - M_s2
          g_mat <- matrix(rep(g_sd_oof, each = G_rep), nrow = G_rep, ncol = K)
          sd_oof <- ifelse(
            oof_n >= 2.0,
            sqrt(pmax(0.0, (oof_s2 - (oof_s1 * oof_s1) / pmax(1.0, oof_n)) / pmax(1.0, oof_n - 1.0))),
            g_mat
          )
          oof_mat <- (oof_n * sd_oof + smoothing * g_mat) / (oof_n + smoothing)
          loo_vals[in_rep] <- oof_mat[cell]
        } else {
          dt_f <- data.table::data.table(
            g = rc_sub,
            f = fd_sub,
            yc_clean = y_c[in_rep],
            y_obs = as.integer(hy_sub)
          )
          f_stats <- dt_f[, .(
            f_s1 = sum(yc_clean),
            f_s2 = sum(yc_clean * yc_clean),
            f_n  = sum(y_obs)
          ), by = .(g, f)]
          rep_n <- cat_n[rep_groups]
          rep_s1 <- cat_s1[rep_groups]
          rep_s2 <- cat_s2[rep_groups]
          f_stats[, `:=`(
            oof_n    = pmax(0.0, rep_n[g] - f_n),
            oof_s1   = rep_s1[g] - f_s1,
            oof_s2   = rep_s2[g] - f_s2,
            g_sd_oof = g_sd_oof[f]
          )]
          f_stats[, sd_oof := ifelse(
            oof_n >= 2.0,
            sqrt(pmax(0.0, (oof_s2 - (oof_s1 * oof_s1) / pmax(1.0, oof_n)) / pmax(1.0, oof_n - 1.0))),
            g_sd_oof
          )]
          f_stats[, oof_val := (oof_n * sd_oof + smoothing * g_sd_oof) / (oof_n + smoothing)]
          loo_vals[in_rep] <- f_stats[dt_f[, .(g, f)], on = .(g, f)]$oof_val
        }
      }
      loo_vals[!is.finite(loo_vals)] <- global_sd
    }

    list(mapping = mapping, global_sd = global_sd, loo_train = loo_vals)
  },
  apply_func = function(data, gene, state) {
    if (is.null(state) || isTRUE(state$valid == FALSE) || is.null(state$mapping)) {
      return(rep(0, nrow(data)))
    }
    .apply_cat_mapping_lookup(data[[gene$input_cols[1]]], state$mapping, val_col = "smoothed", default_val = state$global_sd, key_col = "x")
  },
  name_generator = function(gene) .gene_col_name(gene, "tsd")
)

.knn_dedup_coords <- function(X_query, y_clean, max_ref) {
  coord_cols <- paste0(".__c", seq_len(ncol(X_query)))
  dt_u <- data.table::as.data.table(X_query)
  data.table::setnames(dt_u, coord_cols)
  dt_u[, .y := y_clean]
  u_stats <- dt_u[, .(.cnt = .N, .sum_y = sum(.y)), by = coord_cols]
  M <- nrow(u_stats)
  if (M > max_ref) {
    ref_idx <- unique(as.integer(round(seq(1L, M, length.out = max_ref))))
    u_stats <- u_stats[ref_idx]
  }
  U_mat <- as.matrix(u_stats[, coord_cols, with = FALSE])
  storage.mode(U_mat) <- "double"
  cnt <- u_stats$.cnt
  list(u_ref = U_mat, ref_cnt = cnt, ref_mean = u_stats$.sum_y / cnt, M = M)
}

.knn_query_weighted_mean <- function(u_ref, ref_cnt, ref_mean, X_query, k_eff, g_mean) {
  n_out <- nrow(X_query)
  if (n_out == 0L) return(numeric(0))
  n_ref <- nrow(u_ref)
  if (n_ref == 0L || k_eff < 1L) return(rep(g_mean, n_out))
  if (n_ref == 1L) {
    res <- rep((k_eff * ref_mean[1L] + 2.0 * g_mean) / (k_eff + 2.0), n_out)
    res[!is.finite(res)] <- g_mean
    return(as.numeric(res))
  }
  k_q <- min(as.integer(k_eff), n_ref)
  nn_res <- tryCatch(quitefastmst::knn_euclid(u_ref, k = k_q, Y = X_query), error = function(e) NULL)
  if (is.null(nn_res) || is.null(nn_res$nn.index)) {
    return(rep(g_mean, n_out))
  }
  nn_idx <- matrix(nn_res$nn.index, nrow = n_out, ncol = k_q)
  if (all(ref_cnt == 1L)) {
    y_neighbors <- matrix(ref_mean[nn_idx], nrow = n_out, ncol = k_q)
    mean_nn <- rowMeans(y_neighbors)
  } else {
    rem_vec <- rep(as.numeric(k_eff), n_out)
    acc_sum <- numeric(n_out)
    acc_cnt <- numeric(n_out)
    for (j in seq_len(k_q)) {
      idx_j <- nn_idx[, j]
      w <- pmin(rem_vec, ref_cnt[idx_j])
      acc_sum <- acc_sum + w * ref_mean[idx_j]
      acc_cnt <- acc_cnt + w
      rem_vec <- rem_vec - w
      if (all(rem_vec <= 0)) break
    }
    mean_nn <- ifelse(acc_cnt > 0, acc_sum / acc_cnt, g_mean)
  }
  res <- (k_eff * mean_nn + 2.0 * g_mean) / (k_eff + 2.0)
  res[!is.finite(res)] <- g_mean
  as.numeric(res)
}

# k-Nearest Neighbors Target Encoding
evo_transformers$knn_target_encode <- create_transformer(
  name = "knn_target_encode",
  type = "supervised_multivariate",
  input_type = "numeric",
  output_type = "numeric",
  fit_func = function(data, gene, target_col) {
    input_cols <- gene$input_cols
    y <- .normalize_target_for_encoding(data[[target_col]])
    valid_y <- if (!is.null(y)) (!is.na(y) & is.finite(y)) else logical(0)
    n_valid_y <- sum(valid_y)
    if (is.null(y) || n_valid_y < 2L) {
      return(list(valid = FALSE, global_mean = 0.0, loo_train = NULL))
    }
    global_mean <- mean(y[valid_y])
    if (!is.finite(global_mean)) global_mean <- 0.0

    X <- .extract_numeric_matrix(data, input_cols)
    mu <- colMeans(X[valid_y, , drop = FALSE], na.rm = TRUE)
    sigma <- vapply(seq_len(ncol(X)), function(j) .safe_sd(X[valid_y, j]), numeric(1L))
    names(sigma) <- input_cols
    valid_cols <- !is.na(sigma) & is.finite(sigma) & sigma >= 1e-8
    if (!any(valid_cols)) {
      return(list(valid = FALSE, global_mean = global_mean, loo_train = NULL))
    }
    sigma[!valid_cols] <- 1.0
    mu[is.na(mu) | !is.finite(mu)] <- 0.0

    X_scaled <- .fast_extract_and_scale(data, input_cols, stats = list(mu = mu, sigma = sigma))$X
    X_query <- if (ncol(X_scaled) == 1L) cbind(X_scaled, 0.0) else X_scaled

    N <- nrow(X_query)
    if (N < 2L) {
      return(list(valid = FALSE, global_mean = global_mean, loo_train = NULL))
    }

    # Build reference neighbors strictly from rows with observed finite target y
    max_ref <- max(2L, as.integer(getOption("evoFE.max_clustering_size", 20000L)))
    full_ref <- .knn_dedup_coords(X_query[valid_y, , drop = FALSE], as.numeric(y[valid_y]), max_ref = max_ref)
    if (full_ref$M < 2L) {
      return(list(valid = FALSE, global_mean = global_mean, loo_train = NULL))
    }

    k_req <- if (!is.null(gene$params$k)) as.integer(gene$params$k) else 5L
    k_eff <- max(1L, min(k_req, n_valid_y - 1L))

    # Strict out-of-fold KNN reference construction per fold prevents same-fold / same-group / same-block leakage
    folds <- .make_oof_folds(y, data = data)
    u_f <- sort(unique(folds))
    loo_vals <- rep(global_mean, N)
    if (length(u_f) >= 2L) {
      for (fk in u_f) {
        in_k <- which(folds == fk)
        tr_k <- which(folds != fk & valid_y)
        if (length(tr_k) == 0L) next
        y_tr_k <- as.numeric(y[tr_k])
        g_oof_k <- mean(y_tr_k)
        if (!is.finite(g_oof_k)) g_oof_k <- global_mean
        ref_k <- .knn_dedup_coords(X_query[tr_k, , drop = FALSE], y_tr_k, max_ref = max_ref)
        k_fk <- max(1L, min(k_eff, length(tr_k)))
        loo_vals[in_k] <- .knn_query_weighted_mean(
          ref_k$u_ref, ref_k$ref_cnt, ref_k$ref_mean,
          X_query[in_k, , drop = FALSE], k_fk, g_oof_k
        )
      }
    }
    loo_vals[!is.finite(loo_vals)] <- global_mean

    list(
      valid = TRUE,
      u_ref = full_ref$u_ref,
      ref_cnt = full_ref$ref_cnt,
      ref_mean = full_ref$ref_mean,
      mu = mu,
      sigma = sigma,
      k = k_eff,
      global_mean = global_mean,
      loo_train = loo_vals
    )
  },
  apply_func = function(data, gene, state) {
    n_out <- nrow(data)
    if (n_out == 0L) return(numeric(0))
    g_mean <- if (!is.null(state) && !is.null(state$global_mean) && is.finite(state$global_mean)) state$global_mean else 0.0
    if (is.null(state) || isTRUE(state$valid == FALSE) || is.null(state$u_ref)) {
      return(rep(g_mean, n_out))
    }
    X_scaled <- .fast_extract_and_scale(data, gene$input_cols, stats = state)$X
    X_query <- if (ncol(X_scaled) == 1L) cbind(X_scaled, 0.0) else X_scaled

    .knn_query_weighted_mean(state$u_ref, state$ref_cnt, state$ref_mean, X_query, state$k, g_mean)
  },
  name_generator = function(gene) .gene_col_name(gene, "knnte")
)

.build_ridge_basis <- function(X_sub, mu_k, sigma_k, degree) {
  Z <- sweep(sweep(X_sub, 2L, mu_k, "-"), 2L, sigma_k, "/")
  Z[!is.finite(Z)] <- 0.0
  Z <- pmin(pmax(Z, -10.0), 10.0)
  if (identical(as.integer(degree), 2L)) {
    cbind(Z, (Z * Z - 1.0) * sqrt(0.5))
  } else {
    Z
  }
}

# Closed-Form Hat-Matrix Leave-One-Out Ridge Target Encoding (linear / quadratic)
evo_transformers$ridge_oof_encode <- create_transformer(
  name = "ridge_oof_encode",
  type = "supervised_multivariate",
  input_type = "numeric",
  output_type = "numeric",
  fit_func = function(data, gene, target_col) {
    input_cols <- gene$input_cols
    y <- .normalize_target_for_encoding(data[[target_col]])
    if (is.null(y)) {
      return(list(valid = FALSE, global_mean = 0.0, loo_train = NULL))
    }
    valid_y <- !is.na(y) & is.finite(y)
    if (sum(valid_y) < 4L) {
      return(list(valid = FALSE, global_mean = 0.0, loo_train = NULL))
    }
    y_fit <- y[valid_y]
    global_mean <- mean(y_fit)
    if (!is.finite(global_mean)) global_mean <- 0.0
    if (.safe_sd(y_fit) < 1e-12) {
      return(list(valid = FALSE, global_mean = global_mean, loo_train = NULL))
    }

    X <- .extract_numeric_matrix(data, input_cols)
    X_fit <- X[valid_y, , drop = FALSE]
    mu <- colMeans(X_fit, na.rm = TRUE)
    sigma <- vapply(seq_len(ncol(X_fit)), function(j) .safe_sd(X_fit[, j]), numeric(1L))
    keep_cols <- which(!is.na(sigma) & is.finite(sigma) & sigma >= 1e-8)
    if (length(keep_cols) == 0L) {
      return(list(valid = FALSE, global_mean = global_mean, loo_train = NULL))
    }
    mu_k <- as.numeric(mu[keep_cols])
    sigma_k <- as.numeric(sigma[keep_cols])

    lambda <- if (!is.null(gene$params$lambda) && is.numeric(gene$params$lambda) &&
                  is.finite(gene$params$lambda) && gene$params$lambda > 0) {
      as.numeric(gene$params$lambda)
    } else {
      1.0
    }
    degree <- if (!is.null(gene$params$degree)) as.integer(gene$params$degree) else 1L

    B_all <- .build_ridge_basis(X[, keep_cols, drop = FALSE], mu_k, sigma_k, degree)
    B_fit_raw <- B_all[valid_y, , drop = FALSE]
    phi_mean <- as.numeric(colMeans(B_fit_raw))
    Phi_all <- sweep(B_all, 2L, phi_mean, "-")
    Phi_fit <- Phi_all[valid_y, , drop = FALSE]

    d <- ncol(Phi_fit)
    # Include an unpenalized intercept column so OOF downdate yields the exact OOF intercept and slopes
    Phi_aug <- cbind(1.0, Phi_fit)
    P_diag <- diag(c(0.0, rep(lambda, d)), nrow = d + 1L, ncol = d + 1L)
    XtX_fit <- crossprod(Phi_aug)
    Xty_fit <- crossprod(Phi_aug, y_fit)
    A <- XtX_fit + P_diag
    R_chol <- tryCatch(chol(A), error = function(e) NULL)
    if (is.null(R_chol)) {
      return(list(valid = FALSE, global_mean = global_mean, loo_train = NULL))
    }
    theta <- as.numeric(chol2inv(R_chol) %*% Xty_fit)
    intercept <- theta[1L]
    beta <- theta[-1L]

    # K-fold OOF predictions (follows existing CV/MetaCV folds when attached)
    all_folds <- .make_oof_folds(y, data = data)
    u_f <- sort(unique(all_folds[valid_y]))
    loo_vals <- rep.int(global_mean, nrow(X))
    if (length(u_f) >= 2L) {
      Phi_all_aug <- cbind(1.0, Phi_all)
      folds_fit <- all_folds[valid_y]
      n_fit <- length(y_fit)
      for (fk in u_f) {
        in_fit_k <- which(folds_fit == fk)
        in_all_k <- which(all_folds == fk)
        n_oof <- n_fit - length(in_fit_k)
        if (n_oof < 1L) next
        Phi_k <- Phi_aug[in_fit_k, , drop = FALSE]
        A_k <- (XtX_fit - crossprod(Phi_k)) + P_diag
        Xty_k <- Xty_fit - crossprod(Phi_k, y_fit[in_fit_k])
        theta_k <- tryCatch({
          Rk <- chol(A_k)
          as.numeric(chol2inv(Rk) %*% Xty_k)
        }, error = function(e) {
          Phi_oof <- Phi_aug[-in_fit_k, , drop = FALSE]
          Ak2 <- crossprod(Phi_oof) + P_diag
          Rk2 <- tryCatch(chol(Ak2), error = function(e2) NULL)
          if (is.null(Rk2)) theta else as.numeric(chol2inv(Rk2) %*% crossprod(Phi_oof, y_fit[-in_fit_k]))
        })
        loo_vals[in_all_k] <- as.numeric(Phi_all_aug[in_all_k, , drop = FALSE] %*% theta_k)
      }
    }

    is_bin <- all(y_fit == 0.0 | y_fit == 1.0)
    clip_bounds <- if (is_bin) {
      c(0.0, 1.0)
    } else {
      s_y <- .safe_sd(y_fit)
      c(min(y_fit) - s_y, max(y_fit) + s_y)
    }
    loo_vals <- pmin(pmax(loo_vals, clip_bounds[1L]), clip_bounds[2L])
    loo_vals[!is.finite(loo_vals)] <- global_mean

    list(
      valid = TRUE,
      keep_cols = keep_cols,
      mu = mu_k,
      sigma = sigma_k,
      phi_mean = phi_mean,
      degree = degree,
      lambda = lambda,
      intercept = intercept,
      beta = beta,
      clip_bounds = clip_bounds,
      global_mean = global_mean,
      loo_train = loo_vals
    )
  },
  apply_func = function(data, gene, state) {
    n_out <- nrow(data)
    if (n_out == 0L) return(numeric(0))
    g_mean <- if (!is.null(state) && !is.null(state$global_mean) && is.finite(state$global_mean)) state$global_mean else 0.0
    if (is.null(state) || isTRUE(state$valid == FALSE) || is.null(state$beta) || is.null(state$keep_cols)) {
      return(rep(g_mean, n_out))
    }
    input_cols <- gene$input_cols
    X <- .extract_numeric_matrix(data, input_cols[state$keep_cols])
    B_new <- .build_ridge_basis(X, state$mu, state$sigma, state$degree)
    Phi_new <- sweep(B_new, 2L, state$phi_mean, "-")
    intercept_val <- if (!is.null(state$intercept) && is.finite(state$intercept)) state$intercept else g_mean
    preds <- intercept_val + as.numeric(Phi_new %*% state$beta)
    if (!is.null(state$clip_bounds) && length(state$clip_bounds) == 2L) {
      preds <- pmin(pmax(preds, state$clip_bounds[1L]), state$clip_bounds[2L])
    }
    preds[!is.finite(preds)] <- g_mean
    preds
  },
  name_generator = function(gene) .gene_col_name(gene, "rdgte")
)

evo_transformers$lgb_oof_encode <- create_transformer(
  name = "lgb_oof_encode",
  type = "supervised_multivariate",
  input_type = "numeric",
  output_type = "numeric",
  fit_func = function(data, gene, target_col) {
    input_cols <- gene$input_cols
    y <- .normalize_target_for_encoding(data[[target_col]])
    if (is.null(y)) {
      return(list(valid = FALSE, global_mean = 0.0, loo_train = NULL))
    }
    valid_y <- !is.na(y) & is.finite(y)
    if (sum(valid_y) < 20L || !requireNamespace("lightgbm", quietly = TRUE)) {
      gm <- if (any(valid_y)) mean(y[valid_y]) else 0.0
      return(list(valid = FALSE, global_mean = if (is.finite(gm)) gm else 0.0, loo_train = NULL))
    }
    y_fit <- y[valid_y]
    global_mean <- mean(y_fit)
    if (!is.finite(global_mean)) global_mean <- 0.0
    if (.safe_sd(y_fit) < 1e-12) {
      return(list(valid = FALSE, global_mean = global_mean, loo_train = NULL))
    }

    X_all <- .extract_numeric_matrix(data, input_cols)
    X_fit <- X_all[valid_y, , drop = FALSE]
    sigma <- vapply(seq_len(ncol(X_fit)), function(j) .safe_sd(X_fit[, j]), numeric(1L))
    keep_cols <- which(!is.na(sigma) & is.finite(sigma) & sigma >= 1e-8)
    if (length(keep_cols) == 0L) {
      return(list(valid = FALSE, global_mean = global_mean, loo_train = NULL))
    }
    X_all_k <- X_all[, keep_cols, drop = FALSE]
    X_fit_k <- X_fit[, keep_cols, drop = FALSE]
    n_fit <- nrow(X_fit_k)

    max_d <- if (!is.null(gene$params$max_depth)) as.integer(gene$params$max_depth) else 3L
    nrounds <- if (!is.null(gene$params$nrounds)) as.integer(gene$params$nrounds) else 40L
    is_bin <- all(y_fit == 0.0 | y_fit == 1.0)
    n_th <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
    lgb_params <- list(
      objective = if (is_bin) "binary" else "regression",
      boosting_type = "gbdt",
      learning_rate = 0.05,
      max_depth = max(2L, min(4L, max_d)),
      num_leaves = min(15L, as.integer(2L^max(2L, min(4L, max_d)))),
      min_data_in_leaf = max(8L, min(64L, as.integer(n_fit %/% 25L))),
      lambda_l2 = 5.0,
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

    fit_one_lgb <- function(xm, ym) {
      dtr <- lightgbm::lgb.Dataset(data = xm, label = ym, free_raw_data = TRUE)
      tryCatch(
        lightgbm::lgb.train(
          params = lgb_params,
          data = dtr,
          nrounds = max(10L, min(80L, nrounds)),
          verbose = -1L
        ),
        error = function(e) NULL
      )
    }

    full_mod <- fit_one_lgb(X_fit_k, y_fit)
    if (is.null(full_mod)) {
      return(list(valid = FALSE, global_mean = global_mean, loo_train = NULL))
    }

    all_folds <- .make_oof_folds(y, data = data)
    u_f <- sort(unique(all_folds[valid_y]))
    loo_vals <- rep.int(global_mean, nrow(X_all_k))
    if (length(u_f) >= 2L) {
      folds_fit <- all_folds[valid_y]
      for (fk in u_f) {
        in_fit_k <- which(folds_fit == fk)
        in_all_k <- which(all_folds == fk)
        if (length(in_fit_k) >= n_fit - 10L) next
        mod_k <- fit_one_lgb(X_fit_k[-in_fit_k, , drop = FALSE], y_fit[-in_fit_k])
        if (!is.null(mod_k)) {
          pk <- tryCatch(
            as.numeric(stats::predict(mod_k, X_all_k[in_all_k, , drop = FALSE], params = list(num_threads = n_th))),
            error = function(e) rep.int(global_mean, length(in_all_k))
          )
          loo_vals[in_all_k] <- pk
        }
      }
    }

    clip_bounds <- if (is_bin) {
      c(0.0, 1.0)
    } else {
      s_y <- .safe_sd(y_fit)
      c(min(y_fit) - s_y, max(y_fit) + s_y)
    }
    loo_vals <- pmin(pmax(loo_vals, clip_bounds[1L]), clip_bounds[2L])
    loo_vals[!is.finite(loo_vals)] <- global_mean
    mod_str <- tryCatch(full_mod$save_model_to_string(), error = function(e) NULL)

    list(
      valid = TRUE,
      keep_cols = keep_cols,
      model = full_mod,
      model_str = mod_str,
      clip_bounds = clip_bounds,
      global_mean = global_mean,
      loo_train = loo_vals
    )
  },
  apply_func = function(data, gene, state) {
    n_out <- nrow(data)
    if (n_out == 0L) return(numeric(0))
    g_mean <- if (!is.null(state) && !is.null(state$global_mean) && is.finite(state$global_mean)) state$global_mean else 0.0
    if (is.null(state) || isTRUE(state$valid == FALSE) || is.null(state$keep_cols) ||
        !requireNamespace("lightgbm", quietly = TRUE)) {
      return(rep(g_mean, n_out))
    }
    X_new <- .extract_numeric_matrix(data, gene$input_cols[state$keep_cols])
    n_th <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
    mod <- state$model
    preds <- tryCatch(
      as.numeric(stats::predict(mod, X_new, params = list(num_threads = n_th))),
      error = function(e) {
        if (!is.null(state$model_str) && nzchar(state$model_str)) {
          mod_r <- tryCatch(lightgbm::lgb.load(model_str = state$model_str), error = function(e2) NULL)
          if (!is.null(mod_r)) {
            return(as.numeric(stats::predict(mod_r, X_new, params = list(num_threads = n_th))))
          }
        }
        rep.int(g_mean, n_out)
      }
    )
    if (!is.null(state$clip_bounds) && length(state$clip_bounds) == 2L) {
      preds <- pmin(pmax(preds, state$clip_bounds[1L]), state$clip_bounds[2L])
    }
    preds[!is.finite(preds)] <- g_mean
    preds
  },
  name_generator = function(gene) .gene_col_name(gene, "lgbte")
)
