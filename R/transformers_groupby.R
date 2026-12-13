# Group-by aggregation transformers (categorical x numeric).
# Split out of transformers.R; loaded after it (alphabetical file order).

.prep_groupby_num <- function(raw_n) {
  v <- .to_numeric(raw_n)
  bad <- !is.finite(v)
  if (any(bad)) v[bad] <- NA_real_
  v
}

.lookup_groupby_vec <- function(raw_x, keys, vals, def_val) {
  n_out <- length(raw_x)
  if (n_out == 0L) return(numeric(0))
  def_num <- if (length(def_val) == 1L && is.finite(def_val)) as.numeric(def_val) else 0.0
  if (is.null(keys) || is.null(vals) || length(keys) == 0L) {
    return(rep.int(def_num, n_out))
  }
  if (is.factor(raw_x)) {
    lvl_vals <- vals[match(levels(raw_x), keys)]
    bad_l <- is.na(lvl_vals) | !is.finite(lvl_vals)
    if (any(bad_l)) lvl_vals[bad_l] <- def_num
    codes <- as.integer(raw_x)
    res <- lvl_vals[codes]
    if (anyNA(codes)) {
      na_idx <- match(".__NA__", keys)
      na_val <- if (!is.na(na_idx) && is.finite(vals[na_idx])) vals[na_idx] else def_num
      res[is.na(codes)] <- na_val
    }
    return(as.numeric(res))
  }
  x_char <- if (is.character(raw_x)) raw_x else as.character(raw_x)
  if (anyNA(x_char)) x_char[is.na(x_char)] <- ".__NA__"
  res <- vals[match(x_char, keys)]
  bad <- is.na(res) | !is.finite(res)
  if (any(bad)) res[bad] <- def_num
  as.numeric(res)
}

.fit_groupby_mean <- function(data, gene, target_col = NULL) {
  input_cols <- gene$input_cols
  enc <- .encode_cat_codes(data[[input_cols[1]]])
  n_vec <- .prep_groupby_num(data[[input_cols[2]]])
  G <- length(enc$keys)
  fin <- !is.na(n_vec)
  global_mean <- if (any(fin)) mean(n_vec[fin]) else 0.0
  if (!is.finite(global_mean)) global_mean <- 0.0
  if (G == 0L) {
    return(list(mapping = data.table::data.table(c = character(0), val = numeric(0)), default_val = global_mean))
  }
  cnt <- tabulate(enc$codes[fin], nbins = G)
  vals <- rep(NA_real_, G)
  nz <- which(cnt > 0L)
  if (length(nz) > 0L) {
    rs <- rowsum.default(n_vec[fin], enc$codes[fin], reorder = TRUE)
    vals[nz] <- rs[, 1L] / cnt[nz]
  }
  mapping <- data.table::data.table(c = enc$keys, val = vals)
  data.table::setkey(mapping, c)
  list(mapping = mapping, default_val = global_mean)
}

.fit_groupby_quantile_helper <- function(data, gene, q_prob) {
  input_cols <- gene$input_cols
  enc <- .encode_cat_codes(data[[input_cols[1]]])
  n_vec <- .prep_groupby_num(data[[input_cols[2]]])
  G <- length(enc$keys)
  fin <- !is.na(n_vec)
  if (!any(fin) || G == 0L) {
    mapping <- data.table::data.table(c = enc$keys, val = rep(NA_real_, G))
    if (G > 0L) data.table::setkey(mapping, c)
    return(list(mapping = mapping, default_val = 0.0))
  }
  n_obs <- n_vec[fin]
  c_obs <- enc$codes[fin]
  global_q <- .type7_quantile_sorted(sort(n_obs, method = "radix"), q_prob)
  if (is.na(global_q) || !is.finite(global_q)) global_q <- 0.0
  ord <- order(c_obs, n_obs, method = "radix")
  st <- .sorted_group_type7_quantiles(c_obs[ord], n_obs[ord], G, q_prob)
  mapping <- data.table::data.table(c = enc$keys, val = st$q)
  data.table::setkey(mapping, c)
  list(mapping = mapping, default_val = global_q)
}

.fit_groupby_median <- function(data, gene, target_col = NULL) {
  .fit_groupby_quantile_helper(data, gene, 0.5)
}

.apply_groupby_lookup <- function(data, gene, state) {
  n_out <- nrow(data)
  def_val <- if (!is.null(state) && !is.null(state$default_val) && is.finite(state$default_val)) state$default_val else 0.0
  if (n_out == 0L) return(numeric(0))
  x <- data[[gene$input_cols[1]]]
  if (is.null(x) || length(x) == 0L || is.null(state) || is.null(state$mapping)) {
    return(rep(def_val, n_out))
  }
  .lookup_groupby_vec(x, state$mapping$c, state$mapping$val, def_val)
}

evo_transformers$groupby_mean <- create_transformer(
  name = "groupby_mean",
  type = "mixed_binary",
  input_type = "mixed",
  fit_func = .fit_groupby_mean,
  apply_func = .apply_groupby_lookup,
  name_generator = function(gene) .gene_col_name(gene, "gbm")
)

evo_transformers$groupby_sd <- create_transformer(
  name = "groupby_sd",
  type = "mixed_binary",
  input_type = "mixed",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    enc <- .encode_cat_codes(data[[input_cols[1]]])
    n_vec <- .prep_groupby_num(data[[input_cols[2]]])
    G <- length(enc$keys)
    fin <- !is.na(n_vec)
    global_sd <- if (sum(fin) > 1L) .safe_sd(n_vec[fin]) else 0.0
    if (is.na(global_sd) || !is.finite(global_sd)) global_sd <- 0.0
    vals <- numeric(G)
    if (any(fin) && G > 0L) {
      n_obs <- n_vec[fin]
      c_obs <- enc$codes[fin]
      g_mean <- mean(n_obs)
      nc_obs <- n_obs - g_mean
      cnt <- tabulate(c_obs, nbins = G)
      nz <- which(cnt > 0L)
      if (length(nz) > 0L) {
        rs <- rowsum.default(cbind(nc_obs, nc_obs * nc_obs), c_obs, reorder = TRUE)
        s1 <- numeric(G); s2 <- numeric(G)
        s1[nz] <- rs[, 1L]; s2[nz] <- rs[, 2L]
        ge2 <- which(cnt >= 2L)
        if (length(ge2) > 0L) {
          vals[ge2] <- sqrt(pmax(0.0, (s2[ge2] - (s1[ge2] * s1[ge2]) / cnt[ge2]) / (cnt[ge2] - 1.0)))
        }
      }
      vals[!is.finite(vals)] <- 0.0
    }
    mapping <- data.table::data.table(c = enc$keys, val = vals)
    if (G > 0L) data.table::setkey(mapping, c)
    list(mapping = mapping, default_val = global_sd)
  },
  apply_func = .apply_groupby_lookup,
  name_generator = function(gene) .gene_col_name(gene, "gbsd")
)

.fit_groupby_extrema <- function(data, gene) {
  input_cols <- gene$input_cols
  enc <- .encode_cat_codes(data[[input_cols[1]]])
  n_vec <- .prep_groupby_num(data[[input_cols[2]]])
  G <- length(enc$keys)
  fin <- !is.na(n_vec)
  min_vals <- rep(NA_real_, G)
  max_vals <- rep(NA_real_, G)
  if (!any(fin) || G == 0L) {
    return(list(keys = enc$keys, min_vals = min_vals, max_vals = max_vals, global_min = 0.0, global_max = 0.0, G = G))
  }
  n_obs <- n_vec[fin]
  c_obs <- enc$codes[fin]
  global_min <- min(n_obs)
  global_max <- max(n_obs)
  ord <- order(c_obs, n_obs, method = "radix")
  cs <- c_obs[ord]
  ns <- n_obs[ord]
  cnt <- tabulate(cs, nbins = G)
  present <- which(cnt > 0L)
  ends <- cumsum(cnt[present])
  starts <- ends - cnt[present] + 1L
  min_vals[present] <- ns[starts]
  max_vals[present] <- ns[ends]
  list(keys = enc$keys, min_vals = min_vals, max_vals = max_vals, global_min = global_min, global_max = global_max, G = G)
}

evo_transformers$groupby_max <- create_transformer(
  name = "groupby_max",
  type = "mixed_binary",
  input_type = "mixed",
  fit_func = function(data, gene, target_col = NULL) {
    ex <- .fit_groupby_extrema(data, gene)
    mapping <- data.table::data.table(c = ex$keys, val = ex$max_vals)
    if (ex$G > 0L) data.table::setkey(mapping, c)
    list(mapping = mapping, default_val = ex$global_max)
  },
  apply_func = .apply_groupby_lookup,
  name_generator = function(gene) .gene_col_name(gene, "gbmx")
)

evo_transformers$groupby_min <- create_transformer(
  name = "groupby_min",
  type = "mixed_binary",
  input_type = "mixed",
  fit_func = function(data, gene, target_col = NULL) {
    ex <- .fit_groupby_extrema(data, gene)
    mapping <- data.table::data.table(c = ex$keys, val = ex$min_vals)
    if (ex$G > 0L) data.table::setkey(mapping, c)
    list(mapping = mapping, default_val = ex$global_min)
  },
  apply_func = .apply_groupby_lookup,
  name_generator = function(gene) .gene_col_name(gene, "gbmn")
)

# --- STATEFUL MULTIVARIATE TRANSFORMERS (ADDITIONAL) ---

# Group-by Ratio
evo_transformers$groupby_ratio <- create_transformer(
  name = "groupby_ratio",
  type = "mixed_binary",
  input_type = "mixed",
  fit_func = .fit_groupby_mean,
  apply_func = function(data, gene, state) {
    if (is.null(state) || is.null(state$mapping)) return(rep(0, nrow(data)))
    x_num <- .to_numeric(data[[gene$input_cols[2]]])
    means <- .apply_groupby_lookup(data, gene, state)
    res <- x_num / means
    bad <- !is.finite(res) | (means == 0)
    if (any(bad)) res[bad] <- 0.0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "gbr")
)

# Group-by Z-Score
evo_transformers$groupby_zscore <- create_transformer(
  name = "groupby_zscore",
  type = "mixed_binary",
  input_type = "mixed",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    enc <- .encode_cat_codes(data[[input_cols[1]]])
    n_vec <- .prep_groupby_num(data[[input_cols[2]]])
    G <- length(enc$keys)
    fin <- !is.na(n_vec)
    global_mean <- if (any(fin)) mean(n_vec[fin]) else 0.0
    if (!is.finite(global_mean)) global_mean <- 0.0
    global_sd <- if (sum(fin) > 1L) .safe_sd(n_vec[fin]) else 0.0
    if (!is.finite(global_sd)) global_sd <- 0.0

    mean_vals <- rep(NA_real_, G)
    sd_vals <- numeric(G)
    if (any(fin) && G > 0L) {
      n_obs <- n_vec[fin]
      c_obs <- enc$codes[fin]
      nc_obs <- n_obs - global_mean
      cnt <- tabulate(c_obs, nbins = G)
      nz <- which(cnt > 0L)
      if (length(nz) > 0L) {
        rs <- rowsum.default(cbind(n_obs, nc_obs, nc_obs * nc_obs), c_obs, reorder = TRUE)
        mean_vals[nz] <- rs[, 1L] / cnt[nz]
        s1 <- numeric(G); s2 <- numeric(G)
        s1[nz] <- rs[, 2L]; s2[nz] <- rs[, 3L]
        ge2 <- which(cnt >= 2L)
        if (length(ge2) > 0L) {
          sd_vals[ge2] <- sqrt(pmax(0.0, (s2[ge2] - (s1[ge2] * s1[ge2]) / cnt[ge2]) / (cnt[ge2] - 1.0)))
        }
      }
      sd_vals[!is.finite(sd_vals)] <- 0.0
    }
    mapping <- data.table::data.table(c = enc$keys, mean_val = mean_vals, sd_val = sd_vals)
    if (G > 0L) data.table::setkey(mapping, c)
    list(mapping = mapping, default_mean = global_mean, default_sd = global_sd)
  },
  apply_func = function(data, gene, state) {
    n_out <- nrow(data)
    if (n_out == 0L) return(numeric(0))
    if (is.null(state) || is.null(state$mapping)) return(rep(0, n_out))
    input_cols <- gene$input_cols
    raw_cat <- data[[input_cols[1]]]
    x_num <- .to_numeric(data[[input_cols[2]]])
    def_m <- if (!is.null(state$default_mean) && is.finite(state$default_mean)) state$default_mean else 0.0
    def_s <- if (!is.null(state$default_sd) && is.finite(state$default_sd)) state$default_sd else 0.0
    means <- .lookup_groupby_vec(raw_cat, state$mapping$c, state$mapping$mean_val, def_m)
    sds <- .lookup_groupby_vec(raw_cat, state$mapping$c, state$mapping$sd_val, def_s)
    res <- (x_num - means) / sds
    bad <- !is.finite(res) | (sds == 0)
    if (any(bad)) res[bad] <- 0.0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "gbz")
)

# Group-by Median
evo_transformers$groupby_median <- create_transformer(
  name = "groupby_median",
  type = "mixed_binary",
  input_type = "mixed",
  fit_func = .fit_groupby_median,
  apply_func = .apply_groupby_lookup,
  name_generator = function(gene) .gene_col_name(gene, "gbmed")
)

# Group-by Quantile (Q1 or Q3)
evo_transformers$groupby_quantile <- create_transformer(
  name = "groupby_quantile",
  type = "mixed_binary",
  input_type = "mixed",
  fit_func = function(data, gene, target_col = NULL) {
    q <- if (!is.null(gene$params$q)) as.numeric(gene$params$q) else 0.25
    .fit_groupby_quantile_helper(data, gene, q)
  },
  apply_func = .apply_groupby_lookup,
  name_generator = function(gene) .gene_col_name(gene, "gbq")
)

# Group-by Signed Log (composite: deviation from group mean with signed log damping)
evo_transformers$groupby_signed_log <- create_transformer(
  name = "groupby_signed_log",
  type = "mixed_binary",
  input_type = "mixed",
  output_type = "numeric",
  fit_func = .fit_groupby_mean,
  apply_func = function(data, gene, state) {
    x_num <- .to_numeric(data[[gene$input_cols[2]]])
    means <- .apply_groupby_lookup(data, gene, state)
    diff <- x_num - means
    res <- sign(diff) * log1p(abs(diff))
    res[!is.finite(res)] <- 0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "gbslog")
)

# Group-by Difference from Mean (additive centered deviation: x_num - group_mean)
evo_transformers$groupby_diff <- create_transformer(
  name = "groupby_diff",
  type = "mixed_binary",
  input_type = "mixed",
  output_type = "numeric",
  fit_func = .fit_groupby_mean,
  apply_func = function(data, gene, state) {
    x_num <- .to_numeric(data[[gene$input_cols[2]]])
    means <- .apply_groupby_lookup(data, gene, state)
    res <- x_num - means
    res[!is.finite(res)] <- 0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "gbd")
)

# Group-by Difference from Median (robust centered deviation: x_num - group_median)
evo_transformers$groupby_median_diff <- create_transformer(
  name = "groupby_median_diff",
  type = "mixed_binary",
  input_type = "mixed",
  output_type = "numeric",
  fit_func = .fit_groupby_median,
  apply_func = function(data, gene, state) {
    x_num <- .to_numeric(data[[gene$input_cols[2]]])
    medians <- .apply_groupby_lookup(data, gene, state)
    res <- x_num - medians
    res[!is.finite(res)] <- 0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "gbmd")
)

# Group-by Range Position: normalized position (x_num - group_min) / (group_max - group_min) in [0, 1]
evo_transformers$groupby_range_pos <- create_transformer(
  name = "groupby_range_pos",
  type = "mixed_binary",
  input_type = "mixed",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    ex <- .fit_groupby_extrema(data, gene)
    mapping <- data.table::data.table(c = ex$keys, min_val = ex$min_vals, max_val = ex$max_vals)
    if (ex$G > 0L) data.table::setkey(mapping, c)
    list(mapping = mapping, default_min = ex$global_min, default_max = ex$global_max)
  },
  apply_func = function(data, gene, state) {
    n_out <- nrow(data)
    if (n_out == 0L) return(numeric(0))
    if (is.null(state) || is.null(state$mapping)) return(rep(0.5, n_out))
    input_cols <- gene$input_cols
    raw_cat <- data[[input_cols[1]]]
    x_num <- .to_numeric(data[[input_cols[2]]])
    def_min <- if (!is.null(state$default_min) && is.finite(state$default_min)) state$default_min else 0.0
    def_max <- if (!is.null(state$default_max) && is.finite(state$default_max)) state$default_max else 0.0
    mins <- .lookup_groupby_vec(raw_cat, state$mapping$c, state$mapping$min_val, def_min)
    maxs <- .lookup_groupby_vec(raw_cat, state$mapping$c, state$mapping$max_val, def_max)
    rng <- maxs - mins
    res <- (x_num - mins) / rng
    bad_rng <- !is.finite(rng) | (rng <= 1e-12)
    res <- pmin(1.0, pmax(0.0, res))
    bad <- bad_rng | !is.finite(res)
    if (any(bad)) res[bad] <- 0.5
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "gbrp")
)

.extract_sorted_knots <- function(x, max_knots = 256L) {
  x_clean <- x[!is.na(x) & is.finite(x)]
  if (length(x_clean) == 0L) return(numeric(0))
  if (length(x_clean) <= max_knots) {
    sort(x_clean, method = "radix")
  } else {
    as.numeric(stats::quantile(x_clean, probs = seq(0, 1, length.out = max_knots), names = FALSE, na.rm = TRUE))
  }
}

.eval_midrank_knots <- function(v, knots) {
  L <- length(knots)
  if (L == 0L) return(rep(0.5, length(v)))
  res <- rep(0.5, length(v))
  fin <- !is.na(v) & is.finite(v)
  if (!any(fin)) return(res)
  vf <- v[fin]
  r_high <- findInterval(vf, knots)
  r_low <- findInterval(vf, knots, left.open = TRUE)
  res[fin] <- (r_high + r_low) / (2.0 * L)
  res
}

# Group-by Within-Group Percentile Rank in [0, 1]
evo_transformers$groupby_rank <- create_transformer(
  name = "groupby_rank",
  type = "mixed_binary",
  input_type = "mixed",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    enc <- .encode_cat_codes(data[[input_cols[1]]])
    x_num <- .prep_groupby_num(data[[input_cols[2]]])
    global_knots <- .extract_sorted_knots(x_num)
    G <- length(enc$keys)
    group_knots <- vector("list", G)
    names(group_knots) <- enc$keys
    fin <- !is.na(x_num)
    if (any(fin) && G > 0L) {
      c_obs <- enc$codes[fin]
      n_obs <- x_num[fin]
      ord <- order(c_obs, n_obs, method = "radix")
      cs <- c_obs[ord]
      ns <- n_obs[ord]
      cnt <- tabulate(cs, nbins = G)
      present <- which(cnt > 0L)
      ends <- cumsum(cnt[present])
      starts <- ends - cnt[present] + 1L
      probs_k <- seq(0, 1, length.out = 256L)
      for (idx_p in seq_along(present)) {
        g <- present[idx_p]
        m <- cnt[g]
        slice_v <- ns[starts[idx_p]:ends[idx_p]]
        if (m <= 256L) {
          group_knots[[g]] <- slice_v
        } else {
          # Type-7 quantiles directly on already-sorted slice_v (zero re-sorting!)
          idx_f <- 1.0 + (m - 1.0) * probs_k
          fl <- floor(idx_f)
          cl <- ceiling(idx_f)
          lo <- as.integer(fl)
          hi <- as.integer(cl)
          h <- idx_f - fl
          ql <- slice_v[lo]
          qh <- slice_v[hi]
          group_knots[[g]] <- ifelse(h > 0.0 & qh != ql, (1.0 - h) * ql + h * qh, ql)
        }
      }
      if (any(cnt == 0L)) {
        for (g0 in which(cnt == 0L)) group_knots[[g0]] <- numeric(0)
      }
    }
    list(group_knots = group_knots, global_knots = global_knots)
  },
  apply_func = function(data, gene, state) {
    n_rows <- nrow(data)
    if (n_rows == 0L) return(numeric(0))
    if (is.null(state) || is.null(state$group_knots)) return(rep(0.5, n_rows))
    input_cols <- gene$input_cols
    enc <- .encode_cat_codes(data[[input_cols[1]]])
    x_num <- .prep_groupby_num(data[[input_cols[2]]])
    res <- rep.int(0.5, n_rows)
    G <- length(enc$keys)
    if (G == 0L) return(res)

    ord_c <- order(enc$codes, method = "radix")
    cs <- enc$codes[ord_c]
    cnt <- tabulate(cs, nbins = G)
    present <- which(cnt > 0L)
    ends <- cumsum(cnt[present])
    starts <- ends - cnt[present] + 1L
    gk_names <- names(state$group_knots)
    match_g <- match(enc$keys, gk_names)

    for (idx_p in seq_along(present)) {
      g <- present[idx_p]
      row_idx <- ord_c[starts[idx_p]:ends[idx_p]]
      mk <- match_g[g]
      knots <- if (!is.na(mk)) state$group_knots[[mk]] else NULL
      if (is.null(knots) || length(knots) < 2L) knots <- state$global_knots
      res[row_idx] <- .eval_midrank_knots(x_num[row_idx], knots)
    }
    res[!is.finite(res)] <- 0.5
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "gbrnk")
)

# Group-by Number of Unique Categories (cat1 -> unique count of cat2)
evo_transformers$groupby_nunique <- create_transformer(
  name = "groupby_nunique",
  type = "binary",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    enc1 <- .encode_cat_codes(data[[input_cols[1]]])
    G1 <- length(enc1$keys)
    c2 <- data[[input_cols[2]]]
    vals <- numeric(G1)
    if (G1 > 0L && length(c2) > 0L) {
      valid2 <- !is.na(c2)
      if (any(valid2)) {
        c1_v <- enc1$codes[valid2]
        c2_v <- if (is.factor(c2)) as.integer(c2)[valid2] else match(c2[valid2], unique(c2[valid2]))
        m2 <- max(c2_v)
        pair_id <- (as.double(c1_v) - 1.0) * as.double(m2) + as.double(c2_v)
        u_pairs <- unique(pair_id)
        u_c1 <- as.integer(floor((u_pairs - 1.0) / as.double(m2))) + 1L
        vals <- as.numeric(tabulate(u_c1, nbins = G1))
      }
    }
    mapping <- data.table::data.table(c = enc1$keys, val = vals)
    if (G1 > 0L) data.table::setkey(mapping, c)
    def_val <- if (G1 > 0L) stats::median(vals, na.rm = TRUE) else 0.0
    if (is.na(def_val) || !is.finite(def_val)) def_val <- 0.0
    list(mapping = mapping, default_val = def_val)
  },
  apply_func = .apply_groupby_lookup,
  name_generator = function(gene) .gene_col_name(gene, "gbnu")
)

# Group-by Valid Observation Count (cat1 -> count of finite numeric observations)
evo_transformers$groupby_count <- create_transformer(
  name = "groupby_count",
  type = "mixed_binary",
  input_type = "mixed",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    enc <- .encode_cat_codes(data[[input_cols[1]]])
    n_vec <- .prep_groupby_num(data[[input_cols[2]]])
    G <- length(enc$keys)
    fin <- !is.na(n_vec)
    cnt <- if (G > 0L) as.numeric(tabulate(enc$codes[fin], nbins = G)) else numeric(0)
    mapping <- data.table::data.table(c = enc$keys, val = cnt)
    if (G > 0L) data.table::setkey(mapping, c)
    list(mapping = mapping, default_val = 0.0)
  },
  apply_func = .apply_groupby_lookup,
  name_generator = function(gene) .gene_col_name(gene, "gbcnt")
)
